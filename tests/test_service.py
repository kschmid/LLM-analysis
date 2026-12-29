"""Black-box checks with real processes, Unix sockets and synthetic data only."""

import asyncio
import json
import os
import subprocess
import sys
import time

import pytest
import yaml
from conftest import EP, EXAMPLES

from llm_analysis.files import Conflict
from llm_analysis.service import Request, address, request
from llm_analysis.storage import verify

# QEMU can spend several seconds starting Python before the service
# even parses an argument. Keep task and RPC timeouts independent of it.
PROCESS_GRACE = float(os.environ.get("LLM_ANALYSIS_TEST_STARTUP_GRACE", "0"))


def cli(root, *args):
    return [
        sys.executable,
        "-m",
        "llm_analysis",
        "--root",
        str(root),
        "--config",
        str(root / "installation.yaml"),
        *args,
    ]


def call(root, *args):
    return subprocess.run(
        cli(root, *args),
        capture_output=True,
        text=True,
        timeout=15 + PROCESS_GRACE,
        env={**os.environ, "PYTHONPATH": str(EXAMPLES.parent / "src")},
    )


def rpc(root, action, **kwargs):
    async def once():
        return await asyncio.wait_for(request(root, Request(action=action, **kwargs)), timeout=5)

    return asyncio.run(once())


def wait_for(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        time.sleep(0.03)
    pytest.fail("Timed out waiting for scheduler")


@pytest.fixture
def config(tmp_path):
    for p in EXAMPLES.glob("*.yaml"):
        (tmp_path / p.name).write_bytes(p.read_bytes())
    return tmp_path


def duration(root, seconds):
    f = root / "fixtures.yaml"
    data = yaml.safe_load(f.read_text())
    for item in data["benchmarks"]["example-text"]["tasks"]:
        item["seconds"] = seconds
    f.write_text(yaml.safe_dump(data))


@pytest.fixture
def start(config):
    procs = []

    def boot():
        proc = subprocess.Popen(
            cli(config, "serve"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": str(EXAMPLES.parent / "src")},
        )
        procs.append(proc)

        def ready():
            if proc.poll() is not None:
                pytest.fail(proc.stderr.read().decode())
            try:
                return rpc(config, "status")
            except Conflict:
                return None

        wait_for(ready, timeout=8 + PROCESS_GRACE)
        return proc

    yield boot
    for p in procs:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=5)
        p.stdout.close()
        p.stderr.close()
    address(config).unlink(missing_ok=True)


def test_preview_validation_catalog(config):
    plan = str(config / "single-task.yaml")
    preview = call(config, "submit", plan, "--endpoint", EP, "--json")
    assert preview.returncode == 0
    assert json.loads(preview.stdout)["total"] == 1
    assert not (config / "state").exists()
    assert call(config, "submit", plan, "--endpoint", EP, "--wait").returncode == 2
    assert call(config, "submit", plan, "--endpoint", EP, "--apply").returncode == 3
    assert (
        call(config, "validate", "installation", str(config / "installation.yaml")).returncode == 0
    )
    assert "properties" in json.loads(call(config, "schema", "endpoint").stdout)
    assert call(config, "catalog").returncode == 0


def test_cli_end_to_end(config, start):
    proc = start()
    # All attempts use the same context on this endpoint, even a lone retry.
    cmd = (
        "submit",
        str(config / "plan.yaml"),
        "--endpoint",
        "demo-basic",
        "--apply",
        "--wait",
        "--json",
    )
    run = call(config, *cmd)
    assert run.returncode == 0, run.stderr
    info = json.loads(run.stdout)
    assert info["jobs"]["completed"] == 12 and info["reused"] == 0
    assert len(info["incidents"]) == 4
    pid = info["plan_id"]
    assert call(config, "verify", str(config / "archive" / pid)).returncode == 0
    before = (config / "results.csv").read_bytes()
    assert json.loads(call(config, *cmd).stdout)["reused"] == 12
    assert (config / "results.csv").read_bytes() == before
    assert "completed" in call(config, "status", pid).stdout
    assert call(config, "shutdown").returncode == 0
    assert proc.wait(timeout=5) == 0


def test_simultaneous_submit_and_pause(config, start, single):
    duration(config, 1)
    proc = start()

    async def race():
        q = Request(action="submit", plan=single, endpoint=EP)
        return await asyncio.gather(request(config, q), request(config, q), return_exceptions=True)

    results = asyncio.run(race())
    assert len([r for r in results if isinstance(r, Conflict)]) == 1
    pid = next(r["plan_id"] for r in results if isinstance(r, dict))
    assert pid in str(next(r for r in results if isinstance(r, Conflict)))
    wait_for(lambda: rpc(config, "status", target=pid)["jobs"]["running"])
    rpc(config, "pause", target="all", immediate=True)
    wait_for(lambda: rpc(config, "status", target=pid)["state"] == "paused")
    proc.kill()
    proc.wait(timeout=5)
    proc = start()
    assert rpc(config, "status", target=pid)["state"] == "paused"
    rpc(config, "resume", target=pid)
    wait_for(lambda: rpc(config, "status", target=pid)["jobs"]["running"])
    rpc(config, "cancel", target=pid, immediate=True)
    wait_for(lambda: rpc(config, "status", target=pid)["state"] == "cancelled")
    assert verify(config / "archive" / pid).status == "cancelled"


def test_abrupt_exit_after_dispatch(config, start, single):
    duration(config, 0.8)
    proc = start()
    pid = rpc(config, "submit", endpoint=EP, plan=single)["plan_id"]
    wait_for(lambda: rpc(config, "status", target=pid)["jobs"]["running"])
    proc.kill()
    proc.wait(timeout=5)
    start()
    wait_for(lambda: rpc(config, "status", target=pid)["state"] == "completed")
    info = rpc(config, "status", target=pid)
    assert info["items"][0]["attempts"] == 2
    assert info["items"][0]["retry_count"] == 1
    assert len(list((config / "archive" / pid / "attempts").glob("*.json"))) == 2


def test_graceful_shutdown_and_wait(config, start, single):
    duration(config, 0.8)
    single.entries[0].tasks = ["extract-date"]
    single.entries[0].repetitions = 2
    single.entries[0].parallelism = 1
    proc = start()
    pid = rpc(config, "submit", endpoint=EP, plan=single)["plan_id"]
    wait_for(lambda: rpc(config, "status", target=pid)["jobs"]["running"])
    # Persist intent before spawning a second interpreter. Its startup time
    # should never determine whether the running job wins a race against pause.
    rpc(config, "pause", target="all")
    paused = call(config, "pause", "--all", "--wait")
    assert paused.returncode == 0 and json.loads(paused.stdout)["state"] == "paused"
    jobs = rpc(config, "status", target=pid)["jobs"]
    assert jobs["running"] == 0 and jobs["completed"] == 1 and jobs["pending"] == 1
    rpc(config, "shutdown")
    assert proc.wait(timeout=5) == 0
    start()
    assert rpc(config, "status", target=pid)["state"] == "paused"
    assert call(config, "resume", pid, "--wait").returncode == 0
    assert rpc(config, "status", target=pid)["state"] == "completed"


def test_admission_reopens_and_archives_work_offline(config, start):
    proc = start()
    assert call(config, "pause", "--all", "--wait").returncode == 0
    cmd = (
        "submit",
        str(config / "single-task.yaml"),
        "--endpoint",
        EP,
        "--apply",
        "--wait",
        "--json",
    )
    assert call(config, *cmd).returncode == 3
    assert call(config, "resume", "--all").returncode == 0
    pid = json.loads(call(config, *cmd).stdout)["plan_id"]
    assert call(config, "shutdown").returncode == 0
    assert proc.wait(timeout=5) == 0
    (config / "installation.yaml").unlink()
    assert json.loads(call(config, "status", pid, "--json").stdout)["state"] == "completed"
    assert call(config, "catalog").returncode == 0


def test_service_with_local_measurement_runner(config, workspace):
    """Run a real local read with a Python consumer. No fixture executor or network."""
    from dataclasses import replace

    from llm_analysis.config import Plan
    from llm_analysis.execution import Outcome, local_usage
    from llm_analysis.files import file_digest, load_config
    from llm_analysis.protocols import Result
    from llm_analysis.scheduler import Scheduler
    from llm_analysis.service import SchedulerService

    async def run():
        workspace.suites["example-text"].harness = "test-local-reader"
        workspace.suites["example-text"].scorer = "read-length"
        file = config / "measurements.yaml"
        source = file.read_bytes()
        plan = load_config(file, Plan)
        workspace.workers.pop("worker-b")
        worker = workspace.workers["worker-a"]
        worker.capacity.cpu_vcpu = 2
        worker.capacity.memory_mib = 3500
        worker.capacity.disk_mib = 1024
        workspace.resources.headroom.cpu_vcpu = 0
        workspace.resources.headroom.memory_mib = 0
        # The sampler must be usable without an inference service. Only one host is bound.
        usage = local_usage(config)
        assert usage(worker).used.memory_mib >= 0
        from llm_analysis.execution import simulated_usage

        engine = Scheduler(
            replace(workspace, fixtures=None), config, simulated_usage, executor="local-test"
        )
        seen = []

        async def execute(work):
            seen.append(work.job.task)
            dest = work.native / "input"
            dest.write_bytes(source)
            return Outcome(
                Result(
                    grade_validity="not_applicable",
                    measurements={"bytes": dest.stat().st_size, "hash": file_digest(dest)},
                )
            )

        service = SchedulerService(engine, execute)
        ready = asyncio.Event()
        future = asyncio.create_task(service.serve(ready=ready))
        try:
            await asyncio.wait_for(ready.wait(), timeout=3)
            pid = (await request(config, Request(action="submit", plan=plan, endpoint=EP)))[
                "plan_id"
            ]
            async with asyncio.timeout(5):
                while True:
                    data = await request(config, Request(action="status", target=pid))
                    if data["state"] == "completed":
                        break
                    await asyncio.sleep(0.01)
            assert seen == ["short-answer", "extract-date"]
            rows = list(engine.archive.rows())
            assert len(rows) == 2
            assert all(json.loads(r["measurements"])["hash"] == file_digest(file) for r in rows)
            assert all(r["score"] == "" and r["status"] == "measured" for r in rows)
        finally:
            service.stop()
            await future

    asyncio.run(run())


def test_watcher_jsonlines_does_not_interrupt_work(config, start, single):
    duration(config, 60)
    start()
    pid = rpc(config, "submit", endpoint=EP, plan=single)["plan_id"]
    wait_for(lambda: rpc(config, "status", target=pid)["jobs"]["running"])
    rpc(config, "pause", target=pid)
    current = rpc(config, "status", target=pid)
    aid = current["active_jobs"][0]["attempt_id"]
    watcher = subprocess.Popen(
        cli(config, "status", pid, "--watch", "--json"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": str(EXAMPLES.parent / "src")},
    )
    try:
        import select

        for _ in range(2):
            assert select.select([watcher.stdout], [], [], 10 + PROCESS_GRACE)[0]
            line = json.loads(watcher.stdout.readline())
            assert line["schema_version"] == 1 and line["active_jobs"][0]["attempt_id"] == aid
            assert line["eta"]["reason"] == "pausing"
    finally:
        watcher.terminate()
        _, err = watcher.communicate(timeout=10)
    assert not err
    assert rpc(config, "status", target=pid)["active_jobs"][0]["attempt_id"] == aid
    rpc(config, "cancel", target=pid, immediate=True)
    wait_for(lambda: rpc(config, "status", target=pid)["state"] == "cancelled")


def test_reuse_after_a_solo_retry_preserves_each_effective_window(engine, single):
    from conftest import OUTAGE, PASS, ZERO

    single.entries[0].parallelism = 2
    single.entries[0].repetitions = 2
    with engine.ownership():
        original = engine.submit(single, EP)
        a, b = engine.issue(), engine.issue()
        assert a.active.claim.context == b.active.claim.context == 16384
        engine.finish(a.active, OUTAGE)
        engine.finish(b.active, ZERO)
        retry = engine.issue()
        assert retry.job.id == a.job.id and retry.active.claim.context == 65536
        engine.finish(retry.active, PASS)
        engine.archive.verify(original)
        # Reusing the full-window result leaves the other job on its own.
        # Its valid smaller-window zero remains available for other queries.
        second = engine.submit(single, EP)
        from llm_analysis.status import status

        assert status(engine, second)["reused"] == 1
        work = engine.issue()
        assert work.job.repetition == b.job.repetition and work.active.claim.context == 65536
        engine.finish(work.active, ZERO)
        engine.archive.verify(second)
        assert len(engine.prepare(single, EP).reuse) == 2
