"""Fault injection at dispatch, receipt and storage boundaries."""

import asyncio
import shutil
import threading
from pathlib import Path

import pytest
from conftest import EXAMPLES
from test_initialization import packages, prepared  # noqa: F401
from test_native_execution import emit_evalscope, journal_requests, proofs
from test_remote import EP, LocalLink, pair, reserve, running, wait_for, zero_case  # noqa: F401

from llm_analysis.bench import host, launch
from llm_analysis.bench.runner import NativeRunner
from llm_analysis.config import Plan
from llm_analysis.files import Conflict, Invalid, write_json
from llm_analysis.installation import load_workspace
from llm_analysis.monitoring import Activity
from llm_analysis.remote import agent as workers
from llm_analysis.remote import transfer
from llm_analysis.remote.agent import Agent, journal
from llm_analysis.remote.coordinator import Cluster
from llm_analysis.remote.protocol import Dispatch, Request, ticket
from llm_analysis.remote.transfer import Space
from llm_analysis.service import Request as Command
from llm_analysis.status import status


def test_worker_directory_rename_committed_before_sync_failure(
    workspace, tmp_path, monkeypatch, single
):
    agent, cluster, link = pair(workspace, tmp_path)
    agent.restore()

    def no_sync(path):
        assert path == agent.live
        raise OSError("no space left")

    async def run():
        with cluster.engine.ownership():
            req = await reserve(agent, cluster, single)
            key = req.ticket
            with monkeypatch.context() as m:
                m.setattr(workers, "sync_dir", no_sync)
                with pytest.raises(OSError):
                    await link(req)
            assert (agent.live / key.attempt / "dispatch.json").exists()
            assert not agent.entries
            assert agent.usage.stale and agent.io_failed
            with pytest.raises(Conflict):
                await link(Request(action="observe", ticket=key))
            assert not list(agent.done.iterdir())
        fresh = Agent(workspace, agent.root, agent.worker.id)
        link.agent = fresh
        async with running(fresh, cluster):
            await wait_for(lambda: key.plan not in cluster.engine.plans)
            assert [r["score"] for r in cluster.engine.archive.rows()] == ["", "1.0"]
            assert status(cluster.engine, key.plan)["retries"] == 1

    asyncio.run(run())


def test_shutdown_awaits_transfer_writer(workspace, tmp_path, monkeypatch, single):
    agent, cluster, _ = pair(workspace, tmp_path)
    original = transfer._install
    entered = threading.Event()
    release = threading.Event()
    completed = threading.Event()

    def slow(*args):
        entered.set()
        assert release.wait(12)
        original(*args)
        completed.set()

    monkeypatch.setattr(transfer, "_install", slow)

    async def run():
        async with running(agent):
            ready = asyncio.Event()
            pending = asyncio.create_task(cluster.serve(ready=ready))
            try:
                await wait_for(ready.is_set)
                pid = (await cluster.command(Command(action="submit", plan=single, endpoint=EP)))[
                    "plan_id"
                ]
                await wait_for(entered.is_set)
                attempt = cluster.engine.running[0]
                pending.cancel()
                await asyncio.sleep(0.1)
                other = Cluster(cluster.engine.workspace, cluster.engine.root)
                assert not pending.done()
                with pytest.raises(Conflict), other.engine.ownership():
                    pass
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert completed.is_set()
            other.links[agent.worker.id] = cluster.links[agent.worker.id]
            async with running(other):
                await wait_for(lambda: pid not in other.engine.plans)
                assert len(list(other.engine.archive.folder(pid).rglob(attempt.id))) == 1
                assert [r["score"] for r in other.engine.archive.rows()] == ["", "1.0"]

    asyncio.run(run())


def test_archive_space_includes_earlier_attempts_and_local_work(tmp_path, monkeypatch):
    mb = 1 << 20
    disk = shutil.disk_usage(tmp_path)
    free = 31 * mb
    monkeypatch.setattr(shutil, "disk_usage", lambda _: disk._replace(free=free))
    first = Space(tmp_path, tmp_path, 0)
    first.check(10 * mb, 10 * mb)
    free -= 10 * mb
    later = Space(tmp_path, tmp_path, 0, pending=10 * mb, local=mb)
    assert later.admission() == 10
    with pytest.raises(Invalid, match="insufficient_evidence_space"):
        later.check(10 * mb, 10 * mb)
    later.check(0, 10 * mb)
    with pytest.raises(Invalid):
        later.check(1, 10 * mb)


@pytest.mark.parametrize("constrained", ["archive", "state"])
def test_split_volume_capacity(tmp_path, monkeypatch, constrained):
    from types import SimpleNamespace

    archive = tmp_path / "archive"
    archive.mkdir()
    disk = shutil.disk_usage(tmp_path)
    original = Path.stat

    def stat(path, *args, **kwargs):
        if path == archive:
            return SimpleNamespace(st_dev=-1)
        return original(path, *args, **kwargs)

    def usage(path):
        is_archive = path == archive
        return disk._replace(free=(18 if is_archive == (constrained == "archive") else 100) << 20)

    with monkeypatch.context() as m:
        m.setattr(shutil, "disk_usage", usage)
        m.setattr(Path, "stat", stat)
        budget = Space(tmp_path, archive, 0, pending=10 << 20, local=10 << 20)
        assert budget.admission() == 16
        budget.check(8 << 20, 8 << 20)
        with pytest.raises(Invalid):
            budget.check(9 << 20, 9 << 20)


@pytest.fixture
def external_pair(tmp_path, request, monkeypatch):
    initialize, output, root = request.getfixturevalue("prepared")
    initialize()
    endpoint = tmp_path / "model.json"
    write_json(
        endpoint,
        {
            "id": "test",
            "endpoint": {"base_url": "https://example.invalid/v1", "model": "test"},
            "operating_points": [{"parallelism": 1, "context": 32768}],
            "interface": {"count_route": "analysis/count", "input_mode": "chat"},
            "reasoning_effort": "medium",
        },
    )
    installation = tmp_path / "installation.json"
    data = {
        "inventory": str(EXAMPLES / "workers.yaml"),
        "endpoints": [endpoint.name],
        "prepared": [{"lock": output.name, "venv": "venv"}],
    }
    write_json(installation, data)
    w = load_workspace(installation)
    monkeypatch.setattr(host, "packages", packages)
    monkeypatch.setattr(host, "python", lambda venv: ["python", "-I", "-B"])
    monkeypatch.setattr(host, "probe", lambda *a: {"proofs": proofs()})
    monkeypatch.setattr(workers, "verify_host", lambda _: None)
    data["prepared"][0].pop("venv")
    name = "worker-b"
    data["remotes"] = {name: {"host": "worker", "root": str(root)}}
    write_json(installation, data)
    central = load_workspace(installation)
    central.workers.pop("worker-a")

    def create():
        agent = Agent(w, root, name)
        agent.executor.usage = lambda w: agent.executor.native.runtime.sample(w, preview=True)
        cluster = Cluster(central, tmp_path / "scheduler")
        link = LocalLink(agent, central.remotes[name])
        cluster.links[name] = link
        return agent, cluster, link

    return create, Plan.model_validate({"benchmarks": [{"name": "suite"}]})


def test_native_remote_controlled_grade(external_pair, monkeypatch):
    create, plan = external_pair
    agent, cluster, _ = create()

    async def execute(self, work, m, venv, scratch, args, end):
        journal_requests(work.native, work)
        emit_evalscope(scratch)
        end["exit_code"] = 0

    monkeypatch.setattr(NativeRunner, "execute", execute)

    async def run():
        async with running(agent, cluster):
            pid = (await cluster.command(Command(action="submit", plan=plan, endpoint="test")))[
                "plan_id"
            ]
            await wait_for(lambda: pid not in cluster.engine.plans)
            assert [r["score"] for r in cluster.engine.archive.rows()] == ["0.0"]
            assert cluster.engine.archive.verify(pid).status == "completed"
            assert not cluster.engine.datasets.path.exists()

    asyncio.run(run())


@pytest.mark.parametrize("verdict", [True, False])
def test_stop_journal_at_worker_crash(external_pair, verdict):
    create, plan = external_pair
    agent, cluster, _link = create()
    agent.restore()
    engine = cluster.engine

    async def run():
        with engine.ownership():
            cluster.coordinator(preview=False)
            await cluster.refresh(agent.worker.id)
            pid = engine.submit(plan, "test")
            work = engine.issue()
            key = ticket(work.active)
            assignment = Dispatch.from_work(work, False)
            running_work = agent.work(assignment, Activity())
            folder = agent.live / key.attempt
            journal(folder, assignment)
            locked, venv = agent.workspace.prepared["suite"]
            write_json(running_work.native / "initialization.json", locked.model_dump())
            scratch = agent.executor.native.scratch(running_work.active)
            scratch.mkdir(parents=True)
            launch.prepare(agent.executor.native.runtime, running_work, locked, venv, scratch)
            if verdict:
                journal_requests(running_work.native, running_work)
                emit_evalscope(scratch)
            else:
                write_json(
                    running_work.native / "requests" / "000001.json",
                    {"call": 1, "faults": ["cancelled_request"]},
                )
            engine.control("pause", pid, immediate=True)
            write_json(
                folder / "stop.json",
                Request(action="interrupt", ticket=key, stop="pause").model_dump(),
            )
        restored, service, _ = create()
        engine2 = service.engine
        async with running(restored, service):
            # A committed receipt can precede publication. A real client must
            # never observe terminal status until the archive is available.
            async with asyncio.timeout(12):
                while True:
                    observed = await service.command(Command(action="status", target=pid))
                    if observed["state"] in ("paused", "completed"):
                        break
                    await asyncio.sleep(0.025)
            assert not engine2.running
            if verdict:
                assert observed["state"] == "completed"
                assert status(engine2, pid)["state"] == "completed"
                assert [r["score"] for r in engine2.archive.rows()] == ["0.0"]
            else:
                live = engine2.plans[pid]
                assert live.state == "paused"
                progress = live.jobs[key.job]
                assert (
                    progress.state == "pending"
                    and progress.attempts[0].category == "operator_interruption"
                )
                assert not progress.attempts[0].retry

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["api_request", "sidecar"])
def test_worker_policy_changes_after_reservation(workspace, tmp_path, single, kind):
    agent, cluster, _ = pair(workspace, tmp_path)
    agent.restore()

    async def run():
        with cluster.engine.ownership():
            req = await reserve(agent, cluster, single)
            assert not agent.entries
            workspace.resources.fallbacks[kind].cpu_vcpu = 100
            new = Agent(workspace, agent.root, agent.worker.id)
            new.restore()
            with pytest.raises(Invalid, match="identity"):
                await new.handle(req)
            assert not new.entries

    asyncio.run(run())


@pytest.mark.parametrize("event", ["before", "after"])
def test_worker_execution_precedes_receipt_and_determines_resolution(
    workspace, tmp_path, single, event
):
    from llm_analysis.files import read_json

    agent, cluster, link = pair(workspace, tmp_path)
    workspace.recovery.infrastructure_retries.max_retries_per_job = 0
    tasks = ["extract-date", "short-answer"]
    single.benchmarks[0].tasks = tasks if event == "before" else tasks[::-1]
    single.benchmarks[0].parallelism = 2
    engine = cluster.engine
    agent.restore()

    async def run():
        with engine.ownership():
            cluster.coordinator(preview=False)
            await cluster.refresh(agent.worker.id)
            pid = engine.submit(single, EP, rerun=True)
            work = [engine.issue(), engine.issue()]
            by_task = {item.job.task: item for item in work}
            order = []
            for name in single.benchmarks[0].tasks:
                item = by_task[name]
                key = ticket(item.active)
                await link(
                    Request(action="dispatch", launch=Dispatch.from_work(item, False), ticket=key)
                )
                entry = agent.entries[key.attempt]
                await entry.task
                assert entry.bundle
                order.append((item, entry.bundle.completion))
            for item, completion in reversed(order):
                received = await transfer.receive(
                    link, completion, item.native, cluster.space(transfer=True)
                )
                assert engine.finish(item.active, received)
            engine.archive.verify(pid)
            for item in work:
                row = read_json(engine.archive.folder(pid) / "attempts" / f"{item.active.id}.json")
                assert row["finished_at"] == row["interval"]["finished_at"] <= row["received_at"]
                assert row["interval"]["started_at"] >= row["active"]["started_at"]
            incident = status(engine, pid)["incidents"][0]
            assert incident["status"] == ("open" if event == "before" else "resolved")
            await cluster.refresh(agent.worker.id)
            assert not agent.entries

    asyncio.run(run())


def test_independent_worker_clocks_need_unambiguous_recovery():
    from llm_analysis.state import Incident, Resolution

    outage = Incident(
        endpoint="shared",
        at="2028-01-01T04:55:01Z",
        clock="worker-alpha",
        received_at="2028-01-01T04:55:05Z",
        resolve_on=["successful_run"],
    )
    success = Resolution(
        kind="successful_run",
        clock="worker-beta",
        at="2028-01-01T04:56:51Z",
        dispatched_at="2028-01-01T04:55:00Z",
        evidence="attempt",
    )
    assert not outage.precedes(success)
    success.dispatched_at = "2028-01-01T04:55:06Z"
    assert outage.precedes(success)


def test_durable_fixture_grade_kept_after_runner_config_changes(
    workspace, tmp_path, monkeypatch, single
):
    from dataclasses import replace

    agent, cluster, link = pair(workspace, tmp_path)
    single.benchmarks[0].tasks = ["extract-date"]
    agent.restore()

    def failed(*args):
        raise OSError("no space")

    async def run():
        with cluster.engine.ownership(), monkeypatch.context() as m:
            m.setattr(workers, "publish", failed)
            req = await reserve(agent, cluster, single)
            await link(req)
            await agent.entries[req.ticket.attempt].task
            assert agent.recovering
        replacement = Agent(
            replace(workspace, fixtures=None, definitions={}, suites={}),
            agent.root,
            agent.worker.id,
        )
        async with running(replacement):
            item = replacement.entries[req.ticket.attempt]
            await item.task
            assert item.bundle.layout.report.result.score == 0.0
            assert item.bundle.layout.report.result.grade_validity == "valid"

    asyncio.run(run())


def test_cost_comparison_does_not_depend_on_mapping_order(workspace, tmp_path, single):
    from llm_analysis.config import Component
    from llm_analysis.files import canonical, loads
    from llm_analysis.resources import verified_claim

    workspace.definitions["example-text"].requirements.phases = {
        "setup": [Component(id="prepare", kind="api_request")],
        "execution": [Component(id="client", kind="api_request")],
    }
    agent, cluster, link = pair(workspace, tmp_path)
    agent.restore()

    async def run():
        with cluster.engine.ownership():
            req = await reserve(agent, cluster, single)
            packet = Request.model_validate(loads(canonical(req.model_dump())))
            claim = packet.launch.active.claim
            assert list(packet.launch.job.requirements.phases) == ["execution", "setup"]
            assert verified_claim(agent.worker, packet.launch.job, workspace.resources, claim)
            assert (await link(packet))["state"] == "running"
            await agent.entries[packet.ticket.attempt].task
            claim.sizing.append(claim.sizing[0])
            assert not verified_claim(agent.worker, packet.launch.job, workspace.resources, claim)

    asyncio.run(run())


def mixed_hosts(workspace, tmp_path):
    import platform
    from dataclasses import replace

    from llm_analysis.installation import Remote

    for worker in workspace.workers.values():
        worker.arch = platform.machine().lower()
        worker.os = platform.system().lower()
    name = "worker-a"
    agent = Agent(workspace, tmp_path / "worker", name)
    agent.restore()
    remote = Remote(host="alias", root=str(agent.root))
    cluster = Cluster(replace(workspace, remotes={name: remote}), tmp_path / "central")
    cluster.links[name] = LocalLink(agent, remote)
    return agent, cluster


def test_local_job_counts_fully_against_each_volume(workspace, tmp_path, single, monkeypatch):
    agent, cluster = mixed_hosts(workspace, tmp_path)
    mb = 1 << 20
    monkeypatch.setattr(
        Space, "available", lambda self: (400 * mb - self.local, 1000 * mb - self.pending)
    )
    engine = cluster.engine

    async def run():
        with engine.ownership():
            cluster.coordinator(preview=False)
            agent.usage.pressure = True
            await cluster.refresh(agent.worker.id)
            engine.submit(single, EP, rerun=True)
            local = engine.issue()
            assert local and not local.active.claim.remote
            agent.usage.pressure = False
            await cluster.refresh(agent.worker.id)
            engine.submit(single, "demo-basic", rerun=True)
            assert not engine.issue()

    asyncio.run(run())


def test_large_incoming_evidence_blocks_concurrent_admission(
    workspace, tmp_path, single, monkeypatch
):
    from llm_analysis.application import Execution

    mb = 1 << 20
    single.benchmarks[0].tasks = ["extract-date"]
    workspace.resources.fallbacks["runner_fixed"].disk_mib = 1
    workspace.resources.fallbacks["api_request"].disk_mib = 1
    agent, cluster = mixed_hosts(workspace, tmp_path)
    engine = cluster.engine
    name = agent.worker.id
    initial = Execution.__call__

    async def writer(self, work):
        output = await initial(self, work)
        (work.native / "large").write_bytes(b"x" * (2 * mb))
        return output

    class Interleaved(LocalLink):
        checked = False

        async def __call__(self, req):
            if req.action == "read" and req.section == "evidence" and not self.checked:
                self.checked = True
                engine.submit(single, "demo-basic", rerun=True)
                assert cluster.incoming_extra > 0
                assert not engine.issue()
            return await super().__call__(req)

    def capacity(self):
        already = sum(p.stat().st_size for p in engine.store.path.rglob("large"))
        return 5 * mb - already - self.local - self.pending, None

    monkeypatch.setattr(Execution, "__call__", writer)
    monkeypatch.setattr(Space, "available", capacity)
    link = Interleaved(agent, cluster.links[name].remote)
    cluster.links[name] = link

    async def run():
        with engine.ownership():
            cluster.coordinator(preview=False)
            await cluster.refresh(name)
            engine.submit(single, EP, rerun=True)
            work = engine.issue()
            assert work.active.claim.remote
            async with asyncio.timeout(10):
                answer = await cluster._execute(work)
            assert answer.result.score == 0 and link.checked
            assert not cluster.incoming_extra
            assert cluster.space(transfer=True).available()[0] > 0
            assert engine.finish(work.active, answer)
            assert engine.issue()

    asyncio.run(run())
