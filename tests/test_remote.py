"""Lost packets, restarts and evidence replay using isolated worker directories."""

import asyncio
import base64
import platform
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from base_helpers import SyntheticEndpoint, configuration
from conftest import EP, EXAMPLES, PASS

from llm_analysis.application import Execution, application
from llm_analysis.config import Plan
from llm_analysis.execution import simulated_usage
from llm_analysis.files import (
    Conflict,
    IntegrityError,
    Invalid,
    canonical,
    load_config,
    loads,
    read_json,
    write_json,
)
from llm_analysis.installation import Remote, load_workspace
from llm_analysis.remote.agent import Agent
from llm_analysis.remote.checks import difference, verify_host
from llm_analysis.remote.coordinator import Cluster, confirmed
from llm_analysis.remote.link import Link, LinkError, command
from llm_analysis.remote.protocol import BLOCK, Dispatch, Report, Request, State, Ticket, ticket
from llm_analysis.remote.transfer import Bundle, Space, publish, receive
from llm_analysis.resources import Binding
from llm_analysis.service import Request as Command
from llm_analysis.service import request
from llm_analysis.state import evidence_files
from llm_analysis.status import status


class LocalLink:
    def __init__(self, agent, remote):
        self.agent = agent
        self.remote = remote
        self.calls = []
        self.down = False
        self.lose = None

    async def close(self):
        pass

    async def __call__(self, req):
        self.calls.append(req)
        if self.down:
            raise LinkError("worker_unreachable")
        command = Request.model_validate(loads(canonical(req.model_dump())))
        result = await self.agent.handle(command)
        if self.lose == command.action:
            self.lose = None
            raise LinkError("worker_unreachable")
        return loads(canonical(result))


def pair(workspace, tmp_path):
    name = next(iter(workspace.workers))
    workspace.workers.pop("worker-b", None)
    worker = workspace.workers[name]
    worker.arch = platform.machine().lower()
    worker.os = platform.system().lower()
    remote = Remote(host="worker", root=str(tmp_path / "work"), poll_seconds=1)
    agent = Agent(workspace, Path(remote.root), name)
    central = replace(workspace, remotes={name: remote})
    cluster = application(central, tmp_path / "scheduler")
    assert isinstance(cluster, Cluster)
    channel = LocalLink(agent, remote)
    cluster.links[name] = channel
    return agent, cluster, channel


async def wait_for(check, seconds=12):
    async with asyncio.timeout(seconds):
        while not (result := check()):
            await asyncio.sleep(0.025)
        return result


@asynccontextmanager
async def running(*services):
    tasks = []
    try:
        for service in services:
            ready = asyncio.Event()
            pending = asyncio.create_task(service.serve(ready=ready))
            tasks.append((service, pending))
            await wait_for(lambda ready=ready, pending=pending: ready.is_set() or pending.done())
            if pending.done():
                await pending
        yield
    finally:
        for service, task in reversed(tasks):
            service.stop()
            await asyncio.wait_for(task, timeout=10)


async def remote_submit(cluster, single, endpoint=EP):
    command = Command(action="submit", plan=single, endpoint=endpoint)
    return (await request(cluster.engine.root, command))["plan_id"]


def test_remote_grades_and_transferred_evidence(workspace, tmp_path, single):
    agent, cluster, link = pair(workspace, tmp_path)

    async def run():
        async with running(agent, cluster):
            pid = await remote_submit(cluster, single)
            engine = cluster.engine
            await wait_for(lambda: pid not in engine.plans)
            summary = status(engine, pid)
            assert summary["state"] == "completed" and summary["retries"] == 1
            assert summary["incidents"][0]["status"] == "resolved"
            assert len([r for r in link.calls if r.action == "dispatch"]) == 2
            assert engine.archive.verify(pid).status == "completed"
            await wait_for(lambda: not agent.entries)
            assert len(list(agent.done.glob("*.json"))) == 2
            assert len(list(engine.archive.folder(pid).rglob("result.json"))) == 2
            assert [r["score"] for r in engine.archive.rows()] == ["", "1.0"]
            assert not list(agent.live.iterdir())
            again = await remote_submit(cluster, single)
            assert status(engine, again)["reused"] == 1

    asyncio.run(run())


@pytest.fixture
def zero_case(single):
    single.benchmarks[0].tasks = ["extract-date"]
    return single


async def reserve(agent, cluster, plan):
    engine = cluster.engine
    cluster.coordinator(preview=False)
    await cluster.refresh(agent.worker.id)
    engine.submit(plan, EP, rerun=True)
    work = engine.issue()
    assert work and work.active.claim.remote
    return Request(
        action="dispatch", launch=Dispatch.from_work(work, False), ticket=ticket(work.active)
    )


def hold_execution(monkeypatch):
    launched = []
    release = asyncio.Event()
    real = Execution.__call__

    async def blocked(self, work):
        launched.append(work.active.id)
        await release.wait()
        return await real(self, work)

    monkeypatch.setattr(Execution, "__call__", blocked)
    return launched, release


@pytest.mark.parametrize("event", ["dispatch", "read", "ack"])
def test_lost_reply_keeps_exactly_one_valid_zero(workspace, tmp_path, zero_case, event):
    agent, cluster, link = pair(workspace, tmp_path)
    link.lose = event

    async def run():
        async with running(agent, cluster):
            pid = await remote_submit(cluster, zero_case)
            engine = cluster.engine
            from llm_analysis.cli import _wait

            async with asyncio.timeout(12):
                assert (await _wait(engine.root, pid, "submit"))["state"] == "completed"
            await wait_for(lambda: not agent.entries and link.lose is None)
            assert link.lose is None
            assert len([r for r in link.calls if r.action == "dispatch"]) == 1
            assert len(list(agent.done.iterdir())) == 1
            assert [r["score"] for r in engine.archive.rows()] == ["0.0"]
            assert status(engine, pid)["retries"] == 0

    asyncio.run(run())


@pytest.mark.parametrize("action", ["pause", "cancel"])
def test_disconnect_holds_capacity_and_survives_stop(
    workspace, tmp_path, monkeypatch, zero_case, action
):
    agent, cluster, link = pair(workspace, tmp_path)
    launched, release = hold_execution(monkeypatch)
    engine = cluster.engine

    async def run():
        async with running(agent, cluster):
            pid = await remote_submit(cluster, zero_case)
            await wait_for(lambda: launched)
            link.down = True
            try:
                await wait_for(lambda: engine.plans[pid].blocked == "uncertain_ownership")
                active = engine.running[0]
                view = status(engine, pid)["active_jobs"][0]
                assert view["phase"] == "reconciling" and view["client"] is None
                with pytest.raises(Conflict):
                    await remote_submit(cluster, zero_case)
                await request(engine.root, Command(action=action, target=pid, immediate=True))
                assert engine.store.read().plans[pid].jobs[active.claim.job].active.stop == action
                assert len(engine.running) == len(launched) == 1
            finally:
                link.down = False
            if action == "pause":
                await wait_for(lambda: engine.plans[pid].state == "paused")
                assert not engine.running
                release.set()
                await request(engine.root, Command(action="resume", target=pid))
            await wait_for(lambda: pid not in engine.plans)
            assert status(engine, pid)["state"] == (
                "completed" if action == "pause" else "cancelled"
            )
            rows = engine.archive.rows()
            assert [row["score"] for row in rows] == (["", "0.0"] if action == "pause" else [""])
            assert len(launched) == (2 if action == "pause" else 1)

    asyncio.run(run())


def test_scheduler_interrupted_during_remote_attempt(workspace, tmp_path, monkeypatch, zero_case):
    agent, cluster, link = pair(workspace, tmp_path)
    launched, release = hold_execution(monkeypatch)
    engine = cluster.engine

    async def run():
        async with running(agent):
            ready = asyncio.Event()
            pending = asyncio.create_task(cluster.serve(ready=ready))
            await wait_for(ready.is_set)
            pid = await remote_submit(cluster, zero_case)
            await wait_for(lambda: launched)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert len(agent.entries) == 1
            with (
                pytest.raises(Conflict, match="Restore the worker"),
                application(workspace, engine.root).engine.ownership(),
            ):
                pass
            again = Cluster(engine.workspace, engine.root)
            again.links[agent.worker.id] = link
            async with running(again):
                try:
                    await wait_for(lambda: any(r.action == "observe" for r in link.calls))
                    assert again.engine.running[0].id == launched[0]
                finally:
                    release.set()
                await wait_for(lambda: pid not in again.engine.plans)
                again.engine.archive.verify(pid)
                assert [r["score"] for r in again.engine.archive.rows()] == ["0.0"]
                assert sum(r.action == "dispatch" for r in link.calls) == len(launched) == 1
        assert not agent.entries

    asyncio.run(run())


def test_missing_dispatch_is_fenced_across_worker_restart(workspace, tmp_path, zero_case):
    agent, cluster, link = pair(workspace, tmp_path)
    engine = cluster.engine

    async def run():
        async with running(agent):
            with engine.ownership():
                dispatch = await reserve(agent, cluster, zero_case)
                key = dispatch.ticket
                assert (await link(Request(action="observe", ticket=key)))["state"] == "absent"
                assert (await link(dispatch))["state"] == "absent"
        agent2 = Agent(workspace, agent.root, agent.worker.id)
        link.agent = agent2
        async with running(agent2):
            assert (await link(dispatch))["state"] == "absent"
            assert not agent2.entries
            forged = key.model_copy(update={"fingerprint": "0" * 64})
            with pytest.raises(Conflict):
                await link(Request(action="observe", ticket=forged))
            async with running(cluster):
                pid = key.plan
                await wait_for(lambda: pid not in engine.plans)
                assert status(engine, pid)["retries"] == 1
                assert [row["score"] for row in engine.archive.rows()] == ["", "0.0"]

    asyncio.run(run())


def test_worker_recovery_between_grade_and_report(workspace, tmp_path, monkeypatch, zero_case):
    agent, cluster, link = pair(workspace, tmp_path)
    engine = cluster.engine

    async def run():
        with monkeypatch.context() as m:

            def failed(*args):
                raise OSError("worker disk full")

            m.setattr("llm_analysis.remote.agent.publish", failed)
            async with running(agent):
                with engine.ownership():
                    dispatch = await reserve(agent, cluster, zero_case)
                    await link(dispatch)
                    key = dispatch.ticket
                    entry = agent.entries[key.attempt]
                    await entry.task
                    assert entry.problem and agent.usage.stale
                    assert (entry.folder / "native/result.json").is_file()
                    assert not (entry.folder / "report.json").exists()
        agent2 = Agent(workspace, agent.root, agent.worker.id)
        link.agent = agent2
        delay = asyncio.Event()
        agent2.executor.stopped = lambda _: delay.is_set()
        async with running(agent2):
            assert agent2.usage.stale and agent2.recovering
            assert (await link(dispatch))["state"] == "running"
            delay.set()
            async with running(cluster):
                await wait_for(lambda: key.plan not in engine.plans)
                assert [row["score"] for row in engine.archive.rows()] == ["0.0"]
                assert status(engine, key.plan)["retries"] == 0
        assert not agent2.entries

    asyncio.run(run())


def test_checked_worker_ownership_and_duplicate_report(workspace, tmp_path, zero_case):
    agent, cluster, link = pair(workspace, tmp_path)
    engine = cluster.engine

    async def run():
        async with running(agent):
            with engine.ownership():
                dispatch = await reserve(agent, cluster, zero_case)
                key = dispatch.ticket
                for field in ("instance", "owner"):
                    if field == "owner":
                        agent.authorize(key)
                    changed = key.model_copy(deep=True)
                    setattr(changed.binding, field, "other")
                    with pytest.raises(Conflict):
                        await link(Request(action="observe", ticket=changed))
                altered = dispatch.model_copy(deep=True)
                altered.launch.protocol_sha256 = "b" * 64
                with pytest.raises(Invalid, match="identity"):
                    await link(altered)
                assert not agent.entries
                assert (await link(dispatch))["state"] == "running"
                with pytest.raises(Conflict):
                    await link(altered)
                item = agent.entries[key.attempt]
                await item.task
                response = State.model_validate(await link(dispatch))
                assert response.state == "ready"
                with pytest.raises(Conflict):
                    await link(Request(action="ack", ticket=key, checksum="f" * 64))
                proof = response.completion.seal
                assert not confirmed(engine, key, proof)
                assert item.folder.is_dir()
                active = engine.running[0]
                outcome = await receive(
                    link, response.completion, engine.store.native(active), cluster.space()
                )
                assert not confirmed(engine, key, proof)
                engine.finish(active, outcome)
                assert confirmed(engine, key, proof)
                saved = next(engine.archive.folder(key.plan).rglob("result.json"))
                raw = saved.read_bytes()
                saved.write_text("{}")
                await cluster.refresh(agent.worker.id)
                assert (
                    cluster.latest[agent.worker.id][1].connection_error
                    == "unverified_worker_evidence"
                )
                assert item.folder.is_dir()
                saved.write_bytes(raw)
                await cluster.refresh(agent.worker.id)
                assert not item.folder.exists()
                for packet in (dispatch, Request(action="ack", ticket=key, checksum=proof)):
                    assert (await link(packet))["state"] == "acknowledged"
                assert not agent.entries

    asyncio.run(run())


@pytest.fixture
def bundle(tmp_path):
    key = Ticket(
        attempt="attempt-7",
        plan="plan-1",
        job="job-3",
        binding=Binding(instance="worker", owner="scheduler", resource_policy="0" * 64),
        fingerprint="a" * 64,
    )
    folder = tmp_path / "agent"
    native = folder / "native"
    (native / "sub").mkdir(parents=True)
    (native / "a").write_bytes(b"a" * (BLOCK - 2))
    (native / "b").write_bytes(b"")
    (native / "sub" / "c").write_bytes(b"c" * (BLOCK + 51))
    (native / "z").touch()
    return publish(folder, key, PASS)


def test_partial_evidence_grades_only_after_full_verification(tmp_path, bundle):
    dest = tmp_path / "destination"
    dest.mkdir()
    requested = []

    async def once(packet):
        requested.append(packet.offset)
        if packet.offset == BLOCK:
            raise LinkError("worker_unreachable")
        return bundle.read(packet)

    async def good(packet):
        return bundle.read(packet)

    async def run():
        with pytest.raises(LinkError):
            await receive(once, bundle.completion, dest, Space(dest, dest, 0))
        assert requested == [0, 0, BLOCK] and not list(dest.iterdir())
        stage = tmp_path / ".attempt-7.transfer"
        assert (stage / "sub/c").read_bytes() == b"cc"
        outcome = await receive(good, bundle.completion, dest, Space(dest, dest, 0))
        assert outcome.files == evidence_files(dest) == evidence_files(bundle.native)
        assert (await receive(good, bundle.completion, dest, Space(dest, dest, 0))) == outcome
        assert not stage.exists()

    asyncio.run(run())


@pytest.mark.parametrize(
    "kind",
    [
        "index",
        "evidence",
        "wrong_offset",
        "cut",
        "seal",
        "disk",
        "symlink",
        "hardlink",
        "other",
        "wrong_attempt",
    ],
)
def test_failed_transfer_preserves_destinations(tmp_path, bundle, kind):
    dest = tmp_path / "destination"
    dest.mkdir()
    original = tmp_path / "preserved"
    original.write_bytes(b"evidence")
    completion = bundle.completion.model_copy(deep=True)
    stage = tmp_path / ".attempt-7.transfer"
    if kind == "seal":
        completion.seal = "0" * 64
    if kind == "wrong_attempt":
        completion.ticket.job = "wrong-job"
    if kind in ("symlink", "hardlink"):
        stage.mkdir()
        if kind == "symlink":
            (stage / "a").symlink_to(original)
        else:
            (stage / "a").hardlink_to(original)
    if kind == "other":
        (dest / "a").write_bytes(b"earlier")

    async def corrupt(packet):
        raw = bundle.read(packet)
        if kind == packet.section:
            data = bytearray(base64.b64decode(raw["data"]))
            data[1] ^= 1
            raw["data"] = base64.b64encode(data).decode()
        if kind == "wrong_offset":
            raw["offset"] += 1
        if kind == "cut":
            raw["data"] = raw["data"][:-8]
        return raw

    with pytest.raises((IntegrityError, Invalid)):
        asyncio.run(
            receive(corrupt, completion, dest, Space(dest, dest, 0, 2**60 if kind == "disk" else 0))
        )
    assert original.read_bytes() == b"evidence"
    if kind == "other":
        assert (dest / "a").read_bytes() == b"earlier"
    else:
        assert not list(dest.iterdir())
    assert bundle.index.is_file()


@pytest.mark.parametrize("unsafe", ["/root", ".", "a//b", "a/../b", "x\\y", "a/\x00", "x/y"])
def test_reject_unsafe_file_tree(unsafe):
    key = Ticket(
        attempt="attempt",
        plan="p",
        job="j",
        binding=Binding(instance="w", owner="s", resource_policy="1" * 64),
        fingerprint="0" * 64,
    )
    files = {"x": "b" * 64, unsafe: "f" * 64}
    with pytest.raises(ValueError):
        Report(
            ticket=key,
            result=PASS.result,
            files=files,
            sizes=dict.fromkeys(files, 1),
            observations=[],
        )


@pytest.mark.parametrize("damage", ["report", "no_completion", "native", "completion"])
def test_cannot_restore_damaged_worker_report(bundle, damage):
    folder = bundle.index.parent
    if damage == "native":
        (bundle.native / "b").write_text("extra")
    elif damage == "completion":
        path = folder / "completion.json"
        data = read_json(path)
        data["seal"] = "1" * 64
        write_json(path, data)
    else:
        data = read_json(bundle.index)
        data["result"]["score"] = 0.5
        write_json(bundle.index, data)
        if damage == "no_completion":
            (folder / "completion.json").unlink()
    with pytest.raises(IntegrityError):
        Bundle(folder, bundle.completion.ticket)


def test_public_command_and_stdio_daemon_reconnect(workspace, tmp_path, monkeypatch, zero_case):
    agent, cluster, local = pair(workspace, tmp_path)
    local.remote.executable = "/example/path with space/llm-analysis"
    local.remote.ssh_config = "/example/ssh"
    args = command(local.remote)
    assert args[:2] == ["ssh", "-T"] and "StrictHostKeyChecking=yes" in args
    assert args[-2] == "worker" and "'/example/path with space/llm-analysis'" in args[-1]
    monkeypatch.setattr(
        "llm_analysis.remote.link.command",
        lambda r: [sys.executable, "-m", "llm_analysis", "--root", r.root, "worker-channel"],
    )
    actual = Link(local.remote)
    cluster.links[agent.worker.id] = actual

    async def run():
        async with running(agent):
            sample = (await actual(Request(action="sample")))["sample"]
            assert sample["agent"]["worker"]["id"] == agent.worker.id
            first = actual.process
            assert first
            first.terminate()
            await first.wait()
            assert (await actual(Request(action="sample")))["sample"]["agent"] == sample["agent"]
            assert actual.process.pid != first.pid
            async with running(cluster):
                pid = await remote_submit(cluster, zero_case)
                await wait_for(lambda: pid not in cluster.engine.plans)
            assert not actual.process and not agent.entries
            await actual(Request(action="sample"))
        await actual.close()
        with pytest.raises(LinkError, match="worker_unreachable"):
            await actual(Request(action="sample"))
        assert actual.process is None

    asyncio.run(run())


def test_preview_is_read_only_and_refuses_a_replacement(workspace, tmp_path):
    agent, cluster, link = pair(workspace, tmp_path)

    async def run():
        async with running(agent):
            result = await cluster.preview()
            name = agent.worker.id
            assert result[name].agent.instance == agent.registration.instance
            assert not cluster.engine.root.exists()
            assert not agent.registration.owner and not agent.entries
            assert [r.action for r in link.calls] == ["sample"]
            agent.usage.agent.instance = "changed"
            assert (await cluster.preview())[name].connection_error == "worker_instance_changed"
            link.down = True
            assert (await cluster.preview())[name].connection_error == "worker_unreachable"
            assert not cluster.engine.root.exists()

    asyncio.run(run())


def test_processor_requirements_are_independent(workspace, tmp_path, monkeypatch, zero_case):
    from llm_analysis.planning import resolve
    from llm_analysis.resources import incompatible

    agent, _cluster, _link = pair(workspace, tmp_path)
    worker = agent.worker
    job = resolve(workspace, zero_case, EP).jobs[0]
    target = job.requirements.worker
    target.cpu_vendor = "VendorString"
    target.instructions = ["SSE3"]
    assert incompatible(worker, job) == "cpu_vendor"
    worker.cpu_vendor = "vendorstring"
    assert incompatible(worker, job) == "instructions"
    worker.instructions = ["sse3"]
    assert not incompatible(worker, job)
    monkeypatch.setattr("llm_analysis.remote.checks.cpu_description", lambda: ("other", {"sse3"}))
    with pytest.raises(Invalid, match="vendor"):
        verify_host(worker)
    monkeypatch.setattr(
        "llm_analysis.remote.checks.cpu_description", lambda: ("VendorString", set())
    )
    with pytest.raises(Invalid, match="instruction"):
        verify_host(worker)
    monkeypatch.setattr(
        "llm_analysis.remote.checks.cpu_description", lambda: ("VendorString", {"sse3"})
    )
    verify_host(worker)
    worker.arch = "other"
    with pytest.raises(Invalid, match="host"):
        verify_host(worker)


@pytest.mark.parametrize(
    "reason",
    [
        "worker_release",
        "worker_policy",
        "worker_identity",
        "endpoint_identity",
        "benchmark_identity",
        "worker_mode",
        "other_coordinator",
        "unclaimed_worker_job",
    ],
)
def test_worker_rechecks_assignment_metadata(workspace, tmp_path, zero_case, reason):
    from llm_analysis.planning import resolve

    agent, cluster, _link = pair(workspace, tmp_path)
    agent.restore()
    engine = cluster.engine
    spec = resolve(workspace, zero_case, EP)
    job = spec.jobs[0]
    info = agent.usage.agent.model_copy(deep=True)
    agent.usage.agent = info
    if reason == "worker_release":
        info.runtime.source_sha256 = "b" * 64
    elif reason == "worker_policy":
        info.resource_policy = "1" * 64
    elif reason == "worker_identity":
        info.worker.capacity.cpu_vcpu += 1
    elif reason == "endpoint_identity":
        info.endpoints[EP] = "f" * 64
    elif reason == "benchmark_identity":
        info.suites.clear()
    elif reason == "worker_mode":
        info.fixture = False
    elif reason == "other_coordinator":
        agent.usage.agent.owner = "another"
    elif reason == "unclaimed_worker_job":
        with engine.ownership():
            dispatch = asyncio.run(reserve(agent, cluster, zero_case))
            agent.authorize(dispatch.ticket)
            original = agent.sample

            def modified():
                value = original()
                value["pending"] = [State(ticket=dispatch.ticket, state="running").model_dump()]
                return value

            agent.sample = modified
            engine.snapshot.plans.clear()
    asyncio.run(cluster.refresh(agent.worker.id))
    current = cluster.sample(agent.worker)
    assert difference(engine.workspace, agent.worker, current, spec, job) == reason


def test_remote_base_measurement_uses_only_worker_credentials(tmp_path):
    setup = configuration(tmp_path / "profile", categories=["load", "functional"])
    workspace = load_workspace(setup)
    plan = load_config(EXAMPLES / "base-plan.yaml", Plan)
    agent, cluster, link = pair(workspace, tmp_path)
    server = SyntheticEndpoint()
    agent.executor.base.transport = httpx.MockTransport(server)
    agent.executor.usage = simulated_usage
    coordinator_profile = workspace.endpoints["sample"].model_copy(deep=True)
    coordinator_profile.endpoint.api_key = None
    coordinator_profile.endpoint.base_url = "https://different-location.invalid/v1"
    coordinator_profile.endpoint.credential_env = "UNUSED_CREDENTIAL"
    cluster.engine.workspace = replace(
        cluster.engine.workspace, endpoints={"sample": coordinator_profile}
    )

    async def run():
        async with running(agent, cluster):
            pid = await remote_submit(cluster, plan, "sample")
            await wait_for(lambda: pid not in cluster.engine.plans)
            assert status(cluster.engine, pid)["state"] == "completed"
            folder = cluster.engine.archive.folder(pid)
            cluster.engine.archive.verify(pid)
            assert list(folder.rglob("index.json")) and server.seen
            packets = b"".join(canonical(r.model_dump()) for r in link.calls)
            assert b"temporary-secret-value" not in packets and b"different-location" not in packets
            assert all(
                b"temporary-secret-value" not in p.read_bytes()
                for p in folder.rglob("*")
                if p.is_file()
            )

    asyncio.run(run())


@pytest.mark.parametrize("op", ["pause", "cancel", "shutdown", "cancel-job", "pause-all"])
def test_graceful_control_with_a_pressure_blocked_dispatch(workspace, tmp_path, zero_case, op):
    agent, cluster, link = pair(workspace, tmp_path)
    agent.restore()
    engine = cluster.engine

    async def run():
        with engine.ownership():
            req = await reserve(agent, cluster, zero_case)
            key = req.ticket
            active = engine.running[0]
            activity = engine.activity[key.attempt]
            agent.usage.pressure = True
            task = asyncio.create_task(cluster.follow(active, activity, req.launch))
            await wait_for(lambda: activity.phase == "waiting_for_worker")
            if op == "shutdown":
                cluster.stop()
            else:
                target = {"cancel-job": key.job, "pause-all": "all"}.get(op, key.plan)
                engine.control(op.split("-")[0], target)
            agent.usage.pressure = False
            result = await asyncio.wait_for(task, timeout=5)
            assert not agent.entries and result.result.reason == "withheld_before_start"
            assert (await link(req))["state"] == "absent"
            assert engine.finish(active, result)
            if op.startswith("cancel"):
                assert status(engine, key.plan)["state"] == "cancelled"
            else:
                live = engine.plans[key.plan]
                assert live.state == ("running" if op == "shutdown" else "paused")
                progress = live.jobs[key.job]
                assert not progress.attempts[0].retry and progress.state == "pending"
        if not op.startswith("cancel"):
            next_cluster = Cluster(engine.workspace, engine.root)
            next_cluster.links[agent.worker.id] = link
            async with running(agent, next_cluster):
                if op != "shutdown":
                    assert next_cluster.engine.plans[key.plan].state == "paused"
                    await request(engine.root, Command(action="resume", target=key.plan))
                await wait_for(lambda: key.plan not in next_cluster.engine.plans)
                assert [r["score"] for r in next_cluster.engine.archive.rows()] == ["", "0.0"]
                assert status(next_cluster.engine, key.plan)["retries"] == 0

    asyncio.run(run())


def test_graceful_pause_keeps_started_attempt(workspace, tmp_path, zero_case, monkeypatch):
    agent, cluster, _ = pair(workspace, tmp_path)
    launched, release = hold_execution(monkeypatch)
    engine = cluster.engine

    async def run():
        async with running(agent, cluster):
            pid = await remote_submit(cluster, zero_case)
            await wait_for(lambda: launched)
            await request(engine.root, Command(action="pause", target=pid))
            release.set()
            await wait_for(lambda: pid not in engine.plans)
            assert [r["score"] for r in engine.archive.rows()] == ["0.0"]

    asyncio.run(run())


def test_replacement_does_not_displace_current_owner_after_restart(workspace, tmp_path, zero_case):
    agent, cluster, link = pair(workspace, tmp_path)
    agent.restore()
    name = agent.worker.id

    async def run():
        with cluster.engine.ownership():
            req = await reserve(agent, cluster, zero_case)
            await link(req)
            await agent.entries[req.ticket.attempt].task
        fresh = Agent(workspace, tmp_path / "replacement", name)
        fresh.restore()
        again = Cluster(cluster.engine.workspace, cluster.engine.root)
        link.agent = fresh
        again.links[name] = link
        with again.engine.ownership():
            again.coordinator(preview=False)
            await again.refresh(name)
            assert again.sample(fresh.worker).connection_error == "worker_instance_changed"
            assert not fresh.registration.owner
            assert not again.engine.issue()
            link.agent = agent
            await again.refresh(name)
            assert again.sample(agent.worker).agent.instance == agent.registration.instance

    asyncio.run(run())


@pytest.mark.parametrize("case", ["past", "future", "invalid", "sampling_stopped"])
def test_old_measurement_is_never_refreshed_by_an_rpc(workspace, tmp_path, zero_case, case):
    agent, cluster, link = pair(workspace, tmp_path)
    agent.restore()
    name = agent.worker.id

    async def run():
        with cluster.engine.ownership():
            req = await reserve(agent, cluster, zero_case)
            if case == "sampling_stopped":
                agent.sample_time -= 15
            else:
                agent.usage.sampled_at = {
                    "past": "2001-01-01T00:00:00Z",
                    "future": "2125-01-01T00:00:00Z",
                    "invalid": "unknown",
                }[case]
            await cluster.refresh(name)
            assert cluster.sample(agent.worker).stale
            response = await link(req)
            assert response["state"] == "waiting" and response["reason"] == "telemetry_stale"
            assert not agent.entries
            agent.refresh()
            assert (await link(req))["state"] == "running"
            await agent.entries[req.ticket.attempt].task

    asyncio.run(run())


def test_coordinator_disk_space_before_dispatch(workspace, tmp_path, zero_case, monkeypatch):
    import shutil

    agent, cluster, _ = pair(workspace, tmp_path)
    agent.restore()
    engine = cluster.engine
    actual = shutil.disk_usage(tmp_path)
    name = agent.worker.id
    with engine.ownership():
        cluster.coordinator(preview=False)
        asyncio.run(cluster.refresh(name))
        fake = actual._replace(free=int(actual.total * cluster.space().percent / 100) + 1024)
        with monkeypatch.context() as m:
            m.setattr("llm_analysis.remote.transfer.shutil.disk_usage", lambda _: fake)
            pid = engine.submit(zero_case, EP)
            assert engine.issue() is None
            assert "coordinator_disk_mib" in next(iter(engine.plans[pid].jobs.values())).blocked
        assert engine.issue() is not None


@pytest.mark.parametrize(
    "field",
    [
        "incremental",
        "fixed",
        "sizing",
        "headroom",
        "measurement_factor",
        "worker_jobs_at_start",
        "coordinator_disk_mib",
    ],
)
def test_recompute_claim_before_start(workspace, tmp_path, zero_case, field):
    agent, cluster, link = pair(workspace, tmp_path)
    agent.restore()

    async def run():
        with cluster.engine.ownership():
            req = await reserve(agent, cluster, zero_case)
            active = req.launch.active
            claim = active.claim
            if field in ["incremental", "fixed", "headroom"]:
                getattr(claim, field).disk_mib += 1
            if field == "sizing":
                claim.sizing.pop()
            if field == "measurement_factor":
                claim.measurement_factor += 1
            if field in ("worker_jobs_at_start", "coordinator_disk_mib"):
                setattr(claim, field, 0)
            req.ticket = ticket(active)
            with pytest.raises(Invalid):
                await link(req)
            assert not agent.entries

    asyncio.run(run())
