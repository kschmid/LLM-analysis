"""The index can save work, never grant permission or become authoritative."""

import asyncio
import threading
from contextlib import asynccontextmanager

import pytest
from conftest import EP, PASS, ZERO

from llm_analysis.execution import simulated_usage
from llm_analysis.files import Conflict, IntegrityError
from llm_analysis.scheduler import Scheduler
from llm_analysis.service import Request, SchedulerService, request

OTHER = "demo-basic"


def record(engine, single, endpoint=EP, outcome=PASS):
    pid = engine.submit(single, endpoint, rerun=True)
    job = engine.issue()
    (job.native / "original.log").write_text("unaltered evidence")
    assert engine.finish(job.active, outcome)
    return pid


def test_reuse_checks_only_selected_sources_and_republishes_csv(engine, single, monkeypatch):
    with engine.ownership():
        a = record(engine, single)
        b = record(engine, single, OTHER)
        c = record(engine, single, EP, ZERO)
        cold = engine.archive.reuse_index()
        assert len(cold) == 2
        seen = []
        old_verify = engine.archive.verify

        def verify(run):
            seen.append(run)
            return old_verify(run)

        monkeypatch.setattr(engine.archive, "verify", verify)
        preview = engine.prepare(single, EP)
        ref = next(iter(preview.reuse.values()))
        assert ref.score == 0 and ref.run_id == c
        assert seen == [c] and ref == next(v for v in cold.values() if v.run_id == c)
        ref.score = 1
        assert next(iter(engine.prepare(single, EP).reuse.values())).score == 0
        # The top-level CSV is derived. A damaged projection cannot authorize or deny reuse.
        engine.archive.catalog.write_text("invalid")
        reused = engine.submit(single, EP)
        assert reused not in engine.plans and a not in seen and b not in seen
        before = engine.archive.catalog.read_bytes()
        assert engine.archive.rebuild() == 3 and engine.archive.catalog.read_bytes() == before
        assert engine.prepare(single, OTHER).jobs[0]["source_run_id"] == b
        assert not engine.prepare(single, EP, rerun=True).reuse
    assert engine.catalog is None
    seen.clear()
    with engine.ownership():
        assert set(seen) == {a, b, c, reused}
        assert engine.catalog.latest == engine.archive.reuse_index()


@pytest.mark.parametrize(
    "damage", ["native", "manifest", "moved", "results", "extra", "new_archive"]
)
def test_warm_lookup_fails_closed_before_acceptance(engine, single, damage):
    with engine.ownership():
        origin = record(engine, single)
        where = engine.archive.folder(origin)
        if damage == "native":
            next(where.rglob("original.log")).write_text("tampered")
        elif damage == "manifest":
            (where / "manifest.json").write_text("{}")
        elif damage == "moved":
            where.rename(where.parent / "moved")
        elif damage == "new_archive":
            (where.parent / "plan-new").mkdir()
        elif damage == "results":
            (where / "results.csv").write_text("lost")
        else:
            (where / "extra").write_text("unexpected")
        with pytest.raises(IntegrityError):
            engine.submit(single, EP)
        assert not engine.plans and not engine.store.read().plans
        assert not list(engine.store.plans.glob("plan-*"))


def test_warm_catalog_error_preserves_previous_view_and_staging(engine, single):
    with engine.ownership():
        prior = record(engine, single)
        before = engine.archive.catalog.read_bytes()
        csv = engine.archive.folder(prior) / "results.csv"
        old = csv.read_bytes()
        current = engine.submit(single, OTHER)
        work = engine.issue()
        csv.write_bytes(b"unexpected")
        with pytest.raises(IntegrityError, match="Changed archive results"):
            engine.finish(work.active, ZERO)
        assert engine.poisoned and (engine.store.plans / current).is_dir()
        assert engine.archive.catalog.read_bytes() == before
        csv.write_bytes(old)
    with engine.ownership():
        assert not engine.plans
        assert sorted(r["score"] for r in engine.archive.rows()) == ["0.0", "1.0"]
        assert not (engine.store.plans / current).exists()


def test_catalog_is_scoped_to_executor(engine, single):
    with engine.ownership():
        origin = record(engine, single)
    other = Scheduler(engine.workspace, engine.root, simulated_usage, executor="other")
    with other.ownership():
        assert not other.prepare(single, EP).reuse
        other_run = record(other, single)
        assert next(iter(other.prepare(single, EP).reuse.values())).run_id == other_run
    with engine.ownership():
        assert next(iter(engine.prepare(single, EP).reuse.values())).run_id == origin


@asynccontextmanager
async def serving(service):
    ready = asyncio.Event()
    started = asyncio.create_task(service.serve(ready=ready))
    try:
        await asyncio.wait_for(ready.wait(), 10)
        yield
    finally:
        service.stop()
        await asyncio.wait_for(started, 10)


class SlowDisk:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.thread = None

    def stop_here(self):
        self.thread = threading.get_ident()
        self.started.set()
        if not self.release.wait(10):
            raise AssertionError("event loop failed to release a blocked transaction")


async def completed(service, pid):
    async with asyncio.timeout(10):
        while True:
            state = await service.command(Request(action="status", target=pid))
            if state["state"] == "completed":
                return state
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("stage", ["publish", "record", "clear_staging", "lookup", "submit"])
def test_running_peer_progresses_while_disk_is_blocked(engine, single, monkeypatch, stage):
    disk = SlowDisk()

    async def run():
        launched = asyncio.Event()
        need_reply = asyncio.Event()
        replied = asyncio.Event()

        async def execute(work):
            if work.active.claim.plan == slow[0] or not slow[0]:
                launched.set()
                await need_reply.wait()
                replied.set()
            return ZERO

        service = SchedulerService(engine, execute)
        slow = [None]
        with engine.ownership():
            record(engine, single)
        async with serving(service):
            peer = await service.command(
                Request(action="submit", plan=single, endpoint=OTHER, rerun=True)
            )
            slow[0] = peer["plan_id"]
            await asyncio.wait_for(launched.wait(), 5)
            if stage == "lookup":
                obj, field = engine.catalog, "lookup"
            elif stage == "submit":
                obj, field = engine.store, "publish"
            else:
                obj, field = (engine.store if stage == "record" else engine.archive), stage
            old = getattr(obj, field)

            def delay(*args, **kwargs):
                disk.stop_here()
                return old(*args, **kwargs)

            monkeypatch.setattr(obj, field, delay)
            submit = asyncio.create_task(
                request(
                    engine.root,
                    Request(action="submit", plan=single, endpoint=EP, rerun=stage != "lookup"),
                )
            )
            try:
                assert await asyncio.to_thread(disk.started.wait, 5)
                assert disk.thread != threading.get_ident()
                observer = asyncio.create_task(service.command(Request(action="status")))
                need_reply.set()
                await asyncio.wait_for(replied.wait(), 3)
                assert not observer.done()  # A reader cannot report a partial transaction.
            finally:
                disk.release.set()
                need_reply.set()
            await observer
            second = (await submit)["plan_id"]
            for pid in (peer["plan_id"], second):
                await completed(service, pid)
                assert engine.archive.verify(pid).status == "completed"
                assert not (engine.store.plans / pid).exists()

    asyncio.run(run())


def test_shutdown_awaits_client_publication_even_after_repeated_cancel(engine, single, monkeypatch):
    disk = SlowDisk()
    original = engine.store.publish

    def delay(*args, **kwargs):
        disk.stop_here()
        return original(*args, **kwargs)

    monkeypatch.setattr(engine.store, "publish", delay)

    async def run():
        async def runner(_):
            raise AssertionError("no dispatch during shutdown")

        service = SchedulerService(engine, runner)
        ready = asyncio.Event()
        task = asyncio.create_task(service.serve(ready=ready))
        await asyncio.wait_for(ready.wait(), 5)
        command = asyncio.create_task(
            service.command(Request(action="submit", plan=single, endpoint=EP))
        )
        try:
            assert await asyncio.to_thread(disk.started.wait, 5)
            for _ in range(3):
                task.cancel()
                await asyncio.sleep(0.02)
                assert not task.done()
                fresh = Scheduler(engine.workspace, engine.root, simulated_usage)
                with pytest.raises(Conflict), fresh.ownership():
                    pass
        finally:
            disk.release.set()
        pid = (await command)["plan_id"]
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not service.pending
        with engine.ownership():
            assert list(engine.plans) == [pid] and not engine.running
            work = engine.issue()
            engine.finish(work.active, ZERO)
            assert engine.archive.verify(pid).status == "completed"

    asyncio.run(run())


@pytest.mark.parametrize("when", ["before_finish", "after_publish", "after_projection"])
def test_empty_archive_mount_lost_during_grade_is_recoverable(engine, single, monkeypatch, when):
    root = engine.archive.root
    saved = engine.root / "offline"

    def lose():
        root.rename(saved)
        root.mkdir()  # An empty directory exposed by the unmount.

    def hook(obj, method):
        original = getattr(obj, method)

        def run(*args, **kwargs):
            result = original(*args, **kwargs)
            lose()
            return result

        monkeypatch.setattr(obj, method, run)

    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        if when == "before_finish":
            lose()
        elif when == "after_publish":
            hook(engine.archive, "publish")
        else:
            hook(engine.catalog, "refresh")
        with pytest.raises(IntegrityError, match="volume"):
            engine.finish(work.active, ZERO)
        assert engine.poisoned and pid in engine.store.read().plans
        assert work.native.is_dir() and not list(root.iterdir())
        assert engine.store.load_receipt(pid, work.job.id, work.active.id).result.score == 0
    monkeypatch.undo()
    with pytest.raises(IntegrityError, match="volume"), engine.ownership():
        pass
    root.rmdir()
    saved.rename(root)
    with engine.ownership():
        assert not engine.plans and engine.issue() is None
        assert engine.archive.verify(pid).status == "completed"
        grade = next(iter(engine.prepare(single, EP).reuse.values()))
        assert grade.score == 0 and grade.attempt_id == work.active.id
        assert not work.native.exists()


@pytest.mark.parametrize("volume", ["archive", "state", "everything"])
def test_empty_replacement_never_authorizes_new_reservations(engine, single, volume):
    with engine.ownership():
        engine.submit(single, EP)
        location = {
            "archive": engine.archive.root,
            "state": engine.store.path,
            "everything": engine.root,
        }[volume]
        destination = location.with_name(location.name + "-held")
        location.rename(destination)
        location.mkdir()
        try:
            for operation in (
                lambda: engine.prepare(single, OTHER),
                lambda: engine.submit(single, OTHER, rerun=True),
                engine.issue,
            ):
                with pytest.raises(IntegrityError, match="volume"):
                    operation()
            assert not list(location.iterdir())
        finally:
            location.rmdir()
            destination.rename(location)
        assert engine.issue()


def test_catalog_hit_cannot_change_the_projected_grade(engine, single):
    with engine.ownership():
        record(engine, single)
        original = next(iter(engine.catalog.latest.values()))
        original.score = 0
        with pytest.raises(IntegrityError, match="verified grades"):
            engine.submit(single, EP)
        assert not engine.store.read().plans


@pytest.mark.parametrize("filename", ["results.csv", "attempts.csv", "status.json"])
def test_transient_second_read_is_bound_to_verified_bytes(engine, single, monkeypatch, filename):
    import io
    from pathlib import Path

    from llm_analysis.catalog import Catalog

    with engine.ownership():
        pid = record(engine, single)
        target = engine.archive.folder(pid) / filename
        source = target.read_bytes()
        original = engine.archive.verify
        normal = Path.open

        def verify(run):
            manifest = original(run)

            def substitute(path, *args, **kwargs):
                if path == target:
                    # Changed bytes with the same parsed grade or status.
                    return io.BytesIO(source + (b"\n" if filename.endswith(".csv") else b" "))
                return normal(path, *args, **kwargs)

            monkeypatch.setattr(Path, "open", substitute)
            return manifest

        monkeypatch.setattr(engine.archive, "verify", verify)
        with pytest.raises(IntegrityError, match="Changed archive"):
            Catalog(engine.archive, engine.executor).refresh()


def test_cpu_reading_is_a_real_interval_on_first_admission(workspace, tmp_path, monkeypatch):
    from llm_analysis import execution
    from llm_analysis.execution import local_usage

    sampled = []

    def cpu(*, interval=None):
        sampled.append(interval)
        return 100 if interval else 0

    monkeypatch.setattr(execution.psutil, "cpu_percent", cpu)
    engine = Scheduler(workspace, tmp_path, simulated_usage)
    from conftest import EXAMPLES

    from llm_analysis.config import Plan
    from llm_analysis.files import load_config

    with engine.ownership():
        pid = engine.submit(load_config(EXAMPLES / "single-task.yaml", Plan), EP)
    recovering = Scheduler(workspace, tmp_path, local_usage(tmp_path))
    with recovering.ownership():
        assert pid in recovering.plans
        assert not recovering.issue() and all(
            s.used.cpu_vcpu > 0 for s in recovering.last_samples.values()
        )
        assert sampled and all(interval and interval >= 0.1 for interval in sampled)


def test_failed_pause_does_not_leak_uncommitted_state_to_waiting_readers(
    engine, single, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor

    disk = SlowDisk()

    async def run():
        with engine.ownership(), ThreadPoolExecutor(1) as writer:
            service = SchedulerService(engine, None)
            service.writer = writer
            pid = engine.submit(single, EP)

            def failed(*args):
                disk.stop_here()
                raise OSError("disk full")

            monkeypatch.setattr(engine.store, "save", failed)
            cmd = asyncio.create_task(service.command(Request(action="pause", target=pid)))
            try:
                assert await asyncio.to_thread(disk.started.wait, 5)
                readers = [
                    asyncio.create_task(service.command(req))
                    for req in [
                        Request(action="status", target=pid),
                        Request(action="status"),
                        Request(action="preview", endpoint=OTHER, plan=single),
                    ]
                ]
                await asyncio.sleep(0)
            finally:
                disk.release.set()
            with pytest.raises(OSError, match="disk full"):
                await cmd
            assert engine.poisoned and engine.store.read().plans[pid].state == "running"
            for reader in readers:
                with pytest.raises(Conflict, match="reconcile"):
                    await reader

    asyncio.run(run())


@pytest.mark.parametrize("action", ["pause", "cancel"])
@pytest.mark.parametrize("disconnected", [False, True])
def test_interrupt_is_requested_before_ack_and_before_peer_commit(
    engine, single, monkeypatch, action, disconnected
):
    from concurrent.futures import ThreadPoolExecutor

    disk = SlowDisk()
    writing = SlowDisk()

    async def run():
        with engine.ownership(), ThreadPoolExecutor(1) as writer:
            service = SchedulerService(engine, None)
            service.writer = writer
            first = engine.submit(single, EP)
            a = engine.issue()
            second = engine.submit(single, OTHER)
            b = engine.issue()
            stopped = asyncio.Event()

            async def block():
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    stopped.set()
                    raise

            peer = asyncio.create_task(block())
            done = asyncio.create_task(asyncio.sleep(0, result=PASS))
            service.pending[a.active.id] = (a.active, done)
            service.pending[b.active.id] = (b.active, peer)
            await done
            publish = engine.archive.publish
            save = engine.store.save

            def delayed(*args):
                disk.stop_here()
                return publish(*args)

            def delay_save(*args):
                writing.stop_here()
                return save(*args)

            monkeypatch.setattr(engine.archive, "publish", delayed)
            monkeypatch.setattr(engine.store, "save", delay_save)
            try:
                command = asyncio.create_task(
                    service.command(Request(action=action, target=second, immediate=True))
                )
                assert await asyncio.to_thread(writing.started.wait, 5)
                if disconnected:
                    command.cancel()
                assert not peer.cancelling()
                writing.release.set()
                if disconnected:
                    with pytest.raises(asyncio.CancelledError):
                        await command
                else:
                    await command
                assert peer.cancelling() or peer.cancelled()

                async def harvest():
                    async with service.serial:
                        await service._harvest()

                harvest_task = asyncio.create_task(harvest())
                assert await asyncio.to_thread(disk.started.wait, 5)
                await asyncio.wait_for(stopped.wait(), 2)
            finally:
                writing.release.set()
                disk.release.set()
            await harvest_task
            assert engine.archive.verify(first).status == "completed"
            if action == "pause":
                assert engine.plans[second].state == "paused"
            else:
                assert engine.archive.verify(second).status == "cancelled"

    asyncio.run(run())


def test_reused_source_status_does_not_block_loop(engine, single, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    disk = SlowDisk()

    async def run():
        with engine.ownership(), ThreadPoolExecutor(1) as writer:
            service = SchedulerService(engine, None)
            service.writer = writer
            old = record(engine, single)
            single.benchmarks[0].tasks.append("extract-date")
            current = engine.submit(single, EP)
            assert current in engine.plans and any(
                p.reused for p in engine.plans[current].jobs.values()
            )
            original = Path.is_file

            def is_file(path, *args, **kwargs):
                if old in path.parts and path.name == "application.log":
                    disk.stop_here()
                return original(path, *args, **kwargs)

            monkeypatch.setattr(Path, "is_file", is_file)
            task = asyncio.create_task(service.command(Request(action="status", target=current)))
            try:
                assert await asyncio.to_thread(disk.started.wait, 5)
                assert not task.done() and disk.thread != threading.get_ident()
            finally:
                disk.release.set()
            assert (await task)["state"] == "running"

    asyncio.run(run())


def test_large_replay_and_measurement_seal_are_off_loop(tmp_path, monkeypatch):
    from base_helpers import run_base

    from llm_analysis.base import replay, runner

    first, path, _, _ = run_base(tmp_path / "origin", categories=["load"])
    seen = []
    main = threading.get_ident()

    def observe(obj, name):
        fn = getattr(obj, name)

        def wrapper(*args, **kwargs):
            seen.append((name, threading.get_ident()))
            return fn(*args, **kwargs)

        monkeypatch.setattr(obj, name, wrapper)

    for obj, name in [
        (runner, "source_attempt"),
        (replay, "observations"),
        (runner, "commit_outcome"),
    ]:
        observe(obj, name)
    run_base(tmp_path / "candidate", categories=["load"], replay=(first, path.name))
    assert {name for name, tid in seen if tid != main} == {
        "source_attempt",
        "observations",
        "commit_outcome",
    }
    assert all(tid != main for name, tid in seen)


def test_worker_ownership_change_does_not_block_active_clients(
    workspace, single, tmp_path, monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor

    from test_remote import pair, reserve

    disk = SlowDisk()
    agent, cluster, _ = pair(workspace, tmp_path)
    agent.restore()

    async def run():
        with cluster.engine.ownership(), ThreadPoolExecutor(1) as writer:
            cluster.writer = writer
            req = await reserve(agent, cluster, single)
            save = cluster.engine.store.save

            def delayed(*args):
                disk.stop_here()
                return save(*args)

            monkeypatch.setattr(cluster.engine.store, "save", delayed)
            update = asyncio.create_task(cluster.ownership(req.launch.active, known=False))
            try:
                assert await asyncio.to_thread(disk.started.wait, 5)
                assert disk.thread != threading.get_ident() and cluster.serial.locked()
            finally:
                disk.release.set()
            await update
            assert (
                cluster.engine.store.read().plans[req.ticket.plan].blocked == "uncertain_ownership"
            )

    asyncio.run(run())


@pytest.mark.parametrize("pause", [False, True])
def test_local_authorization_does_not_consume_ssh_request_timeout(
    workspace, single, tmp_path, pause
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from test_remote import pair, reserve

    from llm_analysis.files import loads
    from llm_analysis.remote.link import Link

    agent, cluster, local = pair(workspace, tmp_path)
    agent.restore()

    async def run():
        with cluster.engine.ownership():
            req = await reserve(agent, cluster, single)
            writes = []
            link = Link(
                local.remote.model_copy(update={"timeout_seconds": 1}),
                may_launch=cluster.may_launch,
            )
            link.process = SimpleNamespace(
                returncode=None,
                stdin=SimpleNamespace(write=writes.append, drain=AsyncMock(), close=lambda: None),
                stdout=SimpleNamespace(readline=AsyncMock(return_value=b'{"result":{}}\n')),
                terminate=lambda: None,
                wait=AsyncMock(),
            )
            async with cluster.serial:
                exchange = asyncio.create_task(link(req))
                await asyncio.sleep(1.05)
                assert not writes and not exchange.done()
                if pause:
                    cluster.engine.control("pause", req.ticket.plan)
            assert await exchange == {}
            assert len(writes) == 1 and loads(writes[0])["action"] == (
                "observe" if pause else "dispatch"
            )

    asyncio.run(run())


def test_worker_lost_volume_cannot_launch_new_trial(workspace, single, tmp_path):
    from test_remote import pair, reserve

    agent, cluster, _ = pair(workspace, tmp_path)
    agent.restore()

    async def run():
        with cluster.engine.ownership():
            req = await reserve(agent, cluster, single)
            agent.data.rename(agent.root / "prior")
            agent.data.mkdir()
            with pytest.raises(IntegrityError, match=r"volume|registration"):
                await agent.handle(req)
            assert agent.io_failed and not agent.entries and not list(agent.data.iterdir())

    asyncio.run(run())


def test_remote_stop_not_delayed_by_next_transaction(workspace, single, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from test_remote import pair, reserve, wait_for

    agent, cluster, link = pair(workspace, tmp_path)
    agent.restore()

    async def run():
        with cluster.engine.ownership(), ThreadPoolExecutor(1) as writer:
            cluster.writer = writer
            req = await reserve(agent, cluster, single)
            active = req.launch.active
            blocked = asyncio.create_task(asyncio.Event().wait())
            cluster.pending[active.id] = (active, blocked)
            try:
                await cluster.command(
                    Request(action="cancel", target=req.ticket.plan, immediate=True)
                )
                async with cluster.serial:
                    await wait_for(lambda: any(r.action == "interrupt" for r in link.calls), 3)
                    await wait_for(lambda: cluster.notifying[active.id].done(), 3)
                assert not blocked.cancelling() and not agent.entries
                assert (await agent.handle(req))["state"] == "absent"
            finally:
                await cluster._finalize()

    asyncio.run(run())


@pytest.mark.parametrize("phase", ["preflight", "commit"])
@pytest.mark.parametrize("block", ["pressure", "stale", "draining"])
def test_worker_rechecks_admission_across_every_durable_step(
    workspace, single, tmp_path, monkeypatch, phase, block
):
    from test_remote import pair, reserve

    disk = SlowDisk()
    agent, cluster, _ = pair(workspace, tmp_path)
    agent.restore()

    async def run():
        with cluster.engine.ownership():
            req = await reserve(agent, cluster, single)
            count = 0
            check = agent.check_volumes

            def delayed():
                nonlocal count
                count += 1
                if count == (2 if phase == "preflight" else 3):
                    disk.stop_here()
                check()

            monkeypatch.setattr(agent, "check_volumes", delayed)
            pending = asyncio.create_task(agent.handle(req))
            try:
                assert await asyncio.to_thread(disk.started.wait, 5)
                if block == "draining":
                    agent.stop()
                elif block == "stale":
                    agent.sample_time -= 10
                else:
                    taken, sample = agent.reading()
                    sample.pressure = True
                    agent.refresh((taken, sample))
            finally:
                disk.release.set()
            result = await pending
            assert result["state"] == "waiting" and block in result["reason"]
            assert not agent.entries and not list(agent.live.iterdir())
            if block != "draining":
                agent.refresh()
                assert (await agent.handle(req))["state"] == "running"
                await agent.entries[req.ticket.attempt].task
                assert (await agent.handle(req))["state"] == "ready"

    asyncio.run(run())


def test_worker_volume_lost_after_journal_blocks_before_execution(
    workspace, single, tmp_path, monkeypatch
):
    from test_remote import pair, reserve

    from llm_analysis.remote import agent as worker_module

    agent, cluster, _ = pair(workspace, tmp_path)
    agent.restore()
    previous = agent.root / "prior"
    write = worker_module.journal

    def changed(*args):
        write(*args)
        agent.data.rename(previous)
        agent.data.mkdir()

    monkeypatch.setattr(worker_module, "journal", changed)

    async def run():
        with cluster.engine.ownership():
            req = await reserve(agent, cluster, single)
            with pytest.raises(IntegrityError, match=r"volume|registration"):
                await agent.handle(req)
            assert agent.io_failed and not agent.entries and not list(agent.data.iterdir())
            assert (previous / "attempts" / req.ticket.attempt / "dispatch.json").is_file()
            assert not list((previous / "attempts" / req.ticket.attempt / "native").iterdir())

    asyncio.run(run())


def test_worker_shutdown_waits_for_inflight_admission(workspace, single, tmp_path, monkeypatch):
    from test_remote import pair, reserve

    from llm_analysis.files import canonical, loads
    from llm_analysis.service import address

    agent, cluster, _ = pair(workspace, tmp_path)
    disk = SlowDisk()
    commit = agent._commit

    def delayed(*args):
        commit(*args)
        disk.stop_here()

    monkeypatch.setattr(agent, "_commit", delayed)

    async def run():
        ready = asyncio.Event()
        serve = asyncio.create_task(agent.serve(ready=ready))
        try:
            await asyncio.wait_for(ready.wait(), 10)
            with cluster.engine.ownership():
                req = await reserve(agent, cluster, single)
                reader, writer = await asyncio.open_unix_connection(address(agent.data))
                try:
                    writer.write(canonical(req.model_dump()) + b"\n")
                    await writer.drain()
                    assert await asyncio.to_thread(disk.started.wait, 5)
                    agent.stop()
                    await asyncio.sleep(0.025)
                    assert not serve.done() and not agent.closing
                    disk.release.set()
                    result = loads(await asyncio.wait_for(reader.readline(), 5))["result"]
                    assert result["state"] == "waiting" and result["reason"] == "worker_draining"
                finally:
                    writer.close()
                    await writer.wait_closed()
        finally:
            disk.release.set()
            agent.stop()
            await asyncio.wait_for(serve, 10)
        assert not agent.entries and not list(agent.live.iterdir())

    asyncio.run(run())


def test_discovery_and_unsupported_measurement_writes_are_off_loop(tmp_path, monkeypatch):
    from base_helpers import run_base

    from llm_analysis.base import evidence, session

    called = []
    loop = threading.get_ident()

    def observe(module):
        original = module.write_json

        def write(path, *args, **kwargs):
            if path.name in ("discovery.json", "observation.json"):
                called.append((path.name, threading.get_ident()))
            return original(path, *args, **kwargs)

        monkeypatch.setattr(module, "write_json", write)

    observe(session)
    observe(evidence)
    _, _, rows, _ = run_base(
        tmp_path,
        categories=["capacity", "numerical"],
        endpoint={"interface": {"tokenizer": "bytes", "probabilities": False}},
    )
    assert rows[-1]["finding"]["verdict"] == "unsupported"
    assert {name for name, _ in called} == {"discovery.json", "observation.json"}
    assert all(tid != loop for _, tid in called)


@pytest.mark.parametrize(
    "old_error,new_error,stage",
    [
        ("missing_tokenizer_file", None, "work"),
        ("missing_tokenizer_file", "tokenizer_checksum_mismatch", "work"),
        (None, "missing_tokenizer_file", "work"),
        (None, "missing_tokenizer_file", "journal"),
    ],
)
def test_preflight_honors_newer_client_diagnosis(
    tmp_path, monkeypatch, old_error, new_error, stage
):
    from base_helpers import configuration
    from conftest import EXAMPLES
    from test_remote import pair

    from llm_analysis.config import Plan
    from llm_analysis.files import Invalid, load_config
    from llm_analysis.installation import load_workspace
    from llm_analysis.remote import agent as worker_module
    from llm_analysis.remote.protocol import Dispatch, ticket
    from llm_analysis.remote.protocol import Request as DispatchRequest

    disk = SlowDisk()
    workspace = load_workspace(configuration(tmp_path / "config"))
    agent, cluster, _ = pair(workspace, tmp_path)
    agent.executor.usage = simulated_usage
    agent.restore()
    seen = []

    async def no_inference(*args):
        seen.append("started")

    monkeypatch.setattr(agent, "run", no_inference)
    method = "work" if stage == "work" else "_commit"
    original = getattr(agent, method)

    def slow(*args):
        try:
            return original(*args)
        finally:
            disk.stop_here()

    monkeypatch.setattr(agent, method, slow)
    monkeypatch.setattr(worker_module, "client_error", lambda profile: old_error)

    async def run():
        with cluster.engine.ownership() as engine:
            cluster.coordinator(preview=False)
            await cluster.refresh(agent.worker.id)
            engine.submit(load_config(EXAMPLES / "base-plan.yaml", Plan), "sample")
            work = engine.issue()
            req = DispatchRequest(
                action="dispatch", launch=Dispatch.from_work(work, True), ticket=ticket(work.active)
            )
            incoming = asyncio.create_task(agent.handle(req))
            try:
                assert await asyncio.to_thread(disk.started.wait, 5)
                newer = await asyncio.to_thread(agent.reading)
                expected = {"sample": new_error} if new_error else {}
                newer[1].agent.unavailable = expected.copy()
                agent.refresh(newer)
            finally:
                disk.release.set()
            if old_error:
                with pytest.raises(Invalid):
                    await incoming
            else:
                result = await incoming
                assert result["state"] == "waiting" and result["reason"] == new_error
            assert not seen and not agent.entries and not list(agent.live.iterdir())
            assert agent.usage.agent.unavailable == expected

    asyncio.run(run())
