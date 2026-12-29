"""One worker executes explicitly assigned jobs. Only the coordinator admits new work."""

import asyncio
import contextlib
import os
import shutil
import signal
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from ..application import Execution
from ..base.settings import BASE
from ..config import Name, Plan, Selection, Versioned
from ..execution import Work, execute, interrupted
from ..files import (
    Conflict,
    CoreError,
    IntegrityError,
    Invalid,
    canonical,
    digest,
    joined,
    loads,
    mkdir,
    now,
    sync_dir,
    validate,
    write_json,
)
from ..installation import Workspace
from ..monitoring import Activity
from ..planning import new_id, resolve, resolved_protocol
from ..provenance import runtime
from ..resources import Binding, Sample, expired, incompatible, verified_claim, worker_blocker
from ..service import address
from ..state import ExecutionTime, StateStore, checked
from ..storage import Authority, bind_storage, volumes, worker_storage
from .checks import client_error, describe, difference, unavailable, verify_host
from .protocol import MAX_LINE, Dispatch, Marker, Progress, Request, State, Ticket, ticket
from .transfer import Bundle, publish


class Registration(Versioned):
    instance: Name
    worker: Name
    owner: Name | None = None


@dataclass
class Attempt:
    launch: Dispatch
    folder: Path
    activity: Activity = field(default_factory=Activity)
    task: asyncio.Task | None = None
    process: asyncio.Task | None = None
    bundle: Bundle | None = None
    problem: str | None = None
    recovering: bool = False
    stop: Literal["pause", "cancel"] | None = None

    @property
    def key(self) -> Ticket:
        return ticket(self.launch.active)

    def state(self) -> State:
        if self.problem:
            return State(state="review", ticket=self.key, reason=self.problem)
        if self.bundle:
            return State(state="ready", ticket=self.key, completion=self.bundle.completion)
        return State(
            state="running", ticket=self.key, activity=validate(Progress, self.activity.report())
        )


def journal(folder: Path, launch: Dispatch) -> None:
    """Commit launch and empty evidence directory together before any execution."""
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".incoming-") as directory:
        stage = Path(directory)
        mkdir(stage / "native")
        data = launch.model_dump()
        write_json(
            stage / "dispatch.json", {"launch": data, "checksum": digest(data)}, replace=False
        )
        if folder.exists() or folder.is_symlink():
            raise Conflict("Attempt already exists")
        os.rename(stage, folder)
        sync_dir(folder.parent)


def recorded(folder: Path) -> Dispatch:
    from ..files import read_json

    data = read_json(folder / "dispatch.json")
    if data.get("checksum") != digest(data.get("launch")):
        raise IntegrityError("Corrupt worker assignment")
    launch = validate(Dispatch, data["launch"])
    if (
        launch.active.id != folder.name
        or not (folder / "native").is_dir()
        or (folder / "native").is_symlink()
    ):
        raise IntegrityError("Incomplete worker assignment")
    return launch


class Agent:
    def __init__(self, workspace: Workspace, root: Path, worker: str):
        if worker not in workspace.workers or worker in workspace.remotes:
            raise Invalid("Choose a local worker from its own inventory")
        self.workspace = workspace
        self.worker = workspace.workers[worker]
        verify_host(self.worker)
        self.root = root.resolve()
        self.store = StateStore(self.root / workspace.storage.scheduler_state)
        self.data = self.root / ".llm-worker"
        self.live = self.data / "attempts"
        self.done = self.data / "markers"
        self.executor = Execution(workspace, self.root)
        self.entries: dict[str, Attempt] = {}
        self.authority: Authority | None = None
        self.registration: Registration
        self.draining = False
        self.io_failed = False
        self.shutdown = asyncio.Event()
        self.closing = False
        self.clients: dict[asyncio.StreamWriter, asyncio.Task] = {}
        self.lock = asyncio.Lock()
        self.usage: Sample
        self.sample_time: float = -1.0
        self.diagnosed: dict[str, tuple[float, str | None]] = {}

    def stop(self) -> None:
        self.draining = True
        self.shutdown.set()

    @property
    def identity(self) -> Path:
        return self.data / "registration.json"

    def authorize(self, key: Ticket) -> None:
        self.bind(key.binding)

    def bind(self, binding: Binding) -> None:
        if binding.instance != self.registration.instance:
            raise Conflict("Different worker instance")
        if self.registration.owner is None:
            reg = self.registration.model_copy(update={"owner": binding.owner})
            write_json(self.identity, reg.model_dump())
            self.registration = reg
            if hasattr(self, "usage") and self.usage.agent:
                self.usage.agent.owner = reg.owner
        if binding.owner != self.registration.owner:
            raise Conflict("Worker belongs to another coordinator")

    @property
    def recovering(self) -> bool:
        return self.io_failed or any(a.problem or a.recovering for a in self.entries.values())

    def check_volumes(self) -> None:
        volumes(self.root, self.workspace.storage, "worker", expected=self.authority)

    def reading(self) -> tuple[float, Sample]:
        self.check_volumes()
        taken = time.monotonic()
        usage = self.executor.usage(self.worker)
        usage.agent = self.info.model_copy(update={"unavailable": unavailable(self.workspace)})
        return taken, usage

    def refresh(self, reading: tuple[float, Sample] | None = None) -> None:
        taken, sample = reading or self.reading()
        if taken < self.sample_time:
            return
        self.sample_time, self.usage = taken, sample
        assert self.usage.agent
        self.usage.agent.owner = self.registration.owner
        # A host reading begun before preflight can finish afterward. Merge
        # each newer client diagnosis without renewing the age of host data.
        for endpoint, (start, cause) in list(self.diagnosed.items()):
            if taken >= start:
                del self.diagnosed[endpoint]
            elif cause:
                self.usage.agent.unavailable[endpoint] = cause
            else:
                self.usage.agent.unavailable.pop(endpoint, None)
        if self.draining or self.recovering:
            self.usage.connection_error = "worker_recovering"
            self.usage.stale = True

    def latest(self) -> Sample:
        sample = self.usage
        if time.monotonic() - self.sample_time >= 5 or expired(sample):
            return sample.model_copy(update={"stale": True})
        return sample

    async def monitor(self) -> None:
        while True:
            await asyncio.sleep(1)
            try:
                self.refresh(await joined(self.reading))
            except Exception:
                self.usage.stale = True

    def restore(self) -> None:
        volumes(self.root, self.workspace.storage, "worker")
        worker_storage(self.root, self.workspace.storage)
        if not self.data.exists():
            mkdir(self.data)
            initial = Registration(instance=new_id("worker"), worker=self.worker.id)
            write_json(self.identity, initial.model_dump(), replace=False)
        self.registration = checked(self.identity, Registration)
        if self.registration.worker != self.worker.id:
            raise Conflict("Worker root belongs to another inventory ID")
        self.authority = volumes(self.root, self.workspace.storage, "worker", publish=True)
        assert self.authority
        self.info = describe(
            self.workspace, self.worker, self.registration.instance, self.registration.owner
        )
        if self.live.is_symlink() or self.done.is_symlink():
            raise IntegrityError("Unsafe worker data directory")
        mkdir(self.live)
        mkdir(self.done)
        for folder in self.live.iterdir():
            if folder.name.startswith(".incoming-"):
                continue
            if not folder.is_dir() or folder.is_symlink():
                raise IntegrityError("Unknown attempt entry")
            marker = self.done / (folder.name + ".json")
            if marker.exists():
                entry = checked(marker, Marker)
                self.authorize(entry.ticket)
                if entry.ticket.attempt != folder.name or not entry.seal:
                    raise IntegrityError("Conflicting retirement record")
                # The durable marker precedes removal. The folder may be half removed.
                shutil.rmtree(folder)
                sync_dir(self.live)
                continue
            item = Attempt(recorded(folder), folder)
            self.authorize(item.key)
            self.entries[item.key.attempt] = item
            if (folder / "stop.json").exists():
                stop = checked(folder / "stop.json", Request)
                if stop.action != "interrupt" or stop.ticket != item.key or not stop.stop:
                    raise IntegrityError("Unbound operator action")
                item.stop = stop.stop
            if (folder / "report.json").is_file():
                item.bundle = Bundle(folder, item.key)
            else:
                item.recovering = True
                item.activity.mark("reconciling")
        self.executor.initialize()
        self.refresh()

    def work(self, launch: Dispatch, activity: Activity, reading: Sample | None = None) -> Work:
        job = launch.job
        claim = launch.active.claim
        entry = Selection(name=job.benchmark, tasks=[job.task], parallelism=job.parallelism)
        plan = Plan(measurements=[entry]) if launch.ordered else Plan(benchmarks=[entry])
        spec = resolve(
            replace(self.workspace, capacity_reviews={}),
            plan,
            launch.endpoint,
            effort=job.generation.reasoning_effort,
            dispatched_review=job.capacity_review,
        )
        expected = spec.jobs[0]
        protocol = spec.protocols[job.benchmark]
        # Monitor updates may replace the latest sample while verification runs.
        usage = reading if reading is not None else self.usage.model_copy(deep=True)
        if job.benchmark == BASE and usage.agent:
            # The file or credential may have changed since the last sample.
            error = client_error(self.workspace.profile(launch.endpoint))
            if error:
                usage.agent.unavailable[launch.endpoint] = error
                raise Invalid("Unavailable measurement client")
            usage.agent.unavailable.pop(launch.endpoint, None)
        ignore = {"entry", "id", "repetition", "sources"}
        if (
            launch.active.runtime != runtime()
            or (job.staging_mib and claim.assigned_attempt != launch.active.id)
            or launch.system_sha256 != digest(spec.system)
            or launch.protocol_sha256 != digest(protocol.model_dump())
            or job.model_dump(exclude=ignore) != expected.model_dump(exclude=ignore)
            or not verified_claim(self.worker, job, self.workspace.resources, claim)
            or incompatible(self.worker, job)
            or difference(self.workspace, self.worker, usage, spec, job)
        ):
            raise Invalid("Worker execution identity changed")
        profile = self.workspace.profile(launch.endpoint)
        if spec.ordered and (
            claim.context != job.requirements.context or claim.reserved_parallelism is not None
        ):
            raise Invalid("Invalid measurement reservation")
        if not spec.ordered and (
            not claim.reserved_parallelism
            or claim.reserved_parallelism < claim.endpoint_streams_at_start
            or claim.context < job.requirements.context
            or not any(
                p.parallelism >= claim.reserved_parallelism and p.context == claim.context
                for p in profile.points()
            )
        ):
            raise Invalid("Invalid endpoint reservation")
        if job.benchmark in self.workspace.prepared:
            locked = self.workspace.prepared[job.benchmark][0]
            if locked.sha256 not in usage.qualified or job.task in usage.absent.get(
                locked.sha256, {}
            ):
                raise Invalid("Unavailable native installation")
        return Work(
            job,
            protocol,
            profile,
            self.worker,
            launch.active,
            launch.attempt_number,
            self.live / launch.active.id / "native",
            activity,
        )

    async def run(self, item: Attempt, work: Work | None) -> None:
        launch = item.launch
        try:
            outcome = None
            started = None
            if work and not item.stop:
                started = now()
                item.process = asyncio.create_task(
                    execute(
                        replace(work, operator_stop=lambda: item.stop is not None),
                        self.executor,
                        native=work.job.benchmark in self.workspace.prepared,
                    )
                )
                try:
                    outcome = await item.process
                except asyncio.CancelledError:
                    # If the runner itself was cancelled, reconcile its evidence
                    # here. A daemon shutdown will reconcile on restart.
                    current_task = asyncio.current_task()
                    if not item.stop and current_task and current_task.cancelling():
                        raise
                finally:
                    item.process = None
            if outcome is None:
                item.activity.mark("reconciling")
                while not await joined(self.executor.stopped, launch.active):
                    await asyncio.sleep(0.2)
                outcome = await joined(
                    self.executor.recover,
                    launch.active.model_copy(update={"stop": item.stop}),
                    launch.job,
                    item.folder / "native",
                )
                if not outcome:
                    protocol = None
                    if launch.job.benchmark in self.workspace.definitions:
                        current = resolved_protocol(self.workspace, launch.job.benchmark)
                        if digest(current.model_dump()) == launch.protocol_sha256:
                            protocol = current
                    outcome = interrupted(launch.job, protocol, operator=bool(item.stop))
            if not await joined(self.executor.stopped, launch.active):
                raise IntegrityError("Cannot confirm local cleanup")
            item.activity.mark("collection")
            if started:
                outcome = replace(
                    outcome, interval=ExecutionTime(started_at=started, finished_at=now())
                )
            await joined(self.check_volumes)
            item.bundle = await joined(publish, item.folder, item.key, outcome)
        except Exception:
            # Unknown cleanup or grade state is never a release acknowledgement.
            item.problem = "worker_review_required"
        finally:
            if item.recovering or item.problem:
                item.recovering = False
                try:
                    self.refresh(await joined(self.reading))
                except (CoreError, ValueError, OSError):
                    self.usage.stale = True

    def _blocker(self, launch: Dispatch) -> str | None:
        if self.draining or self.closing:
            return "worker_draining"
        if self.recovering:
            return "worker_recovering"
        if launch.job.benchmark == BASE and self.usage.agent:
            unavailable = self.usage.agent.unavailable.get(launch.endpoint)
            if unavailable:
                return unavailable
        claims = [a.launch.active.claim for a in self.entries.values() if not a.bundle]
        return worker_blocker(
            self.worker,
            self.workspace.resources,
            claims,
            launch.active.claim.model_copy(deep=True),
            self.latest(),
        )

    def _commit(self, folder: Path, launch: Dispatch) -> None:
        journal(folder, launch)
        self.check_volumes()

    def _withdraw(self, folder: Path, launch: Dispatch) -> None:
        # Called with the worker gate held, before ever accepting or executing
        # this launch. Undo only the original, still empty dispatch record.
        self.check_volumes()
        if (
            folder.is_symlink()
            or recorded(folder) != launch
            or {p.name for p in folder.iterdir()} != {"dispatch.json", "native"}
            or any((folder / "native").iterdir())
        ):
            raise IntegrityError("Cannot withdraw an unexpected worker assignment")
        with tempfile.TemporaryDirectory(dir=self.live, prefix=".incoming-") as directory:
            os.rename(folder, Path(directory) / "withdrawn")
            sync_dir(self.live)

    async def start(self, request: Request) -> State:
        launch = request.launch
        key = request.ticket
        assert launch and key
        if self.draining or self.recovering:
            reason = "worker_draining" if self.draining else "worker_recovering"
            return State(state="waiting", ticket=key, reason=reason)
        activity = Activity()
        folder = self.live / key.attempt
        # Verify against a private copy. Publish a new diagnosis on the event
        # loop even if preflight rejects the job before the next monitor tick.
        reading = self.usage.model_copy(deep=True)
        validating = time.monotonic()
        try:
            work = await joined(self.work, launch, activity, reading)
        finally:
            if (
                self.sample_time <= validating
                and launch.job.benchmark == BASE
                and reading.agent
                and self.usage.agent
            ):
                cause = reading.agent.unavailable.get(launch.endpoint)
                self.diagnosed[launch.endpoint] = validating, cause
                if cause:
                    self.usage.agent.unavailable[launch.endpoint] = cause
                else:
                    self.usage.agent.unavailable.pop(launch.endpoint, None)
        await joined(self.check_volumes)
        if conflict := self._blocker(launch):
            return State(state="waiting", ticket=key, reason=conflict)
        await joined(self._commit, folder, launch, settling=True)
        if conflict := self._blocker(launch):
            await joined(self._withdraw, folder, launch, settling=True)
            return State(state="waiting", ticket=key, reason=conflict)
        item = Attempt(launch, folder, activity)
        self.entries[key.attempt] = item
        item.task = asyncio.create_task(self.run(item, work))
        return item.state()

    def sample(self) -> dict:
        return {
            "sample": self.latest().model_dump(),
            "pending": [a.state().model_dump(exclude={"activity"}) for a in self.entries.values()],
        }

    async def handle(self, req: Request) -> dict:
        async with self.lock:
            if self.closing:
                raise Conflict("Worker shutting down")
            if req.action == "sample":
                if req.registration:
                    if (
                        self.io_failed
                        or self.draining
                        or req.registration.resource_policy != self.info.resource_policy
                    ):
                        raise Conflict("Worker cannot bind this installation")
                    try:
                        await joined(self.check_volumes)
                        self.bind(req.registration)
                    except (OSError, IntegrityError):
                        self.io_failed = True
                        raise
                return self.sample()
            if self.io_failed:
                raise Conflict("Restart the worker to reconcile a storage error")
            try:
                await joined(self.check_volumes)
                return await self.apply(req)
            except (OSError, IntegrityError):
                # The filesystem may already contain the new journal or marker
                # even if fsync failed. Never confirm absence from memory alone.
                self.io_failed = True
                self.usage.stale = True
                self.usage.connection_error = "worker_recovering"
                raise

    async def apply(self, req: Request) -> dict:
        key = req.ticket
        assert key
        self.authorize(key)
        marker = self.done / (key.attempt + ".json")
        if marker.exists():
            retired = checked(marker, Marker)
            if retired.ticket != key or (req.action == "ack" and req.checksum != retired.seal):
                raise Conflict("Attempt ID already retired under another assignment")
            return State(
                state="acknowledged" if retired.seal else "absent", ticket=key
            ).model_dump()
        item = self.entries.get(key.attempt)
        if item is None:
            path = self.live / key.attempt
            if path.exists() or path.is_symlink():
                raise IntegrityError("Reconcile a durable worker assignment first")
            if req.action == "dispatch":
                return (await self.start(req)).model_dump()
            if req.action in ("observe", "interrupt"):
                # Fence off a delayed launch packet before confirming non-delivery.
                await joined(
                    lambda: write_json(marker, Marker(ticket=key).model_dump(), replace=False),
                    settling=True,
                )
                return State(state="absent", ticket=key).model_dump()
            raise Invalid("No matching worker receipt")
        if item.key != key or (req.launch and req.launch != item.launch):
            raise Conflict("Attempt ID already assigned to another job")
        if req.action == "interrupt" and not item.bundle:
            await joined(write_json, item.folder / "stop.json", req.model_dump(), settling=True)
            item.stop = req.stop
            if item.process and not item.process.cancelling():
                item.process.cancel()
        if req.action == "read":
            if not item.bundle:
                raise Conflict("Report not ready")
            return await joined(item.bundle.read, req)
        if req.action == "ack":
            if not item.bundle or req.checksum != item.bundle.completion.seal:
                raise Conflict("Coordinator did not acknowledge the committed evidence")
            record = Marker(ticket=key, seal=req.checksum)

            def retire() -> None:
                write_json(marker, record.model_dump(), replace=False)
                self.check_volumes()
                shutil.rmtree(item.folder)
                sync_dir(self.live)

            await joined(retire, settling=True)
            del self.entries[key.attempt]
            return State(state="acknowledged", ticket=key).model_dump()
        return item.state().model_dump()

    async def client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        current = asyncio.current_task()
        assert current
        self.clients[writer] = current
        try:
            while not self.closing and (line := await reader.readline()):
                response: dict
                try:
                    req = validate(Request, loads(line))
                    response = {"result": await self.handle(req)}
                except Conflict:
                    response = {"error": "worker_conflict"}
                except (CoreError, ValueError, KeyError):
                    response = {"error": "invalid_assignment"}
                except OSError:
                    response = {"error": "worker_io_error"}
                raw = canonical(response)
                if len(raw) >= MAX_LINE:
                    raw = canonical({"error": "response_too_large"})
                writer.write(raw + b"\n")
                await writer.drain()
        except (ConnectionError, ValueError):
            pass
        finally:
            self.clients.pop(writer, None)
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()

    async def serve(self, *, ready: asyncio.Event | None = None, signals: bool = False) -> None:
        bind_storage(self.root, self.workspace.storage)
        with self.store.ownership():
            await joined(self.restore)
            sock = address(self.data)
            mkdir(sock.parent)
            sock.unlink(missing_ok=True)
            server = await asyncio.start_unix_server(self.client, path=str(sock), limit=MAX_LINE)
            os.chmod(sock, 0o600)
            loop = asyncio.get_running_loop()
            if signals:
                for sig in (signal.SIGINT, signal.SIGTERM):
                    loop.add_signal_handler(sig, self.stop)
            for item in self.entries.values():
                if not item.bundle:
                    item.task = asyncio.create_task(self.run(item, None))
            sampler = asyncio.create_task(self.monitor())
            if ready:
                ready.set()
            try:
                async with server:
                    try:
                        await self.shutdown.wait()
                        # A dispatch in preflight can still be withdrawing its
                        # journal. Keep the socket available to active clients.
                        async with self.lock:
                            accepted = [a.task for a in self.entries.values() if a.task]
                        await asyncio.gather(*accepted)
                    finally:
                        self.draining = True
                        self.closing = True
                        server.close()
                        clients = list(self.clients.items())
                        for writer, _ in clients:
                            writer.close()
                        await asyncio.gather(*(task for _, task in clients), return_exceptions=True)
            finally:
                unfinished = [a.task for a in self.entries.values() if a.task and not a.task.done()]
                for task in unfinished:
                    task.cancel()
                await asyncio.gather(*unfinished, return_exceptions=True)
                sampler.cancel()
                await asyncio.gather(sampler, return_exceptions=True)
                if signals:
                    for sig in (signal.SIGINT, signal.SIGTERM):
                        loop.remove_signal_handler(sig)
                sock.unlink(missing_ok=True)
