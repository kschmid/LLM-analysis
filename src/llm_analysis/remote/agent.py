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
from ..execution import Outcome, Work, execute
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
from ..planning import new_id, resolve
from ..protocols import Result
from ..provenance import runtime
from ..resources import Binding, Sample, expired, incompatible, verified_claim, worker_blocker
from ..service import address
from ..state import ExecutionTime, StateStore, checked
from ..storage import bind_storage, volumes, worker_storage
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
        self.registration: Registration
        self.draining = False
        self.io_failed = False
        self.shutdown = asyncio.Event()
        self.closing = False
        self.clients: dict[asyncio.StreamWriter, asyncio.Task] = {}
        self.lock = asyncio.Lock()
        self.usage: Sample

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

    def refresh(self) -> None:
        self.sample_time = time.monotonic()
        self.usage = self.executor.usage(self.worker)
        self.usage.agent = self.info.model_copy(
            update={"owner": self.registration.owner, "unavailable": unavailable(self.workspace)}
        )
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
                self.refresh()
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
        volumes(self.root, self.workspace.storage, "worker", publish=True)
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

    def work(self, launch: Dispatch, activity: Activity) -> Work:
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
        if job.benchmark == BASE and self.usage.agent:
            # The file or credential may have changed since the last sample.
            error = client_error(self.workspace.profile(launch.endpoint))
            if error:
                self.usage.agent.unavailable[launch.endpoint] = error
                raise Invalid("Unavailable measurement client")
            self.usage.agent.unavailable.pop(launch.endpoint, None)
        ignore = {"entry", "id", "repetition", "sources"}
        if (
            launch.active.runtime != runtime()
            or launch.system_sha256 != digest(spec.system)
            or launch.protocol_sha256 != digest(protocol.model_dump())
            or job.model_dump(exclude=ignore) != expected.model_dump(exclude=ignore)
            or not verified_claim(self.worker, job, self.workspace.resources, claim)
            or incompatible(self.worker, job)
            or difference(self.workspace, self.worker, self.usage, spec, job)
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
            if locked.sha256 not in self.usage.qualified or job.task in self.usage.absent.get(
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
                        work,
                        self.executor,
                        native=work.job.benchmark in self.workspace.prepared,
                    )
                )
                try:
                    outcome = await item.process
                except asyncio.CancelledError:
                    if not item.stop:
                        raise
                finally:
                    item.process = None
            if outcome is None:
                item.activity.mark("reconciling")
                while not self.executor.stopped(launch.active):
                    await asyncio.sleep(0.2)
                outcome = await joined(
                    self.executor.recover,
                    launch.active.model_copy(update={"stop": item.stop}),
                    launch.job,
                    item.folder / "native",
                )
                if not outcome:
                    outcome = (
                        Outcome(Result(grade_validity="ungraded", category="operator_interruption"))
                        if item.stop
                        else Outcome(
                            Result(
                                grade_validity="ungraded",
                                category="infrastructure_failure",
                                reason="scheduler_interrupted",
                                retryable=True,
                            )
                        )
                    )
            if not self.executor.stopped(launch.active):
                raise IntegrityError("Cannot confirm local cleanup")
            item.activity.mark("collection")
            if started:
                outcome = replace(
                    outcome, interval=ExecutionTime(started_at=started, finished_at=now())
                )
            item.bundle = await joined(publish, item.folder, item.key, outcome)
        except Exception:
            # Unknown cleanup or grade state is never a release acknowledgement.
            item.problem = "worker_review_required"
        finally:
            if item.recovering or item.problem:
                item.recovering = False
                self.refresh()

    def start(self, request: Request) -> State:
        launch = request.launch
        key = request.ticket
        assert launch and key
        if self.draining or self.recovering:
            reason = "worker_draining" if self.draining else "worker_recovering"
            return State(state="waiting", ticket=key, reason=reason)
        activity = Activity()
        work = self.work(launch, activity)
        claims = [a.launch.active.claim for a in self.entries.values() if not a.bundle]
        conflict = worker_blocker(
            self.worker,
            self.workspace.resources,
            claims,
            launch.active.claim.model_copy(deep=True),
            self.latest(),
        )
        if conflict:
            return State(state="waiting", ticket=key, reason=conflict)
        folder = self.live / key.attempt
        journal(folder, launch)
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
                        self.bind(req.registration)
                    except (OSError, IntegrityError):
                        self.io_failed = True
                        raise
                return self.sample()
            if self.io_failed:
                raise Conflict("Restart the worker to reconcile a storage error")
            try:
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
                return self.start(req).model_dump()
            if req.action in ("observe", "interrupt"):
                # Fence off a delayed launch packet before confirming non-delivery.
                write_json(marker, Marker(ticket=key).model_dump(), replace=False)
                return State(state="absent", ticket=key).model_dump()
            raise Invalid("No matching worker receipt")
        if item.key != key or (req.launch and req.launch != item.launch):
            raise Conflict("Attempt ID already assigned to another job")
        if req.action == "interrupt" and not item.bundle:
            write_json(item.folder / "stop.json", req.model_dump())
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
            write_json(marker, record.model_dump(), replace=False)
            await joined(shutil.rmtree, item.folder)
            sync_dir(self.live)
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
                        await asyncio.gather(*(a.task for a in self.entries.values() if a.task))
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
