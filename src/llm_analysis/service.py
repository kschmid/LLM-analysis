"""Local command transport. Clients never mutate the scheduler's state directory."""

import asyncio
import contextlib
import copy
import os
import signal
import socket
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, TypeVar

from .config import Name, Plan, Schema
from .execution import FixtureRunner, Outcome, Run, Work, execute, simulated_usage
from .files import (
    Conflict,
    CoreError,
    Invalid,
    canonical,
    digest,
    finish_task,
    joined,
    loads,
    mkdir,
    validate,
)
from .installation import Workspace
from .scheduler import Scheduler
from .state import Active
from .status import archived_status, status

T = TypeVar("T")

MAX_COMMAND = 8 * 1024 * 1024


def address(root: Path) -> Path:
    """Short path even on macOS, where sockaddr_un is limited to 104 bytes."""
    key = digest(str(root.resolve()))[:32]
    return Path("/tmp") / f"llm-analysis-{os.getuid()}" / f"{key}.sock"


class Request(Schema):
    action: Literal[
        "submit", "preview", "status", "pause", "resume", "cancel", "shutdown", "verified-restart"
    ]
    target: Name | None = None
    plan: Plan | None = None
    endpoint: Name | None = None
    rerun: bool = False
    effort: Name | None = None
    immediate: bool = False
    evidence: Name | None = None


async def request(root: Path, req: Request) -> dict[str, Any]:
    raw = canonical(req.model_dump())
    if len(raw) >= MAX_COMMAND:
        raise Invalid("Plan exceeds local command size limit")
    try:
        reader, writer = await asyncio.open_unix_connection(str(address(root)))
    except (FileNotFoundError, ConnectionRefusedError):
        raise Conflict("No running scheduler for this root. Start llm-analysis serve.") from None
    try:
        writer.write(raw + b"\n")
        await writer.drain()
        data = loads(await reader.read())
    finally:
        writer.close()
        await writer.wait_closed()
    if "error" in data:
        if data.get("conflict"):
            raise Conflict(data["error"])
        raise Invalid(data["error"])
    return data["result"]


class SchedulerService:
    """Serialize client requests and run admitted jobs using the supplied async runner."""

    def __init__(
        self, engine: Scheduler, runner: Run, *, startup: Callable[[], None] | None = None
    ):
        self.startup = startup
        self.engine = engine
        self.runner = runner
        self.root = engine.root
        self.wake = asyncio.Event()
        # A single transaction may run at once. Its blocking filesystem work
        # must not consume a timed inference request's event loop.
        self.serial = asyncio.Lock()
        self.writer: ThreadPoolExecutor | None = None
        self.stopping = False
        self.closing = False
        self.pending: dict[str, tuple[Active, asyncio.Task[Outcome]]] = {}

    def stop(self) -> None:
        self.stopping = True
        if not self.serial.locked():
            self.engine.draining = True
        self.wake.set()

    async def transaction(self, fn: Callable[..., T], *args: Any) -> T:
        # Keep the sampler and scheduler on a stable thread. In particular,
        # psutil tracks the preceding CPU sample per calling thread.
        if self.writer is None or not self.serial.locked():
            raise Conflict("Expected an active scheduler transaction")
        return await finish_task(asyncio.get_running_loop().run_in_executor(self.writer, fn, *args))

    async def command(self, req: Request) -> dict[str, Any]:
        """Run the same serialized operation for embedded and socket clients."""
        async with self.serial:
            if self.closing:
                raise Conflict("Scheduler shutting down")
            if self.engine.poisoned:
                raise Conflict("State write failed. Stop and reconcile before continuing.")
            if (
                req.action != "status"
                or not req.target
                or req.target in self.engine.plans
                or req.target in self.engine.jobs
            ):
                try:
                    return await self._handle(req)
                except (CoreError, ValueError, TimeoutError, OSError):
                    if self.engine.poisoned:
                        self.wake.set()
                    raise
                except Exception:
                    if req.action != "status":
                        self.engine.poisoned = True
                        self.wake.set()
                    raise
        # The independent read must not occupy the writer.
        return await asyncio.to_thread(archived_status, self.engine.archive, req.target)

    async def _handle(self, req: Request) -> dict[str, Any]:
        """Run with serial held. Only the event loop handles signals and timers."""
        if self.stopping:
            self.engine.draining = True
        if req.action == "status":
            # Preserve the event-loop counters as of this poll. File and receipt
            # lookups for active jobs can also touch archived evidence.
            snapshot = copy.copy(self.engine)
            snapshot.monitors = copy.deepcopy(self.engine.monitors)
            snapshot.activity = copy.deepcopy(self.engine.activity)
            return await self.transaction(status, snapshot, req.target)
        if req.action == "verified-restart":
            if not req.endpoint or not req.evidence:
                raise Invalid("Endpoint and restart evidence required")
            await self.transaction(self.engine.verified_restart, req.endpoint, req.evidence)
            return {"endpoint": req.endpoint, "evidence": req.evidence}
        if req.action == "shutdown":
            self.stop()
            self.engine.draining = True
            return {"state": "draining"}
        if req.action in ("submit", "preview"):
            if not req.plan or not req.endpoint:
                raise Invalid("A plan and endpoint are required")
            plan, endpoint = req.plan, req.endpoint
            if req.action == "preview":
                return await self.transaction(
                    lambda: self.engine.prepare(
                        plan, endpoint, rerun=req.rerun, effort=req.effort
                    ).summary()
                )
            pid = await self.transaction(
                lambda: self.engine.submit(plan, endpoint, rerun=req.rerun, effort=req.effort)
            )
            self.wake.set()
            return {"plan_id": pid}
        if not req.target:
            raise Invalid("Missing control target")
        if self.stopping and req.action == "resume":
            raise Conflict("Scheduler shutting down")
        action, target = req.action, req.target
        try:
            await self.transaction(
                lambda: self.engine.control(action, target, immediate=req.immediate)
            )
        finally:
            # Even a client that disconnected during the write may have
            # committed its request. Signal runners before releasing the gate.
            if req.immediate and not self.engine.poisoned:
                self._interrupt()
            self.wake.set()
        return {"action": req.action, "target": req.target}

    async def client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        response: dict[str, Any]
        inspecting = False
        try:
            raw = await asyncio.wait_for(reader.readline(), timeout=10)
            if self.closing:
                raise Conflict("Scheduler shutting down")
            req = validate(Request, loads(raw))
            inspecting = req.action == "status"
            response = {"result": await self.command(req)}
        except (CoreError, ValueError, TimeoutError, OSError) as exc:
            message = str(exc) if isinstance(exc, CoreError) else type(exc).__name__
            response = {"error": message, "conflict": isinstance(exc, Conflict)}
        except Exception:
            if not inspecting:
                raise
            response = {"error": "Could not read the status snapshot"}
        try:
            writer.write(canonical(response) + b"\n")
            await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()

    async def _execute(self, work: Work) -> Outcome:
        return await execute(
            replace(work, operator_stop=lambda: work.active.stop is not None),
            self.runner,
            native=work.job.benchmark in self.engine.workspace.prepared,
        )

    def _interrupt(self) -> None:
        for active in self.engine.running:
            if active.stop and active.id in self.pending and not active.claim.remote:
                issued, task = self.pending[active.id]
                # Apply the durable instruction to the runner's private copy.
                issued.stop = active.stop
                if not task.done() and not task.cancelling():
                    task.cancel()

    async def _harvest(self) -> None:
        self._interrupt()
        for attempt, (active, task) in list(self.pending.items()):
            if not task.done():
                continue
            if task.cancelled():
                # Even a committed stop proves only intent. Confirm the lease
                # and recover any verdict before releasing this assignment.
                await self.transaction(self.engine.lost_runner, active)
            else:
                await self.transaction(self.engine.finish, active, task.result())
            del self.pending[attempt]
        if any(p.blocked == "uncertain_ownership" for p in self.engine.plans.values()):
            await self.transaction(self.engine.reconcile)

    async def _initialize(self) -> None:
        if self.startup:
            await joined(self.startup)

    async def _loop(self) -> None:
        while True:
            self.wake.clear()
            async with self.serial:
                if self.engine.poisoned:
                    raise CoreError("State write failed. Stop and reconcile before continuing.")
                await self._harvest()
                if self.stopping:
                    self.engine.draining = True
                    if not self.pending:
                        self.closing = True
                        return
                if self.engine.draining:
                    await self.transaction(self.engine.samples)
            while not self.stopping:
                async with self.serial:
                    if self.stopping or self.engine.draining:
                        break
                    work = await self.transaction(self.engine.issue)
                    if work is None:
                        break
                    task = asyncio.create_task(self._execute(work))
                    task.add_done_callback(lambda _: self.wake.set())
                    self.pending[work.active.id] = work.active, task
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(1.0):
                    await self.wake.wait()

    async def _finalize(self) -> None:
        """Finish all work while the process still owns the scheduler lock."""
        for _, task in self.pending.values():
            task.cancel()
        await asyncio.gather(*(t for _, t in self.pending.values()), return_exceptions=True)

    async def serve(self, *, ready: asyncio.Event | None = None, signals: bool = False) -> None:
        with (
            self.engine.ownership(),
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="llm-writer") as writer,
        ):
            self.writer = writer
            try:
                await self._initialize()
                await self._serve(ready, signals)
            finally:
                self.closing = True
                await finish_task(asyncio.create_task(self._close()))

    async def _close(self) -> None:
        # A client may still be committing when the main loop is cancelled.
        # Retain the process lock through the last write and runner cleanup.
        async with self.serial:
            self.writer = None
        await self._finalize()

    async def _serve(self, ready: asyncio.Event | None, signals: bool) -> None:
        sock = address(self.root)
        mkdir(sock.parent)
        loop = asyncio.get_running_loop()
        # The scheduler lock owns socket cleanup. Never unlink another live socket.
        if sock.exists():
            with socket.socket(socket.AF_UNIX) as probe:
                if probe.connect_ex(str(sock)) == 0:
                    raise Conflict("A scheduler already serves this storage root")
            sock.unlink()
        server = await asyncio.start_unix_server(self.client, path=str(sock), limit=MAX_COMMAND)
        os.chmod(sock, 0o600)
        if signals:
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, self.stop)
        if ready:
            ready.set()
        try:
            async with server, self.engine.monitors.sampling():
                try:
                    await self._loop()
                finally:
                    self.closing = True
        finally:
            if signals:
                for sig in (signal.SIGINT, signal.SIGTERM):
                    loop.remove_signal_handler(sig)
            sock.unlink(missing_ok=True)


class LocalService(SchedulerService):
    """The shipped command-line executor runs only the bundled offline fixture format."""

    def __init__(self, workspace: Workspace, root: Path):
        if not workspace.fixtures or set(workspace.suites) != set(workspace.fixtures.benchmarks):
            raise Invalid("The local service requires explicitly configured fixture tasks")
        engine = Scheduler(
            workspace,
            root,
            simulated_usage,
            executor="local-fixture",
            confirmed_stopped=lambda _: True,
            recover=FixtureRunner.recover,
        )
        super().__init__(engine, FixtureRunner(workspace.fixtures))
