"""Local command transport. Clients never mutate the scheduler's state directory."""

import asyncio
import contextlib
import os
import signal
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from .config import Name, Plan, Schema
from .execution import FixtureRunner, Outcome, Run, Work, simulated_usage
from .files import (
    Conflict,
    CoreError,
    Invalid,
    canonical,
    digest,
    loads,
    mkdir,
    validate,
)
from .installation import Workspace
from .protocols import Result
from .scheduler import Scheduler
from .state import Active
from .status import archived_status, status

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
        self.stopping = False
        self.pending: dict[str, tuple[Active, asyncio.Task[Outcome]]] = {}

    def stop(self) -> None:
        self.stopping = True
        self.engine.draining = True
        self.wake.set()

    def handle(self, req: Request) -> dict[str, Any]:
        if req.action == "status":
            return status(self.engine, req.target)
        if req.action == "verified-restart":
            if not req.endpoint or not req.evidence:
                raise Invalid("Endpoint and restart evidence required")
            self.engine.verified_restart(req.endpoint, req.evidence)
            return {"endpoint": req.endpoint, "evidence": req.evidence}
        if req.action == "shutdown":
            self.stop()
            return {"state": "draining"}
        if req.action in ("submit", "preview"):
            if not req.plan or not req.endpoint:
                raise Invalid("A plan and endpoint are required")
            if req.action == "preview":
                return self.engine.prepare(
                    req.plan, req.endpoint, rerun=req.rerun, effort=req.effort
                ).summary()
            pid = self.engine.submit(req.plan, req.endpoint, rerun=req.rerun, effort=req.effort)
            self.wake.set()
            return {"plan_id": pid}
        if not req.target:
            raise Invalid("Missing control target")
        if self.stopping and req.action == "resume":
            raise Conflict("Scheduler shutting down")
        self.engine.control(req.action, req.target, immediate=req.immediate)
        self.wake.set()
        return {"action": req.action, "target": req.target}

    async def client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        response: dict[str, Any]
        inspecting = False
        try:
            raw = await asyncio.wait_for(reader.readline(), timeout=10)
            req = validate(Request, loads(raw))
            inspecting = req.action == "status"
            if (
                inspecting
                and req.target
                and req.target not in self.engine.plans
                and req.target not in self.engine.jobs
            ):
                # Verifying a completed run can read gigabytes. Keep that I/O off
                # the inference loop and never pass live scheduler state to the thread.
                response = {
                    "result": await asyncio.to_thread(
                        archived_status, self.engine.archive, req.target
                    )
                }
            else:
                response = {"result": self.handle(req)}
        except (CoreError, ValueError, TimeoutError, OSError) as exc:
            message = str(exc) if isinstance(exc, CoreError) else type(exc).__name__
            response = {"error": message, "conflict": isinstance(exc, Conflict)}
            if self.engine.poisoned:
                self.wake.set()
        except Exception:
            if not inspecting:
                self.engine.poisoned = True
                self.wake.set()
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
        # Native harnesses time the *episode* after setup, never staging or cleanup.
        deadline = asyncio.timeout(
            None
            if work.job.benchmark in self.engine.workspace.prepared
            else work.job.timeout_seconds
        )
        try:
            async with deadline:
                return await self.runner(work)
        except TimeoutError:
            # A timeout inside a runner could be a transport failure. It is not
            # evidence that a published time limit was exhausted.
            if deadline.expired():
                return Outcome(
                    Result(
                        grade_validity="ungraded", category="published_limit", reason="task_timeout"
                    )
                )
            return Outcome(
                Result(grade_validity="ungraded", category="unknown", reason="runner_timeout")
            )
        except Invalid:
            return Outcome(
                Result(
                    grade_validity="ungraded",
                    category="configuration_error",
                    reason="invalid_runner_input",
                )
            )

    def _harvest(self) -> None:
        for attempt, (active, task) in list(self.pending.items()):
            if not task.done():
                continue
            if task.cancelled():
                outcome = Outcome(
                    Result(grade_validity="ungraded", category="operator_interruption")
                )
            else:
                outcome = task.result()
            self.engine.finish(active, outcome)
            del self.pending[attempt]
        for active in self.engine.running:
            if active.stop and active.id in self.pending:
                task = self.pending[active.id][1]
                if not task.cancelling():
                    task.cancel()

    async def _loop(self) -> None:
        while True:
            if self.engine.poisoned:
                raise CoreError("State write failed. Stop and reconcile before continuing.")
            self.wake.clear()
            self._harvest()
            self.engine.reconcile()
            if self.stopping and not self.pending:
                return
            if self.engine.draining:
                self.engine.samples()
            while not self.engine.draining:
                work = self.engine.issue()
                if work is None:
                    break
                task = asyncio.create_task(self._execute(work))
                task.add_done_callback(lambda _: self.wake.set())
                self.pending[work.active.id] = work.active, task
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.wake.wait(), timeout=1.0)

    async def serve(self, *, ready: asyncio.Event | None = None, signals: bool = False) -> None:
        sock = address(self.root)
        mkdir(sock.parent)
        loop = asyncio.get_running_loop()
        with self.engine.ownership():
            if self.startup:
                await asyncio.to_thread(self.startup)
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
                    await self._loop()
            finally:
                if signals:
                    for sig in (signal.SIGINT, signal.SIGTERM):
                        loop.remove_signal_handler(sig)
                sock.unlink(missing_ok=True)
                for _, t in self.pending.values():
                    t.cancel()
                await asyncio.gather(*(t for _, t in self.pending.values()), return_exceptions=True)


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
