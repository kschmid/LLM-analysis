"""Run a qualified external application with a private process tree and journal."""

import asyncio
import contextlib
import fcntl
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import psutil

from ..config import Amount
from ..execution import Outcome, Work
from ..files import CoreError, IntegrityError, Invalid, mkdir, now, write_json
from ..installation import Workspace
from ..planning import Job
from ..state import Active
from . import collect, host, launch, loca, ownership
from .guard import Guard
from .models import Manifest
from .qualification import Qualification
from .relay import Relay, requires_model

T = TypeVar("T")


async def joined(function: Callable[..., T], *args: Any, settling: bool = False) -> T:
    """A cancelled client must not leave a background copy racing cleanup."""
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    interrupted = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            interrupted = True
    result = task.result()
    if interrupted and not settling:
        raise asyncio.CancelledError
    return result


async def track(
    runtime: Qualification, work: Work, process: asyncio.subprocess.Process, guard: Guard | None
) -> None:
    try:
        handle = psutil.Process(process.pid)
        while True:
            # Only measured usage belonging to this reservation may be offset.
            rss = sum(
                getattr(p.memory_full_info(), "uss", 0)
                for p in (handle, *handle.children(recursive=True))
            )
            charged = (
                sum(
                    rows[-1].get("anon_bytes", 0)
                    for rows in guard.samples.values()
                    if rows[-1]["container"] in guard.containers
                )
                if guard
                else 0
            )
            runtime.measured[work.active.id] = Amount(
                cpu_vcpu=0, memory_mib=(rss + charged) >> 20, disk_mib=0
            )
            await asyncio.sleep(1)
    except (psutil.Error, OSError):
        pass
    finally:
        runtime.measured.pop(work.active.id, None)


class NativeRunner:
    def __init__(self, workspace: Workspace, root: Path):
        self.root = root.resolve()
        self.runtime = Qualification(workspace, self.root)

    def scratch(self, active: Active) -> Path:
        return self.root / ".trials" / active.id

    def stopped(self, active: Active) -> bool:
        folder = self.scratch(active)
        path = folder / "lease"
        if folder.is_symlink() or path.is_symlink():
            return False
        if not path.exists():
            return True
        try:
            with path.open("rb") as file:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
        except OSError:
            return False

    def recover(self, active: Active, job: Job, native: Path) -> Outcome | None:
        return collect.finish(self.root, active, job, native, self.scratch(active), self.runtime)

    async def execute(
        self, work: Work, m: Manifest, venv: Path, scratch: Path, args: list[str], end: dict
    ) -> None:
        owner = ownership.owner_id(self.root, work.active.id)
        env = host.environment(venv, scratch)
        with (
            tempfile.TemporaryDirectory(prefix="llm-", dir="/tmp") as directory,
            (scratch / "lease").open("xb") as lease,
            (work.native / "application.log").open("xb") as log,
        ):
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fd = lease.fileno()
            sockets = Path(directory)
            guard = (
                Guard(owner, scratch, work.native, m, m.units[work.job.task]) if m.images else None
            )
            episode = (
                loca.configuration(m.units[work.job.task])
                if m.recipe.evalscope and m.recipe.evalscope.dataset == loca.NAME
                else None
            )
            directory_path = loca.bridge(scratch, sockets) if episode is not None else sockets
            relay = Relay(work, directory_path, episode=episode) if requires_model(m) else None
            model = directory_path / "model.sock"
            try:
                async with contextlib.AsyncExitStack() as stack:
                    if relay:
                        await stack.enter_async_context(relay.socket)
                    if guard:
                        guard.activity = work.activity
                        guard.socket.path = sockets / "docker.sock"
                        env["DOCKER_HOST"] = "unix://" + str(guard.socket.path)
                        await stack.enter_async_context(guard.socket)
                    child = Path(__file__).with_name("child.py")
                    cmd = [
                        sys.executable,
                        "-I",
                        "-B",
                        str(child),
                        str(os.getpid()),
                        str(child.with_name("namespace.py")),
                        str(model),
                        *args,
                    ]
                    end["started_at"] = now()
                    spawning = asyncio.create_task(
                        asyncio.create_subprocess_exec(
                            *cmd,
                            cwd=scratch,
                            env=env,
                            stdin=asyncio.subprocess.DEVNULL,
                            stdout=log,
                            stderr=log,
                            pass_fds=(fd,),
                            start_new_session=True,
                        )
                    )
                    try:
                        process = await asyncio.shield(spawning)
                    except asyncio.CancelledError:
                        process = await spawning
                        if process.returncode is None:
                            process.kill()
                        await process.wait()
                        raise
                    monitors = [asyncio.create_task(track(self.runtime, work, process, guard))]
                    if guard:
                        monitors.append(asyncio.create_task(guard.monitor()))
                    if relay and episode is not None:

                        async def stop_on_policy_error(
                            stop: asyncio.Event, child: asyncio.subprocess.Process
                        ) -> None:
                            await stop.wait()
                            if child.returncode is None:
                                with contextlib.suppress(ProcessLookupError):
                                    child.kill()

                        assert guard
                        for event in (relay.abort, guard.episode_oom):
                            monitors.append(
                                asyncio.create_task(stop_on_policy_error(event, process))
                            )
                    try:
                        end["exit_code"] = await process.wait()
                    finally:
                        if process.returncode is None:
                            # The PID namespace and unshare's kill-child contract cover
                            # grandchildren that moved into other process groups.
                            with contextlib.suppress(ProcessLookupError):
                                process.kill()
                            await process.wait()
                        for task in monitors:
                            task.cancel()
                        await asyncio.gather(*monitors, return_exceptions=True)
                        if guard:
                            guard.observe()
            finally:
                if relay:
                    await relay.client.close()
                    end["model_failures"] = relay.faults + relay.socket.failures
                if guard:
                    await guard.verify_network()
                    end["docker_failures"] = guard.denied + guard.socket.failures

    async def __call__(self, work: Work) -> Outcome:
        work.activity.mark("preparation")
        pair = self.runtime.workspace.prepared.get(work.job.benchmark)
        if not pair:
            raise Invalid("No matching application manifest")
        locked, venv = pair
        scratch = self.scratch(work.active)
        if scratch.exists() or scratch.is_symlink() or scratch.parent.is_symlink():
            raise IntegrityError("Existing native attempt must be reconciled first")
        write_json(work.native / "initialization.json", locked.model_dump(), replace=False)
        mkdir(scratch)
        end: dict[str, Any] = {}
        try:
            command = await joined(launch.prepare, self.runtime, work, locked, venv, scratch)
            work.activity.mark("execution")
            await self.execute(work, locked.manifest, venv, scratch, command, end)
        except asyncio.CancelledError:
            end["interrupted"] = True
        except (CoreError, OSError, KeyError, ValueError) as exc:
            end["setup_error"] = str(exc) if isinstance(exc, CoreError) else type(exc).__name__
            self.runtime.ready.pop(locked.sha256, None)
            self.runtime.problems[work.job.benchmark] = end["setup_error"]
        work.activity.mark("collection")
        end["finished_at"] = now()
        write_json(work.native / "end.json", end, replace=False)
        result = await joined(self.recover, work.active, work.job, work.native, settling=True)
        if result is None:
            raise IntegrityError("Native application did not leave an outcome")
        return result
