"""Run a qualified external application with a private process tree and journal."""

import asyncio
import contextlib
import errno
import fcntl
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from .. import leases
from ..execution import Outcome, Work
from ..files import (
    CoreError,
    IntegrityError,
    Invalid,
    directory,
    finish_task,
    joined,
    mkdir,
    now,
    regular,
    write_json,
)
from ..installation import Workspace
from ..planning import Job
from ..state import Active
from . import collect, host, launch, loca, ownership, sampling
from .guard import Guard
from .models import Manifest
from .qualification import Qualification
from .relay import Relay, requires_model


class NativeRunner:
    def __init__(self, workspace: Workspace, root: Path):
        self.root = root.resolve()
        self.runtime = Qualification(workspace, self.root)

    def scratch(self, active: Active) -> Path:
        return self.root / ".trials" / active.id

    def stopped(self, active: Active) -> bool:
        native = leases.location(self.root, self.runtime.workspace.storage.scheduler_state, active)
        return leases.stopped(self.root / ".trials" / active.id, native)

    def recover(self, active: Active, job: Job, native: Path) -> Outcome | None:
        if not leases.stopped(self.scratch(active), native):
            raise IntegrityError("Cannot establish ownership of the stopped application")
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
            leases.register(lease, scratch, work.native)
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
            stack = contextlib.AsyncExitStack()
            try:
                if relay:
                    await stack.enter_async_context(relay.socket)
                if guard:
                    guard.activity = work.activity
                    guard.concurrency = lambda: self.runtime.concurrency(work.profile.id)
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
                requested_at = now()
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
                    process = await finish_task(spawning, settling=True)
                    end["started_at"] = requested_at
                    if process.returncode is None:
                        with contextlib.suppress(ProcessLookupError):
                            process.kill()
                    await finish_task(asyncio.create_task(process.wait()), settling=True)
                    raise
                end["started_at"] = requested_at
                monitors = [
                    asyncio.create_task(sampling.track(self.runtime, work, process, guard)),
                    asyncio.create_task(sampling.disk(self.runtime, work, scratch, guard)),
                ]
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
                        monitors.append(asyncio.create_task(stop_on_policy_error(event, process)))

                async def settle() -> None:
                    if process.returncode is None:
                        # The PID namespace and unshare's kill-child contract cover
                        # grandchildren that moved into other process groups.
                        with contextlib.suppress(ProcessLookupError):
                            process.kill()
                        await process.wait()
                    for task in monitors:
                        task.cancel()
                    values = await asyncio.gather(*monitors, return_exceptions=True)
                    names = ["process_tree", "trial_files"] + (["container"] if guard else [])
                    errors = [
                        name
                        for name, value in zip(names, values[: len(names)], strict=True)
                        if isinstance(value, Exception)
                    ]
                    if errors:
                        end["monitor_failures"] = errors
                    if guard:
                        if "container" in errors:
                            guard.denied.append("unverified_cgroup")
                        await guard.observe(closing=True)

                try:
                    end["exit_code"] = await process.wait()
                finally:
                    await finish_task(asyncio.create_task(settle()))
            finally:
                # A second operator request cannot abandon open peers or lose
                # an already observed inference or sandbox policy failure.
                async def close_services() -> None:
                    try:
                        await stack.aclose()
                    finally:
                        try:
                            if relay:
                                try:
                                    await relay.client.close()
                                finally:
                                    end["model_failures"] = relay.faults + relay.socket.failures
                        finally:
                            if guard:
                                try:
                                    await guard.verify_network()
                                finally:
                                    end["docker_failures"] = guard.denied + guard.socket.failures

                await finish_task(asyncio.create_task(close_services()))

    async def __call__(self, work: Work) -> Outcome:
        work.activity.mark("preparation")
        pair = self.runtime.workspace.prepared.get(work.job.benchmark)
        if not pair:
            raise Invalid("No matching application manifest")
        locked, venv = pair
        if not venv:
            raise Invalid("No local application environment for this task")
        scratch = self.scratch(work.active)
        directory(scratch.parent)
        if directory(scratch):
            raise IntegrityError("Existing native attempt must be reconciled first")

        def initialize() -> None:
            write_json(work.native / "initialization.json", locked.model_dump(), replace=False)
            mkdir(scratch)

        end: dict[str, Any] = {}
        phase = "initialization"
        try:
            await joined(initialize)
            phase = "preparation"
            command = await joined(launch.prepare, self.runtime, work, locked, venv, scratch)
            await joined(
                lambda: sampling.disk_usage(
                    scratch,
                    work.native,
                    [],
                    self.runtime.concurrency(work.profile.id),
                    prepared=True,
                )
            )
            phase = "launch"
            work.activity.mark("execution")
            await self.execute(work, locked.manifest, venv, scratch, command, end)
        except asyncio.CancelledError:
            end["interrupted"] = True
            if work.operator_stop is None:
                end["interruption_source"] = "caller"
            else:
                end["interruption_source"] = "operator" if work.operator_stop() else "service"
        except (CoreError, OSError, KeyError, ValueError) as exc:
            code = (
                errno.errorcode.get(exc.errno) if isinstance(exc, OSError) and exc.errno else None
            )
            if code in collect.RESOURCE_ERRORS:
                end["host_error"] = code
                end["host_error_phase"] = "running" if "started_at" in end else phase
                # One interrupted write can leave no initialization record.
                # Persist the accepted lock before attempting to seal the error.
                if phase == "initialization" and not regular(work.native / "initialization.json"):
                    await joined(
                        lambda: write_json(
                            work.native / "initialization.json", locked.model_dump(), replace=False
                        ),
                        settling=True,
                    )
            else:
                end["setup_error"] = str(exc) if isinstance(exc, CoreError) else type(exc).__name__
                self.runtime.ready.pop(locked.sha256, None)
                self.runtime.problems[work.job.benchmark] = end["setup_error"]
        if not self.stopped(work.active):
            raise IntegrityError("Cannot confirm termination of the owned application")
        work.activity.mark("collection")
        end["finished_at"] = now()
        await joined(
            lambda: write_json(work.native / "end.json", end, replace=False), settling=True
        )
        result = await joined(self.recover, work.active, work.job, work.native, settling=True)
        if result is None:
            raise IntegrityError("Native application did not leave an outcome")
        return result
