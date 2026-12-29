"""Executable boundary shared by an in-process runner and a dedicated worker."""

from pathlib import Path
from typing import TYPE_CHECKING

from .base.settings import BASE
from .execution import FixtureRunner, Outcome, Usage, Work, local_usage, simulated_usage
from .files import Invalid
from .installation import Workspace
from .outcomes import recover_outcome
from .planning import Job
from .remote.checks import verify_host
from .scheduler import Scheduler
from .service import LocalService, SchedulerService
from .state import Active

if TYPE_CHECKING:
    from .base.runner import BaseRunner
    from .bench.runner import NativeRunner


def executor_id(workspace: Workspace) -> str:
    return "local-fixture" if workspace.fixtures else "application-v1"


class Execution:
    def __init__(self, workspace: Workspace, root: Path):
        self.workspace = workspace
        self.root = root
        self.fixture = FixtureRunner(workspace.fixtures) if workspace.fixtures else None
        self.base: BaseRunner | None = None
        local = bool(workspace.workers.keys() - workspace.remotes.keys())
        if local and workspace.measurements:
            from .base import runner as base_runner

            self.base = base_runner.BaseRunner(workspace, root)
        self.native: NativeRunner | None = None
        self.usage: Usage = (
            simulated_usage
            if self.fixture
            else local_usage(root, pressure=workspace.resources.pressure)
        )
        if not self.fixture and set(workspace.definitions) - set(workspace.prepared) - {BASE}:
            raise Invalid("Prepare the external applications before starting the scheduler")
        if local and any(venv for _, venv in workspace.prepared.values()):
            self.native = self._reconciler()
            self.usage = self.native.runtime.sample

    def _reconciler(self) -> "NativeRunner":
        # A previous installation can still own a trial during startup recovery.
        from .bench.runner import NativeRunner

        return self.native or NativeRunner(self.workspace, self.root)

    def initialize(self) -> None:
        if self.native:
            self.native.runtime.verify()

    def stopped(self, active: Active) -> bool:
        path = self.root / ".trials" / active.id
        if path.is_symlink() or path.parent.is_symlink():
            return False
        return not path.exists() or self._reconciler().stopped(active)

    def recover(self, active: Active, job: Job, native: Path) -> Outcome | None:
        if (self.root / ".trials" / active.id).exists() or (
            native / "initialization.json"
        ).exists():
            return self._reconciler().recover(active, job, native)
        if (native / "result.json").exists():
            return FixtureRunner.recover(active, job, native)
        return recover_outcome(active, job, native)

    async def __call__(self, work: Work) -> Outcome:
        if self.fixture:
            return await self.fixture(work)
        if self.native:
            self.native.runtime.executing[work.active.id] = work.profile.id
        try:
            if work.job.benchmark == BASE:
                if not self.base:
                    raise Invalid("No matching measurement profile")
                return await self.base(work)
            if not self.native:
                raise Invalid("No matching application manifest")
            return await self.native(work)
        finally:
            if self.native:
                self.native.runtime.executing.pop(work.active.id, None)


def application(workspace: Workspace, root: Path) -> SchedulerService:
    if workspace.remotes:
        from .remote.coordinator import Cluster

        return Cluster(workspace, root)
    if workspace.fixtures:
        return LocalService(workspace, root)
    if len(workspace.workers) != 1:
        raise Invalid("Local execution requires one native worker")
    verify_host(next(iter(workspace.workers.values())))
    local = Execution(workspace, root)
    scheduler = Scheduler(
        workspace,
        root,
        local.usage,
        executor=executor_id(workspace),
        confirmed_stopped=local.stopped,
        recover=local.recover,
    )
    return SchedulerService(scheduler, local, startup=local.initialize)
