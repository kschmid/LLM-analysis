"""Executable boundary shared by an in-process runner and a dedicated worker."""

from pathlib import Path
from typing import TYPE_CHECKING

from .base.runner import BaseRunner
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
    from .bench.runner import NativeRunner


def executor_id(workspace: Workspace) -> str:
    return "local-fixture" if workspace.fixtures else "application-v1"


class Execution:
    def __init__(self, workspace: Workspace, root: Path):
        self.workspace = workspace
        self.root = root
        self.fixture = FixtureRunner(workspace.fixtures) if workspace.fixtures else None
        self.base = BaseRunner(workspace, root)
        self.native: NativeRunner | None = None
        self.usage: Usage = simulated_usage if self.fixture else local_usage(root)
        if not self.fixture and set(workspace.definitions) - set(workspace.prepared) - {BASE}:
            raise Invalid("Prepare the external applications before starting the scheduler")
        if any(venv for _, venv in workspace.prepared.values()) or (root / ".trials").exists():
            from .bench import runner

            self.native = runner.NativeRunner(workspace, root)
            self.usage = self.native.runtime.sample

    def initialize(self) -> None:
        if self.native:
            self.native.runtime.verify()

    def stopped(self, active: Active) -> bool:
        return self.native is None or self.native.stopped(active)

    def recover(self, active: Active, job: Job, native: Path) -> Outcome | None:
        if self.native and (
            self.native.scratch(active).exists() or (native / "initialization.json").exists()
        ):
            return self.native.recover(active, job, native)
        if (native / "result.json").exists():
            return FixtureRunner.recover(active, job, native)
        return recover_outcome(active, job, native)

    async def __call__(self, work: Work) -> Outcome:
        if self.fixture:
            return await self.fixture(work)
        if work.job.benchmark == BASE:
            return await self.base(work)
        if not self.native:
            raise Invalid("No matching application manifest")
        return await self.native(work)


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
