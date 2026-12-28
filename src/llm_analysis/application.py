"""Local production application boundary. Fixture runs remain fully offline."""

import platform
from pathlib import Path

from .base.runner import BaseRunner
from .base.settings import BASE
from .execution import Outcome, Work, local_usage
from .files import Invalid
from .installation import Workspace
from .outcomes import recover_outcome
from .resources import architecture
from .scheduler import Scheduler
from .service import LocalService, SchedulerService


def executor_id(workspace: Workspace) -> str:
    return "local-fixture" if workspace.fixtures else "application-v1"


def application(workspace: Workspace, root: Path) -> SchedulerService:
    if workspace.fixtures:
        return LocalService(workspace, root)
    if len(workspace.workers) != 1:
        raise Invalid("Local execution requires one native worker")
    worker = next(iter(workspace.workers.values()))
    if worker.os.lower() != platform.system().lower() or architecture(worker.arch) != architecture(
        platform.machine()
    ):
        raise Invalid("Local worker declaration does not match the host")
    if workspace.prepared or (root / ".trials").exists():
        from .bench.runner import NativeRunner

        if set(workspace.definitions) - set(workspace.prepared) - {BASE}:
            raise Invalid("Prepare the external applications before starting the scheduler")
        native = NativeRunner(workspace, root)
        scheduler = Scheduler(
            workspace,
            root,
            native.runtime.sample,
            executor=executor_id(workspace),
            confirmed_stopped=native.stopped,
            recover=native.recover,
        )
        measurements = BaseRunner(workspace, root)

        async def dispatch(work: Work) -> Outcome:
            if work.job.benchmark == BASE:
                return await measurements(work)
            return await native(work)

        return SchedulerService(scheduler, dispatch, startup=native.runtime.verify)
    if set(workspace.definitions) != {BASE}:
        raise Invalid("No compatible benchmark application configured")
    runner = BaseRunner(workspace, root)
    scheduler = Scheduler(
        workspace,
        root,
        local_usage(root),
        executor=executor_id(workspace),
        confirmed_stopped=lambda _: True,
        recover=recover_outcome,
    )
    return SchedulerService(scheduler, runner)
