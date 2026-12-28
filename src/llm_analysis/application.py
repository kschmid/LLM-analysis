"""Local production application boundary. Fixture runs remain fully offline."""

import platform
from pathlib import Path

from .base.runner import BaseRunner, recover_outcome
from .base.settings import BASE
from .execution import local_usage
from .files import Invalid
from .installation import Workspace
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
