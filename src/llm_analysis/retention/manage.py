"""Coordinate explicit storage actions with the scheduler and initializer locks."""

import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..config import Storage
from ..files import Conflict, Invalid, lock
from ..installation import Maintenance, Workspace
from ..storage import storage_at, volumes
from . import images
from .inventory import Inventory, local
from .model import Query
from .removal import remove_dataset, remove_run


@contextlib.contextmanager
def maintenance(inventory: Inventory, apply: bool) -> Iterator[None]:
    volumes(inventory.root, inventory.storage)
    if not apply:
        yield
        return
    root = inventory.root
    if not root.is_dir():
        raise Invalid("No initialized storage root")
    store = inventory.store
    local(store.path, "scheduler.lock")
    if (
        not local(root, ".llm-analysis-storage.json").is_file()
        or storage_at(root) != inventory.storage
    ):
        raise Conflict("Bind or restore the original storage layout before changes")
    with store.ownership(), lock(local(root, ".llm-analysis-init.lock")):
        volumes(root, inventory.storage)
        layout = storage_at(root)
        if layout != inventory.storage:
            raise Conflict("Bind or restore the original storage layout before changes")
        yield


def assets(inventory: Inventory, query: Query, percent: float) -> dict:
    if query.kind == "dataset":
        return remove_dataset(inventory, query)
    if query.kind in ("image", "export"):
        return images.operate(inventory, query, percent)
    return inventory.overview()


def manage(
    root: Path,
    query: Query,
    workspace: Workspace | Maintenance | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    bound = storage_at(root)
    layout = workspace.storage if workspace else bound or Storage()
    if bound and bound != layout:
        raise Conflict("Storage layout differs from the bound root")
    inventory = Inventory(root, layout)
    percent = workspace.resources.headroom.disk_percent if workspace else 10
    with maintenance(inventory, query.apply):
        inventory.schedules()
        inventory.manifests([b[0] for b in workspace.prepared.values()] if workspace else [])
        if query.kind == "run":
            assert query.key
            configured = bool(
                workspace
                and workspace.replay
                and Path(workspace.replay.archive).resolve() == inventory.archive.folder(query.key)
            )
            return remove_run(inventory, query, configured=configured)
        return assets(inventory, query, percent)
