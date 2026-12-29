"""Coordinate explicit storage actions with the scheduler and initializer locks."""

import contextlib
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..config import Storage
from ..files import Conflict, CoreError, IntegrityError, Invalid, canonical, digest, loads, lock
from ..installation import Maintenance, Remote, Workspace
from ..provenance import runtime
from ..remote.agent import Registration
from ..remote.coordinator import Coordinator
from ..remote.link import command
from ..remote.protocol import Marker
from ..state import checked
from ..storage import storage_at, volumes, worker_storage
from . import images
from .inventory import Inventory, children, local
from .model import Dependencies, Query, Retirement, WorkerRequest
from .removal import remove_dataset, remove_run

MAX_REQUEST = 16 << 20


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
    if query.kind == "run":
        raise Invalid("Archives are managed only at the coordinator")
    return inventory.overview()


def worker(root: Path, request: WorkerRequest) -> dict:
    """One SSH request. No worker or scheduler can start while mutating its storage."""
    root = root.resolve()
    data = local(root, ".llm-worker")
    if request.source_sha256 != runtime().source_sha256:
        raise Conflict("Worker implementation differs")
    layout = storage_at(root)
    if not layout:
        raise Invalid("Worker has no bound storage layout")
    inventory = Inventory(root, layout, request.dependencies)
    query = request.query
    with maintenance(inventory, query.apply):
        worker_storage(root, layout)
        record = checked(local(data, "registration.json"), Registration)
        if request.worker != record.worker or (record.owner and request.owner != record.owner):
            raise Conflict("Different worker or coordinator")
        if query.apply and (not record.owner or request.owner != record.owner):
            raise Conflict("Bind this worker to its scheduler before maintenance")
        if request.retirement:
            if query.operation != "inventory" or record.instance != request.retirement.instance:
                raise Conflict("Unexpected retirement probe")
            for key, fingerprint in request.retirement.attempts.items():
                target = local(data, "markers", key + ".json")
                receipt = checked(target, Marker)
                if (
                    receipt.ticket.attempt != key
                    or digest(receipt.model_dump()) != fingerprint
                    or local(data, "attempts", key).exists()
                ):
                    raise Conflict("Unconfirmed evidence retirement")
            return {"retired": True}
        if query.apply and children(local(data, "attempts")):
            raise Conflict("Reconcile pending worker attempts before maintenance")
        inventory.manifests()
        return assets(inventory, query, request.disk_percent)


def remote_query(remote: Remote, payload: WorkerRequest) -> dict:
    raw = canonical(payload.model_dump())
    if len(raw) > MAX_REQUEST:
        raise Invalid("Dependency summary exceeds the maintenance channel limit")
    try:
        proc = subprocess.run(
            command(remote, maintenance=True),
            input=raw,
            capture_output=True,
            timeout=7500 if payload.query.apply else 600,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise Conflict(
            "Worker storage connection failed. Check inventory before retrying"
        ) from None
    if proc.returncode:
        raise Conflict(
            "Worker storage operation failed. Confirm the worker identity, locks and storage"
        )
    reply = loads(proc.stdout)
    if not isinstance(reply, dict):
        raise IntegrityError("Unexpected worker storage response")
    if reply.get("blocked"):
        raise Conflict(
            "Worker refused maintenance. Check pending work, ownership and storage integrity"
        )
    return reply


def missing_retirement(
    inventory: Inventory, run: str, owner: str | None, workspace: Workspace | Maintenance | None
) -> bool:
    """Keep the coordinator's last copy until every originating worker acknowledged it."""
    for (name, coordinator, instance), attempts in inventory.retirement.get(run, {}).items():
        if coordinator != owner:
            return True
        if not workspace or name not in workspace.remotes:
            return True
        query = WorkerRequest(
            worker=name,
            owner=owner,
            source_sha256=runtime().source_sha256,
            query=Query(),
            dependencies=Dependencies(),
            disk_percent=0,
            retirement=Retirement(instance=instance, attempts=attempts),
        )
        try:
            if remote_query(workspace.remotes[name], query).get("retired") is not True:
                return True
        except CoreError:
            return True
    return False


def manage(
    root: Path,
    query: Query,
    workspace: Workspace | Maintenance | None = None,
    *,
    worker_id: str | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    bound = storage_at(root)
    layout = workspace.storage if workspace else bound or Storage()
    if bound and bound != layout:
        raise Conflict("Storage layout differs from the bound root")
    inventory = Inventory(root, layout)
    if worker_id and (not workspace or worker_id not in workspace.remotes or query.kind == "run"):
        raise Invalid("Choose a remote worker for a dataset or image action")
    percent = workspace.resources.headroom.disk_percent if workspace else 10
    with maintenance(inventory, query.apply):
        if query.apply and local(root, ".llm-worker").exists():
            raise Conflict("Manage a worker from its coordinator with --worker")
        inventory.schedules()
        inventory.manifests([b[0] for b in workspace.prepared.values()] if workspace else [])
        identity = local(inventory.store.path, "coordinator.json")
        owner = checked(identity, Coordinator).id if identity.exists() else None
        if worker_id and workspace:
            if query.apply and not owner:
                raise Conflict("The scheduler has not established its identity")
            request = WorkerRequest(
                worker=worker_id,
                owner=owner,
                query=query,
                source_sha256=runtime().source_sha256,
                dependencies=inventory.refs,
                disk_percent=percent,
            )
            return remote_query(workspace.remotes[worker_id], request)
        if query.kind == "run":
            assert query.key
            pending = missing_retirement(inventory, query.key, owner, workspace)
            configured = bool(
                workspace
                and workspace.replay
                and Path(workspace.replay.archive).resolve() == inventory.archive.folder(query.key)
            )
            return remove_run(inventory, query, pending=pending, configured=configured)
        return assets(inventory, query, percent)
