"""Retire only verified and explicitly selected data under scheduler ownership."""

import os
from collections.abc import Callable
from pathlib import Path

from ..files import (
    IntegrityError,
    Invalid,
    digest,
    file_digest,
    mkdir,
    read_json,
    sync_dir,
    write_json,
)
from ..state import evidence_files
from .inventory import Inventory, bytes_on_disk, local
from .model import Query, action


def retire(
    path: Path,
    identity: str,
    apply: bool,
    *,
    expected: dict[str, str] | None = None,
    rebuild: Callable[[], int] | None = None,
) -> dict:
    """Rename before unlinking, retaining a journal to resume an interrupted deletion."""
    parent = local(path.parent, ".retiring")
    marker = local(parent, identity + ".json")
    staged = local(parent, identity)
    fresh = path.exists()
    if fresh and staged.exists():
        raise IntegrityError("Conflicting storage retirement directories")
    location = path if fresh else staged
    if not location.exists() and not marker.exists():
        raise Invalid("No matching stored directory")
    actual = evidence_files(location) if location.exists() else {}
    if fresh and expected is not None and actual != expected:
        raise IntegrityError("Stored files changed after verification")
    if marker.exists():
        data = read_json(marker)
        files = data.get("files")
        if (
            not isinstance(files, dict)
            or not all(isinstance(value, str) for value in files.values())
            or data.get("sha256") != digest([identity, files])
            or (fresh and actual != files)
            or not actual.items() <= files.items()
        ):
            raise IntegrityError("Storage retirement journal or evidence changed")
    else:
        if not fresh:
            raise IntegrityError("Missing storage retirement journal")
        files = actual
    report = {**bytes_on_disk(location / name for name in actual), "resuming": marker.exists()}
    if not apply:
        return report
    mkdir(parent)
    if not marker.exists():
        write_json(marker, {"files": files, "sha256": digest([identity, files])}, replace=False)
    if fresh:
        os.rename(path, staged)
        sync_dir(parent)
        sync_dir(path.parent)
    if staged.exists():
        if evidence_files(staged) != actual:
            raise IntegrityError("Evidence changed while retiring storage")
        # Never construct a removal path from an arbitrary journal entry.
        for name, value in actual.items():
            entry = local(staged, name)
            if file_digest(entry) != value:
                raise IntegrityError("Evidence changed while retiring storage")
            entry.unlink()
        for directory, _, _ in os.walk(staged, topdown=False):
            folder = Path(directory)
            sync_dir(folder)
            folder.rmdir()
        sync_dir(parent)
    if rebuild:
        report["catalog_rows"] = rebuild()
    marker.unlink()
    sync_dir(parent)
    return report


def remove_run(
    catalog: Inventory, query: Query, *, pending: bool = False, configured: bool = False
) -> dict:
    key = query.key
    assert key
    refs = catalog.refs.uses("run", key)
    blocked = []
    if configured:
        blocked.append("configured_replay_source")
    if refs.archives:
        blocked.append("referenced_by_archive")
    if catalog.refs.legacy_measurements:
        blocked.append("legacy_measurement_inputs_unknown")
    if pending:
        blocked.append("unconfirmed_worker_retirement")
    folder = local(catalog.archive.root, key)
    marker = local(folder.parent, ".retiring", key + ".json")
    if key not in catalog.runs and not marker.exists():
        blocked.append("missing_archive")
    if folder.exists() and key not in catalog.runs:
        raise IntegrityError("Unverified archive")
    files = None
    if folder.exists():
        manifest = catalog.archive.verify(key)
        files = {**manifest.files, "manifest.json": file_digest(folder / "manifest.json")}
    report = action(query, scope="archive", refs=refs, blockers=blocked)
    if folder.exists() or marker.exists():
        apply = query.apply and not report["blockers"]
        report.update(retire(folder, key, apply, expected=files, rebuild=catalog.archive.rebuild))
        if apply:
            report["applied"] = True
    return report


def remove_dataset(catalog: Inventory, query: Query) -> dict:
    key = query.key
    assert key
    catalog.scan_datasets(only=key)
    found = catalog.datasets.get(key)
    refs = catalog.refs.uses("dataset", key)
    blocked = []
    if not found:
        blocked.append("missing_dataset")
    elif not found["verified"]:
        blocked.append("checksum_mismatch")
    elif found["type"] == "corpus" and catalog.refs.legacy_measurements:
        blocked.append("legacy_measurement_inputs_unknown")
    report = action(query, scope="shared_cache", refs=refs, blockers=blocked, **(found or {}))
    if query.apply and not report["blockers"] and found:
        path = local(catalog.root, found["path"])
        actual = digest(read_json(path)) if found["type"] == "corpus" else file_digest(path)
        if actual != key:
            raise IntegrityError("Shared dataset changed before retirement")
        path.unlink()
        sync_dir(path.parent)
        report["applied"] = True
    return report
