"""Guard user-selected export destinations across installations and filesystems."""

import os
from pathlib import Path

from .config import Storage, path_key
from .files import Invalid, local


def _protected(target: Path, where: Path, layout: Storage) -> bool:
    key = path_key(target)
    base = path_key(where)
    if key.is_relative_to(base):
        parts = key.relative_to(base).parts
        if not parts or parts[0].startswith(".llm-analysis-"):
            return True
    for name in (
        layout.archive,
        layout.scheduler_state,
        layout.datasets.store,
        layout.catalog,
        ".llm-worker",
        ".trials",
    ):
        for boundary in (where / name, (where / name).resolve()):
            guard = path_key(boundary)
            if key.is_relative_to(guard) or guard.is_relative_to(key):
                return True
    return False


def _parents(path: Path) -> dict[Path, Storage]:
    from .storage import storage_at

    roots = {}
    for parent in path.parents:
        if ((parent / "manifest.json").is_file() and (parent / "plan.yaml").is_file()) or (
            parent / ".llm-analysis-volume.json"
        ).exists():
            raise Invalid("Keep outputs outside saved archives and managed volumes")
        if bound := storage_at(parent):
            roots[parent] = bound
    return roots


def check_directory(path: Path, *, write: bool = True) -> None:
    # Validate the nearest existing parent without creating a directory in a preview.
    for folder in (path, *path.parents):
        try:
            folder.stat()
        except FileNotFoundError:
            if folder.is_symlink():
                raise Invalid("Unresolved directory link") from None
            continue
        except (NotADirectoryError, PermissionError):
            raise Invalid("Cannot access the destination directory") from None
        access = os.X_OK | (os.W_OK if write else 0)
        if not folder.is_dir() or not os.access(folder, access):
            raise Invalid(
                "Choose an accessible destination directory with the required permissions"
            )
        return
    raise Invalid("No accessible parent directory")


def output_path(
    path: Path, root: Path | None, storage: Storage | None = None, *, suffix: str | None = ".json"
) -> Path:
    """Check the final file, including its resolved parents and any bound storage."""
    from .storage import storage_at

    if (
        (suffix and path.suffix != suffix)
        or path.is_symlink()
        or (path.exists() and not path.is_file())
    ):
        raise Invalid(f"Choose a regular {suffix or 'file'} output path")
    target = path.resolve()
    layouts = _parents(target)
    if root is not None:
        root = root.resolve()
        layout = storage or storage_at(root) or Storage()
        local(root, layout.datasets.store)
        for name in (
            ".llm-analysis-storage.json",
            ".llm-analysis-init.lock",
            ".llm-analysis-locks",
        ):
            local(root, name)
        for where, bound in _parents(root / ".llm-analysis-storage.json").items():
            if where != root and _protected(root, where, bound):
                raise Invalid("Nested installation inside managed storage")
        if _protected(target, root, layout):
            raise Invalid("Keep outputs outside managed state, archives and caches")
    if any(_protected(target, where, bound) for where, bound in layouts.items()):
        raise Invalid("Keep outputs outside managed state, archives and caches")
    return target
