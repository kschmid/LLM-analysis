"""Check and normalize dataset trees once. Never follow links out of the source."""

import errno
import os
import shutil
import stat
import tarfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import BinaryIO

import httpx

from ..files import IntegrityError, Invalid, digest, file_digest
from .models import Source, checked_path


def entries(root: Path) -> Iterator[tuple[str, Path, os.stat_result]]:
    if root.is_symlink() or not root.is_dir():
        raise Invalid("The dataset source must be a directory")
    for path in sorted(root.iterdir()):
        info = path.lstat()
        name = checked_path(path.name)
        if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
            raise Invalid(f"Materialize linked or special file before initialization: {name}")
        yield name, path, info
        if stat.S_ISDIR(info.st_mode):
            for rel, child, child_info in entries(path):
                yield f"{name}/{rel}", child, child_info


def tree(root: Path) -> str:
    return digest(
        [
            (name, bool(info.st_mode & 0o111), file_digest(path) if path.is_file() else None)
            for name, path, info in entries(root)
        ]
    )


def pack(root: Path, destination: Path) -> None:
    if destination.resolve().is_relative_to(root.resolve()):
        raise Invalid("Keep the cache and staging area outside the source")
    files = 0
    with tarfile.open(destination, mode="x", format=tarfile.PAX_FORMAT) as tar:
        for name, path, info in entries(root):
            member = tarfile.TarInfo(name)
            if stat.S_ISDIR(info.st_mode):
                member.type = tarfile.DIRTYPE
                member.mode = 0o755
                tar.addfile(member)
            else:
                files += 1
                member.mode = 0o755 if info.st_mode & 0o111 else 0o644
                member.size = info.st_size
                with path.open("rb") as stream:
                    tar.addfile(member, stream)
                if info.st_mtime_ns != path.stat().st_mtime_ns:
                    raise IntegrityError("Source changed during initialization")
    if files == 0:
        raise Invalid("Empty dataset")


def unpack(
    source: Path,
    folder: Path,
    *,
    prefix: str | None = None,
    max_bytes: int | None = None,
    space_limit: int | None = None,
) -> None:
    """Extract only ordinary files to a fresh root, optionally just one native task."""
    folder.mkdir(mode=0o700)
    if prefix:
        checked_path(prefix)
    found: set[str] = set()
    free = shutil.disk_usage(folder).free
    declared = max_bytes
    try:
        with tarfile.open(source, mode="r:*") as archive:
            for member in archive:
                raw = member.name.removeprefix("./")
                if raw in ("", ".") and member.isdir():
                    continue
                name = checked_path(raw)
                if name in found or not (member.isfile() or member.isdir()):
                    raise IntegrityError("Duplicate, linked or special archive member")
                found.add(name)
                if prefix and name != prefix and not name.startswith(prefix + "/"):
                    continue
                path = folder / name
                if member.isdir():
                    path.mkdir(parents=True, exist_ok=True)
                    continue
                if member.size < 0 or (declared is not None and member.size > declared):
                    raise IntegrityError("Archive exceeds declared size")
                if space_limit is not None:
                    if member.size > space_limit:
                        raise IntegrityError("Not enough space after initialization headroom")
                    space_limit -= member.size
                if member.size > free:
                    raise OSError(errno.ENOSPC, "Not enough space to unpack the dataset")
                free -= member.size
                if declared is not None:
                    declared -= member.size
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = archive.extractfile(member)
                if payload is None:
                    raise IntegrityError("Missing archive member")
                with payload, path.open("xb") as dest:
                    shutil.copyfileobj(payload, dest)
                path.chmod(0o755 if member.mode & 0o111 else 0o644)
    except (tarfile.TarError, EOFError):
        raise IntegrityError("Invalid dataset archive") from None
    if not found or (prefix and not (folder / prefix).is_dir()):
        raise IntegrityError("Archive is empty or lacks selected task")


class BudgetWriter:
    def __init__(self, out: BinaryIO, available: Callable[[], int]):
        self.out = out
        self.available = available
        self.budget = available()

    def write(self, data: bytes) -> int:
        if len(data) > min(self.budget, self.available()):
            raise Invalid("Dataset download exceeds available disk after headroom")
        self.budget -= len(data)
        return self.out.write(data)


def _fetch(url: str, stream: BudgetWriter) -> None:
    with httpx.stream("GET", url, follow_redirects=False, timeout=120) as response:
        if response.status_code != 200:
            raise Invalid(f"Archive source returned HTTP {response.status_code}")
        for chunk in response.iter_bytes():
            stream.write(chunk)


def download(source: Source, scratch: Path, available: Callable[[], int]) -> Path:
    assert source.url and source.sha256
    target = scratch / "download.tar"
    try:
        with target.open("xb") as out:
            _fetch(source.url, BudgetWriter(out, available))
    except httpx.HTTPError:
        raise Invalid("Dataset download failed") from None
    if file_digest(target) != source.sha256:
        raise IntegrityError("Remote dataset checksum mismatch")
    dest = scratch / "unpacked"
    unpack(target, dest, space_limit=max(0, available()))
    return dest / source.folder if source.folder else dest
