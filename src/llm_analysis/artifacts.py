"""Shared dataset snapshots. Container images stay in each worker's runtime."""

import os
import shutil
import stat
import tempfile
from pathlib import Path

from .files import IntegrityError, file_digest, mkdir, sync_dir
from .protocols import DatasetRef


class DatasetCache:
    """One regular file per content hash. It may itself be a snapshot manifest."""

    def __init__(self, path: Path):
        self.path = path
        self._verified: dict[Path, tuple[int, ...]] = {}

    def location(self, ref: DatasetRef) -> Path:
        return self.path / ref.sha256[:2] / ref.sha256

    def available(self, ref: DatasetRef) -> bool:
        try:
            return self.verified(ref)
        except OSError:
            return False

    def verified(self, ref: DatasetRef) -> bool:
        """A missing or changed snapshot differs from a host failing to read it."""
        path = self.location(ref)
        try:
            info = path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return False
        if not stat.S_ISREG(info.st_mode):
            return False
        key = info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
        if key != self._verified.get(path):
            if file_digest(path) != ref.sha256:
                return False
            self._verified[path] = key
        return True

    def put(self, source: Path, ref: DatasetRef) -> Path:
        """Publish verified bytes once, without ever replacing another snapshot."""
        target = self.location(ref)
        if self.available(ref):
            return target
        if source.is_symlink() or not source.is_file():
            raise IntegrityError("Expected a regular dataset file")
        mkdir(target.parent)
        fd, name = tempfile.mkstemp(dir=target.parent, prefix=".import-")
        stage = Path(name)
        try:
            with os.fdopen(fd, "wb") as out, source.open("rb") as stream:
                shutil.copyfileobj(stream, out)
                out.flush()
                os.fsync(out.fileno())
            if file_digest(stage) != ref.sha256:
                raise IntegrityError("Dataset checksum differs from the requested snapshot")
            try:
                os.link(stage, target)
            except FileExistsError:
                if not self.available(ref):
                    raise IntegrityError("Corrupt existing dataset snapshot") from None
        finally:
            stage.unlink(missing_ok=True)
        sync_dir(target.parent)
        return target
