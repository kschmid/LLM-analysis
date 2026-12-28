"""Shared dataset snapshots. Container images stay in each worker's runtime."""

import os
import shutil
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
        path = self.location(ref)
        try:
            if path.is_symlink() or not path.is_file():
                return False
            stat = path.stat()
            key = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
            if key != self._verified.get(path):
                if file_digest(path) != ref.sha256:
                    return False
                self._verified[path] = key
            return True
        except OSError:
            return False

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
