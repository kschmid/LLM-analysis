"""Bind the inherited application lock to its durable attempt before launch."""

import fcntl
import hashlib
import os
from pathlib import Path
from typing import BinaryIO

from .files import IntegrityError, directory, read_json, regular, sync_dir, write_json
from .state import Active, StateStore


def location(root: Path, scheduler_state: str, active: Active) -> Path:
    if active.claim.remote:
        return root / ".llm-worker" / "attempts" / active.id / "native"
    return StateStore(root / scheduler_state).native(active)


def identity(attempt: str, inode: int, token: bytes) -> dict:
    return {"attempt": attempt, "inode": inode, "sha256": hashlib.sha256(token).hexdigest()}


def register(file: BinaryIO, scratch: Path, native: Path) -> None:
    """Called under the exclusive lock, before a child can inherit the descriptor."""
    token = os.urandom(32)
    file.write(token)
    file.flush()
    os.fsync(file.fileno())
    sync_dir(scratch)
    write_json(
        native / "lease.json",
        identity(scratch.name, os.fstat(file.fileno()).st_ino, token),
        replace=False,
    )


def stopped(scratch: Path, native: Path) -> bool:
    """A missing or replaced lock cannot release an unsealed application."""
    path = scratch / "lease"
    proof = native / "lease.json"
    try:
        directory(scratch.parent)
        tracked = regular(proof)
        if not directory(scratch) or not regular(path):
            # A pre-launch attempt has no process. After disposal, recovery
            # must still verify the complete seal before accepting a result.
            return regular(native / "outcome.json") or (
                not tracked and not regular(native / "application.log")
            )
        with path.open("rb") as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            info = os.fstat(file.fileno())
            if not os.path.samestat(info, path.lstat()):
                return False
            if not tracked:
                # Earlier versions launched under a plain inherited lock.
                return True
            return info.st_size == 32 and read_json(proof) == identity(
                scratch.name, info.st_ino, file.read(32)
            )
    except (IntegrityError, OSError):
        return False
