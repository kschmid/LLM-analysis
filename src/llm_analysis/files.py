"""Strict configuration input and crash-safe single-writer filesystem primitives."""

import asyncio
import contextlib
import fcntl
import hashlib
import json
import math
import os
import stat
import tempfile
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, TypeVar

import yaml
from pydantic import BaseModel, ValidationError


class CoreError(Exception):
    """Expected, operator-readable failure."""


class Invalid(CoreError):
    """Invalid or inconsistent input."""


class Conflict(CoreError):
    """A requested operation cannot proceed in the current state."""


class IntegrityError(CoreError):
    """Stored evidence is missing, inconsistent or corrupted."""


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        self.flatten_mapping(node)
        return unique(self.construct_pairs(node, deep=True))

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            raise Invalid("YAML aliases are unsupported")
        return super().compose_node(parent, index)


def unique(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
    # As in the original runner.strict_dict, never let a duplicate replace a setting.
    out = dict(pairs)
    if len(out) != len(pairs) or any(type(k) is not str for k in out):
        raise Invalid("Expected distinct string keys")
    return out


def _nonfinite(_: str) -> None:
    raise Invalid("Expected a finite number")


def _finite(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise Invalid("Expected a finite number")
    return value


def loads(raw: str | bytes) -> Any:
    try:
        return json.loads(
            raw, object_pairs_hook=unique, parse_constant=_nonfinite, parse_float=_finite
        )
    except (ValueError, RecursionError):
        raise Invalid("Malformed JSON") from None


def read_config(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = loads(raw) if path.suffix == ".json" else yaml.load(raw, Loader=_Loader)
        if not isinstance(data, dict):
            raise Invalid("Expected a mapping")
        # Exclude non-JSON YAML types, infinite numbers and invalid Unicode.
        canonical(data)
        return data
    except (yaml.YAMLError, ValueError, RecursionError, TypeError, OSError, Invalid) as e:
        reason = str(e) if isinstance(e, Invalid) else "Cannot read valid JSON or YAML"
        raise Invalid(f"{path}: {reason}") from None


Model = TypeVar("Model", bound=BaseModel)


def validate(model: type[Model], value: Any, source: str = "input") -> Model:
    try:
        return model.model_validate(value)
    except ValidationError as e:
        # Never echo input values from private configuration files.
        errors = [
            ".".join(map(str, err["loc"])) + " " + err["msg"]
            for err in e.errors(include_input=False, include_context=False)[:6]
        ]
        raise Invalid(f"{source}: {', '.join(errors)}") from None


def load_config(path: Path, model: type[Model]) -> Model:
    return validate(model, read_config(path), str(path))


def canonical(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def sync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def local(root: Path, *parts: str) -> Path:
    """Check each managed component, including dangling links."""
    path = root.joinpath(*parts)
    if not path.is_relative_to(root) or ".." in path.parts:
        raise IntegrityError("Storage target lies outside its root")
    here = root
    for part in path.relative_to(root).parts:
        here = here / part
        if here.is_symlink():
            raise IntegrityError(f"Unexpected storage link at {here}")
    return path


def mkdir(path: Path) -> None:
    if path.is_dir():
        return
    if path.parent != path:
        mkdir(path.parent)
    path.mkdir(exist_ok=True, mode=0o700)
    sync_dir(path.parent)


def sync_tree(root: Path) -> None:
    """Sync a previously validated, quiescent evidence tree before publication."""
    for folder, _, files in os.walk(root, topdown=False):
        for name in files:
            with (Path(folder) / name).open("rb") as stream:
                os.fsync(stream.fileno())
        sync_dir(Path(folder))


@contextlib.contextmanager
def atomic_file(path: Path, *, replace: bool = True) -> Iterator[BinaryIO]:
    """Adapted from dispatch.save_json. Sync both the file and its directory."""
    mkdir(path.parent)
    fd, filename = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    tmp = Path(filename)
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(tmp, path)
        else:
            # Publication must never clobber an existing immutable record.
            os.link(tmp, path)
            tmp.unlink()
        sync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_bytes(path: Path, data: bytes, *, replace: bool = True) -> None:
    with atomic_file(path, replace=replace) as stream:
        stream.write(data)


def write_json(path: Path, data: Any, *, replace: bool = True) -> None:
    atomic_bytes(path, canonical(data) + b"\n", replace=replace)


def _exists_as(path: Path, check: Callable[[int], bool]) -> bool:
    # Path.exists/is_file can suppress I/O errors, including on readable volumes.
    # An error during recovery must leave the lease and any staged data intact.
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if not check(mode):
        raise IntegrityError(f"Unexpected type of evidence path {path}")
    return True


def regular(path: Path) -> bool:
    return _exists_as(path, stat.S_ISREG)


def directory(path: Path) -> bool:
    return _exists_as(path, stat.S_ISDIR)


def read_json(path: Path) -> dict[str, Any]:
    try:
        return read_evidence(path)
    except OSError:
        raise IntegrityError(f"Cannot read record {path}") from None


def read_evidence(path: Path) -> dict[str, Any]:
    """Allow a caller to retry a failed read without treating it as malformed data."""
    try:
        data = loads(path.read_bytes())
        if not isinstance(data, dict):
            raise IntegrityError(f"Expected object in {path}")
        return data
    except (Invalid, FileNotFoundError, NotADirectoryError):
        raise IntegrityError(f"Cannot read record {path}") from None


@contextlib.contextmanager
def lock(path: Path, *, wait: bool = False) -> Iterator[None]:
    mkdir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise Conflict(f"Already locked: {path.name}") from None
        yield


T = TypeVar("T")


async def joined(function: Callable[..., T], *args: Any, settling: bool = False) -> T:
    """A cancelled client must not leave a background copy racing cleanup."""
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    return await finish_task(task, settling=settling)


async def finish_task(task: asyncio.Future[T], *, settling: bool = False) -> T:
    """Hold ownership across repeated cancellation until the protected work stops."""
    interrupted = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            interrupted = True
    result = task.result()
    if interrupted and not settling:
        raise asyncio.CancelledError
    return result
