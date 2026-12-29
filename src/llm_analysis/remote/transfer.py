"""Stream a sealed directory in bounded blocks without a shared mount or extra tar copy."""

import base64
import bisect
import hashlib
import os
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from ..execution import Outcome
from ..files import (
    IntegrityError,
    Invalid,
    digest,
    file_digest,
    joined,
    loads,
    mkdir,
    read_json,
    sync_dir,
    sync_tree,
    validate,
    write_json,
)
from ..state import checked, evidence_files
from .protocol import BLOCK, Completion, Report, Request, Ticket, seal

RPC = Callable[[Request], Awaitable[dict]]


def _report(data: dict) -> Report:
    if not isinstance(data, dict) or data.pop("_sha256", None) != digest(data):
        raise IntegrityError("Corrupt worker report")
    return validate(Report, data)


def publish(folder: Path, key: Ticket, outcome: Outcome) -> "Bundle":
    native = folder / "native"
    files = evidence_files(native)
    if outcome.files is not None and files != outcome.files:
        raise IntegrityError("Worker evidence changed before publishing the report")
    report = Report(
        ticket=key,
        result=outcome.result,
        observations=outcome.observations,
        interval=outcome.interval,
        files=files,
        sizes={name: (native / name).stat().st_size for name in files},
    )
    sync_tree(native)
    index = folder / "report.json"
    if index.exists():
        if _report(read_json(index)) != report:
            raise IntegrityError("Existing report differs from the recovered outcome")
    else:
        data = report.model_dump()
        write_json(index, {**data, "_sha256": digest(data)}, replace=False)
    return Bundle(folder, key)


class Layout:
    def __init__(self, report: Report):
        self.report = report
        self.names = sorted(report.files)
        self.ends = []
        count = 0
        for name in self.names:
            count += report.sizes[name]
            self.ends.append(count)
        self.size = count

    def segments(self, offset: int, length: int):
        pos = bisect.bisect_right(self.ends, offset)
        while length > 0 and pos < len(self.names):
            name = self.names[pos]
            start = self.ends[pos] - self.report.sizes[name]
            count = min(length, self.ends[pos] - offset)
            if count:
                yield name, offset - start, count
            offset += count
            length -= count
            pos += 1
        if length:
            raise IntegrityError("Incomplete transfer block")


class Bundle:
    def __init__(self, folder: Path, key: Ticket):
        self.native = folder / "native"
        self.index = folder / "report.json"
        report = _report(read_json(self.index))
        if report.ticket != key:
            raise IntegrityError("Report belongs to another attempt")
        self.layout = Layout(report)
        self.completion = Completion(
            ticket=key,
            checksum=file_digest(self.index),
            size=self.index.stat().st_size,
            seal=seal(key, report.outcome()),
        )
        path = folder / "completion.json"
        if path.exists() and checked(path, Completion) != self.completion:
            raise IntegrityError("Stored worker completion changed")
        if evidence_files(self.native) != report.files or any(
            (self.native / name).stat().st_size != expected
            for name, expected in report.sizes.items()
        ):
            raise IntegrityError("Worker evidence differs from the stored report")
        if not path.exists():
            write_json(path, self.completion.model_dump(), replace=False)

    def read(self, req: Request) -> dict:
        if req.ticket != self.completion.ticket or req.checksum != self.completion.checksum:
            raise IntegrityError("Report changed during transfer")
        size = self.completion.size if req.section == "index" else self.layout.size
        if req.offset >= size:
            raise Invalid("Invalid transfer offset")
        length = min(size - req.offset, BLOCK)
        data = bytearray()
        if req.section == "index":
            with self.index.open("rb") as stream:
                stream.seek(req.offset)
                data.extend(stream.read(length))
        else:
            for name, start, count in self.layout.segments(req.offset, length):
                path = self.native / name
                if path.is_symlink() or self.native.resolve() not in path.resolve().parents:
                    raise IntegrityError("Unexpected target in evidence")
                with path.open("rb") as stream:
                    stream.seek(start)
                    part = stream.read(count)
                    if len(part) != count:
                        raise IntegrityError("Evidence truncated during transfer")
                    data.extend(part)
        return {"offset": req.offset, "data": base64.b64encode(data).decode("ascii")}


def volume(path: Path) -> Path:
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


@dataclass(frozen=True)
class Space:
    state: Path
    archive: Path
    percent: float
    pending: int = 0
    local: int = 0

    def available(self) -> tuple[int, int | None]:
        workspace = volume(self.state)
        destination = volume(self.archive)
        disk = shutil.disk_usage(workspace)
        capacity = disk.free - int(disk.total * self.percent / 100) - self.local
        if workspace.stat().st_dev == destination.stat().st_dev:
            return capacity - self.pending, None
        other = shutil.disk_usage(destination)
        return capacity, other.free - int(other.total * self.percent / 100) - self.pending

    def admission(self) -> int:
        staging, publish = self.available()
        # Admission uses the combined size for the two copies.
        return max(0, staging if publish is None else 2 * min(staging, publish)) >> 20

    def check(self, missing: int, size: int) -> None:
        staging, publish = self.available()
        if publish is None:
            insufficient = missing + size > staging
        else:
            insufficient = missing > staging or size > publish
        if insufficient:
            raise Invalid("insufficient_evidence_space")


def _stage(folder: Path, layout: Layout, reserve: Space) -> None:
    if folder.is_symlink() or folder.parent.is_symlink():
        raise IntegrityError("Invalid transfer staging area")
    mkdir(folder)
    existing = evidence_files(folder)
    if not existing.keys() <= layout.report.files.keys():
        raise IntegrityError("Unrecognized partial transfer")
    missing = 0
    for name in layout.names:
        path = folder / name
        expected = layout.report.sizes[name]
        mkdir(path.parent)
        if name not in existing:
            # Exclusive create also detects aliases on case-insensitive filesystems.
            with path.open("xb"):
                pass
        if path.stat().st_nlink != 1:
            raise IntegrityError("Unexpected shared partial transfer")
        current = path.stat().st_size
        if current > expected:
            raise IntegrityError("Oversized partial transfer")
        missing += expected - current
    # Allow for the scheduler's second, verified copy at archive publication.
    reserve.check(missing, layout.size)


def _write(folder: Path, layout: Layout, offset: int, data: bytes) -> None:
    cursor = 0
    for name, start, count in layout.segments(offset, len(data)):
        path = folder / name
        with open(path, "r+b", opener=lambda n, flags: os.open(n, flags | os.O_NOFOLLOW)) as stream:
            if os.fstat(stream.fileno()).st_nlink != 1:
                raise IntegrityError("Unexpected shared partial transfer")
            stream.seek(start)
            stream.write(data[cursor : cursor + count])
        cursor += count


def _install(folder: Path, native: Path, report: Report) -> None:
    if evidence_files(folder) != report.files:
        raise IntegrityError("Transferred evidence differs from the worker report")
    sync_tree(folder)
    if native.is_symlink() or not native.is_dir() or any(native.iterdir()):
        raise IntegrityError("Unrecognized evidence at scheduler destination")
    os.replace(folder, native)
    sync_dir(native.parent)


async def receive(
    call: RPC,
    completion: Completion,
    native: Path,
    reserve: Space | Callable[[int], Awaitable[Space]],
) -> Outcome:
    async def block(offset: int, total: int, *, index: bool = False) -> bytes:
        result = await call(
            Request(
                action="read",
                ticket=completion.ticket,
                checksum=completion.checksum,
                offset=offset,
                section="index" if index else "evidence",
            )
        )
        data = base64.b64decode(result["data"], validate=True)
        if result.get("offset") != offset or len(data) != min(total - offset, BLOCK):
            raise IntegrityError("Wrong block or incomplete transfer")
        return data

    metadata = bytearray()
    while len(metadata) < completion.size:
        metadata.extend(await block(len(metadata), completion.size, index=True))
    if hashlib.sha256(metadata).hexdigest() != completion.checksum:
        raise IntegrityError("Transferred index checksum mismatch")
    report = _report(loads(bytes(metadata)))
    if (
        report.ticket != completion.ticket
        or seal(report.ticket, report.outcome()) != completion.seal
    ):
        raise IntegrityError("Invalid report binding")
    layout = Layout(report)

    async def budget() -> Space:
        return await reserve(layout.size) if callable(reserve) else reserve

    await budget()
    if await joined(evidence_files, native) == report.files:
        await joined((await budget()).check, 0, layout.size)
        return report.outcome()
    staging = native.parent / ("." + completion.ticket.attempt + ".transfer")
    await joined(_stage, staging, layout, await budget())
    offset = 0
    while offset < layout.size:
        part = await block(offset, layout.size)
        await joined(_write, staging, layout, offset, part)
        offset += len(part)
    await joined((await budget()).check, 0, layout.size)
    await joined(_install, staging, native, report)
    await joined((await budget()).check, 0, layout.size)
    return report.outcome()
