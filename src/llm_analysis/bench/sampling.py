"""Worker-local accounting for a native process tree and its private files."""

import asyncio
import os
import re
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import psutil

from ..config import Amount
from ..execution import Work
from ..files import CoreError, canonical, joined, now, write_json
from ..pressure import measure
from .images import docker

if TYPE_CHECKING:
    from .guard import Guard
    from .qualification import Qualification

MIB = 1 << 20


def record(native: Path, name: str, data: dict) -> None:
    with (native / (name + ".jsonl")).open("ab") as stream:
        stream.write(canonical(data) + b"\n")


def processes(handle: psutil.Process) -> dict:
    """A missing child invalidates one reading. Retry the tree on the next tick."""
    current = {"timestamp": now(), "monotonic_ns": time.monotonic_ns()}
    try:
        children = handle.children(recursive=True)
        rss = uss = reads = writes = 0
        cpu = 0.0
        private = traffic = True
        for proc in (handle, *children):
            with proc.oneshot():
                times = proc.cpu_times()
                # Linux reports children_user/system for *waited* children.
                # Live children are collected individually above.
                cpu += times.user + times.system
                cpu += getattr(times, "children_user", 0) + getattr(times, "children_system", 0)
                rss += proc.memory_info().rss
                try:
                    uss += proc.memory_full_info().uss
                except (psutil.AccessDenied, AttributeError, NotImplementedError):
                    private = False
                try:
                    getter = getattr(proc, "io_counters", None)
                    if getter is None:
                        raise NotImplementedError
                    io = getter()
                    reads += io.read_bytes
                    writes += io.write_bytes
                except (psutil.AccessDenied, AttributeError, NotImplementedError):
                    traffic = False
        if not handle.is_running() or set(children) != set(handle.children(recursive=True)):
            return {**current, "unavailable": "tree_changed"}
        return {
            **current,
            "processes": len(children) + 1,
            "resident_bytes": rss,
            "unique_bytes": uss if private else None,
            "cpu_usec": round(cpu * 1_000_000),
            "io_read_bytes": reads if traffic else None,
            "io_write_bytes": writes if traffic else None,
        }
    except (OSError, psutil.Error, ValueError, NotImplementedError):
        return {**current, "unavailable": "process_unavailable"}


@dataclass(frozen=True)
class Meter:
    pid: int
    created: float
    guard: "Guard | None"
    roots: tuple[Path, ...] = ()

    def private_memory(self) -> int:
        """Recheck current private pages inside the host accounting window."""
        try:
            root = psutil.Process(self.pid)
            if root.create_time() != self.created:
                return 0
            charge = processes(root).get("unique_bytes") or 0
        except (OSError, ValueError, psutil.Error):
            return 0
        if self.guard:
            from .ownership import fields

            groups = {
                item.root / item.group.lstrip("/") for item in self.guard.containers.copy().values()
            }
            for group in groups:
                try:
                    charge += fields(group / "memory.stat").get("anon", 0)
                except (OSError, ValueError):
                    continue
        return charge // MIB

    def counters(self) -> dict[str, int]:
        """Match individual processes across snapshots, never credit waited children twice."""
        counts: dict[str, int] = {}
        try:
            root = psutil.Process(self.pid)
            if root.create_time() != self.created:
                return counts
            for proc in (root, *root.children(recursive=True)):
                try:
                    identity = f"pid:{proc.pid}:{proc.create_time()}"
                    times = proc.cpu_times()
                    if proc.is_running():
                        counts[identity] = round((times.user + times.system) * 1e6)
                except (OSError, ValueError, psutil.Error):
                    continue
        except (OSError, ValueError, psutil.Error):
            return {}
        if self.guard:
            from .ownership import fields

            for item in self.guard.containers.copy().values():
                path = item.root / item.group.lstrip("/")
                try:
                    # Docker services are siblings of the harness process,
                    # outside its PID tree. A cgroup is counted at most once.
                    counts["group:" + item.group] = fields(path / "cpu.stat")["usage_usec"]
                except (OSError, KeyError, ValueError):
                    continue
        return counts


def attributed_cpu(meters: dict[str, Meter]) -> tuple[float, dict[str, float]]:
    """Measure live components strictly inside the same host utilization interval."""
    active = meters.copy()
    if not active:
        return psutil.cpu_percent(interval=0.1) / 100, {}
    # psutil maintains a per-thread baseline for non-blocking host readings.
    # Both calls here run in the same synchronous worker thread.
    start = time.monotonic_ns()
    psutil.cpu_percent(interval=None)
    first = {key: meter.counters() for key, meter in active.items()}
    time.sleep(0.1)
    last = {key: meter.counters() for key, meter in active.items() if meters.get(key) is meter}
    busy = psutil.cpu_percent(interval=None) / 100
    elapsed = (time.monotonic_ns() - start) / 1000
    if elapsed < 100_000 or elapsed > 1_000_000:
        return busy, {}
    # user and system process times have clock tick precision. Discount
    # one tick for each before claiming overlap with host CPU consumption.
    discount = 2_000_000 / os.sysconf("SC_CLK_TCK")
    shares = {}
    for key, values in last.items():
        delta = sum(
            max(0, values[name] - first[key][name] - (discount if name.startswith("pid:") else 0))
            for name in values.keys() & first[key].keys()
        )
        shares[key] = delta / elapsed
    return busy, shares


Allocation = dict[tuple[int, int, int, int], int]


def allocated(
    *roots: Path,
    budget: float = 0.25,
    maximum: int = 50000,
    private_device: int | None = None,
    inventory: Allocation | None = None,
) -> tuple[int, bool]:
    """Allocated private file blocks. Never traverse a symlink or count an inode twice."""
    start = time.monotonic()
    size = 0
    visited: set[tuple[int, int]] = set()
    complete = True

    def failed(_: OSError) -> None:
        nonlocal complete
        complete = False

    for root in roots:
        try:
            if root.is_symlink() or not root.is_dir():
                complete = False
                continue
            for _, _, files, fd in os.fwalk(root, follow_symlinks=False, onerror=failed):
                if time.monotonic() - start >= budget:
                    return size, False
                for name in files:
                    if len(visited) >= maximum or time.monotonic() - start >= budget:
                        return size, False
                    try:
                        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    except OSError:
                        complete = False
                        continue
                    identity = info.st_dev, info.st_ino
                    if stat.S_ISREG(info.st_mode) and identity not in visited:
                        visited.add(identity)
                        if private_device is None or (
                            info.st_dev == private_device and info.st_nlink == 1
                        ):
                            size += info.st_blocks * 512
                            if inventory is not None:
                                inventory[(*identity, info.st_ctime_ns, info.st_size)] = (
                                    info.st_blocks * 512
                                )
        except (OSError, RecursionError):
            complete = False
    return size, complete


def private_files(root: Path, meters: dict[str, Meter]) -> dict[str, Allocation]:
    """Inventory complete, same-volume, single-link private file scans."""
    start = time.monotonic()
    device = root.stat().st_dev
    result = {}
    for key, meter in meters.copy().items():
        budget = 0.1 - (time.monotonic() - start)
        if budget <= 0:
            break
        inventory: Allocation = {}
        _, complete = allocated(
            *meter.roots, budget=budget, private_device=device, inventory=inventory
        )
        if complete and meters.get(key) is meter:
            result[key] = inventory
    return result


def live_disk(
    root: Path, meters: dict[str, Meter], before: dict[str, Allocation] | None = None
) -> dict[str, int]:
    """Only stable storage on both sides of the host reading can earn a credit."""
    current = private_files(root, meters)
    earlier = current if before is None else before
    return {
        key: sum(min(count, earlier[key].get(identity, 0)) for identity, count in files.items())
        // MIB
        for key, files in current.items()
        if key in earlier
    }


def layers(ids: list[str]) -> dict[str, int | None]:
    """Only request writable layer sizes of the exact objects already verified."""
    if not ids or not all(re.fullmatch(r"[a-f0-9]{64}", v) for v in ids):
        return {}
    values: dict[str, int | None] = dict.fromkeys(ids)
    try:
        response = docker(
            ["container", "inspect", "--size", "--format", "{{.Id}} {{.SizeRw}}", *ids], timeout=5
        )
        for line in response.splitlines():
            ident, size = line.split()
            if ident in values and size.isdigit():
                values[ident] = int(size)
    except (CoreError, ValueError, OSError):
        pass
    return values


def disk_usage(
    scratch: Path,
    native: Path,
    ids: list[str],
    concurrency: dict,
    *,
    final: bool = False,
    prepared: bool = False,
) -> None:
    size, complete = allocated(scratch, native)
    data = {
        **concurrency,
        "timestamp": now(),
        "monotonic_ns": time.monotonic_ns(),
        "allocated_bytes": size,
        "scan_complete": complete,
        "final": final,
        "phase": "preparation" if prepared else "collection" if final else None,
        "layers": layers(ids),
    }
    if final or prepared:
        target = "prepared-occupancy.json" if prepared else "final-occupancy.json"
        write_json(native / target, data, replace=False)
    else:
        record(native, "occupancy", data)


async def disk(runtime: "Qualification", work: Work, scratch: Path, guard: "Guard|None") -> None:
    while True:
        ids = list(guard.containers) if guard else []
        await joined(disk_usage, scratch, work.native, ids, runtime.concurrency(work.profile.id))
        await asyncio.sleep(5)


def capture(handle: psutil.Process, runtime: "Qualification", native: Path, scope: dict) -> dict:
    sample = processes(handle)
    pressure = measure(runtime.workspace.resources.pressure)
    sample.update(scope, host_pressure=pressure.model_dump())
    record(native, "application-resources", sample)
    return sample


async def track(
    runtime: "Qualification", work: Work, process: asyncio.subprocess.Process, guard: "Guard | None"
) -> None:
    """Only measured usage belonging to a live reservation may offset usage."""
    try:
        try:
            handle = psutil.Process(process.pid)
            runtime.meters[work.active.id] = Meter(
                handle.pid,
                handle.create_time(),
                guard,
                (runtime.root / ".trials" / work.active.id, work.native),
            )
        except psutil.Error:
            return
        while True:
            sample = await joined(
                capture, handle, runtime, work.native, runtime.concurrency(work.profile.id)
            )
            charged = 0
            if guard:
                instant = time.monotonic_ns()
                for ident, row in guard.samples.items():
                    if (
                        ident in guard.containers
                        and 0 <= instant - row.get("monotonic_ns", 0) < 1_000_000_000
                    ):
                        charged += row.get("anon_bytes") or 0
            amount = Amount(
                cpu_vcpu=0,
                memory_mib=((sample.get("unique_bytes") or 0) + charged) // MIB,
                disk_mib=0,
            )
            runtime.measured[work.active.id] = (time.monotonic(), amount)
            await asyncio.sleep(0.25)
    finally:
        runtime.measured.pop(work.active.id, None)
        runtime.meters.pop(work.active.id, None)
