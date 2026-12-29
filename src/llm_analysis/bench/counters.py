"""Read optional Linux counters within one verified container scope."""

import os
from pathlib import Path

from ..pressure import read


def processes(root: Path) -> set[int]:
    """cgroup.procs describes direct children only. Include nested cgroups."""
    result: set[int] = set()
    pending = [root]
    while pending:
        path = pending.pop()
        result.update(int(p) for p in (path / "cgroup.procs").read_text().split())
        for entry in path.iterdir():
            if entry.is_dir() and not entry.is_symlink():
                pending.append(entry)
    return result


def resident(root: Path, proc: Path = Path("/proc")) -> tuple[int | None, int | None]:
    """Sum current per-process RSS. Shared pages can be counted more than once."""
    try:
        pids = processes(root)
        if not pids:
            return 0, 0
        pages = 0
        for pid in pids:
            if pid <= 0:
                return None, None
            value = int((proc / str(pid) / "statm").read_text().split()[1])
            if value < 0:
                return None, None
            pages += value
        # A partial sum can be much smaller than the actual resident set.
        if pids == processes(root):
            return pages * os.sysconf("SC_PAGE_SIZE"), len(pids)
    except (OSError, ValueError, IndexError):
        pass
    return None, None


def block_io(path: Path) -> tuple[int | None, int | None]:
    """Cumulative traffic across reported devices, never disk occupancy."""
    try:
        incoming = outgoing = 0
        rows = (path / "io.stat").read_text().splitlines()
        for row in rows:
            values = dict(kv.split("=", 1) for kv in row.split()[1:])
            if int(values["rbytes"]) < 0 or int(values["wbytes"]) < 0:
                return None, None
            incoming += int(values["rbytes"])
            outgoing += int(values["wbytes"])
        return incoming, outgoing
    except (OSError, KeyError, ValueError):
        return None, None


def optional(path: Path) -> dict:
    rss, count = resident(path)
    reads, writes = block_io(path)
    stall = read(path / "io.pressure", "full")
    return {
        "resident_bytes": rss,
        "processes": count,
        "io_read_bytes": reads,
        "io_write_bytes": writes,
        "io_full_usec": stall.total_usec if stall else None,
        "io_full_percent": stall.avg10_percent if stall else None,
    }
