"""Prove container ownership and enforced limits. Never prune the host."""

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..files import IntegrityError, Invalid, digest, loads, now
from . import counters
from .images import docker

OWNER = "org.llm-analysis.attempt"
ROLE = "org.llm-analysis.role"
SLICE = "benchmarks.slice"
CGROOT = Path("/sys/fs/cgroup")


def owner_id(root: Path, attempt: str) -> str:
    return digest([str(root.resolve()), attempt])


def require_slice(root: Path = CGROOT) -> None:
    group = root / SLICE
    if not (root / "cgroup.controllers").is_file() or not (group / "memory.swap.max").is_file():
        raise Invalid("The dedicated benchmark slice and cgroup v2 swap accounting are required")
    if (group / "memory.swap.max").read_text().strip() != "0":
        raise Invalid("The dedicated benchmark slice does not enforce zero swap")


def group_of(pid: int, proc: Path = Path("/proc")) -> str:
    lines = (proc / str(pid) / "cgroup").read_text().splitlines()
    matches = [line[3:] for line in lines if line.startswith("0::")]
    if (
        len(matches) != 1
        or not matches[0].startswith("/" + SLICE + "/")
        or ".." in matches[0].split("/")
    ):
        raise Invalid("Container outside the dedicated slice")
    return matches[0]


def fields(path: Path) -> dict[str, int]:
    return {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}


def _limit(path: Path) -> int | None:
    text = path.read_text().strip()
    return None if text == "max" else int(text)


@dataclass(frozen=True)
class Container:
    id: str
    role: str
    group: str
    ram: int | None
    image: str
    cpu: float | None
    root: Path = CGROOT
    project: str | None = None
    started_at: str | None = None

    def sample(self) -> dict[str, Any]:
        require_slice(self.root)
        path = self.root / self.group.lstrip("/")
        limit = _limit(path / "memory.max")
        swap = int((path / "memory.swap.current").read_text())
        quota, period = (path / "cpu.max").read_text().split()
        cpu = None if quota == "max" else int(quota) / int(period)
        if (
            limit != self.ram
            or swap
            or (self.cpu is not None and (cpu is None or abs(cpu - self.cpu) > 0.001))
        ):
            raise Invalid("The actual CPU, memory or swap policy differs from the trial")
        stamp = now()
        monotonic = time.monotonic_ns()
        usage = fields(path / "cpu.stat")
        return {
            "timestamp": stamp,
            "monotonic_ns": monotonic,
            "started_at": self.started_at,
            "container": self.id,
            "role": self.role,
            "image": self.image,
            "group": self.group,
            "ancestor": "/" + SLICE,
            "ancestor_swap_max": 0,
            "cpu_vcpu": cpu,
            "memory_max": limit,
            "memory_swap_max": _limit(path / "memory.swap.max"),
            "swap_bytes": swap,
            "memory_bytes": int((path / "memory.current").read_text()),
            "anon_bytes": fields(path / "memory.stat").get("anon")
            if (path / "memory.stat").exists()
            else 0,
            "memory_peak_bytes": int((path / "memory.peak").read_text()),
            "cpu_usec": usage["usage_usec"],
            "throttled_usec": usage.get("throttled_usec"),
            "nr_throttled": usage.get("nr_throttled"),
            **counters.optional(path),
            "events": fields(path / "memory.events"),
        }


def object_info(kind: str, ident: str, owner: str) -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", ident):
        raise Invalid("Invalid Docker object")
    raw = loads(docker([kind, "inspect", ident]))
    if len(raw) != 1:
        raise IntegrityError("Cannot establish object identity")
    data = raw[0]
    labels = data["Config"]["Labels"] if kind == "container" else data.get("Labels")
    if (labels or {}).get(OWNER) != owner:
        raise IntegrityError("Refusing to modify an object belonging to a different attempt")
    return data


def cpu_limit(cfg: dict) -> float | None:
    nano = cfg.get("NanoCpus") or 0
    quota = cfg.get("CpuQuota") or 0
    period = cfg.get("CpuPeriod") or 100000
    if quota > 0:
        if nano or period < 1:
            raise Invalid("Conflicting Docker CPU controls")
        return float(quota / period)
    return float(nano / 1e9) if nano else None


def started(ident: str, owner: str, images: set[str]) -> Container:
    data = object_info("container", ident, owner)
    cfg = data["HostConfig"]
    pid = data["State"]["Pid"]
    if not pid or data["Image"] not in images or cfg["CgroupParent"] != SLICE:
        raise Invalid("Unexpected image, PID or cgroup parent")
    group = group_of(pid)
    if data["Id"] not in group:
        raise Invalid("Container process changed before cgroup verification")
    return Container(
        data["Id"],
        data["Config"]["Labels"][ROLE],
        group,
        cfg["Memory"] or None,
        data["Image"],
        cpu_limit(cfg),
        project=data["Config"]["Labels"].get("com.docker.compose.project"),
        started_at=data["State"].get("StartedAt"),
    )


def owned(kind: str, owner: str) -> list[str]:
    if not re.fullmatch(r"[a-f0-9]{64}", owner):
        raise Invalid("Invalid attempt label")
    args = [kind, "ls", "--filter", "label=" + OWNER + "=" + owner, "-q"]
    if kind != "volume":
        args.append("--no-trunc")
    if kind == "container":
        args.append("--all")
    return docker(args).splitlines()


def cleanup(owner: str) -> dict[str, list[str]]:
    """Remove only exact, independently inspected IDs. Refuse shared or busy volumes."""
    removed = {}
    for kind in ("container", "network", "volume"):
        cleaned = []
        for ident in owned(kind, owner):
            obj = object_info(kind, ident, owner)
            if (obj["Name"] if kind == "volume" else obj["Id"]) != ident:
                raise IntegrityError("Docker object changed during cleanup")
            if kind == "network" and obj.get("Containers"):
                raise Invalid("An owned network still has attached services")
            flags = ["--force", "--volumes"] if kind == "container" else []
            docker([kind, "rm", *flags, ident])
            cleaned.append(ident)
        if owned(kind, owner):
            raise Invalid("Owned trial objects are still present")
        removed[kind] = cleaned
    return removed
