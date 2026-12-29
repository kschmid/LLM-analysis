"""Linux pressure stall information. Never turn unavailable gauges into zeros."""

import math
from pathlib import Path
from typing import Literal

from pydantic import Field

from .config import PressurePolicy, Schema


class Reading(Schema):
    avg10_percent: float = Field(ge=0, le=100)
    total_usec: int = Field(ge=0)


class Pressure(Schema):
    source: Literal["linux_psi"] = "linux_psi"
    limits: PressurePolicy
    cpu_some: Reading | None
    memory_full: Reading | None
    io_full: Reading | None
    unavailable: list[str]
    exceeded: list[str]


def read(path: Path, kind: Literal["some", "full"]) -> Reading | None:
    try:
        # Keep malformed, negative or duplicate kernel fields out of admission.
        rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
        selected = [parts[1:] for parts in rows if parts[0] == kind]
        if len(selected) != 1:
            return None
        values = dict(part.split("=", 1) for part in selected[0])
        if len(values) != len(selected[0]):
            return None
        value = float(values["avg10"])
        total = int(values["total"])
        if not math.isfinite(value) or not 0 <= value <= 100 or total < 0:
            return None
        return Reading(avg10_percent=value, total_usec=total)
    except (OSError, KeyError, ValueError, OverflowError):
        return None


def measure(limits: PressurePolicy, root: Path = Path("/proc/pressure")) -> Pressure:
    gauges = {
        "cpu_some": read(root / "cpu", "some"),
        "memory_full": read(root / "memory", "full"),
        "io_full": read(root / "io", "full"),
    }
    missing, exceeded = [], []
    for key, reading in gauges.items():
        limit = getattr(limits, key + "_percent")
        if reading is None:
            missing.append(key)
        elif limit is not None and reading.avg10_percent >= limit:
            exceeded.append(key)
    return Pressure(
        limits=limits,
        cpu_some=gauges["cpu_some"],
        memory_full=gauges["memory_full"],
        io_full=gauges["io_full"],
        unavailable=missing,
        exceeded=exceeded,
    )


def required_missing(report: Pressure) -> bool:
    return report.limits.require_metrics and any(
        getattr(report.limits, key + "_percent") is not None for key in report.unavailable
    )
