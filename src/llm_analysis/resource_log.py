"""A streaming resource record shared by adapters and the archive writer."""

import gzip
import zlib
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import model_validator

from .config import Count, Name, Positive, Quantity, Schema
from .files import IntegrityError, atomic_file, canonical

FILE = "resource-samples-v1.jsonl.gz"
Source = Literal["container", "process_tree", "trial_files", "writable_layer"]


class Reading(Schema):
    record_kind: Literal["sample", "phase_peak", "gap"] = "sample"
    source: Source
    phase: Name
    component: Name
    instance: Name | None = None
    sampled_at: str | None = None
    interval_seconds: Quantity | None = None
    worker_jobs: Count | None = None
    worker_endpoint_jobs: Count | None = None
    processes: Count | None = None
    cpu_vcpu: Quantity | None = None
    cpu_phase: Name | None = None
    cpu_also_in: Name | None = None
    memory_mib: Count | None = None
    disk_mib: Count | None = None
    resident_mib: Count | None = None
    unique_mib: Count | None = None
    swap_mib: Count | None = None
    oom_events: Count | None = None
    charged_peak_mib: Count | None = None
    cpu_throttled_seconds: Quantity | None = None
    throttled_periods: Count | None = None
    io_read_bytes: Count | None = None
    io_write_bytes: Count | None = None
    io_full_percent: Quantity | None = None
    host_cpu_some_percent: Quantity | None = None
    host_memory_full_percent: Quantity | None = None
    host_io_full_percent: Quantity | None = None
    cpu_limit_vcpu: Quantity | None = None
    memory_limit_mib: Positive | None = None
    coverage: Name | None = None

    @model_validator(mode="after")
    def timestamp(self) -> Self:
        if self.sampled_at is None:
            if self.record_kind != "gap":
                raise ValueError("Expected a time for a resource reading")
        elif (
            len(self.sampled_at) > 64 or datetime.fromisoformat(self.sampled_at).utcoffset() is None
        ):
            raise ValueError("Expected timestamp with UTC offset")
        if self.record_kind == "gap" and not self.coverage:
            raise ValueError("Expected a reason for missing data")
        return self


def publish(native: Path, rows: Iterator[Reading]) -> int:
    count = 0
    with (
        atomic_file(native / FILE) as out,
        gzip.GzipFile(fileobj=out, filename="", mode="wb", mtime=0, compresslevel=2) as compressed,
    ):
        for reading in rows:
            compressed.write(canonical(reading.model_dump(exclude_none=True)) + b"\n")
            count += 1
    return count


def records(native: Path) -> Iterator[dict]:
    try:
        with gzip.open(native / FILE, "rb") as stream:
            while line := stream.readline(8192):
                if not line.endswith(b"\n"):
                    raise IntegrityError("Incomplete resource reading")
                yield Reading.model_validate_json(line).model_dump(exclude_none=True)
    except (ValueError, OSError, EOFError, zlib.error) as error:
        raise IntegrityError("Invalid resource journal") from error
