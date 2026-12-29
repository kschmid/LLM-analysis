"""Distinguish observations, high-water marks and evidence safe for reservation sizing."""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import Limits, PressurePolicy
from ..files import CoreError, IntegrityError, loads, read_json
from ..planning import Job
from ..resource_log import Reading, Source
from ..resources import Metric, Observation
from .sampling import MIB


def mib(value: int | None) -> int | None:
    return None if value is None else (value + MIB - 1) // MIB


def stamp(raw: str) -> float:
    point = datetime.fromisoformat(raw)
    if point.tzinfo is None:
        raise ValueError("Expected a time zone")
    return point.timestamp()


@dataclass(frozen=True)
class Phases:
    initial: str
    verification: float | None = None
    overlap: float | None = None

    @classmethod
    def resolve(cls, job: Job, native: Path | None = None) -> "Phases":
        phases = job.requirements.phases
        initial = next((k for k in ("agent", "verifier") if k in phases), "execution")
        if native and "agent" in phases and "verifier" in phases:
            try:
                (trial,) = (native / "jobs" / "run").glob("*/result.json")
                raw = read_json(trial)
                start = stamp(raw["verifier"]["started_at"])
                if stamp(raw["started_at"]) <= start <= stamp(raw["finished_at"]):
                    return cls(initial, start)
            except (OSError, ValueError, TypeError, KeyError, CoreError, OverflowError):
                pass
        return cls(initial)

    def at(self, row: dict, domain: str | None = None) -> str:
        if domain == "verifier" or (
            self.verification is not None and stamp(row["timestamp"]) >= self.verification
        ):
            return "verifier"
        return domain or self.initial

    def span(self, row: dict, previous: dict | None, domain: str | None = None) -> tuple[str, ...]:
        """A rate accumulated over [start, end) belongs to every phase it overlaps."""
        phase = self.at(row, domain)
        boundary = self.verification
        if domain == "verifier" or boundary is None:
            return (phase,)
        if stamp(row["timestamp"]) <= (self.overlap if self.overlap is not None else boundary):
            return (domain or self.initial,)
        start = previous["timestamp"] if previous else row.get("started_at")
        if start and stamp(start) < boundary:
            return (domain or self.initial, "verifier")
        return (phase,)


def confirmed_end(row: dict, terminal: dict | None) -> bool:
    """An attempted stop alone is insufficient. Verify the last live sample against Docker."""
    if not terminal or row.get("truncated"):
        return False
    try:
        return bool(
            terminal["id"] == row["container"]
            and terminal["role"] == row["role"]
            and terminal["started_at"] == row["started_at"]
            and terminal["restarts"] == 0
            and not terminal["oom"]
            and 0 <= stamp(terminal["finished_at"]) - stamp(row["timestamp"]) <= 0.75
        )
    except (ValueError, TypeError, KeyError, OverflowError, OSError):
        return False


def binding(row: dict) -> tuple[str | None, str]:
    role, service = row["role"].split("/", 1)
    if role == "infrastructure":
        domain = row.get("domain")
        if domain not in ("agent", "verifier"):
            return None, "unattributed-helper"
        return domain, domain + "-network"
    return role, role if service == "main" else role + "-" + service


def interval(before: dict | None, after: dict) -> float | None:
    if before is None:
        if not after.get("started_at"):
            return None
        try:
            elapsed = stamp(after["timestamp"]) - stamp(after["started_at"])
        except (ValueError, TypeError, OverflowError):
            return None
    elif "monotonic_ns" in after and "monotonic_ns" in before:
        elapsed = (after["monotonic_ns"] - before["monotonic_ns"]) / 1e9
    else:
        elapsed = stamp(after["timestamp"]) - stamp(before["timestamp"])
    return elapsed if elapsed > 0 else None


def rate(before: dict | None, after: dict, elapsed: float | None) -> float | None:
    old = before.get("cpu_usec") if before else 0
    new = after.get("cpu_usec")
    if elapsed is None or old is None or new is None or new < old:
        return None
    return (new - old) / 1_000_000 / elapsed


def slots(row: dict) -> dict:
    return {k: row.get(k) for k in ("worker_jobs", "worker_endpoint_jobs")}


def timed(row: dict, previous: dict | None, phases: Phases, domain: str | None = None) -> dict:
    seconds = interval(previous, row)
    cpu = rate(previous, row, seconds)
    span = phases.span(row, previous, domain) if cpu is not None else ()
    return {
        **slots(row),
        "sampled_at": row["timestamp"],
        "interval_seconds": seconds,
        "cpu_vcpu": cpu,
        "cpu_phase": span[0] if span else None,
        "cpu_also_in": span[1] if len(span) > 1 else None,
        "processes": row.get("processes"),
        "resident_mib": mib(row.get("resident_bytes")),
        "io_read_bytes": row.get("io_read_bytes"),
        "io_write_bytes": row.get("io_write_bytes"),
    }


def oom(row: dict) -> int | None:
    # memory.events counts both a failed allocation and a resulting kill.
    # Do not sum those two counters for one incident.
    events = row.get("events", {})
    value = max(events.get(key, 0) for key in ("oom", "oom_kill"))
    return value if value or {"oom", "oom_kill"} <= events.keys() else None


def readings(rows: Iterable[dict], phases: Phases) -> Iterator[Reading]:
    previous = None
    for row in rows:
        domain, key = binding(row)
        throttled = row.get("throttled_usec")
        yield Reading(
            source="container",
            component=key,
            instance=row["container"],
            phase=phases.at(row, domain),
            **timed(row, previous, phases, domain),
            memory_mib=mib(row.get("memory_bytes")),
            charged_peak_mib=mib(row.get("memory_peak_bytes")),
            swap_mib=mib(row.get("swap_bytes")),
            oom_events=oom(row),
            cpu_limit_vcpu=row.get("cpu_vcpu"),
            memory_limit_mib=mib(row.get("memory_max")),
            cpu_throttled_seconds=throttled / 1e6 if throttled is not None else None,
            throttled_periods=row.get("nr_throttled"),
            io_full_percent=row.get("io_full_percent"),
            coverage="before_stop" if row.get("closing") else "cgroup",
        )
        previous = row


Series = Mapping[str, Iterable[dict]]


def first(rows: Iterable[dict]) -> dict:
    return next(iter(rows))


def earlier_verifier(phases: Phases, series: Series) -> Phases:
    """A separate verifier can start consuming resources before the native phase clock."""
    if phases.verification is None:
        return phases
    overlap = phases.verification
    for rows in series.values():
        opening = first(rows)
        if binding(opening)[0] != "verifier":
            continue
        try:
            overlap = min(overlap, stamp(opening["started_at"]))
        except (ValueError, TypeError, KeyError, OSError, OverflowError):
            # Leave every agent interval chargeable against both phases.
            overlap = float("-inf")
    return Phases(phases.initial, phases.verification, overlap)


@dataclass
class Window:
    count: int = 0
    rss: int | None = None
    last: str | None = None
    cpu: float | None = None
    longest: float | None = None
    intervals: int = 0
    positive: int = 0
    elapsed: float = 0

    def observe(self, row: dict) -> None:
        self.count += 1
        self.last = row["timestamp"]
        self.rss = higher(self.rss, row.get("resident_bytes"))

    def add(self, seconds: float | None, busy: float | None) -> None:
        if seconds is not None:
            self.elapsed += seconds
            self.intervals += 1
            self.longest = max(self.longest or 0, seconds)
        if busy is not None:
            self.cpu = max(self.cpu or 0, busy)
            self.positive += int(busy > 0)

    @property
    def sampled_cpu(self) -> bool:
        return (
            self.positive >= 3
            and self.intervals >= 4
            and self.elapsed >= 0.75
            and (self.longest or 0) <= 0.75
        )


def higher(a: int | None, b: int | None) -> int | None:
    return b if a is None else a if b is None else max(a, b)


@dataclass
class Lifetime:
    start: dict
    last: dict | None = None
    count: int = 0
    charge: int | None = None
    swap: int | None = None
    throttled: int | None = None
    periods: int | None = None
    events: int | None = None
    full: float | None = None
    coherent: bool = True
    memory: bool = True
    cpu: bool = True
    windows: dict[str, Window] = field(default_factory=dict)

    def add(self, row: dict, phases: Phases, domain: str | None) -> None:
        self.count += 1
        previous = self.last
        self.last = row
        self.windows.setdefault(phases.at(row, domain), Window()).observe(row)
        seconds = interval(previous, row)
        demand = rate(previous, row, seconds)
        if (
            seconds is None
            or seconds > 1.0
            or any(
                row.get(key) != self.start.get(key)
                for key in (
                    "started_at",
                    "container",
                    "role",
                    "domain",
                    "group",
                    "cpu_vcpu",
                    "memory_max",
                )
            )
        ):
            self.coherent = False
        elif previous is not None:
            wall = stamp(row["timestamp"]) - stamp(previous["timestamp"])
            if wall <= 0 or abs(wall - seconds) > 0.05:
                self.coherent = False
        for phase in phases.span(row, previous, domain):
            self.windows.setdefault(phase, Window()).add(seconds, demand)
        if demand is None or row.get("throttled_usec") is None or row.get("nr_throttled") is None:
            self.cpu = False
        self.periods = higher(self.periods, row.get("nr_throttled"))
        self.throttled = higher(self.throttled, row.get("throttled_usec"))
        current = row.get("memory_bytes")
        peak = row.get("memory_peak_bytes")
        if (
            peak is None
            or current is None
            or peak < current
            or peak < (self.charge or 0)
            or row.get("swap_bytes") is None
            or not {"oom", "oom_kill"} <= row.get("events", {}).keys()
        ):
            self.memory = False
        self.charge = higher(self.charge, higher(current, peak))
        self.swap = higher(self.swap, row.get("swap_bytes"))
        self.events = higher(self.events, oom(row))
        if row.get("io_full_percent") is not None:
            self.full = max(self.full or 0, row["io_full_percent"])


def summaries(
    job: Job,
    series: Series,
    *,
    complete: bool,
    phases: Phases | None = None,
    pressure: PressurePolicy | None = None,
    disk: dict[str, int] | None = None,
    stopped: dict[str, dict] | None = None,
) -> list[Observation]:
    result = []
    boundary = earlier_verifier(phases or Phases.resolve(job), series)
    by_component: dict[str, list[str]] = {}
    for ident, rows in series.items():
        domain, key = binding(first(rows))
        if domain:
            by_component.setdefault(key, []).append(ident)
    limit = (pressure or PressurePolicy()).io_full_percent
    for key, identities in by_component.items():
        for ident in identities:
            rows = series[ident]
            life = Lifetime(first(rows))
            domain, _ = binding(life.start)
            for row in rows:
                life.add(row, boundary, domain)
            assert life.last
            missing_boundary = (
                domain == "agent"
                and "verifier" in job.requirements.phases
                and boundary.verification is None
            )
            has_end = confirmed_end(life.last, (stopped or {}).get(ident))
            whole = (
                complete
                and has_end
                and life.coherent
                and len(identities) == 1
                and life.count >= 4
                and not missing_boundary
            )
            for phase, parts in job.requirements.phases.items():
                if not any(c.id == key for c in parts):
                    continue
                section = life.windows.get(phase, Window())
                eligible: list[Metric] = []
                if whole and section.count:
                    if life.charge and life.memory and life.swap == 0 and life.events == 0:
                        eligible.append("memory_mib")
                    if (
                        life.cpu
                        and section.sampled_cpu
                        and life.throttled == 0
                        and life.periods == 0
                    ):
                        eligible.append("cpu_vcpu")
                # A cgroup charge is a lifetime high water mark. Keep that
                # upper bound in every phase. Sampled RSS remains separate.
                result.append(
                    Observation(
                        phase=phase,
                        component=key,
                        peak=Limits(
                            cpu_vcpu=section.cpu or None,
                            memory_mib=mib(life.charge) or None,
                            disk_mib=mib((disk or {}).get(ident)) or None,
                        ),
                        resident_mib=mib(section.rss),
                        interval_seconds=section.longest,
                        sampled_at=section.last or life.last["timestamp"],
                        sample_count=section.count,
                        reliable=bool(eligible),
                        eligible=eligible,
                        coverage=(
                            "missing_phase_boundary"
                            if missing_boundary
                            else "missing_phase"
                            if not section.count
                            else "unconfirmed_end"
                            if not has_end
                            else "partial"
                            if not whole
                            else "inconsistent_memory_counter"
                            if not life.memory
                            else "lifetime_charge"
                        ),
                        impaired=["cpu_vcpu"] if life.periods else [],
                        swap_mib=mib(life.swap),
                        oom_events=life.events,
                        cpu_throttled_seconds=life.throttled / 1e6
                        if life.throttled is not None
                        else None,
                        io_pressure=life.full >= limit
                        if limit is not None and life.full is not None
                        else None,
                    )
                )
    return result


def lines(path: Path) -> Iterator[bytes]:
    """Bound allocation even when a crash leaves a long, incomplete final line."""
    with path.open("rb") as stream:
        while line := stream.readline(65536):
            if line.endswith(b"\n"):
                yield line
                continue
            while tail := stream.readline(65536):
                if tail.endswith(b"\n"):
                    raise IntegrityError("Oversized worker measurement")
            yield b""
            return


def entries(native: Path, stem: str) -> Iterator[dict[str, Any]]:
    path = native / (stem + ".jsonl")
    if path.is_file():
        for line in lines(path):
            if line:
                yield loads(line)


def occupancy(native: Path) -> Iterator[dict]:
    prepared = native / "prepared-occupancy.json"
    if prepared.is_file():
        yield read_json(prepared)
    yield from entries(native, "occupancy")
    final = native / "final-occupancy.json"
    if final.is_file():
        yield read_json(final)


def high_water(native: Path) -> dict[str, int]:
    result: dict[str, int] = {}
    for row in occupancy(native):
        for ident, count in row["layers"].items():
            if count is not None:
                result[ident] = max(result.get(ident, 0), count)
    return result


def samples(native: Path, series: Series, phases: Phases) -> Iterator[Reading]:
    phases = earlier_verifier(phases, series)
    for rows in series.values():
        yield from readings(rows, phases)
    previous = None
    for row in entries(native, "application-resources"):
        system = row["host_pressure"]
        yield Reading(
            source="process_tree",
            phase=phases.at(row),
            component="runner_fixed",
            **timed(row, previous, phases),
            unique_mib=mib(row.get("unique_bytes")),
            coverage=row.get("unavailable", "tree"),
            host_cpu_some_percent=(system.get("cpu_some") or {}).get("avg10_percent"),
            host_memory_full_percent=(system.get("memory_full") or {}).get("avg10_percent"),
            host_io_full_percent=(system.get("io_full") or {}).get("avg10_percent"),
        )
        previous = row
    for row in occupancy(native):
        yield Reading(
            source="trial_files",
            sampled_at=row["timestamp"],
            **slots(row),
            phase=row.get("phase") or phases.at(row),
            component="runner_fixed",
            disk_mib=mib(row["allocated_bytes"]),
            coverage="allocated" if row["scan_complete"] else "partial_scan",
        )
        for ident, count in row["layers"].items():
            origin = series.get(ident)
            domain, key = binding(first(origin)) if origin else (None, "unobserved")
            yield Reading(
                source="writable_layer",
                phase=row.get("phase") or phases.at(row, domain),
                component=key,
                sampled_at=row["timestamp"],
                instance=ident,
                disk_mib=mib(count),
                **slots(row),
                coverage="layer" if count is not None else "size_unavailable",
            )


def torn(path: Path) -> bool:
    if not path.is_file():
        return False
    if not path.stat().st_size:
        return True
    with path.open("rb") as stream:
        stream.seek(-1, 2)
        return stream.read() != b"\n"


def gaps(native: Path, series: Series, phases: Phases) -> Iterator[Reading]:
    end = read_json(native / "end.json") if (native / "end.json").is_file() else {}
    failures = end.get("monitor_failures", [])
    started = (native / "launch.json").is_file()

    def gap(
        source: Source,
        reason: str,
        phase: str = "unknown",
        instance: str | None = None,
        component: str = "runner_fixed",
        when: str | None = None,
    ) -> Reading:
        return Reading(
            record_kind="gap",
            source=source,
            component=component,
            phase=phase,
            instance=instance,
            sampled_at=when,
            coverage=reason,
        )

    for path in sorted((native / "containers").glob("*.jsonl")):
        if torn(path):
            rows = series.get(path.stem)
            key = binding(first(rows))[1] if rows else "unobserved"
            yield gap("container", "interrupted_journal", instance=path.stem, component=key)
    if "container" in failures:
        yield gap("container", "monitor_failed", component="unobserved")
    names: dict[Source, str] = {"process_tree": "application-resources", "trial_files": "occupancy"}
    for source, name in names.items():
        path = native / (name + ".jsonl")
        if torn(path):
            yield gap(source, "interrupted_journal")
        elif started and not path.is_file():
            yield gap(source, "missing_journal", phases.initial)
        if source in failures:
            yield gap(source, "monitor_failed")
    if started:
        # Worker setup and collection can overlap other trials. These
        # shared CPU/RSS costs cannot be attributed to an individual child.
        yield gap("process_tree", "shared_worker", "preparation", when=end.get("started_at"))
        yield gap("process_tree", "shared_worker", "collection", when=end.get("finished_at"))
        if not end:
            yield gap("process_tree", "interrupted_collection")
        if not (native / "prepared-occupancy.json").is_file():
            yield gap("trial_files", "missing_scan", "preparation")
        if not (native / "final-occupancy.json").is_file():
            yield gap("trial_files", "missing_scan", "collection")


def report(native: Path, series: Series, phases: Phases) -> Iterator[Reading]:
    peaks: dict[tuple[str, str, Source, str | None], dict[str, Any]] = {}
    partial: set[tuple[Source, str | None]] = set()
    for gap in gaps(native, series, phases):
        yield gap
        if gap.coverage in ("interrupted_journal", "monitor_failed", "interrupted_collection"):
            partial.add((gap.source, gap.instance))
    for sample in samples(native, series, phases):
        yield sample
        scope = (sample.phase, sample.component, sample.source, sample.instance)
        values = peaks.setdefault(scope, {})
        values["sampled_at"] = sample.sampled_at
        if (
            sample.coverage not in {"tree", "allocated", "layer", "before_stop", "cgroup"}
            or (sample.source, sample.instance) in partial
            or (sample.source, None) in partial
            or (
                sample.source == "container"
                and (sample.oom_events is None or sample.resident_mib is None)
            )
        ):
            values["coverage"] = "partial"
        if sample.cpu_vcpu is not None:
            for affected in (sample.cpu_phase, sample.cpu_also_in):
                if affected:
                    target = peaks.setdefault(
                        (affected, sample.component, sample.source, sample.instance), {}
                    )
                    target["sampled_at"] = sample.sampled_at
                    target["cpu_vcpu"] = max(sample.cpu_vcpu, target.get("cpu_vcpu", 0))
        for metric in (
            "processes",
            "memory_mib",
            "disk_mib",
            "resident_mib",
            "unique_mib",
            "charged_peak_mib",
            "swap_mib",
            "cpu_throttled_seconds",
            "oom_events",
            "io_full_percent",
            "host_cpu_some_percent",
            "host_memory_full_percent",
            "host_io_full_percent",
            "worker_jobs",
            "worker_endpoint_jobs",
        ):
            value = getattr(sample, metric)
            if value is not None:
                values[metric] = max(value, values.get(metric, 0))
    for (phase, key, source, instance), values in peaks.items():
        yield Reading(
            record_kind="phase_peak",
            phase=phase,
            component=key,
            source=source,
            instance=instance,
            coverage=values.pop("coverage", "sampled"),
            **values,
        )
