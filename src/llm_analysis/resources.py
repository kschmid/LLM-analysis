"""Admission and calibration. This module does not perform I/O or choose a worker."""

import math
from collections.abc import Iterable
from decimal import ROUND_CEILING, Decimal
from typing import Literal

from pydantic import Field

from .config import (
    Amount,
    Component,
    Count,
    Limits,
    Name,
    Quantity,
    Resources,
    Schema,
    Worker,
)
from .files import Invalid, digest, now
from .planning import Job, new_id
from .pressure import Pressure
from .protocols import SHA
from .provenance import Runtime

Metric = Literal["cpu_vcpu", "memory_mib", "disk_mib"]
METRICS: tuple[Metric, ...] = ("cpu_vcpu", "memory_mib", "disk_mib")


def zero() -> Amount:
    return Amount(cpu_vcpu=0, memory_mib=0, disk_mib=0)


def total(amounts: Iterable[Amount]) -> Amount:
    entries = list(amounts)
    return Amount(
        cpu_vcpu=round(math.fsum(a.cpu_vcpu for a in entries), 9),
        memory_mib=sum(a.memory_mib for a in entries),
        disk_mib=sum(a.disk_mib for a in entries),
    )


def maximum(amounts: list[Amount]) -> Amount:
    return Amount(**{key: max(getattr(a, key) for a in amounts) for key in METRICS})


def expired(sample: "Sample", lifetime: float = 5) -> bool:
    """Receiving a cached reading does not renew its measurement time."""
    from .monitoring import elapsed

    try:
        age = elapsed(sample.sampled_at, now())
    except (ValueError, OverflowError):
        return True
    return not -1 <= age < lifetime


class AgentInfo(Schema):
    instance: Name
    worker: Worker
    runtime: Runtime
    resource_policy: SHA
    fixture: bool
    endpoints: dict[Name, SHA]
    suites: dict[Name, SHA]
    unavailable: dict[Name, Name] = Field(default_factory=dict)
    owner: Name | None = None


class Binding(Schema):
    instance: Name
    owner: Name
    resource_policy: SHA


class Sample(Schema):
    """Usage includes managed allocations. A worker can report its managed subset."""

    sampled_at: str = Field(default_factory=now)
    agent: AgentInfo | None = None
    connection_error: Name | None = None
    coordinator_disk_mib: Count | None = None
    measured: Amount | None = None
    used: Amount
    managed: Amount = Field(default_factory=zero)
    managed_attempts: dict[Name, Amount] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    stale: bool = False
    pressure: bool = False
    pressure_report: Pressure | None = Field(default=None, exclude_if=lambda p: p is None)
    qualified: list[str] = Field(default_factory=list)
    absent: dict[str, dict[str, str]] = Field(default_factory=dict)
    qualification_errors: dict[str, str] = Field(default_factory=dict)
    images: dict[str, list[str]] = Field(default_factory=dict)  # platform -> immutable references


class Observation(Schema):
    """Worker-reported peak for one phase/component with explicit calibration eligibility."""

    phase: Name
    component: Name
    peak: Limits = Field(default_factory=Limits)
    reliable: bool = False
    eligible: list[Metric] | None = Field(default=None, exclude_if=lambda v: v is None)
    sample_count: Count | None = Field(default=None, exclude_if=lambda v: v is None)
    coverage: Name | None = Field(default=None, exclude_if=lambda v: v is None)
    impaired: list[Metric] = Field(default_factory=list)
    interval_seconds: Quantity | None = None
    sampled_at: str = Field(default_factory=now)
    swap_mib: Count | None = None
    resident_mib: Count | None = None
    oom_events: Count | None = None
    cpu_throttled_seconds: Quantity | None = None
    io_pressure: bool | None = None

    def affected(self) -> set[Metric]:
        affected = set(self.impaired)
        if self.swap_mib or self.oom_events:
            affected.add("memory_mib")
        if self.cpu_throttled_seconds:
            affected.add("cpu_vcpu")
        if self.io_pressure:
            affected.add("disk_mib")
        return affected


class History(Schema):
    interval_basis: bool = Field(default=False, exclude_if=lambda v: not v)
    count: Count = 0
    peak: Quantity = 0
    review_id: Name | None = None


Calibration = dict[str, History]


def _key(job: Job, phase: str, component: str, metric: str) -> str:
    return digest([job.calibration_key, phase, component, metric])


def _prior(history: Calibration, job: Job, key: str) -> History:
    old = history.get(key, History())
    if getattr(job, "staging_mib", 0) and not old.interval_basis:
        # Legacy native peaks lacked separate phase and coverage checks.
        # Keep a pressure hold even when discarding old sizing evidence.
        return History(review_id=old.review_id)
    return old


class Sizing(Schema):
    review_id: Name | None = Field(default=None, exclude_if=lambda s: s is None)
    phase: Name
    component: Name
    metric: Metric
    source: Literal["limit", "fallback", "calibrated", "minimum", "reviewed"]
    count: Count
    peak: Quantity | None
    reserved: Quantity


def rebuild_sizing(
    history: Calibration,
    events: Iterable[tuple[Job, list[Sizing], list[Observation], bool]],
) -> None:
    """Replay one affected key after a change in grade validity. Preserve pressure holds."""
    working: Calibration = {}
    keys: set[str] = set()
    for job, decisions, observations, valid in events:
        for phase, parts in job.requirements.phases.items():
            for component in parts:
                for metric in METRICS:
                    key = _key(job, phase, component.id, metric)
                    if key not in keys:
                        # A pressure event can predate the retained evidence.
                        # Only claims stamped with that hold can revalidate it.
                        keys.add(key)
                        previous = history.get(key)
                        if previous and previous.review_id:
                            working[key] = History(review_id=previous.review_id)
        learn(working, job, observations, valid=valid, decisions=decisions, prior_holds=history)
    for key in keys:
        previous = history.pop(key, None)
        updated = working.get(key)
        if previous and previous.review_id and (not updated or not updated.review_id):
            # The pressure event itself can predate the retained evidence.
            history[key] = History(review_id=previous.review_id)
        elif updated:
            history[key] = updated


def learn(
    history: Calibration,
    job: Job,
    observations: list[Observation],
    *,
    valid: bool,
    policy: Resources | None = None,
    prior_holds: Calibration | None = None,
    decisions: list[Sizing] | None = None,
) -> None:
    """Apply at most one observation per attempt, phase, component and metric."""
    stamps = {
        _key(job, row.phase, row.component, row.metric): row.review_id
        for row in decisions or ()
        if row.review_id
    }
    peaks: dict[str, float] = {}
    impaired: set[str] = set()
    unbounded: set[str] = set()
    sparse: set[str] = set()
    native = bool(getattr(job, "staging_mib", 0))
    for obs in observations:
        if not any(c.id == obs.component for c in job.requirements.phases.get(obs.phase, [])):
            raise Invalid("Unrecognized resource observation")
        for metric in METRICS:
            k = _key(job, obs.phase, obs.component, metric)
            if metric in obs.affected():
                impaired.add(k)
                component = next(
                    c for c in job.requirements.phases[obs.phase] if c.id == obs.component
                )
                if getattr(component.maximum, metric) is None:
                    unbounded.add(k)
            value = getattr(obs.peak, metric)
            if native and (
                obs.eligible is None
                or metric not in obs.eligible
                or not obs.reliable
                or value is None
            ):
                if valid and obs.sample_count is not None:
                    sparse.add(k)
                continue
            if (
                valid
                and obs.reliable
                and value is not None
                and (obs.eligible is None or metric in obs.eligible)
            ):
                peaks[k] = max(peaks.get(k, 0), value)
    if valid and native:
        # A completely absent journal or component is also sparse evidence.
        # A valid grade alone cannot carry forward an old reduction.
        sparse.update(
            _key(job, phase, component.id, metric)
            for phase, parts in job.requirements.phases.items()
            for component in parts
            for metric in METRICS
            if _key(job, phase, component.id, metric) not in peaks
        )
    for k in sparse - impaired:
        old = history.pop(k, None)
        if old and old.review_id:
            history[k] = History(review_id=old.review_id)
    for k in impaired:
        if k in unbounded:
            hold = prior_holds.get(k) if prior_holds else None
            history[k] = History(review_id=(hold.review_id if hold else None) or new_id("pressure"))
        else:
            history.pop(k, None)
    for k, value in peaks.items():
        if k not in impaired and k not in sparse:
            previous = _prior(history, job, k)
            if previous.review_id:
                # A plan can pause and receive approval after submission.
                # A concurrent job dispatched before a new hold cannot clear it.
                if decisions is not None:
                    if stamps.get(k) != previous.review_id:
                        continue
                elif policy is None or previous.review_id not in policy.reviewed_estimates:
                    continue
            history[k] = History(
                count=previous.count + 1,
                interval_basis=native,
                peak=max(previous.peak, value),
                review_id=previous.review_id,
            )


def size(policy: Resources, component: Component, metric: Metric, history: History) -> float | int:
    limit = getattr(component.maximum, metric)
    floor = getattr(component.minimum, metric) or 0
    if history.count >= policy.minimum_completed_runs and not component.dedicated:
        scaled = Decimal(str(history.peak)) * Decimal(str(policy.measurement_factor))
        quantum = Decimal("0.001" if metric == "cpu_vcpu" else "1")
        rounded = scaled.quantize(quantum, rounding=ROUND_CEILING)
        amount: float | int = float(rounded) if metric == "cpu_vcpu" else int(rounded)
        if limit is not None:
            amount = min(amount, limit)
    elif limit is not None:
        amount = limit
    elif history.review_id is not None:
        reviewed = policy.reviewed_estimates.get(history.review_id)
        if reviewed is None or getattr(reviewed, metric) is None:
            raise Invalid(f"review_required/{history.review_id}/{component.id}/{metric}")
        amount = getattr(reviewed, metric)
    elif component.kind in policy.fallbacks:
        amount = getattr(policy.fallbacks[component.kind], metric)
    else:
        raise Invalid(f"No fallback for {component.kind}.{metric}")
    return max(amount, floor)


def demand(
    job: Job, policy: Resources, history: Calibration, *, decisions: list[Sizing] | None = None
) -> Amount:
    """Sum concurrent components, take component-wise maxima over sequential phases."""
    phases = []
    # The canonical wire format sorts mappings. Derive a stable list in either process.
    for phase, parts in sorted(job.requirements.phases.items()):
        items = []
        for component in parts:
            amounts: dict[str, int | float] = {}
            for metric in METRICS:
                stats = _prior(history, job, _key(job, phase, component.id, metric))
                amount = size(policy, component, metric, stats)
                amounts[metric] = amount
                if decisions is not None:
                    source: Literal["limit", "fallback", "calibrated", "minimum", "reviewed"]
                    if getattr(component.minimum, metric) == amount:
                        source = "minimum"
                    elif getattr(component.maximum, metric) == amount:
                        source = "limit"
                    elif stats.count >= policy.minimum_completed_runs and not component.dedicated:
                        source = "calibrated"
                    elif stats.review_id:
                        source = "reviewed"
                    else:
                        source = "fallback"
                    decisions.append(
                        Sizing(
                            phase=phase,
                            component=component.id,
                            metric=metric,
                            source=source,
                            count=stats.count,
                            review_id=stats.review_id,
                            reserved=amount,
                            peak=stats.peak if stats.count else None,
                        )
                    )
            items.append(Amount.model_validate(amounts))
        phases.append(total(items))
    return maximum(phases)


class Reservation(Schema):
    remote: Binding | None = Field(default=None, exclude_if=lambda b: b is None)
    assigned_attempt: Name | None = Field(default=None, exclude_if=lambda v: v is None)
    coordinator_disk_mib: Count | None = Field(default=None, exclude_if=lambda v: v is None)
    worker: Name
    plan: Name
    entry: Count
    job: Name
    incremental: Amount
    fixed: Amount
    locks: list[str]
    streams: int
    context: int
    exclusive: bool
    sizing: list[Sizing]
    capacity: Amount
    headroom: Amount
    measurement_factor: Quantity
    minimum_completed_runs: int
    worker_jobs_at_start: int = 0
    endpoint_streams_at_start: int = 0
    available_before: Amount | None = None
    pressure_before: Pressure | None = Field(default=None, exclude_if=lambda p: p is None)
    worker_profile: Worker | None = None
    reserved_parallelism: int | None = None

    @property
    def instance(self) -> tuple[str, int, str]:
        return self.plan, self.entry, self.worker


def reservation(
    worker: Worker, plan_id: str, job: Job, policy: Resources, history: Calibration
) -> Reservation:
    if "runner_fixed" not in policy.fallbacks:
        raise Invalid("Missing fixed runner estimate")
    req = job.requirements
    decisions: list[Sizing] = []
    additional = demand(job, policy, history, decisions=decisions)
    fixed = Amount.model_validate(policy.fallbacks["runner_fixed"].model_dump())
    if job.staging_mib:
        # Native processes have no shared runner within a plan entry.
        additional = total(
            [additional, fixed, Amount(cpu_vcpu=0, memory_mib=0, disk_mib=job.staging_mib)]
        )
        fixed = zero()
    return Reservation(
        worker=worker.id,
        worker_profile=worker.model_copy(deep=True),
        plan=plan_id,
        entry=job.entry,
        job=job.id,
        incremental=additional,
        fixed=fixed,
        sizing=decisions,
        capacity=Amount.model_validate(worker.capacity.model_dump()),
        headroom=headroom(policy, worker),
        measurement_factor=policy.measurement_factor,
        minimum_completed_runs=policy.minimum_completed_runs,
        locks=req.locks,
        streams=req.streams,
        context=req.context,
        exclusive=req.exclusive,
    )


def verified_claim(worker: Worker, job: Job, policy: Resources, claim: Reservation) -> bool:
    """Recompute all static costs from the reported calibration inputs."""
    history = {
        _key(job, row.phase, row.component, row.metric): History(
            count=row.count,
            peak=row.peak or 0,
            review_id=row.review_id,
            interval_basis=bool(job.staging_mib),
        )
        for row in claim.sizing
    }
    expected = reservation(worker, claim.plan, job, policy, history)
    derived = {
        "available_before",
        "pressure_before",
        "assigned_attempt",
        "worker_jobs_at_start",
        "endpoint_streams_at_start",
        "reserved_parallelism",
        "remote",
        "context",
        "coordinator_disk_mib",
    }
    return (
        claim.remote is not None
        and claim.remote.resource_policy == digest(policy.model_dump())
        and claim.model_dump(exclude=derived) == expected.model_dump(exclude=derived)
        and claim.coordinator_disk_mib == 2 * policy.fallbacks["runner_fixed"].disk_mib
        and claim.worker_jobs_at_start > 0
        and claim.endpoint_streams_at_start >= claim.streams
        and claim.available_before is not None
    )


def reserved(claims: list[Reservation]) -> Amount:
    fixed = {c.instance: c.fixed for c in claims}
    return total([*fixed.values(), *(c.incremental for c in claims)])


def headroom(policy: Resources, worker: Worker) -> Amount:
    h = policy.headroom
    return Amount(
        cpu_vcpu=h.cpu_vcpu,
        memory_mib=h.memory_mib,
        disk_mib=math.ceil(worker.capacity.disk_mib * h.disk_percent / 100),
    )


def remaining(
    worker: Worker,
    policy: Resources,
    held: Amount,
    sample: Sample,
    claims: list[Reservation] | None = None,
) -> Amount:
    """Reserve once per host. Only deduct measured usage overlapping our claims once."""
    h = headroom(policy, worker)
    free = {}
    for k in METRICS:
        overlap = getattr(sample.managed, k)
        if sample.managed_attempts is not None:
            # A recently finished job or a previous attempt must never
            # offset a different reservation in a delayed worker report.
            overlap = min(
                overlap,
                sum(
                    min(
                        getattr(claim.incremental, k),
                        getattr(sample.managed_attempts[claim.assigned_attempt], k),
                    )
                    for claim in claims or []
                    if claim.worker == worker.id
                    and claim.assigned_attempt
                    and claim.assigned_attempt in sample.managed_attempts
                ),
            )
        managed = min(getattr(held, k), getattr(sample.used, k), overlap)
        available = (
            getattr(worker.capacity, k)
            - getattr(h, k)
            - getattr(held, k)
            - getattr(sample.used, k)
            + managed
        )
        free[k] = max(0, round(available, 9))
    return Amount(**free)


def architecture(arch: str) -> str:
    name = arch.lower()
    return {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(name, name)


def compatible_platform(worker: Worker, platform: str) -> bool:
    parts = platform.lower().split("/")
    if len(parts) < 2:
        return False
    return parts[0] == worker.os.lower() and architecture(parts[1]) == architecture(worker.arch)


def incompatible(worker: Worker, job: Job) -> str | None:
    r = job.requirements.worker
    if r.os and r.os != worker.os:
        return "os"
    if r.arch and architecture(r.arch) != architecture(worker.arch):
        return "arch"
    if r.cpu_vendor and r.cpu_vendor.casefold() != (worker.cpu_vendor or "").casefold():
        return "cpu_vendor"
    if not {i.casefold() for i in r.instructions}.issubset(
        i.casefold() for i in worker.instructions
    ):
        return "instructions"
    if not set(r.capabilities).issubset(worker.capabilities):
        return "capabilities"
    return None


def worker_blocker(
    worker: Worker,
    policy: Resources,
    claims: list[Reservation],
    requested: Reservation,
    sample: Sample,
) -> str | None:
    if sample.stale:
        return "telemetry_stale"
    if sample.pressure:
        return "pressure"
    if any(set(requested.locks).intersection(c.locks) for c in claims):
        return "exclusive_resource"
    local = [c for c in claims if c.worker == worker.id]
    free = remaining(worker, policy, reserved(local), sample, local)
    requested.worker_jobs_at_start = len(local) + 1
    requested.endpoint_streams_at_start = requested.streams + sum(
        c.streams for c in claims if c.plan == requested.plan
    )
    requested.available_before = free
    requested.pressure_before = sample.pressure_report
    additional = requested.incremental
    if not any(c.instance == requested.instance for c in local):
        additional = total([additional, requested.fixed])
    for key in METRICS:
        if getattr(additional, key) > getattr(free, key):
            return key
    return None


def endpoint_blocker(
    points: list[dict[str, int]], claims: list[Reservation], job: Job
) -> str | None:
    if claims and (job.requirements.exclusive or any(c.exclusive for c in claims)):
        return "endpoint_exclusive"
    if sum(c.entry == job.entry for c in claims) >= job.parallelism:
        return "entry_parallelism"
    streams = sum(c.streams for c in claims) + job.requirements.streams
    context = max([job.requirements.context, *(c.context for c in claims)])
    if not any(p["parallelism"] >= streams and p["context"] >= context for p in points):
        return "endpoint_capacity"
    return None
