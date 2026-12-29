"""Crash boundaries for a single scheduling writer and its durable records."""

import contextlib
import os
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import Field, ValidationError, model_validator

from .config import Count, Name, Schema, Text, Versioned
from .files import IntegrityError, digest, file_digest, lock, now, read_json, sync_tree, write_json
from .planning import Resolved
from .protocols import SHA, Result
from .provenance import Runtime, runtime
from .resources import Calibration, Observation, Reservation

Terminal = Literal["completed", "cancelled", "incomplete"]
FINISHED = frozenset({"completed", "cancelled", "incomplete"})


class Reuse(Schema):
    reassessment: dict[Text, Name] = Field(default_factory=dict, exclude_if=lambda d: not d)
    identity: SHA | None = None
    run_id: Name
    job_id: Name
    attempt_id: Name
    finished_at: Text
    score: float | None
    grade_validity: Literal["valid", "not_applicable"]
    category: str | None = None


class Active(Versioned):
    id: Name
    started_at: Text
    claim: Reservation
    runtime: Runtime = Field(default_factory=runtime)
    stop: Literal["pause", "cancel"] | None = None


class ExecutionTime(Schema):
    """Worker-clock interval, separate from dispatch and coordinator receipt."""

    started_at: Text
    finished_at: Text

    @model_validator(mode="after")
    def ordered(self):
        from .monitoring import instant

        if instant(self.finished_at) < instant(self.started_at):
            raise ValueError("Execution end precedes start")
        return self


class Receipt(Versioned):
    """Written before changing the attempt's scheduler status."""

    active: Active
    interval: ExecutionTime | None = Field(default=None, exclude_if=lambda s: s is None)
    received_at: Text | None = Field(default=None, exclude_if=lambda s: s is None)
    finished_at: Text
    result: Result
    files: dict[str, SHA]
    observations: list[Observation] = Field(default_factory=list)

    @property
    def started_at(self) -> str:
        return self.interval.started_at if self.interval else self.active.started_at

    @property
    def clock(self) -> str | None:
        remote = self.active.claim.remote
        if not remote:
            return None
        return remote.instance if self.interval else "uncertain"

    @model_validator(mode="after")
    def chronology(self):
        if self.interval and (
            self.received_at is None
            or not self.active.claim.remote
            or self.interval.finished_at != self.finished_at
        ):
            raise ValueError("Invalid worker execution interval")
        return self

    def recheck(self, native: Path) -> dict[str, str]:
        """Retain the original receipt and record any adverse reassessment separately."""
        if "initialization.json" not in self.files or "index.json" not in self.files:
            return {}
        from .bench.termination import legacy_faults

        return {str(k): v for k, v in legacy_faults(native, self.result.score).items()}

    def reviewed(self, rejected: dict[str, str]) -> "Receipt":
        if not rejected or not self.result.complete:
            return self
        updated = self.result.model_copy(
            update={
                "grade_validity": "under_review",
                "score": None,
                "category": "unknown",
                "reason": sorted(rejected.values())[0],
                "retryable": False,
            }
        )
        return self.model_copy(update={"result": updated})


class ReceiptEnvelope(Receipt):
    """JSON wire format since 0.1.2. The digest covers all fields except itself."""

    checksum: SHA = Field(alias="_sha256")


class Completed(Schema):
    reassessment: dict[Text, Name] = Field(default_factory=dict, exclude_if=lambda d: not d)
    staged_bytes: Count | None = Field(default=None, exclude_if=lambda n: n is None)
    grade_validity: Name | None = Field(default=None, exclude_if=lambda s: s is None)
    reason: Name | None = Field(default=None, exclude_if=lambda s: s is None)
    stop_requested: Literal["pause", "cancel"] | None = Field(
        default=None, exclude_if=lambda s: s is None
    )
    worker: Name | None = Field(default=None, exclude_if=lambda s: s is None)
    started_at: Text | None = Field(default=None, exclude_if=lambda s: s is None)
    id: Name
    checksum: SHA
    category: str | None = None
    finished_at: Text
    retry: bool = False

    def verify_summary(self, receipt: Receipt) -> None:
        receipt = receipt.reviewed(self.reassessment)
        if self.category != receipt.result.category or self.finished_at != receipt.finished_at:
            raise IntegrityError("Stored attempt conflicts with its receipt")
        if self.grade_validity is not None and (
            self.grade_validity != receipt.result.grade_validity
            or self.reason != receipt.result.reason
            or self.worker != receipt.active.claim.worker
            or self.started_at != receipt.started_at
            or self.stop_requested != receipt.active.stop
        ):
            raise IntegrityError("Stored attempt summary conflicts with its receipt")


class Progress(Schema):
    state: Literal["pending", "running", "completed", "cancelled", "incomplete"] = "pending"
    blocked: str | None = None
    cancel: bool = False
    active: Active | None = None
    attempts: list[Completed] = Field(default_factory=list)
    reused: Reuse | None = None


EventKind = Literal["successful_run", "verified_restart"]


class Resolution(Schema):
    clock: Name | None = Field(default=None, exclude_if=lambda s: s is None)
    dispatched_at: Text | None = Field(default=None, exclude_if=lambda s: s is None)
    kind: EventKind
    at: Text
    evidence: Name


class Incident(Schema):
    clock: Name | None = Field(default=None, exclude_if=lambda s: s is None)
    received_at: Text | None = Field(default=None, exclude_if=lambda s: s is None)
    endpoint: Name
    at: Text
    resolve_on: list[EventKind]
    resolution: Resolution | None = None

    def precedes(self, event: Resolution) -> bool:
        if self.clock == event.clock and self.clock != "uncertain":
            return self.at < event.at
        # Across hosts, require the later job to have been dispatched after
        # the incident was received. The hosts' wall clocks may disagree.
        return (self.received_at or self.at) < (event.dispatched_at or event.at)


class LivePlan(Versioned):
    incidents: dict[Name, Incident] = Field(default_factory=dict)
    id: Name
    endpoint_id: Name
    executor: Name
    spec_sha256: SHA
    started_at: Text
    intent: Literal["run", "pause", "cancel"] = "run"
    state: Literal[
        "running", "pausing", "paused", "cancelling", "cancelled", "incomplete", "completed"
    ] = "running"
    jobs: dict[Name, Progress]
    finished_at: str | None = None
    blocked: str | None = None


class Snapshot(Versioned):
    grade_policy_checked: bool = Field(default=False, exclude_if=lambda ready: not ready)
    incidents: dict[Name, Incident] = Field(default_factory=dict)
    latest_success: dict[Name, Resolution] = Field(default_factory=dict)
    plans: dict[Name, LivePlan] = Field(default_factory=dict)
    history: Calibration = Field(default_factory=dict)
    generation: Count = 0


T = TypeVar("T", bound=Schema)


def checked(
    path: Path, model: type[T], checksum: str | None = None, *, pending_receipt: bool = False
) -> T:
    data = read_json(path)
    try:
        # Pre-0.1.2 receipts are acceptable with an enclosing snapshot or archive
        # hash. During crash recovery there is no enclosing hash yet.
        if model is Receipt and ("_sha256" in data or pending_receipt):
            embedded = data.pop("_sha256", None)
            if embedded != digest(data):
                raise IntegrityError(f"Receipt checksum mismatch: {path}")
        if checksum is not None and digest(data) != checksum:
            raise IntegrityError(f"Checksum mismatch: {path}")
        return model.model_validate(data)
    except (ValidationError, ValueError, UnicodeError):
        raise IntegrityError(f"Invalid record: {path}") from None


def evidence_files(directory: Path) -> dict[str, str]:
    result = {}
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise IntegrityError(f"Invalid evidence directory: {directory}")
    # Recursive globbing may silently skip unreadable subdirectories.
    pending = [directory]
    while pending:
        parent = pending.pop()
        with os.scandir(parent) as entries:
            for entry in entries:
                path = Path(entry.path)
                mode = entry.stat(follow_symlinks=False).st_mode
                if stat.S_ISDIR(mode):
                    pending.append(path)
                elif stat.S_ISREG(mode):
                    result[path.relative_to(directory).as_posix()] = file_digest(path)
                else:
                    raise IntegrityError(f"Unsafe evidence path: {path}")
    return result


class StateStore:
    """The snapshot is the commit point. Records outside it may be staged work."""

    def __init__(self, path: Path):
        self.path = path
        self.current = path / "current.json"
        self.plans = path / "plans"
        self.owned = False

    @contextlib.contextmanager
    def ownership(self) -> Iterator[None]:
        with lock(self.path / "scheduler.lock"):
            self.owned = True
            try:
                yield
            finally:
                self.owned = False

    def _require_owner(self) -> None:
        if not self.owned:
            raise RuntimeError("scheduler lock required")

    def read(self) -> Snapshot:
        if not self.current.exists():
            if self.plans.exists() or (self.path / "initialized").exists():
                raise IntegrityError("Lost scheduler snapshot, manual reconciliation required")
            return Snapshot()
        payload = read_json(self.current)
        if "snapshot" not in payload or digest(payload["snapshot"]) != payload.get("sha256"):
            raise IntegrityError("Scheduler snapshot checksum mismatch")
        try:
            snapshot = Snapshot.model_validate(payload["snapshot"])
        except ValidationError:
            raise IntegrityError("Invalid scheduler snapshot") from None
        endpoints: set[str] = set()
        for key, plan in snapshot.plans.items():
            if key != plan.id or plan.endpoint_id in endpoints:
                raise IntegrityError("Conflicting ownership in scheduler snapshot")
            endpoints.add(plan.endpoint_id)
        return snapshot

    def save(self, snapshot: Snapshot) -> None:
        self._require_owner()
        snapshot.generation += 1
        data = snapshot.model_dump()
        write_json(self.current, {"snapshot": data, "sha256": digest(data)})
        if not (self.path / "initialized").exists():
            write_json(self.path / "initialized", {"schema_version": 1}, replace=False)

    def publish(
        self, spec: Resolved, reuse: dict[str, Reuse], executor: str, unsupported: dict[str, str]
    ) -> LivePlan:
        self._require_owner()
        folder = self.plans / spec.id
        data = spec.model_dump()
        write_json(folder / "plan.json", data, replace=False)
        jobs = {}
        for job in spec.jobs:
            write_json(folder / "jobs" / job.id / "job.json", job.model_dump(), replace=False)
            source = reuse.get(job.id)
            if source is not None:
                jobs[job.id] = Progress(state="completed", reused=source)
            elif job.id in unsupported:
                jobs[job.id] = Progress(state="incomplete", blocked=unsupported[job.id])
            else:
                jobs[job.id] = Progress()
        return LivePlan(
            id=spec.id,
            endpoint_id=spec.endpoint_id,
            executor=executor,
            spec_sha256=digest(data),
            jobs=jobs,
            started_at=now(),
        )

    def load_plan(self, live: LivePlan, *, reassess: bool = False) -> Resolved:
        folder = self.plans / live.id
        spec = checked(folder / "plan.json", Resolved, live.spec_sha256)
        if (
            spec.id != live.id
            or spec.endpoint_id != live.endpoint_id
            or set(live.jobs) != {job.id for job in spec.jobs}
        ):
            raise IntegrityError("Plan and job snapshot disagree")
        for job in spec.jobs:
            if read_json(folder / "jobs" / job.id / "job.json") != job.model_dump():
                raise IntegrityError("Immutable job record differs from plan")
            progress = live.jobs[job.id]
            if (progress.state == "running") != (progress.active is not None):
                raise IntegrityError("Running job has inconsistent claim")
            if progress.active:
                claim = progress.active.claim
                if claim.job != job.id or claim.plan != spec.id:
                    raise IntegrityError("Job reservation belongs to a different attempt")
            for ref in progress.attempts:
                receipt = self.load_receipt(live.id, job.id, ref.id, ref.checksum)
                ref.verify_summary(receipt)
                if reassess and not ref.reassessment:
                    changes = receipt.recheck(self.native(receipt.active))
                    if changes:
                        ref.reassessment = changes
                        result = receipt.reviewed(changes).result
                        ref.category = result.category
                        ref.grade_validity = result.grade_validity
                        ref.reason = result.reason
                        ref.worker = receipt.active.claim.worker
                        ref.started_at = receipt.started_at
                        ref.stop_requested = receipt.active.stop
        return spec

    def native(self, active: Active) -> Path:
        return self.plans / active.claim.plan / "native" / active.claim.job / active.id

    def receipt_path(self, plan: str, job: str, attempt: str) -> Path:
        return self.plans / plan / "jobs" / job / "attempts" / f"{attempt}.json"

    def record(
        self,
        active: Active,
        result: Result,
        observations: list[Observation],
        *,
        expected: dict[str, str] | None = None,
        interval: ExecutionTime | None = None,
    ) -> Receipt:
        self._require_owner()
        files = evidence_files(self.native(active))
        if expected is not None and files != expected:
            raise IntegrityError("Runner evidence changed before receipt")
        sync_tree(self.native(active))
        at = now()
        receipt = Receipt(
            active=active,
            result=result,
            observations=observations,
            finished_at=interval.finished_at if interval else at,
            files=files,
            received_at=at if interval else None,
            interval=interval,
        )
        write_json(
            self.receipt_path(active.claim.plan, active.claim.job, active.id),
            {**receipt.model_dump(), "_sha256": digest(receipt.model_dump())},
            replace=False,
        )
        return receipt

    def load_receipt(
        self, plan: str, job: str, attempt: str, checksum: str | None = None
    ) -> Receipt:
        receipt = checked(
            self.receipt_path(plan, job, attempt),
            Receipt,
            checksum,
            pending_receipt=checksum is None,
        )
        a = receipt.active
        if (a.claim.plan, a.claim.job, a.id) != (plan, job, attempt):
            raise IntegrityError("Attempt receipt ID mismatch")
        if evidence_files(self.native(a)) != receipt.files:
            raise IntegrityError("Native evidence checksum mismatch")
        return receipt
