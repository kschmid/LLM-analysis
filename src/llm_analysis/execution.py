"""In-process execution boundary. Scheduling never imports a benchmark framework."""

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from .config import Amount, EndpointProfile, PressurePolicy, Worker
from .files import IntegrityError, Invalid, digest, read_json, write_json
from .generation import Consumption, RequestWindow, request_window
from .monitoring import Activity
from .planning import Job, Protocol
from .pressure import measure, required_missing
from .protocols import Fixtures, Result
from .resources import Observation, Sample, total, zero
from .state import Active, ExecutionTime


@dataclass(frozen=True)
class Work:
    job: Job
    protocol: Protocol
    profile: EndpointProfile = field(repr=False)
    worker: Worker
    active: Active
    attempt_number: int
    native: Path
    activity: Activity = field(default_factory=Activity, compare=False, repr=False)
    # Managed runners must distinguish cancellation of a task on shutdown
    # from a durable immediate stop. Direct callers own their cancellation.
    operator_stop: Callable[[], bool] | None = field(default=None, compare=False, repr=False)

    def request_window(
        self, formatted_tokens: int, consumed: Consumption | None = None
    ) -> RequestWindow:
        claim = self.active.claim
        if not claim.reserved_parallelism:
            raise Invalid("No benchmark window reserved for this measurement")
        window = request_window(
            self.profile,
            self.job.generation,
            formatted_tokens=formatted_tokens,
            parallelism=claim.reserved_parallelism,
            consumed=consumed,
        )
        if window.context != claim.context:
            raise Invalid("Profile no longer matches the reserved context")
        return window


@dataclass(frozen=True)
class Outcome:
    result: Result
    observations: list[Observation] = field(default_factory=list)
    files: dict[str, str] | None = None
    interval: ExecutionTime | None = None


def interrupted(job: Job, protocol: Protocol | None, *, operator: bool) -> Outcome:
    """A stopped worker left no grade or evidence of its last execution phase."""
    if operator:
        return Outcome(Result(grade_validity="ungraded", category="operator_interruption"))
    # In Harbor only a documented eligible pre-agent error allows a retry.
    eligible = protocol is not None and not (
        protocol.prepared and protocol.definition.provider == "harbor"
    )
    return Outcome(
        Result(
            grade_validity="ungraded",
            category="infrastructure_failure",
            reason="scheduler_interrupted",
            retryable=eligible and job.retry_allowed,
        )
    )


Run = Callable[[Work], Awaitable[Outcome]]
Recover = Callable[[Active, Job, Path], Outcome | None]
Usage = Callable[[Worker], Sample]


def local_usage(
    root: Path,
    tracked: Callable[[], Amount] = zero,
    *,
    pressure: PressurePolicy | None = None,
    attributed_cpu: Callable[[], tuple[float, dict[str, float]]] | None = None,
) -> Usage:
    """One local worker. External reservations can report measured, overlapping usage."""

    # The first non-blocking cpu_percent call on a thread has no baseline.
    # Measure a real interval and share it across a burst of issue calls.
    lock = threading.Lock()
    measured_at: float | None = None
    load = 0.0
    shares: dict[str, float] = {}

    def sample(worker: Worker) -> Sample:
        nonlocal measured_at, load, shares
        with lock:
            if measured_at is None or time.monotonic() - measured_at >= 0.25:
                if attributed_cpu:
                    load, shares = attributed_cpu()
                else:
                    load = psutil.cpu_percent(interval=0.1) / 100
                measured_at = time.monotonic()
            busy = load
            cpu = {
                key: Amount(cpu_vcpu=value, memory_mib=0, disk_mib=0)
                for key, value in shares.items()
            }
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage(str(root))
        actual = psutil.cpu_count() or 1
        # A configured ceiling may be smaller than the physical host. Count only
        # enough pressure to reflect physical free resources within that ceiling.
        cap = worker.capacity
        used = Amount(
            cpu_vcpu=max(0.0, cap.cpu_vcpu - actual * (1 - busy)),
            memory_mib=max(0, cap.memory_mib - (mem.available >> 20)),
            disk_mib=max(0, cap.disk_mib - (disk.free >> 20)),
        )
        measured = Amount(
            cpu_vcpu=actual * busy,
            memory_mib=(mem.total - mem.available) >> 20,
            disk_mib=disk.used >> 20,
        )
        report = measure(pressure or PressurePolicy())
        return Sample(
            used=used,
            measured=measured,
            managed=total(cpu.values()) if attributed_cpu else tracked(),
            managed_attempts=cpu if attributed_cpu else None,
            pressure=bool(report.exceeded),
            pressure_report=report,
            stale=required_missing(report),
        )

    return sample


def simulated_usage(_: Worker) -> Sample:
    return Sample(used=zero())


class FixtureRunner:
    """Runs only explicitly declared test fixtures. Never resolves a URL or calls a shell."""

    def __init__(self, fixtures: Fixtures):
        self.items = {(name, t.id): t for name, f in fixtures.benchmarks.items() for t in f.tasks}

    async def __call__(self, work: Work) -> Outcome:
        job = work.job
        source = self.items.get((job.benchmark, job.task))
        if (
            work.protocol.harness != "llm-analysis-fixture"
            or source is None
            or digest(source.model_dump()) != job.task_checksum
        ):
            raise Invalid("Fixture mismatch")
        work.activity.mark("fixture")
        await asyncio.sleep(source.seconds)
        result = source.attempts[min(work.attempt_number, len(source.attempts)) - 1]
        payload = {
            "fixture": True,
            "task": job.task,
            "task_checksum": job.task_checksum,
            "job_id": job.id,
            "attempt_id": work.active.id,
            "result": result.model_dump(),
        }
        write_json(
            work.native / "result.json", {**payload, "sha256": digest(payload)}, replace=False
        )
        return Outcome(result)

    @staticmethod
    def recover(active: Active, job: Job, native: Path) -> Outcome | None:
        """A verdict can reach disk just before the coordinator receives the report."""
        path = native / "result.json"
        if not path.exists():
            return None
        payload = read_json(path)
        checksum = payload.pop("sha256", None)
        if (
            checksum != digest(payload)
            or payload.get("attempt_id") != active.id
            or payload.get("job_id") != job.id
            or payload.get("task") != job.task
            or payload.get("task_checksum") != job.task_checksum
            or payload.get("fixture") is not True
        ):
            raise IntegrityError("Fixture verdict conflicts with the active attempt")
        try:
            return Outcome(Result.model_validate(payload.get("result")))
        except ValueError:
            raise IntegrityError("Unreadable fixture verdict") from None


async def execute(work: Work, runner: Run, *, native: bool) -> Outcome:
    # Native harnesses time the *episode* after setup, never staging or cleanup.
    deadline = asyncio.timeout(None if native else work.job.timeout_seconds)
    try:
        async with deadline:
            return await runner(work)
    except TimeoutError:
        # A timeout inside a runner could be a transport failure. It is not
        # evidence that a published time limit was exhausted.
        if deadline.expired():
            return Outcome(
                Result(grade_validity="ungraded", category="published_limit", reason="task_timeout")
            )
        return Outcome(
            Result(grade_validity="ungraded", category="unknown", reason="runner_timeout")
        )
    except Invalid:
        return Outcome(
            Result(
                grade_validity="ungraded",
                category="configuration_error",
                reason="invalid_runner_input",
            )
        )
