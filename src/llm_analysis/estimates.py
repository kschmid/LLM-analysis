"""Descriptive, read-only ETA ranges. Never use a time limit as a duration estimate."""

import heapq
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .files import CoreError
from .monitoring import elapsed, instant
from .planning import Job, Resolved
from .state import LivePlan, Receipt, StateStore, checked
from .storage import Archive


@dataclass(frozen=True)
class Timing:
    plan: str
    start: float
    end: float
    streams: int = 1
    identity: str | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start


def throughput(completed: list[Timing]) -> float | None:
    """Jobs per busy wall second, merging overlapping successful attempt intervals."""
    if len(completed) < 2:
        return None
    busy = 0.0
    boundary = float("-inf")
    for row in sorted(completed, key=lambda x: x.start):
        busy += max(0.0, row.end - max(boundary, row.start))
        boundary = max(boundary, row.end)
    return len(completed) / busy if busy else None


class Durations:
    def __init__(self) -> None:
        self.samples: dict[tuple[str, int], dict[str, Timing]] = defaultdict(dict)
        self.live: dict[str, dict[str, Timing]] = defaultdict(dict)

    def add(self, spec: Resolved, job: Job, receipt: Receipt) -> None:
        result, active = receipt.result, receipt.active
        claim = active.claim
        eligible = (
            receipt.clock != "uncertain"
            and result.complete
            and result.category
            not in (
                "endpoint_unavailable",
                "benchmark_defect",
                "configuration_error",
                "unknown",
            )
        )
        identity = (
            spec.effective_identity(job, claim.context if claim.reserved_parallelism else None)
            if eligible
            else None
        )
        try:
            a = instant(receipt.started_at).timestamp()
            b = instant(receipt.finished_at).timestamp()
        except (OverflowError, OSError, ValueError):
            return
        if a < b:
            self.live[spec.id][active.id] = Timing(spec.id, a, b, claim.streams, identity)

    def classify(
        self, plan: str, active: LivePlan | None = None
    ) -> dict[tuple[str, int], dict[str, Timing]]:
        """Simultaneous launches are serialized in the journal. Recover actual overlap.

        Include all attempts, even interruptions, in the occupied stream count.
        Only use a finished attempt at its peak concurrency if that concurrency
        covered most of its lifetime. A partly overlapping task is never a solo sample.
        """
        rows = self.live.get(plan, {}).copy()
        if active:
            for p in active.jobs.values():
                attempt = p.active
                if attempt:
                    rows[attempt.id] = Timing(
                        plan,
                        instant(attempt.started_at).timestamp(),
                        float("inf"),
                        attempt.claim.streams,
                    )
        events = sorted(
            (time, opening, name)
            for name, row in rows.items()
            for time, opening in ((row.start, True), (row.end, False))
        )
        groups: dict[tuple[str, int], dict[str, Timing]] = defaultdict(dict)
        running: set[str] = set()
        peak: dict[str, int] = {}
        busy: dict[str, float] = defaultdict(float)
        total = 0
        previous = 0.0
        for time, opening, name in events:
            if time > previous and time != float("inf"):
                for key in running:
                    if total > peak.get(key, 0):
                        peak[key] = total
                        busy[key] = 0.0
                    if total == peak[key]:
                        busy[key] += time - previous
            previous = time
            row = rows[name]
            if opening:
                running.add(name)
                total += row.streams
            else:
                running.remove(name)
                total -= row.streams
                if row.identity and busy[name] > row.duration / 2:
                    groups[row.identity, peak[name]][name] = row
        return groups

    def close(self, plan: str) -> None:
        for key, data in self.classify(plan).items():
            self.samples[key].update(data)
        self.live.pop(plan, None)

    def restore(
        self,
        archive: Archive,
        store: StateStore,
        executor: str,
        plans: dict[str, LivePlan],
        specs: dict[str, Resolved],
    ) -> None:
        """Read committed receipts once, after archive and state verification on startup."""
        # Recovery may have completed an interrupted plan before all its earlier
        # overlapping attempts were visible. Rebuild once from the complete records.
        self.live.clear()
        self.samples.clear()
        for pid, live in plans.items():
            for job in specs[pid].jobs:
                progress = live.jobs[job.id]
                for ref in progress.attempts:
                    self.add(
                        specs[pid],
                        job,
                        checked(
                            store.receipt_path(pid, job.id, ref.id), Receipt, ref.checksum
                        ).reviewed(ref.reassessment),
                    )
        for folder in archive.runs():
            try:
                status = checked(folder / "status.json", LivePlan)
                if status.executor != executor:
                    continue
                spec = checked(folder / "plan.yaml", Resolved, status.spec_sha256)
                for job in spec.jobs:
                    p = status.jobs[job.id]
                    for ref in p.attempts:
                        receipt = checked(
                            folder / "attempts" / f"{ref.id}.json", Receipt, ref.checksum
                        )
                        changes = ref.reassessment or receipt.recheck(
                            folder / "native" / job.id / ref.id
                        )
                        self.add(spec, job, receipt.reviewed(changes))
                self.close(spec.id)
            except (OSError, CoreError, KeyError):
                # If an offline archive was moved after startup validation, omit its estimate.
                continue

    def estimate(self, spec: Resolved, live: LivePlan, stamp: str) -> dict[str, Any]:
        def unknown(reason: str) -> dict[str, Any]:
            return {"remaining_seconds_range": None, "observed_at": stamp, "reason": reason}

        if live.finished_at:
            return unknown("terminal")
        if live.blocked:
            return unknown(live.blocked)
        if live.state != "running":
            return unknown(live.state)
        todo = [job for job in spec.jobs if live.jobs[job.id].state in ("running", "pending")]
        for job in todo:
            p = live.jobs[job.id]
            if p.blocked and p.blocked not in (
                "entry_parallelism",
                "endpoint_exclusive",
                "endpoint_capacity",
            ):
                return unknown("blocked")
            if p.cancel:
                return unknown("cancelling")
        active = [job for job in todo if live.jobs[job.id].active]
        if not active:
            return unknown("no_observed_concurrency")
        if not spec.system.get("deployment"):
            return unknown("undeclared_deployment")
        streams = sum(job.requirements.streams for job in active)
        parallel = len(active)
        if parallel > 1 and (
            len({job.requirements.streams for job in todo}) > 1
            or any(job.requirements.exclusive or job.parallelism < parallel for job in todo)
        ):
            return unknown("changing_concurrency")
        context = (
            None
            if spec.ordered
            else max(
                p["context"] for p in spec.system["operating_points"] if p["parallelism"] >= streams
            )
        )
        low: list[float] = []
        high: list[float] = []
        seen: dict[str, Timing] = {}
        current = self.classify(spec.id, live)
        duration_bounds: dict[str, tuple[float, float]] = {}
        for job in sorted(todo, key=lambda j: live.jobs[j.id].active is None):
            attempt = live.jobs[job.id].active
            if job.requirements.streams != active[0].requirements.streams:
                return unknown("changing_concurrency")
            actual = attempt.claim.context if attempt else context
            identity = spec.effective_identity(job, actual)
            if identity not in duration_bounds:
                key = identity, streams
                matching = {**self.samples.get(key, {}), **current.get(key, {})}
                if len(matching) < 2:
                    return unknown("insufficient_history")
                seen.update(matching)
                durations = [item.duration for item in matching.values()]
                duration_bounds[identity] = (min(durations), max(durations))
            shortest, longest = duration_bounds[identity]
            if attempt:
                seconds = max(0.0, elapsed(attempt.started_at, stamp))
                if seconds >= longest:
                    return unknown("past_observed_range")
                heapq.heappush(low, max(0, shortest - seconds))
                heapq.heappush(high, longest - seconds)
            else:
                heapq.heapreplace(low, low[0] + shortest)
                heapq.heapreplace(high, high[0] + longest)
        recent = [item for item in seen.values() if item.plan == live.id]
        rate = throughput(recent)
        bounds = [max(low), max(high)]
        if rate:
            # Broaden the historical range if observed throughput for this workload
            # implies a slower or faster drain. Partial active jobs are already in flight.
            bounds[0] = (
                min(bounds[0], (len(todo) - parallel) / rate) if len(todo) > parallel else bounds[0]
            )
            bounds[1] = max(bounds[1], len(todo) / rate)
        return {
            "remaining_seconds_range": bounds,
            "reason": None,
            "observed_at": stamp,
            "basis": "matching_task_durations_and_current_throughput"
            if rate
            else "matching_task_durations",
            "samples": len(seen),
            "current_plan_samples": len(recent),
            "jobs_per_busy_second": rate,
            "observed_concurrent_jobs": parallel,
            "endpoint_streams": streams,
            "assumption": "unchanged_concurrency",
        }
