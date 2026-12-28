"""Read-only projections for scripts and the terminal."""

from datetime import datetime
from typing import Any

from .files import Invalid, now, read_json
from .planning import Job, Resolved
from .resources import METRICS, remaining, reserved
from .scheduler import Scheduler
from .state import LivePlan, Progress, Snapshot, checked
from .storage import Archive


def _job(job: Job, progress: Progress, stamp: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "job_id": job.id,
        "benchmark": job.benchmark,
        "task": job.task,
        "repetition": job.repetition,
        "parallelism": job.parallelism,
        "endpoint_exclusive": job.requirements.exclusive,
        "isolation_reason": job.isolation_reason,
        "llm_activity": job.sources.get("llm_activity"),
        "streams_per_job": job.requirements.streams,
        "attempts": len(progress.attempts) + bool(progress.active),
        "state": progress.state,
        "blocker": progress.blocked,
        "reused_from": progress.reused.run_id if progress.reused else None,
        "retry_count": sum(a.retry for a in progress.attempts),
        "last_category": progress.attempts[-1].category if progress.attempts else None,
    }
    if progress.active:
        a = progress.active
        elapsed = (
            datetime.fromisoformat(stamp) - datetime.fromisoformat(a.started_at)
        ).total_seconds()
        row.update(
            attempt_id=a.id,
            worker=a.claim.worker,
            elapsed_seconds=max(0.0, elapsed),
            started_at=a.started_at,
            last_activity_at=a.started_at,
            phase="execution",
            timeout_seconds=job.timeout_seconds,
            stop_requested=a.stop,
        )
    return row


def _plan(
    live: LivePlan, spec: Resolved, stamp: str, *, detail: bool, snapshot: Snapshot
) -> dict[str, Any]:
    counts = dict.fromkeys(
        ["pending", "running", "blocked", "completed", "incomplete", "cancelled"], 0
    )
    incidents = []
    groups: dict[tuple[str, int], dict[str, Any]] = {}
    successes = sorted(
        (p.attempts[-1].finished_at, p.attempts[-1].id)
        for p in live.jobs.values()
        if p.state == "completed" and p.attempts
    )
    items = []
    for job in spec.jobs:
        progress = live.jobs[job.id]
        key = "blocked" if progress.blocked and progress.state == "pending" else progress.state
        counts[key] += 1
        group = groups.setdefault(
            (job.benchmark, job.repetition),
            {
                "benchmark": job.benchmark,
                "repetition": job.repetition,
                "total": 0,
                **dict.fromkeys(counts, 0),
            },
        )
        group["total"] += 1
        group[key] += 1
        if detail or progress.active:
            items.append(_job(job, progress, stamp))
        for attempt in progress.attempts:
            if attempt.category == "endpoint_unavailable":
                observed = snapshot.incidents.get(attempt.id) or live.incidents.get(attempt.id)
                success = next((s for s in successes if s[0] > attempt.finished_at), None)
                kind = "successful_run" if success else None
                if observed:
                    event = observed.resolution
                    success = (event.at, event.evidence) if event else None
                    kind = event.kind if event else None
                incidents.append(
                    {
                        "attempt_id": attempt.id,
                        "job_id": job.id,
                        "category": attempt.category,
                        "observed_at": attempt.finished_at,
                        "status": "resolved" if success else "open",
                        "resolved_at": success[0] if success else None,
                        "resolution_attempt_id": success[1]
                        if success and kind == "successful_run"
                        else None,
                        "resolution": kind,
                        "resolution_evidence": success[1] if success else None,
                        "include_in_scoring": False,
                        "include_in_reliability": False,
                    }
                )
    active = [j for j in items if j["state"] == "running"]
    info: dict[str, Any] = {
        "plan_id": live.id,
        "endpoint_id": live.endpoint_id,
        "state": live.state,
        "started_at": live.started_at,
        "finished_at": live.finished_at,
        "blocker": live.blocked,
        "jobs": {"total": len(live.jobs), **counts},
        "reused": sum(j.reused is not None for j in live.jobs.values()),
        "active_jobs": active,
        "incidents": incidents,
        "by_repetition": list(groups.values()),
        "eta": {
            "remaining_seconds_range": None,
            "reason": "terminal" if live.finished_at else "insufficient_history",
        },
    }
    if detail:
        info["items"] = items
    return info


def _workers(engine: Scheduler) -> list[dict]:
    samples = engine.samples()
    info = []
    for worker in engine.workspace.workers.values():
        sample = samples[worker.id]
        held = reserved([a.claim for a in engine.running if a.claim.worker == worker.id])
        free = remaining(worker, engine.workspace.resources, held, sample)
        row: dict[str, Any] = {"id": worker.id, "pressure": sample.pressure, "stale": sample.stale}
        if sample.qualification_errors:
            row["unverified_installations"] = sample.qualification_errors
        if any(sample.absent.values()):
            row["missing_images"] = {k: v for k, v in sample.absent.items() if v}
        for key in METRICS:
            row[key] = {
                "available": None if sample.stale else getattr(free, key),
                "used": None if sample.stale else getattr(sample.used, key),
                "reserved": getattr(held, key),
            }
        info.append(row)
    return info


def status(engine: Scheduler, target: str | None = None) -> dict[str, Any]:
    stamp = now()
    data: dict[str, Any] = {"schema_version": 1, "observed_at": stamp}
    if target is None:
        return {
            **data,
            "draining": engine.draining,
            "workers": _workers(engine),
            "plans": [
                _plan(p, engine.specs[p.id], stamp, detail=False, snapshot=engine.snapshot)
                for p in engine.plans.values()
            ],
        }
    for live in engine.plans.values():
        if target == live.id:
            return {
                **data,
                **_plan(live, engine.specs[live.id], stamp, detail=True, snapshot=engine.snapshot),
                "workers": _workers(engine),
            }
        if target in live.jobs:
            return {
                **data,
                "plan_id": live.id,
                **_job(engine.jobs[target], live.jobs[target], stamp),
            }
    return archived_status(engine.archive, target)


def archived_status(archive: Archive, target: str) -> dict[str, Any]:
    """Inspect transferred evidence without installation settings, endpoint or scheduler."""
    stamp = now()
    data: dict[str, Any] = {"schema_version": 1, "observed_at": stamp}
    for folder in archive.runs():
        if target == folder.name or (
            target.startswith("job-")
            and target in read_json(folder / "status.json").get("jobs", {})
        ):
            archive.verify(folder.name)
            completed = checked(folder / "status.json", LivePlan)
            spec = checked(folder / "plan.yaml", Resolved, completed.spec_sha256)
            if completed.id == target:
                return {
                    **data,
                    **_plan(
                        completed,
                        spec,
                        stamp,
                        detail=True,
                        snapshot=Snapshot(incidents=archive.incidents()),
                    ),
                }
            job = next(item for item in spec.jobs if item.id == target)
            return {**data, "plan_id": completed.id, **_job(job, completed.jobs[target], stamp)}
    raise Invalid(f"Unknown plan or job: {target}")
