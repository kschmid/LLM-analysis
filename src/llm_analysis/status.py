"""Read-only projections for scripts and the terminal."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .files import IntegrityError, Invalid, file_digest, now
from .monitoring import elapsed, instant
from .planning import Job, Resolved
from .resources import METRICS, headroom, remaining, reserved
from .scheduler import Scheduler
from .state import LivePlan, Progress, Receipt, Snapshot, checked
from .storage import Archive, Manifest


def _paths(folder: Path, job_id: str, attempt_id: str) -> dict[str, Any]:
    root = folder / "native" / job_id / attempt_id
    log = root / "application.log"
    return {
        "evidence": str(root) if root.is_dir() else None,
        "log": str(log) if log.is_file() and not log.is_symlink() else None,
    }


def _history(job: Job, progress: Progress, folder: Path, engine: Scheduler | None) -> list[dict]:
    rows = []
    for attempt in progress.attempts:
        row = attempt.model_dump(exclude={"checksum"}, exclude_none=False)
        if not attempt.grade_validity:
            path = (
                (folder / "jobs" / job.id if engine else folder) / "attempts" / f"{attempt.id}.json"
            )
            receipt = checked(path, Receipt, attempt.checksum)
            row.update(
                worker=receipt.active.claim.worker,
                started_at=receipt.started_at,
                stop_requested=receipt.active.stop,
                grade_validity=receipt.result.grade_validity,
                reason=receipt.result.reason,
            )
        row.setdefault("reason", None)
        row.setdefault("stop_requested", None)
        row.update(_paths(folder, job.id, attempt.id))
        if row["grade_validity"] in ("valid", "not_applicable"):
            row["action"] = "preserved"
        elif attempt.retry:
            row["action"] = "retry"
        elif row["stop_requested"]:
            row["action"] = row["stop_requested"]
        elif progress.state == "cancelled":
            row["action"] = "cancel"
        else:
            row["action"] = "review"
        rows.append(row)
    return rows


def _state(progress: Progress, plan_blocker: str | None = None) -> str:
    if progress.state == "pending" and (progress.blocked or plan_blocker):
        return "blocked"
    return progress.state


def _requires_action(progress: Progress, plan_blocker: str | None = None) -> bool:
    if progress.state == "incomplete":
        return True
    if progress.state not in ("running", "pending"):
        return False
    if plan_blocker:
        return True
    reason = progress.blocked
    if not reason:
        return False
    transient = {
        "entry_parallelism",
        "endpoint_exclusive",
        "endpoint_capacity",
        "placement_changed",
    }
    if reason in transient:
        return False
    # A busy compatible worker may still accept the task after pressure clears.
    return not any(
        part.partition("/")[2] in {*METRICS, "telemetry_stale", "exclusive_resource", "pressure"}
        for part in reason.split(", ")
    )


def _job(
    job: Job,
    progress: Progress,
    stamp: str,
    folder: Path,
    engine: Scheduler | None,
    spec: Resolved,
    plan_blocker: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "job_id": job.id,
        "benchmark": job.benchmark,
        "task": job.task,
        "repetition": job.repetition,
        "parallelism": job.parallelism,
        "requested_parallelism": spec.plan.entries[job.entry].parallelism,
        "request_timeout_kind": job.sources.get("request_timeout"),
        "request_timeout_scope": job.sources.get("request_timeout_scope"),
        "endpoint_exclusive": job.requirements.exclusive,
        "isolation_reason": job.isolation_reason,
        "llm_activity": job.sources.get("llm_activity"),
        "streams_per_job": job.requirements.streams,
        **({"capacity_review": job.capacity_review.summary()} if job.capacity_review else {}),
        "attempts": len(progress.attempts) + bool(progress.active),
        "state": _state(progress, plan_blocker),
        "scheduler_state": progress.state,
        "blocker": (plan_blocker if progress.state == "pending" else None) or progress.blocked,
        "reused_from": progress.reused.run_id if progress.reused else None,
        "retry_count": sum(a.retry for a in progress.attempts),
        "last_category": progress.attempts[-1].category if progress.attempts else None,
    }
    row.update(
        timeout_seconds=job.timeout_seconds or job.timeouts.get("episode"),
        timeouts=job.timeouts,
        request_timeout_seconds=job.timeouts.get("request"),
        action_required=_requires_action(progress, plan_blocker),
        history=_history(job, progress, folder, engine),
    )
    if progress.reused:
        ref = progress.reused
        parent = engine.archive.root if engine else folder.parent
        row.update(
            phase="review" if ref.reassessment else "reused",
            **({"reassessment": ref.reassessment} if ref.reassessment else {}),
            source_job_id=ref.job_id,
            source_attempt_id=ref.attempt_id,
            **_paths(parent / ref.run_id, ref.job_id, ref.attempt_id),
        )
    if progress.active:
        a = progress.active
        files = _paths(folder, job.id, a.id)
        row.update(
            attempt_id=a.id,
            attempt=row["attempts"],
            worker=a.claim.worker,
            elapsed_seconds=max(0.0, elapsed(a.started_at, stamp)),
            started_at=a.started_at,
            last_activity_at=a.started_at,
            last_activity_source="dispatch",
            phase="reconciling" if progress.blocked == "uncertain_ownership" else "execution",
            stop_requested=a.stop,
            stall_confirmed=None,
            **files,
        )
        activity = engine.activity.get(a.id) if engine else None
        if activity:
            row.update(activity.report())
            if progress.blocked == "uncertain_ownership" and not a.claim.remote:
                row["phase"] = "reconciling"
            if a.claim.remote and activity.remote is None:
                # A coordinator has no client counters of its own for this attempt.
                row["client"] = None
            if row.get("request_timeout_seconds") is None:
                row["request_timeout_seconds"] = job.timeouts.get("request")
        if files["log"] and not (activity and activity.remote):
            try:
                modified = min(
                    datetime.fromtimestamp(Path(files["log"]).stat().st_mtime, UTC), instant(stamp)
                )
                if modified > instant(row["last_activity_at"]):
                    row.update(
                        last_activity_at=modified.isoformat().replace("+00:00", "Z"),
                        last_activity_source="application_log",
                    )
            except (OSError, ValueError, OverflowError):
                pass
        row["seconds_since_activity"] = max(0.0, elapsed(row["last_activity_at"], stamp))
    elif progress.attempts:
        last = row["history"][-1]
        row.update(
            attempt_id=last["id"],
            attempt=len(progress.attempts),
            worker=last["worker"],
            phase="retry_pending"
            if progress.state == "pending" and last["retry"]
            else progress.state,
            started_at=last["started_at"],
            finished_at=last["finished_at"],
            last_activity_at=last["finished_at"],
            elapsed_seconds=max(0.0, elapsed(last["started_at"], last["finished_at"]))
            if last["started_at"]
            else None,
            **_paths(folder, job.id, last["id"]),
        )
    if job.capacity_review and not progress.active:
        receipt = None
        if progress.attempts:
            done = progress.attempts[-1]
            path = (folder / "jobs" / job.id if engine else folder) / "attempts" / f"{done.id}.json"
            receipt = checked(path, Receipt, done.checksum)
        elif progress.reused:
            origin = progress.reused
            path = (
                (engine.archive.root if engine else folder.parent)
                / origin.run_id
                / "attempts"
                / (origin.attempt_id + ".json")
            )
            if path.is_file() and not path.is_symlink():
                receipt = checked(path, Receipt)
                if (
                    receipt.active.id != origin.attempt_id
                    or receipt.active.claim.job != origin.job_id
                    or receipt.active.claim.plan != origin.run_id
                ):
                    raise IntegrityError("Wrong reused review receipt")
        if receipt and "capacity_source" in receipt.result.measurements:
            summary = receipt.result.measurements
            row["capacity_review"].update(
                outcome=summary["capacity_source"],
                recheck_reason=summary.get("capacity_recheck_reason"),
            )
    return row


def _incidents(
    live: LivePlan, snapshot: Snapshot, spec: Resolved, target: str | None = None
) -> list[dict]:
    incidents = []
    successes = sorted(
        (p.attempts[-1].finished_at, p.attempts[-1].id)
        for job in spec.jobs
        if spec.uses_endpoint(job)
        if (p := live.jobs[job.id]).state == "completed" and p.attempts
    )
    for job_id, progress in live.jobs.items():
        if target and target != job_id:
            continue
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
                        "job_id": job_id,
                        "category": attempt.category,
                        "observed_at": attempt.finished_at,
                        "status": "resolved" if success else "open",
                        "resolved_at": success[0] if success else None,
                        "resolution_attempt_id": success[1]
                        if success and kind == "successful_run"
                        else None,
                        "resolution": kind,
                        "resolution_evidence": success[1] if success else None,
                        "action_required": not success and progress.state == "incomplete",
                        "include_in_scoring": False,
                        "include_in_reliability": False,
                    }
                )
    return incidents


def _plan(
    live: LivePlan,
    spec: Resolved,
    stamp: str,
    *,
    detail: bool,
    snapshot: Snapshot,
    folder: Path,
    engine: Scheduler | None = None,
) -> dict[str, Any]:
    counts = dict.fromkeys(
        ["pending", "running", "blocked", "completed", "incomplete", "cancelled"], 0
    )
    groups: dict[tuple[str, int], dict[str, Any]] = {}
    items = []
    blocked_jobs = []
    for job in spec.jobs:
        progress = live.jobs[job.id]
        key = _state(progress, live.blocked)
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
            items.append(_job(job, progress, stamp, folder, engine, spec, live.blocked))
        if key in ("blocked", "incomplete"):
            blocked_jobs.append(
                {
                    "job_id": job.id,
                    "state": key,
                    "reason": (live.blocked if key == "blocked" else None) or progress.blocked,
                    "action_required": _requires_action(progress, live.blocked),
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
        "remaining": sum(counts[k] for k in ("running", "pending", "blocked")),
        "blockers": blocked_jobs,
        "action_required": bool(
            live.blocked or any(row["action_required"] for row in blocked_jobs)
        ),
        "retries": sum(a.retry for p in live.jobs.values() for a in p.attempts),
        "incidents": _incidents(live, snapshot, spec),
        "by_repetition": list(groups.values()),
        "eta": engine.durations.estimate(spec, live, stamp)
        if engine
        else {
            "observed_at": stamp,
            "remaining_seconds_range": None,
            "reason": "terminal" if live.finished_at else "insufficient_history",
        },
    }
    if engine:
        info["telemetry"] = engine.monitors.report(live.endpoint_id, stamp)
    if detail:
        info["items"] = items
    return info


def _workers(engine: Scheduler, stamp: str) -> list[dict]:
    info = []
    for worker in engine.workspace.workers.values():
        sample = engine.last_samples.get(worker.id)
        claims = [a.claim for a in engine.running if a.claim.worker == worker.id]
        held = reserved(claims)
        free = (
            remaining(worker, engine.workspace.resources, held, sample, claims) if sample else None
        )
        margin = headroom(engine.workspace.resources, worker)
        stamp_sample = sample.sampled_at if sample else None
        stale = (
            not sample
            or sample.stale
            or not (
                0
                <= elapsed(sample.sampled_at, stamp)
                < (
                    max(5, engine.workspace.remotes[worker.id].poll_seconds * 3)
                    if worker.id in engine.workspace.remotes
                    else 5
                )
            )
        )
        row: dict[str, Any] = {
            "id": worker.id,
            "connection_error": sample.connection_error if sample else None,
            "instance": sample.agent.instance if sample and sample.agent else None,
            "transport": "ssh" if worker.id in engine.workspace.remotes else "local",
            "pressure": sample.pressure if sample and not stale else None,
            "pressure_report": sample.pressure_report.model_dump()
            if sample and sample.pressure_report
            else None,
            "sampled_at": stamp_sample,
            "stale": stale,
            "scope": "worker",
            "source": "fixture" if engine.workspace.fixtures else "worker",
            "unavailable": "awaiting_sample" if not sample else "stale" if stale else None,
        }
        if sample and sample.qualification_errors:
            row["unverified_installations"] = sample.qualification_errors
        if sample and any(sample.absent.values()):
            row["missing_images"] = {k: v for k, v in sample.absent.items() if v}
        for key in METRICS:
            row[key] = {
                "capacity": getattr(worker.capacity, key),
                "headroom": getattr(margin, key),
                "available": None if stale or not free else getattr(free, key),
                "used": None
                if stale or not sample
                else getattr(sample.measured or sample.used, key),
                "charged": None if stale or not sample else getattr(sample.used, key),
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
            "endpoints": [
                {
                    "endpoint_id": key,
                    "plan_id": next(
                        (p.id for p in engine.plans.values() if p.endpoint_id == key), None
                    ),
                    "telemetry": engine.monitors.report(key, stamp),
                }
                for key in engine.workspace.endpoints
            ],
            "workers": _workers(engine, stamp),
            "plans": [
                _plan(
                    p,
                    engine.specs[p.id],
                    stamp,
                    detail=False,
                    snapshot=engine.snapshot,
                    folder=engine.store.plans / p.id,
                    engine=engine,
                )
                for p in engine.plans.values()
            ],
        }
    for live in engine.plans.values():
        if target == live.id:
            return {
                **data,
                **_plan(
                    live,
                    engine.specs[live.id],
                    stamp,
                    detail=True,
                    snapshot=engine.snapshot,
                    folder=engine.store.plans / live.id,
                    engine=engine,
                ),
                "workers": _workers(engine, stamp),
            }
        if target in live.jobs:
            return {
                **data,
                "plan_id": live.id,
                "incidents": _incidents(live, engine.snapshot, engine.specs[live.id], target),
                "endpoint_id": live.endpoint_id,
                "telemetry": engine.monitors.report(live.endpoint_id, stamp),
                "workers": _workers(engine, stamp),
                **_job(
                    engine.jobs[target],
                    live.jobs[target],
                    stamp,
                    engine.store.plans / live.id,
                    engine,
                    engine.specs[live.id],
                    live.blocked,
                ),
            }
    return archived_status(engine.archive, target)


def archived_status(archive: Archive, target: str) -> dict[str, Any]:
    """Inspect transferred evidence without installation settings, endpoint or scheduler."""
    stamp = now()
    data: dict[str, Any] = {"schema_version": 1, "observed_at": stamp}
    unreadable = False
    for folder in archive.runs():
        match = target == folder.name
        if not match and target.startswith("job-"):
            try:
                manifest = checked(folder / "manifest.json", Manifest)
                index = folder / "status.json"
                if manifest.run_id != folder.name or file_digest(index) != manifest.files.get(
                    "status.json"
                ):
                    raise IntegrityError("Archived job index changed")
                match = target in checked(index, LivePlan).jobs
            except (IntegrityError, OSError):
                unreadable = True
                continue
        if match:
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
                        folder=folder,
                    ),
                }
            job = next(item for item in spec.jobs if item.id == target)
            return {
                **data,
                "plan_id": completed.id,
                "endpoint_id": completed.endpoint_id,
                "incidents": _incidents(
                    completed, Snapshot(incidents=archive.incidents()), spec, target
                ),
                **_job(job, completed.jobs[target], stamp, folder, None, spec),
            }
    if unreadable:
        raise IntegrityError("Cannot rule out a job in an unreadable archive")
    raise Invalid(f"Unknown plan or job: {target}")
