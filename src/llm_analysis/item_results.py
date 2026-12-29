"""Stable item and attempt identities across upgrades, retries and reuse."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .files import IntegrityError, canonical
from .item_evidence import (
    Grade,
    inventory_for,
    observed,
    read_index,
    rechecked,
    request_records,
    select_grade,
)
from .planning import Job, Resolved
from .roster import Roster
from .state import LivePlan, Progress, Receipt, checked

Row = dict[str, Any]

IDENTITY = [
    "run_id",
    "endpoint_id",
    "model",
    "model_revision",
    "engine",
    "engine_version",
    "quantization",
    "hardware",
    "job_id",
    "benchmark",
    "revision",
    "task",
    "repetition",
    "identity",
    "reasoning_effort",
    "attempt_id",
]
ATTEMPT_FIELDS = [
    *IDENTITY,
    "status",
    "grade_validity",
    "score",
    "category",
    "reason",
    "retry",
    "started_at",
    "finished_at",
    "worker",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "ttft_seconds",
    "latency_seconds",
    "stop_reason",
    "measurements",
    "evidence",
    "source_run_id",
    "source_job_id",
]
SHARED = [
    *IDENTITY,
    "worker",
    "started_at",
    "finished_at",
    "retry",
    "source_run_id",
    "source_job_id",
]
RESULT_FIELDS = [
    *SHARED,
    "plan_id",
    "attempt_number",
    "clock",
    "timing_scope",
    "record_kind",
    "item_id",
    "fingerprint",
    "metric",
    "status",
    "outcome",
    "grade_validity",
    "score",
    "category",
    "reason",
    "request",
    "evidence",
    "selection",
    "selection_outcome",
    "selection_reason",
    "selected",
    "retry_disagreement",
    "metric_disagreements",
    "attempt_status",
    "attempt_grade_validity",
    "attempt_category",
    "attempt_reason",
    "attempt_evidence",
]


def inventories(
    folder: Path, spec: Resolved, live: LivePlan, files: dict[str, str]
) -> dict[str, Roster]:
    """A later attempt may be the only surviving copy of a pre-roster release."""
    tasks: dict[str, dict[str, str]] = defaultdict(dict)
    sources: dict[str, dict[str, Path]] = defaultdict(dict)
    for job in spec.jobs:
        tasks[job.benchmark][job.task] = job.task_checksum
        for ref in live.jobs[job.id].attempts:
            key = f"native/{job.id}/{ref.id}/initialization.json"
            if checksum := files.get(key):
                sources[job.benchmark][checksum] = folder / key
    return {
        name: inventory_for(
            spec.protocols[name],
            spec.rosters.get(name),
            expected,
            ((path, checksum) for checksum, path in sources[name].items()),
        )
        for name, expected in tasks.items()
    }


def context(row: Row, number: int | None, clock: str | None) -> Row:
    return {
        **{k: row.get(k) for k in SHARED},
        "plan_id": row["run_id"],
        "clock": clock or ("coordinator" if number else None),
        "timing_scope": "attempt" if number else "source" if row["status"] == "reused" else None,
        "attempt_number": number,
        **{
            "attempt_" + k: row.get(k)
            for k in ("status", "grade_validity", "category", "reason", "evidence")
        },
    }


def unscored(
    row: Row, number: int | None, clock: str | None, kind: str, job: Job, final: bool
) -> Row:
    """Measurements and unsplittable historical units do not imply individual grades."""
    measured = row["grade_validity"] == "not_applicable"
    graded = kind == "measurement" and row["grade_validity"] == "valid"
    return {
        **context(row, number, clock),
        "record_kind": kind,
        "item_id": job.task if kind == "measurement" else None,
        "fingerprint": job.task_checksum if kind == "measurement" else None,
        "status": row["status"],
        "outcome": "unknown_unit" if kind == "unknown_unit" else row["status"],
        "grade_validity": row["grade_validity"] if kind == "measurement" else "ungraded",
        "category": row.get("category"),
        "reason": row.get("reason"),
        "evidence": row.get("evidence") or "status.json",
        "score": row.get("score") if graded else None,
        "selection": "complete"
        if graded and final
        else "measured"
        if measured and final
        else "missing",
        "selected": (measured or graded) and final,
    }


def reference(row: Row, expected: dict[str, str]) -> Iterator[Row]:
    for key, sha in (expected or {"": ""}).items():
        yield {
            **context(row, None, None),
            "record_kind": "reference",
            "item_id": key,
            "fingerprint": sha,
            "status": "reused",
            "outcome": "reference",
            "evidence": f"attempts/{row['attempt_id']}.json",
            "selection": "reference",
            "selected": False,
        }


def items(
    folder: Path,
    spec: Resolved,
    job: Job,
    progress: Progress,
    inventory: Roster | None,
    summaries: Iterator[Row],
) -> Iterator[Row]:
    if inventory and inventory.tasks.get(job.task) != job.task_checksum:
        raise IntegrityError("Task differs from prepared inventory")
    expected = (
        dict(sorted(inventory.units.get(job.task, {}).items()))
        if inventory
        else {job.task: job.task_checksum}
    )
    protocol = spec.protocols[job.benchmark]
    framework = protocol.prepared
    per_attempt: list[tuple[Row, dict[str, Grade]]] = []
    verified: dict[str, list[Grade]] = defaultdict(list)
    complete = False
    for seq, ref in enumerate(progress.attempts or [None], 1):
        row = next(summaries, None)
        if not row or row["job_id"] != job.id:
            raise IntegrityError("Missing or misplaced attempt summary")
        if progress.reused:
            if ref or row["status"] != "reused":
                raise IntegrityError("Reuse conflicts with attempts")
            yield from reference(row, expected)
            continue
        if (row.get("attempt_id") or None) != (ref.id if ref else None):
            raise IntegrityError("Attempt summary and receipt disagree")
        receipt = (
            checked(folder / "attempts" / f"{ref.id}.json", Receipt, ref.checksum) if ref else None
        )
        clock = receipt.clock if receipt else None
        number = seq if receipt else None
        if not inventory or not expected:
            kind = "measurement" if not inventory else "unknown_unit"
            yield unscored(row, number, clock, kind, job, seq == len(progress.attempts))
            continue
        index: Row = {}
        calls: dict[int, Row] = {}
        evidence = "status.json"
        missing = progress.blocked or progress.state
        if receipt:
            aid = receipt.active.id
            path = folder / "native" / job.id / aid
            index = read_index(path, receipt, protocol, job.task)
            evidence = (
                (path / "index.json").relative_to(folder).as_posix()
                if index
                else f"attempts/{aid}.json"
            )
            if framework:
                calls = {c["call"]: c for c in request_records(path, receipt) if c.get("call")}
            complete = receipt.result.complete and not (ref and ref.reassessment)
        grades = {
            g.id: rechecked(g, ref.reassessment) if ref else g
            for g in observed(
                inventory,
                receipt,
                index,
                expected,
                framework,
                progress.state,
                missing,
                evidence,
                calls,
            )
        }
        for key, grade in grades.items():
            verified[key].append(grade)
        per_attempt.append((context(row, number, clock), grades))

    # Keep one batch in memory. A later retry can change selection of earlier grades.
    selected = {
        key: select_grade(history, complete, progress.state) for key, history in verified.items()
    }
    for common, grades in per_attempt:
        for key, grade in grades.items():
            chosen = selected[key]
            valid = grade.score is not None
            yield {
                **common,
                "record_kind": "item",
                "item_id": key,
                "fingerprint": grade.fingerprint,
                "metric": grade.metric,
                "status": "graded" if valid else "ungraded",
                "outcome": grade.status,
                "grade_validity": "valid"
                if valid
                else "under_review"
                if grade.status == "under_review"
                else "ungraded",
                "score": grade.score,
                "category": grade.category,
                "reason": grade.reason,
                "request": canonical(grade.request).decode()
                if isinstance(grade.request, list)
                else grade.request,
                "evidence": grade.evidence,
                "selection": chosen.selection,
                "selection_outcome": chosen.status,
                "selection_reason": chosen.reason,
                "selected": valid and grade.attempt_id == chosen.attempt_id,
                "retry_disagreement": chosen.disagreement,
                "metric_disagreements": canonical(chosen.metric_disagreements).decode()
                if chosen.metric_disagreements
                else None,
            }


def project(
    folder: Path, spec: Resolved, live: LivePlan, summaries: Iterable[Row], files: dict[str, str]
) -> Iterator[Row]:
    """Emit the same item table for new runs and the global view of older ones."""
    known = {} if spec.ordered else inventories(folder, spec, live, files)
    rows = iter(summaries)
    for job in spec.jobs:
        yield from items(folder, spec, job, live.jobs[job.id], known.get(job.benchmark), rows)
    if next(rows, None) is not None:
        raise IntegrityError("Unexpected attempt summary")
