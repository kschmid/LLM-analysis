"""Read the actual provider verdict and roster. Do not infer success from process exit."""

from collections import defaultdict
from pathlib import Path

from ..files import IntegrityError, Invalid
from ..item_evidence import (
    Grade,
    inventory_for,
    observed,
    read_index,
    rechecked,
    request_records,
    select_grade,
)
from ..monitoring import instant
from ..planning import Job, Protocol
from ..roster import Roster
from ..state import Receipt
from .model import Json
from .outcomes import Attempt, TrialSet, UnitResult
from .records import Measurement, Selection
from .usage import complete_sum


def native_path(entry: Selection, receipt: Receipt) -> Path:
    assert entry.source and entry.original
    return entry.source.folder / "native" / entry.original.id / receipt.active.id


def roster(record: Measurement, entries: list[Selection], protocol: Protocol) -> Roster:
    sources = (
        (native_path(entry, receipt) / "initialization.json", checksum)
        for entry in entries
        for receipt in reversed(entry.history)
        if (checksum := receipt.files.get("initialization.json"))
    )
    return inventory_for(
        protocol,
        record.run.spec.rosters.get(protocol.definition.benchmark),
        {e.job.task: e.job.task_checksum for e in entries},
        sources,
    )


def trial(entry: Selection, receipt: Receipt, index: Json, framework: bool) -> Attempt:
    assert entry.source
    path = native_path(entry, receipt)
    source = entry.source.id
    calls = request_records(path, receipt) if framework else []
    result = receipt.result
    elapsed = (instant(receipt.finished_at) - instant(receipt.started_at)).total_seconds()
    usage = index.get("usage", {})
    if result.complete and usage and len(calls) != usage.get("calls"):
        raise IntegrityError("Inconsistent inference request count")
    return Attempt(
        id=receipt.active.id,
        source=source,
        evidence=f"{source}/attempts/{receipt.active.id}.json",
        validity=result.grade_validity,
        category=result.category,
        reason=result.reason,
        started_at=receipt.started_at,
        finished_at=receipt.finished_at,
        clock=receipt.clock,
        elapsed_seconds=elapsed if elapsed >= 0 and receipt.clock != "uncertain" else None,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        cached_tokens=result.cached_tokens,
        llm_seconds=(
            complete_sum([c["latency_seconds"] for c in calls])
            if calls
            else None
            if index
            else result.latency_seconds
        ),
        stop_reason=result.stop_reason,
        tool_calls=index.get("aggregation", {}).get("tool_calls"),
        network=index.get("network", {}),
        runtime_dependencies=index.get("runtime_dependencies", {}),
        verifier_resolution=index.get("verifier_resolution"),
        calls=calls,
        faults=usage.get("faults", []),
    )


def conditions(job: Job, protocol: Protocol, record: Measurement) -> Json:
    support = record.run.spec.system
    definition = protocol.definition
    return {
        "revision": definition.revision,
        "timed": definition.timed,
        "task_timed": job.sources.get("timed") == "yes",
        "required_repetitions": definition.required_repetitions,
        "protocol": definition.protocol,
        "harness": protocol.harness,
        "harness_version": protocol.harness_version,
        "scorer": protocol.scorer,
        "environment": protocol.network,
        "artifacts": protocol.artifacts.model_dump(),
        "generation": job.generation.model_dump(),
        "task_timeout_seconds": job.timeout_seconds,
        "request_timeout_seconds": definition.request_timeout_seconds,
        **(
            {
                "request_timeout_policy": definition.request_timeout_policy.model_dump(
                    exclude_none=True
                )
                if definition.request_timeout_policy
                else {"kind": job.sources["request_timeout"]}
            }
            if "request_timeout" in job.sources
            else {}
        ),
        **(
            {"request_timeout_scope": job.sources["request_timeout_scope"]}
            if "request_timeout_scope" in job.sources
            else {}
        ),
        "timeouts": job.timeouts,
        "tool_budget": definition.tool_budget,
        "endpoint_ceiling": support.get("output_ceiling"),
        "supports_effort": support.get("supports_effort"),
        "omitted_output": support.get("omitted_output"),
        "streams": job.requirements.streams,
        "exclusive": job.requirements.exclusive,
    }


def aggregate_fields(raw: Json) -> Json:
    """Native summaries and arbitrary configuration belong only in the archive."""
    data: Json = {
        k: v
        for k, v in raw.items()
        if k
        in (
            "source",
            "denominator",
            "mode",
            "verified_items",
            "report",
            "steps",
            "tool_calls",
            "native_retries",
            "subproblem_pass_rate",
            "subproblems",
        )
        and isinstance(v, (str, float, int))
    }
    metric = raw.get("metric")
    if isinstance(metric, dict):
        data["metric"] = {
            k: v for k, v in metric.items() if k in ("name", "aggregation") and isinstance(v, str)
        }
    elif isinstance(metric, str):
        data["metric"] = metric
    return data


def read_unit(
    record: Measurement, entry: Selection, inventory: Roster, protocol: Protocol
) -> UnitResult:
    job = entry.job
    task = job.task
    if inventory.tasks.get(task) != job.task_checksum:
        raise IntegrityError("Task differs from prepared inventory")
    framework = protocol.prepared
    attempts = []
    expected = inventory.units.get(task, {})
    grades: dict[str, list[Grade]] = defaultdict(list)
    index: Json = {}
    for receipt in entry.history:
        index = read_index(native_path(entry, receipt), receipt, protocol, task)
        attempts.append(trial(entry, receipt, index, framework))
        assert entry.original
        attempt = attempts[-1]
        evidence = (
            f"{attempt.source}/native/{entry.original.id}/{attempt.id}/index.json"
            if index
            else attempt.evidence
        )
        calls = {c["call"]: c for c in attempt.calls if c.get("call")}
        rejected = (
            receipt.recheck(native_path(entry, receipt))
            if framework and (receipt.result.complete or index.get("items"))
            else {}
        )
        if rejected:
            attempt.validity = "under_review"
            attempt.category = "unknown"
            attempt.reason = sorted(rejected.values())[0]
            attempt.faults = sorted(set(attempt.faults) | set(rejected.values()))
        for row in observed(
            inventory,
            receipt,
            index,
            expected,
            framework,
            entry.status.state,
            entry.missing,
            evidence,
            calls,
        ):
            grades[row.id].append(rechecked(row, rejected))
    if not attempts:
        for row in observed(
            inventory,
            None,
            {},
            expected,
            framework,
            entry.status.state,
            entry.missing,
            entry.evidence,
            {},
        ):
            grades[row.id].append(row)
    grade = entry.receipt.result if entry.receipt else None
    complete = bool(grade and grade.complete and attempts and attempts[-1].validity == "valid")
    items = [select_grade(rows, complete, entry.status.state) for rows in grades.values()]
    aggregation = index.get("aggregation", {})
    return UnitResult(
        job_id=job.id,
        benchmark=job.benchmark,
        task=task,
        repetition=job.repetition,
        requested_identity=job.identity,
        conditions=conditions(job, protocol, record),
        reused=bool(entry.status.reused),
        state=entry.status.state,
        missing=entry.missing
        if not grade or not grade.complete
        else None
        if complete
        else attempts[-1].reason,
        attempts=attempts,
        items=items,
        aggregation=aggregate_fields(aggregation),
        native_score=grade.score if grade and framework else None,
        unknown_size=not bool(expected),
    )


def collect(record: Measurement) -> dict[str, TrialSet]:
    if record.run.spec.ordered:
        raise Invalid("Choose an archive of established benchmark jobs")
    by_name: dict[str, list[Selection]] = defaultdict(list)
    for entry in record.jobs:
        by_name[entry.job.benchmark].append(entry)
    results = {}
    for name, entries in by_name.items():
        protocol = record.run.spec.protocols[name]
        inventory = roster(record, entries, protocol)
        results[name] = TrialSet(
            benchmark=name,
            roster=inventory,
            jobs=[read_unit(record, entry, inventory, protocol) for entry in entries],
        )
    return results
