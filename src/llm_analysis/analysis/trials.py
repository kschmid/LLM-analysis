"""Read the actual provider verdict and roster. Do not infer success from process exit."""

from collections import defaultdict
from pathlib import Path

from ..bench.models import Locked
from ..files import IntegrityError, Invalid, digest, read_json
from ..monitoring import instant
from ..planning import Job, Protocol
from ..protocols import Result
from ..roster import Roster, from_lock
from ..state import Receipt
from ..storage import accepted_item
from .model import Json
from .outcomes import Attempt, Grade, Item, Status, TrialSet, UnitResult
from .parameters import sampling, settings_for_item
from .records import Measurement, Selection
from .usage import complete_sum


def native_path(entry: Selection, receipt: Receipt) -> Path:
    assert entry.source and entry.original
    return entry.source.folder / "native" / entry.original.id / receipt.active.id


def roster(record: Measurement, entries: list[Selection], protocol: Protocol) -> Roster:
    """Recover earlier rosters from identical locked releases if needed."""
    name = protocol.definition.benchmark
    frozen = record.run.spec.rosters.get(name)
    lock = protocol.network.get("initialization", {}).get("sha256")
    if lock:
        seen = None
        for entry in entries:
            for receipt in reversed(entry.history):
                checksum = receipt.files.get("initialization.json")
                if not checksum or checksum == seen:
                    continue
                path = native_path(entry, receipt) / "initialization.json"
                native = Locked.model_validate(read_json(path))
                if native.sha256 != lock:
                    raise IntegrityError("Framework lock differs from the accepted release")
                original = from_lock(native)
                if frozen and original != frozen:
                    raise IntegrityError("Requested and recorded native rosters disagree")
                frozen = original
                seen = checksum
    if frozen:
        return frozen
    # In pre-roster runs a cancelled EvalScope job may have no sample inventory.
    tasks = {entry.job.task: entry.job.task_checksum for entry in entries}
    if protocol.harness == "llm-analysis-fixture" and protocol.scorer == "recorded-verdict-v1":
        return Roster(
            provider="fixture",
            scale="binary",
            dataset=name,
            aggregation="fallback",
            primary="binary",
            tasks=tasks,
            units={t: {t: digest([name, protocol.definition.revision, t])} for t in tasks},
        )
    return Roster(
        provider="unknown",
        aggregation="unknown",
        tasks=tasks,
        known=False,
        units={}
        if protocol.harness == "evalscope"
        else {task: {task: sha} for task, sha in tasks.items()},
    )


def trial(entry: Selection, receipt: Receipt, index: Json) -> Attempt:
    assert entry.source
    path = native_path(entry, receipt)
    source = entry.source.id
    calls: list[Json] = []
    for number, file in enumerate(sorted((path / "requests").glob("*.json")), 1):
        wire = read_json(file)
        if wire.get("call") != number and receipt.result.complete:
            raise IntegrityError("Noncontiguous inference evidence")
        calls.append(
            {
                key: wire.get(key)
                for key in (
                    "at",
                    "call",
                    "window",
                    "omission_policy",
                    "count_source",
                    "status",
                    "effective_effort",
                    "reasoning_effort",
                    "termination",
                    "limit_sources",
                    "timeout_seconds",
                    "elapsed_seconds",
                    "latency_seconds",
                    "input_tokens",
                    "output_tokens",
                    "cached_tokens",
                    "ttft_seconds",
                    "faults",
                )
            }
        )
        calls[-1]["sampling"] = sampling(wire)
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
        "timeouts": job.timeouts,
        "tool_budget": definition.tool_budget,
        "endpoint_ceiling": support.get("output_ceiling"),
        "supports_effort": support.get("supports_effort"),
        "omitted_output": support.get("omitted_output"),
        "streams": job.requirements.streams,
        "exclusive": job.requirements.exclusive,
    }


def classify(
    code: float | None, grade: Result | None, entry: Selection, category: str | None
) -> Status:
    if code is not None:
        if code == 1:
            return "correct"
        if code == 0:
            return "counted_failure" if category == "published_limit" else "incorrect"
        return "partial_credit" if 0 < code < 1 else "native_grade"
    if grade and grade.grade_validity == "under_review":
        return "under_review"
    if entry.status.state == "cancelled":
        return "cancelled"
    if entry.status.state in ("pending", "running"):
        return "pending"
    return "excluded_error"


def attribution(
    native: Json, calls: dict[int, Json], grade: Result | None, code: float | None, single: bool
) -> tuple[str | None, str | None]:
    """A limit on one response is not a failure of every item in the batch."""
    if code is None or grade is None:
        return (grade.category if grade else None, grade.reason if grade else None)
    if (
        single
        and grade.complete
        and (native.get("failure") or grade.reason == "native_agent_limit")
    ):
        return grade.category, native.get("failure") or grade.reason
    numbers = native.get("request", list(calls) if single else [])
    if not isinstance(numbers, list):
        numbers = [numbers]
    linked = [calls.get(n, {}) for n in numbers if type(n) is int]
    if linked and code == 0:
        final = linked[-1]
        window = final.get("window") or {}
        binding = final.get("limit_sources") or window.get("binding", [])
        if (
            final.get("termination") == "length"
            and window.get("allowance") is not None
            and (
                final.get("output_tokens") == window["allowance"]
                and set(binding).intersection({"per_response", "task", "episode"})
            )
        ):
            return "published_limit", "published_generation_limit"
        if any(c.get("termination") == "published_limit" for c in linked):
            return "published_limit", "native_published_limit"
    if single and grade.complete and (not linked or grade.reason != "native_published_limit"):
        return grade.category, grade.reason
    return None, None


def evidence_metrics(native: Json, inventory: Roster) -> Json:
    """Only accepted numeric auxiliary grades may leave the framework evidence."""
    values = native.get("metrics") or {}
    fields = {inventory.primary}
    if inventory.dataset == "measure_bench":
        fields.update(("number_acc", "unit_acc", "acc"))
    if inventory.dataset == "loca_bench_256k":
        fields.add("steps")
    # SciCode verifies an exact list of generated subproblem IDs and their grades.
    science = inventory.dataset == "scicode_verified"
    metrics = {
        k: v for k, v in values.items() if (science or k in fields) and type(v) in (float, int)
    }
    data: Json = {"metrics": metrics} if metrics else {}
    for key in ("failure", "subset", "index", "evidence", "grade_validity"):
        if isinstance(native.get(key), str):
            data[key] = native[key]
    return data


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


def observe_grades(
    entry: Selection,
    inventory: Roster,
    receipt: Receipt | None,
    attempt: Attempt | None,
    index: Json,
    expected: dict[str, str],
    framework: bool,
) -> list[Grade]:
    result = receipt.result if receipt else None
    aggregation = index.get("aggregation", {})
    entries = {v["id"]: v for v in index.get("items", [])}
    if len(entries) != len(index.get("items", [])) or entries.keys() - expected.keys():
        raise IntegrityError("Ambiguous native item attribution")
    if framework and result and result.complete:
        if not index or not expected or entries.keys() != expected.keys():
            raise IntegrityError("Incomplete official results")
        if (
            Result.model_validate(index["result"]) != result
            or aggregation.get("source") != inventory.provider
        ):
            raise IntegrityError("Framework and committed verdict disagree")
    calls = {c["call"]: c for c in attempt.calls if c.get("call")} if attempt else {}
    evidence = entry.evidence
    if attempt and receipt:
        assert entry.original
        evidence = (
            f"{attempt.source}/native/{entry.original.id}/{attempt.id}/index.json"
            if index
            else attempt.evidence
        )
    observations = []
    for key, fingerprint in expected.items():
        native = entries.get(key, {})
        if native.get("fingerprint", fingerprint) != fingerprint:
            raise IntegrityError("Sample differs from frozen inventory")
        score = None
        if result:
            if framework:
                if native and accepted_item(result, index, native):
                    score = native.get("score")
                    if type(score) not in (int, float):
                        raise IntegrityError("Verified item has no numeric score")
            else:
                score = result.score
        category, reason = attribution(native, calls, result, score, len(expected) == 1)
        status = classify(score, result, entry, category)
        if score is not None and inventory.scale == "native":
            status = "native_grade"
        if (
            score is not None
            and inventory.provider == "harbor"
            and (
                (inventory.scale == "binary" and score not in (0, 1))
                or (inventory.scale == "fraction" and not 0 <= score <= 1)
            )
        ):
            status = "native_grade"
        if score is None:
            reason = reason or entry.missing
        elif status == "counted_failure":
            reason = reason or category
        # Missing EvalScope items have no verified link to the other calls
        # of an interrupted batch. Harbor calls cover a single task episode.
        environment = {}
        attributed = not framework or (
            (inventory.provider == "harbor" and len(expected) == 1)
            or native.get("request") is not None
        )
        if attributed:
            if framework and attempt:
                environment = {
                    "network": attempt.network,
                    "runtime_dependencies": attempt.runtime_dependencies,
                }
                if attempt.verifier_resolution:
                    environment["verifier_resolution"] = {
                        k: v for k, v in attempt.verifier_resolution.items() if k != "report_sha256"
                    }
            environment.update(
                settings_for_item(
                    calls,
                    native.get("request"),
                    aggregation,
                    inventory,
                    receipt.active.claim.context if receipt else None,
                )
            )
        observations.append(
            Grade(
                id=key,
                fingerprint=fingerprint,
                status=status,
                metric=native.get("metric") or inventory.primary,
                score=score,
                category=category,
                reason=reason,
                evidence=evidence,
                request=native.get("request"),
                native=evidence_metrics(native, inventory),
                attempt_id=attempt.id if attempt else None,
                conditions=environment,
            )
        )
    return observations


def select_grade(rows: list[Grade], complete: bool) -> Item:
    """Apply one provider result or preserve each verified item across incomplete tries."""
    verified = [row for row in rows if row.score is not None]
    last = rows[-1]
    if not verified:
        return Item(**last.model_dump(), selection="missing")
    changed = len({(r.score, r.status, r.metric, digest(r.conditions)) for r in verified}) > 1
    if changed and not complete:
        disputed = last.model_dump()
        disputed.update(
            status="under_review",
            score=None,
            reason="conflicting_retry_grades",
            conditions={},
            category="unknown",
            native={},
            request=None,
            attempt_id=None,
        )
        return Item(**disputed, selection="unresolved", disagreement=True, other_grades=verified)
    winner = last if complete else verified[0]
    return Item(
        **winner.model_dump(),
        selection="complete" if complete else "first_verified",
        other_grades=[g for g in verified if g is not winner],
        disagreement=changed,
    )


def read_unit(
    record: Measurement, entry: Selection, inventory: Roster, protocol: Protocol
) -> UnitResult:
    job = entry.job
    task = job.task
    if inventory.tasks.get(task) != job.task_checksum:
        raise IntegrityError("Task differs from prepared inventory")
    framework = protocol.harness in ("harbor", "evalscope")
    attempts = []
    expected = inventory.units.get(task, {})
    grades: dict[str, list[Grade]] = defaultdict(list)
    index: Json = {}
    for receipt in entry.history:
        index = {}
        if framework and "index.json" in receipt.files:
            index = read_json(native_path(entry, receipt) / "index.json")
            ready = protocol.network["initialization"]["sha256"]
            if (
                index.get("schema_version") != 1
                or index.get("manifest_sha256") != ready
                or index.get("unit") != task
                or index.get("framework") != protocol.harness
            ):
                raise IntegrityError("Native result identity mismatch")
        attempts.append(trial(entry, receipt, index))
        for row in observe_grades(
            entry, inventory, receipt, attempts[-1], index, expected, framework
        ):
            grades[row.id].append(row)
    if not attempts:
        for row in observe_grades(entry, inventory, None, None, {}, expected, framework):
            grades[row.id].append(row)
    grade = entry.receipt.result if entry.receipt else None
    items = [select_grade(rows, bool(grade and grade.complete)) for rows in grades.values()]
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
        missing=entry.missing if not grade or not grade.complete else None,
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
