"""Map captured item evidence to outcomes shared by the archive and offline reports."""

import hashlib
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from .bench.models import Locked
from .config import Name, Schema, Text
from .files import IntegrityError, Invalid, digest, loads
from .planning import Protocol
from .protocols import SHA, Result
from .request_parameters import sampling, settings_for_item
from .roster import Roster, from_lock, in_scale
from .state import Receipt

Json = dict[str, Any]


Status = Literal[
    "correct",
    "incorrect",
    "counted_failure",
    "excluded_error",
    "pending",
    "cancelled",
    "under_review",
    "partial_credit",
    "native_grade",
]
GRADED = {"correct", "incorrect", "counted_failure", "partial_credit", "native_grade"}
BINARY = {"correct", "incorrect", "counted_failure"}


class Grade(Schema):
    attempt_id: Name | None
    conditions: Json
    id: Text
    fingerprint: SHA
    metric: Text | None
    status: Status
    score: float | None
    reason: Text | None = None
    category: Name | None = None
    evidence: Text
    request: int | str | list[int] | None = None
    native: Json = Field(default_factory=dict)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.status in GRADED) != (self.score is not None):
            raise ValueError("Grades require an available score")
        if self.status == "correct" and self.score != 1:
            raise ValueError("Incorrect success credit")
        if self.status in ("incorrect", "counted_failure") and self.score != 0:
            raise ValueError("Incorrect zero credit")
        if self.status == "partial_credit" and not (self.score is not None and 0 < self.score < 1):
            raise ValueError("Invalid partial credit")
        return self


class Item(Grade):
    selection: Literal["complete", "first_verified", "unresolved", "missing"]
    other_grades: list[Grade] = Field(default_factory=list)
    disagreement: bool = False
    metric_disagreements: list[str] = Field(default_factory=list, exclude_if=lambda x: not x)


def accepted_item(grade: Result, index: dict, entry: dict) -> bool:
    """One validity rule for the normalized CSV and offline benchmark analysis."""
    return grade.complete or (
        entry.get("grade_validity") == "valid"
        and index.get("aggregation", {}).get("mode") == "missing"
        and (
            index["aggregation"].get("verified_items") is True
            or grade.reason in ("missing_official_report", None)
        )
        and not index.get("validation")
    )


def classify(code: float | None, grade: Result | None, state: str, category: str | None) -> Status:
    if code is not None:
        if code == 1:
            return "correct"
        if code == 0:
            return "counted_failure" if category == "published_limit" else "incorrect"
        return "partial_credit" if 0 < code < 1 else "native_grade"
    if grade and grade.grade_validity == "under_review":
        return "under_review"
    if state == "cancelled":
        return "cancelled"
    if state in ("pending", "running"):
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


def request_records(path: Path, receipt: Receipt) -> list[Json]:
    """Normalize the linked request journal without copying answers or prompts."""
    calls: list[Json] = []
    files = sorted(
        name
        for name in receipt.files
        if Path(name).parent == Path("requests") and name.endswith(".json")
    )
    for number, name in enumerate(files, 1):
        wire = captured(path / name, receipt.files[name])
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
        if wire.get("relay_rejection"):
            calls[-1]["relay_rejection"] = wire["relay_rejection"]
            calls[-1]["client_status"] = wire["client_status"]
        if wire.get("timeout_policy"):
            calls[-1]["timeout_policy"] = wire["timeout_policy"]
        if wire.get("timeout_scope"):
            calls[-1]["timeout_scope"] = wire["timeout_scope"]
        calls[-1]["sampling"] = sampling(wire)
    return calls


def observed(
    inventory: Roster,
    receipt: Receipt | None,
    index: Json,
    expected: dict[str, str],
    framework: bool,
    state: str,
    missing: str | None,
    evidence: str,
    calls: dict[int, Json],
) -> Iterator[Grade]:
    """One result for each requested item, even if its attempt never yielded a grade."""
    result = receipt.result if receipt else None
    if receipt and result:
        # A later cancellation changes final coverage, never the state of a prior attempt.
        state = (
            "cancelled"
            if receipt.active.stop == "cancel" and result.category == "operator_interruption"
            else "incomplete"
        )
        missing = result.reason or result.category or result.grade_validity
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
        status = classify(score, result, state, category)
        if (
            native.get("grade_validity") == "under_review"
            and native.get("review_reason") == "request_deadline_mismatch"
            and score is None
        ):
            status, category, reason = "under_review", "unknown", native["review_reason"]
        if score is not None and inventory.scale == "native":
            status = "native_grade"
        if (
            score is not None
            and inventory.provider == "harbor"
            and not in_scale(inventory.scale, score)
        ):
            status = "native_grade"
        if score is None:
            reason = reason or missing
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
            if framework and receipt:
                environment = {
                    "network": index.get("network", {}),
                    "runtime_dependencies": index.get("runtime_dependencies", {}),
                }
                if resolution := index.get("verifier_resolution"):
                    environment["verifier_resolution"] = {
                        k: v for k, v in resolution.items() if k != "report_sha256"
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
        yield (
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
                native={}
                if status == "under_review" and native.get("review_reason")
                else evidence_metrics(native, inventory),
                attempt_id=receipt.active.id if receipt else None,
                conditions=environment,
            )
        )


def rechecked(row: Grade, rejected: dict[str, str]) -> Grade:
    if not rejected or row.score is None:
        return row
    refs = row.request if isinstance(row.request, list) else [row.request]
    if (
        "0" not in rejected
        and refs
        and all(type(n) is int and str(n) not in rejected for n in refs)
    ):
        return row
    reason = next(
        (rejected[str(n)] for n in refs if str(n) in rejected), sorted(rejected.values())[0]
    )
    return row.model_copy(
        update={
            "score": None,
            "status": "under_review",
            "reason": reason,
            "category": "unknown",
            "native": {},
        }
    )


def select_grade(rows: list[Grade], complete: bool, state: str) -> Item:
    """Apply one provider result or preserve each verified item across incomplete tries."""
    verified = [row for row in rows if row.score is not None]
    last = rows[-1]
    if not verified:
        final = last.model_dump()
        if state == "cancelled" and last.status != "under_review":
            final["status"] = "cancelled"
        return Item(**final, selection="missing")
    changed = len({(r.score, r.status, r.metric, digest(r.conditions)) for r in verified}) > 1
    metrics = [r.native.get("metrics", {}) for r in verified]
    differences = sorted(
        key
        for key in {k for values in metrics for k in values}
        if len({values.get(key) for values in metrics}) > 1
    )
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
        return Item(
            **disputed,
            selection="unresolved",
            disagreement=True,
            other_grades=verified,
            metric_disagreements=differences,
        )
    winner = last if complete else verified[0]
    return Item(
        **winner.model_dump(),
        selection="complete" if complete else "first_verified",
        other_grades=[g for g in verified if g is not winner],
        disagreement=changed or bool(differences),
        metric_disagreements=differences,
    )


def captured(path: Path, checksum: str) -> Json:
    """Bind the actual evidence used for attribution to its committed bytes."""
    try:
        data = path.read_bytes()
        if path.is_symlink() or hashlib.sha256(data).hexdigest() != checksum:
            raise IntegrityError("Item evidence changed during reading")
        raw = loads(data)
        if not isinstance(raw, dict):
            raise IntegrityError("Invalid item evidence")
        return raw
    except (OSError, Invalid):
        raise IntegrityError("Unreadable item evidence") from None


def read_index(path: Path, receipt: Receipt, protocol: Protocol, task: str) -> Json:
    if not protocol.prepared or "index.json" not in receipt.files:
        return {}
    index = captured(path / "index.json", receipt.files["index.json"])
    if (
        index.get("schema_version") != 1
        or index.get("manifest_sha256") != protocol.network["initialization"]["sha256"]
        or index.get("unit") != task
        or index.get("framework") != protocol.harness
    ):
        raise IntegrityError("Native result identity mismatch")
    return index


def inventory_for(
    protocol: Protocol,
    frozen: Roster | None,
    tasks: dict[str, str],
    sources: Iterable[tuple[Path, str]],
) -> Roster:
    """Use a frozen roster or recover an older one from the identical sealed release."""
    name = protocol.definition.benchmark
    lock = protocol.network.get("initialization", {}).get("sha256")
    if lock:
        seen: set[str] = set()
        for path, checksum in sources:
            if checksum in seen:
                continue
            native = Locked.model_validate(captured(path, checksum))
            if native.sha256 != lock:
                raise IntegrityError("Framework lock differs from the accepted release")
            original = from_lock(native)
            if frozen and original != frozen:
                raise IntegrityError("Requested and recorded native rosters disagree")
            frozen = original
            seen.add(checksum)
    if frozen:
        return frozen
    # In pre-roster runs a cancelled EvalScope job may have no sample inventory.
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
        if protocol.prepared and protocol.harness == "evalscope"
        else {task: {task: sha} for task, sha in tasks.items()},
    )
