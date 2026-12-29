"""A cross-run selection is descriptive. Scores still belong to individual reports."""

import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from typing import Literal, Self

from pydantic import Field, model_validator

from ..config import Count, Positive, Scalar, Schema, Text, Versioned
from ..files import Invalid, canonical, digest
from ..protocols import SHA
from .outcomes import Counts

Fields = dict[str, Scalar | None]


class Row(Schema):
    run_id: Text
    unit: Literal["base_case", "benchmark_item", "unresolved_job", "historical_record"]
    source_id: Text | None
    observation_id: SHA | None
    evidence: Text
    status: Text
    reason: Text | None
    observed_at: Text | None
    reused: bool | None
    dimensions: Fields
    measurements: Fields

    def fields(self) -> Fields:
        return {
            **self.dimensions,
            **self.measurements,
            "run_id": self.run_id,
            "unit": self.unit,
            "source_id": self.source_id,
            "status": self.status,
            "reason": self.reason,
            "observed_at": self.observed_at,
            "reused": self.reused,
            "observation_id": self.observation_id,
            "evidence": self.evidence,
        }


class Input(Schema):
    kind: Literal["base", "benchmark", "historical"]
    checksum: SHA
    dependencies: dict[Text, SHA] = Field(default_factory=dict)
    report_id: SHA | None = None
    historical_format: Text | None = None
    rows: Count
    matched: Count


class SectionScore(Schema):
    run_id: Text
    report_id: SHA
    benchmark: Text
    totals: Counts


class Diversity(Schema):
    distinct: Count
    examples: list[Scalar]
    unavailable: Count


class Group(Schema):
    by: Fields
    rows: Positive
    by_status: dict[Text, Positive]
    by_unit: dict[Text, Positive]
    runs: Positive
    reuse_rows: Count
    historical_rows: Count
    distinct_observations: Count
    distinct_by_status: dict[Text, Positive]
    duplicate_observations: Count
    mixed: dict[Text, Diversity]
    unavailable: dict[Text, Positive]


class QueryBody(Versioned):
    method: Literal["query-v1"] = "query-v1"
    where: dict[str, list[str]]
    missing: list[Text]
    group_by: list[Text]
    columns: list[Text]
    inputs: dict[Text, Input]
    rows: list[Row]
    groups: list[Group]
    overall: Group | None
    complete_sections: list[SectionScore]


class QueryReport(QueryBody):
    query_id: SHA

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.query_id != digest(self.model_dump(exclude={"query_id"})):
            raise ValueError("Query checksum mismatch")
        if sum(g.rows for g in self.groups) != len(self.rows) or (
            self.overall.rows if self.overall else 0
        ) != len(self.rows):
            raise ValueError("Incorrect query group sizes")
        matched = Counter(r.run_id for r in self.rows)
        if not matched.keys() <= self.inputs.keys() or any(
            source.matched != matched[name] or source.matched > source.rows
            for name, source in self.inputs.items()
        ):
            raise ValueError("Query input coverage mismatch")
        return self


def filters(
    where: list[str], missing: list[str], group_by: list[str], columns: set[str]
) -> dict[str, list[str]]:
    tests: dict[str, set[str]] = defaultdict(set)
    for item in where:
        name, sep, value = item.partition("=")
        if not (sep and name and value):
            raise Invalid("Use --where field=value")
        tests[name].add(value)
    if set(missing) & tests.keys():
        raise Invalid("Cannot require a field to be both present and missing")
    if len(group_by) != len(set(group_by)) or len(missing) != len(set(missing)):
        raise Invalid("Repeated grouping or missing field")
    if (set(group_by) | set(missing) | tests.keys()) - columns:
        raise Invalid("Unknown query field. Inspect the columns in an unfiltered query")
    return {name: sorted(tests[name]) for name in sorted(tests)}


def equal(value: Scalar, label: str) -> bool:
    if isinstance(value, str):
        return value == label
    if isinstance(value, bool):
        return str(value).lower() == label
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", label):
        return False
    try:
        return Decimal(str(value)) == Decimal(label)
    except InvalidOperation:
        return False


def matches(row: Row, where: dict[str, list[str]], missing: list[str]) -> bool:
    fields = row.fields()
    for key in missing:
        if fields.get(key) is not None:
            return False
    for field, values in where.items():
        value = fields.get(field)
        if value is None:
            return False
        if not any(equal(value, label) for label in values):
            return False
    return True


# Retain all the selected fields on each row. Highlight identity, protocol and
# measured scope changes separately from timestamps, job IDs and measurements.
IDENTITY = {
    "model",
    "engine",
    "model_revision",
    "quantization",
    "engine_version",
    "hardware",
    "harness",
    "harness_version",
    "scorer",
    "benchmark",
    "revision",
    "task",
    "metric",
    "protocol_sha256",
    "sampling_sha256",
    "effort",
    "effective_effort",
    "output_budget",
    "legacy_max_tokens",
    "output_policy",
    "context",
    "parallelism",
    "family",
    "scenario",
    "profile_sha256",
    "input_sha256",
    "task_checksum",
    "seed",
    "repetition",
    "item",
    "cache",
    "historical_format",
    "system_sha256",
    "conditions_sha256",
    "unit",
    "level",
    "variant",
    "executor",
    "serving_settings_sha256",
    "output_ceiling",
    "selection",
    "case_repetition",
    "trial",
    "explicit_controls",
    "overlap",
    "stage",
    "step",
    "target_tokens",
    "input_tokens",
    "legacy_gen_tokens",
    "limit_source_sha256",
    "prompt_seed",
    "task_timeout_seconds",
    "request_timeout_seconds",
    "tool_budget",
    "timed",
    "suite_timed",
    "task_timed",
    "exclusive",
    "isolation_reason",
    "llm_activity",
    "streams",
    "reserved_output",
    "protocol_version",
    "protocol",
    "document",
    "original_family",
    "warmup",
    "request",
    "item_index",
    "deterministic",
    "asked",
    "job_identity",
    "temperature",
    "effective_output_limit",
    "budget_parallelism",
    "effective_context",
    "recorded_limits_sha256",
    "core_version",
    "scope_sha256",
    "generation_sha256",
    "fingerprints_sha256",
    "decode_source",
    "unit_conditions_sha256",
    "runtime_sha256",
    "corpus_sha256",
}


def summary(rows: list[Row], by: Fields) -> Group:
    seen: dict[str, str] = {}
    duplicates = 0
    values: dict[str, dict[bytes, Scalar]] = defaultdict(dict)
    counts: Counter[str] = Counter()
    for row in rows:
        for name, value in row.fields().items():
            if (
                name in IDENTITY
                or name.startswith(
                    (
                        "system.",
                        "sampling.",
                        "generation.",
                        "profile.",
                        "scope.",
                        "effective.",
                        "timeouts.",
                        "decode_sources.",
                    )
                )
            ) and value is not None:
                values[name][canonical(value)] = value
                counts[name] += 1
        if row.observation_id:
            if row.observation_id in seen:
                if seen[row.observation_id] != row.status:
                    raise Invalid("A shared observation has inconsistent outcomes")
                duplicates += 1
            seen[row.observation_id] = row.status
    mixed = {}
    for name in sorted(values):
        unique = values[name]
        if len(unique) > 1 or counts[name] < len(rows):
            mixed[name] = Diversity(
                distinct=len(unique),
                examples=[unique[k] for k in sorted(unique)[:10]],
                unavailable=len(rows) - counts[name],
            )
    return Group(
        by=by,
        rows=len(rows),
        by_status=dict(Counter(r.status for r in rows)),
        by_unit=dict(Counter(r.unit for r in rows)),
        runs=len({r.run_id for r in rows}),
        reuse_rows=sum(r.reused is True for r in rows),
        historical_rows=sum(r.unit == "historical_record" for r in rows),
        distinct_observations=len(seen),
        distinct_by_status=dict(Counter(seen.values())),
        duplicate_observations=duplicates,
        mixed=mixed,
        unavailable={
            k: len(rows) - counts[k]
            for k in sorted(IDENTITY | values.keys())
            if counts[k] < len(rows)
        },
    )


def summarize(rows: list[Row], group_by: list[str]) -> tuple[Group | None, list[Group]]:
    if not rows:
        return None, []
    total = summary(rows, {})
    if not group_by:
        return total, [total]
    groups: dict[bytes, list[Row]] = defaultdict(list)
    keys: dict[bytes, Fields] = {}
    for row in rows:
        fields = row.fields()
        key = {k: fields.get(k) for k in group_by}
        token = canonical(key)
        keys[token] = key
        groups[token].append(row)
    return total, [summary(groups[k], keys[k]) for k in sorted(groups)]
