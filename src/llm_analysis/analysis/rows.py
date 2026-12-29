"""Project shareable fields from verified evidence. Leave prompts and answers in place."""

from typing import Any

from ..files import digest, read_json
from ..item_evidence import Item
from .legacy import Legacy
from .model import Json
from .outcomes import Attempt, UnitResult
from .probes import Probe, Series
from .records import Measurement, Selection
from .report import BenchmarkReport
from .selection import Fields, Row


def flatten(value: Any, key: str) -> Fields:
    out: Fields = {}
    if isinstance(value, dict):
        for name, part in value.items():
            segment = name.replace("~", "~0").replace(".", "~1")
            out.update(flatten(part, f"{key}.{segment}"))
    elif isinstance(value, list):
        for i, part in enumerate(value):
            out.update(flatten(part, f"{key}.{i}"))
    else:
        out[key] = value
    return out


def fields(m: Measurement, selection: Selection) -> Fields:
    spec = m.run.spec
    system = spec.system
    deployment = system.get("deployment") or {}
    job = selection.job
    settings = job.generation.model_dump()
    protocol = spec.protocols[job.benchmark]
    definition = protocol.definition
    receipt = selection.receipt
    return {
        "level": "A" if spec.ordered else "B",
        "model": system.get("model"),
        **{
            k: deployment.get(k)
            for k in ("engine", "engine_version", "quantization", "hardware", "model_revision")
        },
        **flatten(system, "system"),
        "serving_settings_sha256": digest(deployment["serving_settings"])
        if "serving_settings" in deployment
        else None,
        "system_sha256": digest(system),
        "output_ceiling": system.get("output_ceiling"),
        "core_version": selection.source.manifest.core_version if selection.source else None,
        "executor": m.run.status.executor,
        "run_status": m.run.manifest.status,
        "job_id": job.id,
        "job_status": selection.status.state,
        "attempt_count": len(selection.history) if not selection.error else None,
        "attempt_id": receipt.active.id if receipt else None,
        "benchmark": job.benchmark,
        "task": job.task,
        "task_checksum": job.task_checksum,
        "repetition": job.repetition,
        "job_identity": job.identity,
        "parallelism": job.parallelism,
        "streams": job.requirements.streams,
        "revision": definition.revision,
        "harness": protocol.harness,
        "harness_version": protocol.harness_version,
        "scorer": protocol.scorer,
        "protocol": definition.protocol,
        "protocol_sha256": digest(protocol.model_dump()),
        "suite_timed": definition.timed,
        "task_timed": job.sources.get("timed") == "yes" if not spec.ordered else None,
        "timed": job.sources.get("timed") == "yes" if not spec.ordered else None,
        "llm_activity": job.sources.get("llm_activity"),
        "exclusive": job.requirements.exclusive,
        "isolation_reason": job.isolation_reason,
        "tool_budget": definition.tool_budget,
        "task_timeout_seconds": job.timeout_seconds,
        "request_timeout_seconds": definition.request_timeout_seconds,
        **flatten(job.timeouts, "timeouts"),
        **(
            {"timeouts.request_scope": job.sources["request_timeout_scope"]}
            if "request_timeout_scope" in job.sources
            else {}
        ),
        **(
            flatten(
                definition.request_timeout_policy.model_dump(exclude_none=True)
                if definition.request_timeout_policy
                else {"kind": job.sources["request_timeout"]},
                "timeouts.request_policy",
            )
            if "request_timeout" in job.sources
            else {}
        ),
        **flatten(settings, "generation"),
        "generation_sha256": digest(settings),
        "effort": job.generation.reasoning_effort,
        "output_budget": None if spec.ordered else job.generation.output_budget,
        "recorded_limits_sha256": digest(settings["published_token_limits"]),
    }


def origin(s: Selection) -> str | None:
    return s.source.id if s.source else s.status.reused.run_id if s.status.reused else None


def unresolved(m: Measurement, selection: Selection, reason: str) -> Row:
    return Row(
        run_id=m.id,
        unit="unresolved_job",
        source_id=origin(selection),
        observation_id=None,
        evidence=selection.evidence,
        status="unresolved",
        reason=reason,
        observed_at=None,
        reused=bool(selection.status.reused),
        dimensions=fields(m, selection),
        measurements={},
    )


def wire(rows: list[Json]) -> Fields:
    """Expose the actual request controls. Only use an alias shared by every turn."""
    out: Fields = flatten(rows, "wire")
    for field, name in (
        ("seed", "seed"),
        ("temperature", "temperature"),
        ("reasoning_effort", "effective_effort"),
        ("allowance", "effective_output_limit"),
        ("parallelism", "budget_parallelism"),
    ):
        options = {digest(row.get(field)): row.get(field) for row in rows}
        out[name] = next(iter(options.values())) if len(options) == 1 else None
    return out


def base_controls(probe: Probe) -> Fields:
    rows = [
        {**entry, "allowance": entry.get("max_tokens", entry.get("max_completion_tokens"))}
        for entry in probe.controls
    ]
    return {
        **wire(rows),
        "output_budget": "forced_continuation"
        if probe.case.scenario == "decode"
        else "fixed_probe",
        "sampling_sha256": digest(rows) if rows else None,
    }


def benchmark_controls(unit: UnitResult, item: Item, attempt: Attempt | None) -> Fields:
    if not attempt:
        return wire([])
    calls = {c["call"]: c for c in attempt.calls if c.get("call")}
    if item.request is None:
        numbers = (
            list(calls)
            if len(unit.items) == 1 and unit.conditions.get("harness") == "harbor"
            else []
        )
    elif isinstance(item.request, list):
        numbers = item.request
    elif isinstance(item.request, int):
        numbers = [item.request]
    else:
        return wire([])
    rows = []
    for number in numbers:
        call = calls.get(number, {})
        window = call.get("window") or {}
        parameters = (call.get("sampling") or {}).get("parameters", {})
        rows.append(
            {
                **{k: parameters.get(k) for k in ("temperature", "seed", "top_p")},
                **{
                    k: window.get(k)
                    for k in ("allowance", "parallelism", "context", "formatted_tokens", "binding")
                },
                "reasoning_effort": call.get("effective_effort"),
            }
        )
    return wire(rows)


def base_values(probe: Probe) -> Fields:
    out: Fields = {}
    for name in (
        "wall_seconds",
        "latency_ms",
        "latency_percentiles_ms",
        "ttft_seconds",
        "prefill_tokens_per_second",
        "decode_tokens_per_second",
        "aggregate_tokens_per_second",
        "actual_output_tokens",
        "cached_tokens",
        "retrieval_accuracy",
        "cache_verified",
        "verified_residency",
        "submitted_streams",
        "gpu_count",
    ):
        if name in probe.details:
            out.update(flatten(probe.details[name], name))
    return out


def base_rows(m: Measurement) -> list[Row]:
    series = Series.load(m)
    result = [unresolved(m, sel, reason) for sel, reason in series.missing]
    attempts = {s.receipt.active.id: s for s in m.jobs if s.receipt}
    profiles: dict[str, Fields] = {}

    def add(probe: Probe, skip: str | None = None) -> None:
        sel = attempts[probe.attempt]
        assert sel.path
        if probe.attempt not in profiles:
            profile = read_json(sel.path / "measurement.json")
            review = series.record.capabilities[sel.evidence].get("capacity_review")
            profiles[probe.attempt] = {
                **fields(m, sel),
                **flatten(profile, "profile"),
                **(flatten(review, "capacity_review") if review else {}),
                "profile_sha256": digest(profile),
                "corpus_sha256": digest(read_json(sel.path / "corpus.json")),
            }
        case = probe.case
        dim: Fields = {
            **profiles[probe.attempt],
            **flatten(probe.scope, "scope"),
            **base_controls(probe),
            "family": probe.scope["family"],
            "scenario": case.scenario,
            "original_family": case.family,
            "input_sha256": probe.inputs,
            "scope_sha256": digest(probe.scope),
            "context": case.context or None,
            "parallelism": case.parallelism,
            "cache": case.cache,
            "document": case.document,
            "case_repetition": case.repetition,
            "retry": case.retry,
            "warmup": case.warmup,
            "selection": case.selection,
            "input_tokens": case.input_tokens,
            "reserved_output": case.reserved_output,
            "protocol_version": probe.protocol,
            "fingerprints_sha256": digest(probe.fingerprints) if probe.fingerprints else None,
            "fingerprint_count": len(probe.fingerprints) if probe.fingerprints else None,
            **flatten(list(probe.decode_sources), "decode_sources"),
            "decode_source": probe.decode_sources[0]
            if len(set(probe.decode_sources)) == 1
            else None,
            "capacity_verified": probe.verified if probe.capacity else None,
            "retrieval_recorded": probe.retrieved if case.scenario == "retrieval" else None,
            "deterministic": probe.frozen,
            "verdict": probe.finding.verdict,
            "omitted": skip,
            "non_monotonic": probe.capacity_issue == "non_monotonic",
            **(
                {"mixed_server": True} if probe.server_issue == "server_fingerprint_changed" else {}
            ),
        }
        usable = probe.ok and skip is None
        name = probe.finding.evidence
        assert name
        result.append(
            Row(
                run_id=m.id,
                unit="base_case",
                source_id=origin(sel),
                observation_id=digest([probe.attempt, name]) if usable else None,
                evidence=probe.evidence,
                status="skipped"
                if skip
                else "inconclusive"
                if probe.unstable
                else probe.finding.verdict,
                reason=skip or probe.reason,
                observed_at=series.record.observations[sel.evidence]["case_times"][name],
                reused=bool(sel.status.reused),
                dimensions=dim,
                measurements=base_values(probe),
            )
        )

    for probe in series.probes:
        add(probe)
    for probe, reason in series.skipped:
        add(probe, reason)
    return sorted(result, key=lambda r: r.evidence)


def benchmark_row(
    m: Measurement, sel: Selection, unit: UnitResult, item: Item, common: Fields
) -> Row:
    attempt = next((a for a in unit.attempts if a.id == item.attempt_id), None)
    context = item.conditions.get("context")
    sampling = item.conditions.get("sampling")
    dim: Fields = {
        **common,
        "attempt_id": item.attempt_id,
        "item": item.id,
        "input_sha256": item.fingerprint,
        "metric": item.metric,
        "selection": item.selection,
        "category": item.category,
        "disagreement": item.disagreement,
        "unit_conditions_sha256": digest(unit.conditions),
        "conditions_sha256": digest(item.conditions) if item.conditions else None,
        "sampling_sha256": digest(sampling) if sampling else None,
        "context": context,
        "effective_context": context,
        **benchmark_controls(unit, item, attempt),
        **flatten(item.conditions, "effective"),
        "runtime_sha256": digest(attempt.runtime_dependencies)
        if attempt and item.conditions and attempt.runtime_dependencies
        else None,
    }
    return Row(
        run_id=m.id,
        unit="benchmark_item",
        source_id=origin(sel),
        observation_id=digest([item.attempt_id, item.id])
        if item.score is not None and attempt
        else None,
        evidence=item.evidence,
        status=item.status,
        reason=item.reason,
        observed_at=attempt.finished_at if attempt and item.conditions else None,
        reused=unit.reused,
        dimensions=dim,
        measurements={"score": item.score},
    )


def benchmark_rows(m: Measurement, report: BenchmarkReport) -> list[Row]:
    entries = {s.job.id: s for s in m.jobs}
    result = []
    for section in report.benchmarks.values():
        for unit in section.jobs:
            sel = entries[unit.job_id]
            common = fields(m, sel)
            if unit.unknown_size:
                result.append(unresolved(m, sel, unit.missing or "unknown_item_inventory"))
            for item in unit.items:
                result.append(benchmark_row(m, sel, unit, item, common))
    return result


LEGACY_METRICS = {
    "legacy_score",
    "legacy_correct",
    "asked",
    "wall_s",
    "latency_s",
    "ttft_s",
    "ttft_median_s",
    "prefill_tps",
    "decode_tps",
    "decode_tps_total",
    "decode_tps_all_writing",
    "server_prefill_tps",
    "server_decode_tps",
    "cached_tokens",
    "output_tokens",
    "active_together",
    "short_answers",
    "errors",
    "timeouts",
}


def historical_rows(legacy: Legacy) -> list[Row]:
    result = []
    for row in legacy.rows:
        fields: Fields = {**dict.fromkeys(row.unavailable), **row.values}
        measured: Fields = {k: fields.pop(k) for k in sorted(LEGACY_METRICS) if k in fields}
        if "status" in fields:
            fields["legacy_status"] = fields.pop("status")
        at = row.values.get("observed_at")
        result.append(
            Row(
                run_id=legacy.legacy_id,
                unit="historical_record",
                source_id=legacy.source_sha256,
                observation_id=None,
                evidence=f"sha256/{legacy.source_sha256}/record/{row.record}",
                status="historical_only",
                reason="unverified_protocol",
                observed_at=at if isinstance(at, str) else None,
                reused=None,
                dimensions={
                    **fields,
                    "level": "B" if legacy.format == "benchy-tasks" else "A",
                    "historical_format": legacy.format,
                    "record": row.record,
                    "redacted_fields": len(row.redacted),
                },
                measurements=measured,
            )
        )
    return result
