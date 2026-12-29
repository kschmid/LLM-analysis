"""Question-level comparisons with distinct repeated observations as evidence."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from ..files import digest
from ..item_evidence import BINARY, Item
from ..protocols import BenchmarkAnalysis
from .aggregate import exact_mean
from .groups import Groups, Sample
from .model import Json, Record
from .outcomes import Counts, UnitResult
from .records import Measurement
from .report import BenchmarkReport, Section, assemble, settings

Side = Literal["baseline", "candidate", "calibration"]
BINARY_METRIC = "benchmark_accuracy"
TOTAL_METRICS = ["benchmark_score", "cost_per_solved"]
Key = tuple[str, str, str]


@dataclass(frozen=True)
class Observation:
    run: str
    job: UnitResult
    item: Item
    planned: str = ""

    @property
    def attempt(self) -> str | None:
        return self.item.attempt_id

    def row(self) -> Json:
        return {
            "run": self.run,
            "repetition": self.job.repetition,
            "job": self.job.job_id,
            "attempt": self.attempt,
            "evidence": self.item.evidence,
            "status": self.item.status,
            "score": self.item.score,
            "reason": self.item.reason,
            "request": self.item.request,
            "reused": self.job.reused,
            "selection": self.item.selection,
            "retry_disagreement": self.item.disagreement,
            **(
                {"metric_disagreements": self.item.metric_disagreements}
                if self.item.metric_disagreements
                else {}
            ),
            "other_grades": [g.model_dump() for g in self.item.other_grades],
        }


def roster(report: BenchmarkReport, name: str) -> dict[Key, list[Observation]]:
    rows: dict[Key, list[Observation]] = defaultdict(list)
    if name not in report.benchmarks:
        return rows
    section = report.benchmarks[name]
    rules = section.roster.model_dump(exclude={"tasks", "units"})
    for job in section.jobs:
        identity = digest([rules, job.conditions])
        for item in job.items:
            planned = digest([identity, item.fingerprint, item.metric])
            signature = digest([planned, item.conditions]) if item.score is not None else planned
            rows[job.task, item.id, signature].append(
                Observation(report.measurement.id, job, item, planned)
            )
    return rows


def align_missing(*lists: dict[Key, list[Observation]]) -> None:
    """An undispatched repetition has no measured context or native sampling policy.

    Attach its gap to the same planned question only when there is a unique observed
    condition. An unknown never contributes a value or crosses a known difference.
    """
    observed: dict[Key, set[Key]] = defaultdict(set)
    for rows in lists:
        for key, items in rows.items():
            for o in items:
                if o.item.score is not None:
                    observed[o.job.task, o.item.id, o.planned].add(key)
    for rows in lists:
        for key in list(rows):
            options = observed.get(key)
            if options and len(options) == 1 and rows[key][0].item.score is None:
                rows.setdefault(next(iter(options)), []).extend(rows.pop(key))
        for items in rows.values():
            items.sort(key=lambda o: o.job.repetition)


def variation(reference: list[Observation], candidate: list[Observation]) -> Json:
    """Each distinct pair of reference observations enters the spread once."""
    first = sorted(row.item.score for row in reference if row.item.score is not None)
    second = [row.item.score for row in candidate if row.item.score is not None]
    pairs = len(first) * (len(first) - 1) // 2
    same = sum(n * (n - 1) // 2 for n in Counter(first).values())
    changed = pairs - same
    total = len(first) * len(second)
    gains = sum(bisect_left(first, x) for x in second)
    losses = sum(len(first) - bisect_right(first, x) for x in second)
    grades = Counter(obs.item.status for obs in reference)
    verdict_changes = sum(len(first) - grades[obs.item.status] for obs in candidate)
    return {
        "reference_observations": len(first),
        "candidate_observations": len(second),
        "reference_range": [min(first), max(first)] if first else None,
        "reference_pairs": pairs,
        "reference_score_changes": changed,
        "reference_disagreement": changed / pairs if pairs else None,
        "reference_verdict_changes": pairs - sum(n * (n - 1) // 2 for n in grades.values()),
        "candidate_pairs": total,
        "gains": gains,
        "losses": losses,
        "ties": total - gains - losses,
        "candidate_verdict_changes": verdict_changes,
        "candidate_disagreement": (gains + losses) / total if total else None,
        "outside_reference_range": sum(x < first[0] or x > first[-1] for x in second)
        if pairs
        else None,
    }


def distinct(
    rows: list[Observation], blocked: set[str], groups: Groups, point: Json, side: Side
) -> list[Observation]:
    valid = []
    for row in rows:
        duplicate = row.attempt in blocked
        if row.item.score is None or duplicate or not row.attempt:
            groups.exclude(
                point,
                [BINARY_METRIC],
                "reused_observation" if duplicate else row.item.reason or row.item.status,
                [row.item.evidence],
                side=side,
                detail={"task": row.job.task, "item": row.item.id, **row.row()},
                missing="not_required"
                if side == "calibration"
                else "not_comparable"
                if duplicate
                else "not_measured",
            )
            continue
        valid.append(row)
        blocked.add(row.attempt)
    return valid


def accuracy(rows: list[Observation]) -> Fraction:
    return Fraction(sum(row.item.status == "correct" for row in rows), len(rows))


def compact(report: BenchmarkReport) -> Json:
    return {
        "report_id": report.report_id,
        "benchmarks": {
            name: section.model_dump(exclude={"jobs", "roster"})
            for name, section in report.benchmarks.items()
        },
    }


def value(section: Section) -> Fraction | None:
    total = section.totals
    if total.score is None:
        return None
    if total.source == "fallback":
        return Fraction(total.correct, total.denominator)
    if total.aggregation == "mean":
        return exact_mean(section.jobs)
    if total.aggregation == "sum":
        return sum((Fraction(str(j.native_score)) for j in section.jobs), Fraction())
    return Fraction(str(total.score))


def cost(a: Counts, b: Counts) -> Sample:
    first, second = a.operations, b.operations
    if first["currency"] and second["currency"] and first["currency"] != second["currency"]:
        return Sample.gap("different_currencies", True)
    if first["cost_per_solved"] is None or second["cost_per_solved"] is None:
        return Sample.gap(first["cost_unavailable"] or second["cost_unavailable"] or "no_cost")
    return Sample.paired(
        Fraction(**first["exact_cost"]) / first["solved"],
        Fraction(**second["exact_cost"]) / second["solved"],
        "estimated_final_attempt_cost_per_solved",
    )


def total(
    groups: Groups,
    name: str,
    old: Section | None,
    new: Section | None,
    same_selection: bool,
    proportional: bool,
    independent: bool,
) -> None:
    point = {"family": "benchmark", "scenario": name, "scope": "benchmark_total"}
    evidence = list(
        dict.fromkeys(
            j.final.evidence for section in (old, new) if section for j in section.jobs if j.final
        )
    )
    if not old:
        groups.exclude(point, TOTAL_METRICS, "candidate_only", evidence, side="candidate")
        return
    if not new:
        groups.gap(point, TOTAL_METRICS, "baseline_only", evidence)
        return
    a, b = old.totals, new.totals
    detail = {"baseline": a.model_dump(), "candidate": b.model_dump()}
    if not independent or not same_selection:
        reason = "shared_observations" if not independent else "different_coverage_or_protocol"
        groups.gap(
            point, TOTAL_METRICS, reason, evidence, incompatible=True, detail=detail, side="both"
        )
        return
    if a.reason == "incompatible_task_conditions" or b.reason == "incompatible_task_conditions":
        groups.gap(
            point,
            TOTAL_METRICS,
            "incompatible_task_conditions",
            evidence,
            side="both",
            incompatible=True,
            detail=detail,
        )
        return
    if not proportional:
        groups.gap(
            point,
            TOTAL_METRICS,
            "different_question_weights",
            evidence,
            incompatible=True,
            side="both",
            detail=detail,
        )
        return
    if a.coverage != "complete" or b.coverage != "complete":
        groups.gap(
            point, TOTAL_METRICS, "incomplete_workload", evidence, side="both", detail=detail
        )
        return
    score = Sample.paired(value(old), value(new), a.aggregation)
    if a.score is None or b.score is None:
        score = Sample.gap(a.reason or b.reason or "aggregate_unavailable")
    elif (a.aggregation, a.source) != (b.aggregation, b.source):
        score = Sample.gap("different_aggregation", True)
    elif a.aggregation == "sum" and a.denominator != b.denominator:
        score = Sample.gap("different_sum_denominators", True)
    groups.add(point, {"benchmark_score": score, "cost_per_solved": cost(a, b)}, evidence, detail)


def dependency_warnings(name: str, reports: list[BenchmarkReport]) -> list[Json]:
    """Explain exclusions even when only the grading package set changed."""
    by_task: dict[str, dict[str, list[Json]]] = defaultdict(lambda: defaultdict(list))
    mirrored = set()
    for report in reports:
        if name not in report.benchmarks:
            continue
        for job in report.benchmarks[name].jobs:
            mirror = job.conditions.get("environment", {}).get("mirror")
            if mirror:
                mirrored.add(job.task)
            resolutions: list[tuple[str | None, Json | None]] = [
                (a.id, {k: v for k, v in a.verifier_resolution.items() if k != "report_sha256"})
                for a in job.attempts
                if a.verifier_resolution
            ]
            if not resolutions:
                resolutions = [(None, None)]
            for attempt, observed in resolutions:
                by_task[job.task][digest([mirror, observed])].append(
                    {
                        "run": report.measurement.id,
                        "job": job.job_id,
                        "attempt": attempt,
                        "mirror": mirror,
                        "observed": observed,
                    }
                )
    return [
        {
            "reason": "different_verifier_dependencies",
            "role": "verifier",
            "task": task,
            "variants": [
                {"identity": key, "evidence": by_task[task][key]} for key in sorted(by_task[task])
            ],
        }
        for task in sorted(mirrored)
        if len(by_task[task]) > 1
    ]


def benchmark(
    groups: Groups,
    name: str,
    baseline: BenchmarkReport,
    candidate: BenchmarkReport,
    calibrations: list[BenchmarkReport],
) -> Json:
    before, after = roster(baseline, name), roster(candidate, name)
    align_missing(before, after)
    extras = {key[:2] for key in after.keys() - before.keys()}
    qualifying = all(
        r.benchmarks[name].roster.known and r.benchmarks[name].roster.provider != "unknown"
        for r in (baseline, candidate)
        if name in r.benchmarks
    )
    left = {key[:2] for key in before}
    right = {key[:2] for key in after}
    controls = {v.measurement.id: roster(v, name) for v in calibrations}
    point = {"family": "benchmark", "scenario": name, "scope": "matched_questions"}
    variants: dict[tuple[str, str], int] = Counter(k[:2] for k in before)
    totals: Counter[str] = Counter()
    warnings = dependency_warnings(name, [baseline, candidate, *calibrations])
    for report in [baseline, candidate, *calibrations]:
        if name not in report.benchmarks:
            continue
        for job in report.benchmarks[name].jobs:
            for attempt in job.attempts:
                for role, resolution in attempt.runtime_dependencies.items():
                    if resolution == "unknown":
                        warnings.append(
                            {
                                "reason": "unknown_runtime_dependencies",
                                "role": role,
                                "run": report.measurement.id,
                                "attempt": attempt.id,
                                "job": job.job_id,
                                "evidence": attempt.evidence,
                            }
                        )
            for it in job.items:
                if it.disagreement:
                    warnings.append(
                        {
                            "reason": "retry_disagreement",
                            "run": report.measurement.id,
                            "job": job.job_id,
                            "item": it.id,
                            "evidence": it.evidence,
                        }
                    )
    multiple_generations = (
        len({digest(rows[0].job.conditions["generation"]) for rows in before.values()}) > 1
    )
    common_point = point
    independent = True
    for report, side in ((baseline, "baseline"), (candidate, "candidate")):
        if name not in report.benchmarks:
            continue
        for job in report.benchmarks[name].jobs:
            if not job.unknown_size:
                continue
            detail: Json = {"run": report.measurement.id, "task": job.task, "job": job.job_id}
            if side == "baseline":
                groups.gap(point, [BINARY_METRIC], "unknown_sample_inventory", [], detail=detail)
            else:
                groups.exclude(
                    point,
                    [BINARY_METRIC],
                    "unknown_sample_inventory",
                    [],
                    side="candidate",
                    detail=detail,
                )
    for run, other in controls.items():
        for key in sorted(other.keys() - before.keys()):
            groups.exclude(
                point,
                [],
                "unmatched_calibration_item",
                [o.item.evidence for o in other[key]],
                side="calibration",
                detail={"run": run, "task": key[0], "item": key[1], "condition_id": key[2]},
            )
    for key in sorted(before.keys() | after.keys()):
        task, question, identity = key
        first = before.get(key, [])
        second = after.get(key, [])
        sample = next((o for o in first + second if o.item.score is not None), (first or second)[0])
        point = common_point.copy()
        if multiple_generations:
            point["generation"] = sample.job.conditions["generation"]
        if variants[key[:2]] > 1:
            point["condition_id"] = identity
        detail = {
            "task": task,
            "item": question,
            "condition_id": identity,
            "fingerprint": sample.item.fingerprint,
            "conditions": {**sample.job.conditions, **sample.item.conditions},
            "metric": sample.item.metric,
            "baseline": [o.row() for o in first],
            "candidate": [o.row() for o in second],
        }
        evidence = list(dict.fromkeys(o.item.evidence for o in first + second))
        if not first:
            reason = "different_item_or_protocol" if key[:2] in left else "candidate_only"
            groups.exclude(
                point, [BINARY_METRIC], reason, evidence, side="candidate", detail=detail
            )
            totals["candidate_only"] += 1
            continue
        if not second:
            conflict = key[:2] in right
            reason = "different_item_or_protocol" if conflict else "baseline_only"
            groups.gap(
                point, [BINARY_METRIC], reason, evidence, incompatible=conflict, detail=detail
            )
            totals["incompatible" if conflict else "baseline_only"] += 1
            continue
        if not qualifying:
            groups.gap(
                point,
                [BINARY_METRIC],
                "unknown_scoring_semantics",
                evidence,
                incompatible=True,
                detail=detail,
            )
            continue
        seen: set[str] = set()
        base = distinct(first, seen, groups, point, "baseline")
        overlap = any(o.attempt in seen for o in second)
        independent &= not overlap
        updated = distinct(second, seen, groups, point, "candidate")
        reference = base.copy()
        for run, values in controls.items():
            if key not in values:
                groups.exclude(
                    point,
                    [],
                    "calibration_item_unavailable",
                    [],
                    side="calibration",
                    detail={"task": task, "item": question, "run": run, "condition_id": identity},
                )
                continue
            if base:
                reference.extend(distinct(values[key], seen, groups, point, "calibration"))
        evidence.extend(o.item.evidence for o in reference[len(base) :])
        spread = variation(reference, updated)
        detail.update(calibration=[o.row() for o in reference[len(base) :]], variation=spread)
        for k in (
            "reference_pairs",
            "reference_score_changes",
            "reference_verdict_changes",
            "candidate_pairs",
            "gains",
            "losses",
            "ties",
            "candidate_verdict_changes",
        ):
            totals[k] += spread[k]
        if base and updated:
            totals["matched_items"] += 1
        if key[:2] in extras:
            reading = Sample.gap("additional_incompatible_or_missing_repetitions", True)
        elif len(first) != len(base) or len(second) != len(updated):
            reason = "shared_observations" if overlap else "incomplete_repetitions"
            reading = Sample.gap(reason, overlap)
        elif any(
            report.benchmarks[name].roster.scale != "binary" for report in (baseline, candidate)
        ) or not all(row.item.status in BINARY for row in base + updated):
            reading = Sample.gap("requires_binary_outcomes", True)
        else:
            reading = Sample.paired(accuracy(base), accuracy(updated), "equal_weight_per_question")
        groups.add(point, {BINARY_METRIC: reading}, list(dict.fromkeys(evidence)), detail)
    total(
        groups,
        name,
        baseline.benchmarks.get(name),
        candidate.benchmarks.get(name),
        bool(before) and before.keys() == after.keys(),
        len({Fraction(len(before[k]), len(after[k])) for k in before.keys() & after.keys()}) == 1,
        independent,
    )
    return {
        "warnings": warnings,
        "baseline_items": len(before),
        "candidate_items": len(after),
        **{
            k: totals[k]
            for k in (
                "matched_items",
                "baseline_only",
                "candidate_only",
                "incompatible",
                "reference_pairs",
                "reference_score_changes",
                "reference_verdict_changes",
                "candidate_pairs",
                "gains",
                "losses",
                "ties",
                "candidate_verdict_changes",
            )
        },
        "reference_disagreement": totals["reference_score_changes"] / totals["reference_pairs"]
        if totals["reference_pairs"]
        else None,
        "candidate_disagreement": (totals["gains"] + totals["losses"]) / totals["candidate_pairs"]
        if totals["candidate_pairs"]
        else None,
    }


def compare(
    original: Measurement,
    updated: Measurement,
    controls: list[Measurement],
    cfg: BenchmarkAnalysis | None,
) -> tuple[list[Record], Groups, Json]:
    cfg = cfg or settings()
    reports = [assemble(record, cfg) for record in [original, updated, *controls]]
    old, new, *calibration = reports
    names = sorted({n for report in reports for n in report.benchmarks})
    matched = Groups(original.id)
    return (
        [v.measurement for v in reports],
        matched,
        {
            "settings": cfg.model_dump(),
            "reports": {v.measurement.id: compact(v) for v in reports},
            "benchmarks": {name: benchmark(matched, name, old, new, calibration) for name in names},
        },
    )
