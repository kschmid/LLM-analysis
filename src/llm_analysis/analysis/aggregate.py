"""Reconcile grades before choosing the benchmark's aggregate."""

from collections import Counter, defaultdict
from fractions import Fraction
from typing import Literal, get_args

from ..files import IntegrityError, digest
from ..item_evidence import BINARY, GRADED, Item, Status
from ..protocols import Prices, Report
from ..roster import Roster, in_scale
from .model import Json
from .outcomes import Counts, TrialSet, UnitResult
from .statistics import Statistics, describe
from .usage import operational


def mean(values: list[float]) -> float:
    return float(sum((Fraction(str(x)) for x in values), Fraction()) / len(values))


def secondary(inventory: Roster, jobs: list[UnitResult], items: list[Item]) -> Json:
    data: Json = {}
    if duplicates := [it for it in items if it.other_grades]:
        data["items_with_prior_grades"] = len(duplicates)
        data["retry_disagreements"] = sum(i.disagreement for i in duplicates)
        conflicts = Counter(
            k
            for item in duplicates
            if item.selection != "complete"
            for k in item.metric_disagreements
        )
        if conflicts:
            data["disputed_metrics"] = dict(conflicts)
    if inventory.dataset == "scicode_verified":
        steps = [
            v
            for j in items
            if j.status in GRADED
            for k, v in j.native.get("metrics", {}).items()
            if k != "main_problem"
            and (j.selection == "complete" or k not in j.metric_disagreements)
        ]
        if steps:
            data.update(
                subproblems=len(steps),
                solved_subproblems=sum(steps),
                subproblem_pass_rate=mean(steps),
            )
    if inventory.dataset == "loca_bench_256k":
        measured = [
            job.aggregation["steps"]
            for job in jobs
            if job.native_score is not None
            and job.final
            and job.final.validity == "valid"
            and "steps" in job.aggregation
        ]
        if measured:
            data.update(mean_steps=mean(measured), graded_episodes=len(measured))
    if inventory.dataset == "measure_bench":
        for key in ("number_acc", "unit_acc"):
            vals = [
                it.native["metrics"][key]
                for it in items
                if it.status in GRADED
                and key in it.native.get("metrics", {})
                and (it.selection == "complete" or key not in it.metric_disagreements)
            ]
            if vals:
                data[key] = {"mean": mean(vals), "denominator": len(vals)}
    return data


def native(jobs: list[UnitResult], inventory: Roster) -> tuple[float | None, str | None]:
    """A provider's score has precedence even when binary counting gives another answer."""
    if not inventory.known or inventory.aggregation == "unknown":
        return None, "unavailable_aggregation"
    if not jobs or any(job.native_score is None for job in jobs):
        return None, "missing_native_aggregate"
    # Items from multiple interrupted tries do not validate any one native report.
    if any(
        job.final is None
        or job.final.validity != "valid"
        or any(item.selection != "complete" for item in job.items)
        for job in jobs
    ):
        return None, "unverified_native_aggregate"
    scores = [j.native_score for j in jobs if j.native_score is not None]
    for j in jobs:
        agg = j.aggregation
        if agg.get("source") != inventory.provider:
            raise IntegrityError("Scorer differs from the native roster")
        if inventory.provider == "evalscope":
            if agg.get("mode") != "native" or agg.get("denominator") != len(j.items):
                raise IntegrityError("Invalid native denominator")
            metric = agg.get("metric", {})
            if metric.get("name") != inventory.primary:
                raise IntegrityError("Invalid primary metric")
            if inventory.aggregation == "mean" and metric.get("aggregation") != (
                "identity" if inventory.dataset == "scicode_verified" else "mean"
            ):
                raise IntegrityError("Unexpected provider aggregation")
        elif inventory.provider == "harbor" and (
            agg.get("metric") != inventory.primary
            or len(j.items) != 1
            or j.items[0].score != j.native_score
        ):
            raise IntegrityError("Inconsistent verifier reward")
    if inventory.provider == "harbor" and any(not in_scale(inventory.scale, x) for x in scores):
        return None, "reward_scale_mismatch"
    if inventory.provider == "harbor" and inventory.aggregation == "native_only":
        # The trial reward is not the result of an arbitrary dataset-wide scorer.
        return None, "provider_aggregate_required"
    if len(jobs) == 1:
        return scores[0], None
    if inventory.aggregation == "mean":
        # A provider may round each subset independently. Its original reports remain
        # on the jobs. Recombine the verified observations using their real counts.
        return float(exact_mean(jobs)), None
    if inventory.aggregation == "max":
        return max(scores), None
    if inventory.aggregation == "min":
        return min(scores), None
    if inventory.aggregation == "sum":
        return float(sum(Fraction(str(s)) for s in scores)), None
    return None, "provider_aggregate_required"


def exact_mean(jobs: list[UnitResult]) -> Fraction:
    grades = [it.score for j in jobs for it in j.items]
    if not grades or any(g is None for g in grades):
        raise IntegrityError("Incomplete native mean")
    return sum((Fraction(str(g)) for g in grades), Fraction()) / len(grades)


def conflicting(jobs: list[UnitResult]) -> list[str]:
    conditions: dict[tuple[str, str], set[str]] = defaultdict(set)
    declared: dict[str, set[str]] = defaultdict(set)
    for job in jobs:
        common = digest(job.conditions)
        for it in job.items:
            if it.status in GRADED:
                declared[digest(job.conditions["generation"])].add(job.task)
                conditions[job.task, it.id].add(digest([common, it.conditions, it.metric]))
    if len(declared) > 1:
        return sorted(set.union(*declared.values()))
    return sorted({task for (task, _), variants in conditions.items() if len(variants) > 1})


def tally(inventory: Roster, jobs: list[UnitResult], prices: Prices | None = None) -> Counts:
    records = [i for job in jobs for i in job.items]
    statuses: Counter[str] = Counter(i.status for i in records)
    reason_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        if record.status not in GRADED or record.status == "counted_failure":
            reason_counts[record.status][record.reason or record.category or "unspecified"] += 1
    failed = dict(reason_counts.pop("counted_failure", {}))
    errors = dict(reason_counts.pop("excluded_error", {}))
    denominator = sum(statuses[k] for k in GRADED)
    missing_sizes = [j.job_id for j in jobs if j.unknown_size]
    by_rep: dict[int, set[str]] = defaultdict(set)
    for j in jobs:
        if j.task in by_rep[j.repetition]:
            raise IntegrityError("Repeated task within one repetition")
        by_rep[j.repetition].add(j.task)
    missing = (
        sorted(set(inventory.tasks) - set.intersection(*by_rep.values()))
        if by_rep
        else sorted(inventory.tasks)
    )
    complete = denominator == len(records) and bool(records)
    how = inventory.aggregation
    extra = secondary(inventory, jobs, records)
    score = None
    source: Literal["fallback", "native", "unavailable"] = "unavailable"
    reason = None
    if conflicts := conflicting(jobs):
        reason = "incompatible_task_conditions"
        extra["tasks_with_multiple_conditions"] = conflicts
    elif missing_sizes:
        reason = "unknown_sample_inventory"
    elif not denominator:
        reason = "no_graded_items"
    elif how == "fallback":
        if any(s in GRADED - BINARY for s in statuses):
            reason = "no_binary_fallback_for_native_credit"
        else:
            score = statuses["correct"] / denominator
            source = "fallback"
    elif not complete:
        reason = "incomplete_official_evidence"
    else:
        score, reason = native(jobs, inventory)
        if score is not None:
            if missing:
                extra["selected_only"] = {"score": score, "denominator": denominator}
                score, reason = None, "partial_task_selection"
            else:
                source = "native"
    return Counts.model_validate(
        {
            **{key: statuses[key] for key in get_args(Status)},
            "requested": len(records),
            "denominator": denominator,
            "score": score,
            "reason": reason,
            "source": source,
            "aggregation": "successes_over_counted_outcomes" if how == "fallback" else how,
            "coverage": "unknown" if missing_sizes else "complete" if complete else "partial",
            "counted_failure_reasons": failed,
            "excluded_error_reasons": errors,
            "other_reasons": {k: dict(v) for k, v in reason_counts.items()},
            "unknown_units": missing_sizes,
            "missing_tasks": missing,
            "secondary": extra,
            "operations": operational(jobs, prices, binary=inventory.scale == "binary"),
        }
    )


def summarize(
    trials: TrialSet, settings: Report, prices: Prices | None
) -> tuple[Counts, dict[str, Counts], Statistics]:
    jobs = trials.jobs
    inventory = trials.roster
    by_rep: dict[str, list[UnitResult]] = defaultdict(list)
    for j in jobs:
        by_rep[str(j.repetition)].append(j)
    reps = {k: tally(inventory, j, prices) for k, j in by_rep.items()}
    eligible = {}
    skipped = {}
    scopes = set()
    coverage = set()
    warnings = []
    attempts: set[str] = set()
    for key, rep in reps.items():
        subset = by_rep[key]
        scope = digest(sorted((j.task, it.id, it.fingerprint) for j in subset for it in j.items))
        coverage.add(
            digest(
                sorted(
                    (j.task, it.id, it.fingerprint)
                    for j in subset
                    for it in j.items
                    if it.status in GRADED
                )
            )
        )
        observations = {job.final.id for job in subset if job.final}
        scopes.add(scope)
        if rep.score is None:
            skipped[key] = rep.reason or "unavailable"
        elif not observations.isdisjoint(attempts):
            skipped[key] = "reused_observations"
        else:
            eligible[key] = rep.score
        attempts.update(observations)
    if conflicting(jobs):
        warnings.append("incompatible_task_conditions")
        skipped.update(dict.fromkeys(eligible, "incompatible_task_conditions"))
        eligible.clear()
    if len(scopes) > 1:
        warnings.append("different_selections")
        skipped.update(dict.fromkeys(eligible, "different_selections"))
        eligible.clear()
    if len(coverage) > 1:
        warnings.append("different_graded_sets")
    if any(v.coverage != "complete" for v in reps.values()):
        warnings.append("possible_selection_bias")
    stats = describe(eligible, skipped, settings, warnings)
    return tally(inventory, jobs, prices), reps, stats
