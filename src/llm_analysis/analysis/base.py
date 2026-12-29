"""Pair archived base measurements independent of how each engine found its limits."""

from collections import Counter

from ..metrics import metrics
from . import functional, numerical, performance
from .groups import Groups
from .model import Json
from .probes import Match, Probe, Series


def rules(probe: Probe) -> list[str]:
    if probe.case.family == "performance":
        return performance.names(probe)
    if probe.case.family == "numerical":
        return numerical.DIRECT
    if probe.case.scenario == "functional":
        return metrics("functional")
    return functional.names(probe)


def capable(series: Series) -> list[Json]:
    return [
        {
            "context": p.case.context,
            "parallelism": p.case.parallelism,
            "attempt": p.attempt,
            "workload": p.case.scenario,
            "verdict": p.capacity.verdict if p.capacity else p.finding.verdict,
            "reason": p.capacity.reason if p.capacity and not p.unstable else p.reason,
            "confirmed": p.verified,
            "evidence": p.evidence,
        }
        for p in series.probes
        if p.case.family in ("capacity", "retrieval")
    ]


def repeats(
    groups: Groups, matchers: list[Match], left: Probe, right: Probe
) -> list[tuple[Series, Probe]]:
    observations = []
    used = {left.attempt, right.attempt}
    for matcher in matchers:
        series = matcher.right
        control = matcher.take(left)
        reason = numerical.calibration_issue(left, control, used)
        if reason:
            groups.exclude(
                left.scope,
                numerical.LAYOUT,
                reason,
                [left.evidence] + ([control.evidence] if control else []),
                side="calibration",
                missing="not_comparable" if control and control.ok else "not_measured",
                detail={"calibration_id": series.record.id},
            )
            continue
        assert control
        used.add(control.attempt)
        observations.append((series, control))
    return observations


def covered(probe: Probe, timed: bool) -> bool:
    return (probe.case.family == "performance") == timed


def expected(probe: Probe) -> list[tuple[Json, list[str]]]:
    """Never let the candidate change a measured reference denominator."""
    if probe.case.family == "numerical":
        return [
            unit
            for row in numerical.samples(probe).values()
            for unit in numerical.positions(probe, row)
        ]
    if probe.case.family in ("capacity", "retrieval"):
        return [(probe.scope, [functional.CAPACITY])] + [
            (functional.coordinates(probe, record), [functional.RETRIEVAL])
            for record in functional.record_index(probe).values()
        ]
    if probe.case.family == "performance":
        return performance.units(probe)
    return [(probe.scope, rules(probe))]


def gap(
    groups: Groups,
    probe: Probe,
    reason: str,
    evidence: list[str],
    details: Json,
    *,
    incompatible: bool = False,
) -> None:
    for coords, missing in expected(probe):
        groups.gap(
            coords,
            missing,
            reason,
            evidence,
            detail=details,
            incompatible=incompatible,
            side="both" if incompatible else "candidate" if len(evidence) > 1 else "baseline",
        )


def compare(
    reference: Series, other: Series, calibration: list[Series], *, timed: bool
) -> tuple[Groups, Json]:
    groups = Groups(reference.record.id)
    matcher = Match(other, reference)
    calibrators = [Match(series, reference) for series in calibration]
    counts: Counter[str] = Counter()
    changes = []
    for source in (reference, other):
        for skipped, reason in source.skipped:
            if covered(skipped, timed):
                groups.exclude(
                    skipped.scope,
                    rules(skipped),
                    reason,
                    [skipped.evidence],
                    side="baseline" if source is reference else "candidate",
                )
        for selection, error in source.missing:
            missing = {
                "family": "performance" if timed else "base",
                "scenario": "unavailable_job",
                "job": selection.job.id,
                "repetition": selection.job.repetition,
            }
            if source is reference:
                # The requested baseline scope cannot be reconstructed from a missing job.
                relevant = (
                    metrics("performance")
                    if timed
                    else (metrics("functional") + metrics("capacity") + metrics("numerical"))
                )
                groups.gap(missing, relevant, error, [selection.evidence])
            else:
                groups.exclude(missing, [], error, [selection.evidence], side="candidate")
    for left in reference.probes:
        if not covered(left, timed):
            continue
        counts["baseline"] += 1
        right = matcher.take(left)
        names = rules(left)
        evidence = [left.evidence] + ([right.evidence] if right else [])
        details = {
            "baseline_input_sha256": left.inputs,
            "candidate_input_sha256": right.inputs if right else None,
            "candidate_conditions": right.scope if right else None,
        }
        issue = left.incompatible(right) if right else None
        if left.case.family in ("capacity", "retrieval"):
            event = "unverified"
            if right and not issue and not left.unstable and not right.unstable:
                if right.verified and left.verified:
                    event = "retained"
                elif left.verified and right.finding.verdict == "capacity_failure":
                    event = "lost"
                elif left.finding.verdict == "capacity_failure" and right.verified:
                    event = "gained"
                elif left.finding.verdict == right.finding.verdict == "capacity_failure":
                    event = "both_rejected"
            changes.append({"conditions": left.scope, "status": event, "evidence": evidence})
        if (
            left.case.family == "capacity"
            and left.finding.verdict == "capacity_failure"
            and not left.unstable
        ):
            # Search bounds that never worked do not request successful answers on that workload.
            groups.exclude(
                left.scope,
                names,
                "rejected_search_bound",
                evidence,
                side="baseline",
                detail=details,
            )
            counts["rejected_search_bounds"] += 1
        elif not left.ok:
            groups.gap(left.scope, names, left.reason, evidence, detail=details)
            counts["unverified_baseline"] += 1
        elif right is None:
            gap(groups, left, "baseline_only", evidence, details)
            counts["baseline_only"] += 1
        elif not right.ok and not (
            left.case.family in ("capacity", "retrieval")
            and right.finding.verdict == "capacity_failure"
            and not right.unstable
        ):
            gap(groups, left, right.reason, evidence, details)
            counts["unverified_candidate"] += 1
        elif issue:
            gap(groups, left, issue, evidence, details, incompatible=True)
            counts["incompatible"] += 1
        else:
            counts["paired_cases"] += 1
            if timed:
                performance.compare(groups, left, right)
            elif left.case.family == "numerical":
                calibration_pairs = repeats(groups, calibrators, left, right)
                numerical.compare(groups, reference, other, left, right, calibration_pairs)
            elif left.case.family in ("capacity", "retrieval"):
                functional.lookup(groups, left, right)
            else:
                functional.answers(groups, left, right)
    for probe in other.probes:
        if not covered(probe, timed):
            continue
        counts["candidate"] += 1
        if probe.evidence not in matcher.used:
            counts["candidate_only"] += 1
            for condition, extra in expected(probe) if probe.ok else [(probe.scope, rules(probe))]:
                groups.exclude(
                    condition,
                    extra,
                    "candidate_only",
                    [probe.evidence],
                    side="candidate",
                    detail={
                        "candidate_input_sha256": probe.inputs,
                        "verdict": probe.finding.verdict,
                        "reason": probe.reason,
                    },
                )
    if not timed:
        for calibrator in calibrators:
            for probe in calibrator.right.probes:
                if probe.case.family == "numerical" and probe.evidence not in calibrator.used:
                    groups.exclude(
                        probe.scope,
                        numerical.LAYOUT,
                        "calibration_only",
                        [probe.evidence],
                        side="calibration",
                        detail={"calibration_id": calibrator.right.record.id},
                    )
    result: Json = {"reference_id": reference.record.id, "cases": dict(counts)}
    if not timed:
        result["capacity"] = {
            "baseline": capable(reference),
            "candidate": capable(other),
            "changes": changes,
        }
    return groups, result
