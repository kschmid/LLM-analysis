"""Apply a versioned acceptance policy without reading any measurement or live service."""

from fractions import Fraction
from typing import Any, Literal, Self

from pydantic import Field, RootModel, model_validator

from ..config import Count, Name, Positive, Schema, Text, Versioned
from ..files import Invalid, digest
from ..metrics import METRICS
from ..protocols import SHA, Policy, Rule
from .model import Comparison, ComparisonPoint, Exclusion, Value

EXIT = {"pass": 0, "warning": 1, "failure": 2, "inconclusive": 3, "descriptive": 4, "error": 64}
Verdict = Literal["pass", "warning", "failure", "inconclusive", "descriptive"]


class Finding(Versioned):
    metric: Name
    point: Text
    reference_id: Name
    matched: Count
    required: Count
    status: Literal["pass", "improved", "warning", "failure", "inconclusive", "descriptive"]
    reason: Name
    baseline: float | None = None
    candidate: float | None = None
    value: float | None = None
    unit: Text
    warn_above: float | None = None
    limit: float | None = None
    calibration_ids: list[Name] = Field(default_factory=list)
    evidence: list[Text] = Field(default_factory=list)
    missing: Literal["not_measured", "not_comparable"] | None = None


class Evaluation(Versioned):
    comparison_id: SHA
    baseline_id: Name
    candidate_id: Name
    policy: Policy
    policy_sha256: SHA
    status: Verdict
    exit_code: Literal[0, 1, 2, 3, 4]
    results: list[Finding] = Field(min_length=1)
    exclusions: list[Exclusion]
    evaluation_id: SHA

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if EXIT[self.status] != self.exit_code or self.policy_sha256 != digest(
            self.policy.model_dump()
        ):
            raise ValueError("Invalid policy identity or exit code")
        if self.evaluation_id != digest(self.model_dump(exclude={"evaluation_id"})):
            raise ValueError("Evaluation checksum mismatch")
        if verdict(self.results, self.policy) != self.status:
            raise ValueError("Inconsistent evaluation decision")
        return self


class PolicyIdentity(Schema):
    id: Name
    version: Positive


class EvaluationError(Versioned):
    status: Literal["error"]
    exit_code: Literal[64]
    error_code: Literal[
        "invalid_arguments",
        "invalid_comparison",
        "invalid_policy",
        "evaluation_error",
        "output_error",
    ]
    comparison_id: SHA | None = None
    baseline_id: Name | None = None
    candidate_id: Name | None = None
    policy: PolicyIdentity | None = None


class EvaluationOutput(RootModel[Evaluation | EvaluationError]):
    """Every evaluate invocation yields exactly one success or error object."""


def verdict(results: list[Finding], policy: Policy) -> Verdict:
    kinds = {r.status for r in results}
    if policy.mode == "describe":
        return "descriptive" if "descriptive" in kinds else "inconclusive"
    if "failure" in kinds:
        return "failure"
    if "inconclusive" in kinds or not results:
        return "inconclusive"
    return "warning" if "warning" in kinds else "pass"


def decimal(value: float) -> Fraction:
    """Compare decimal threshold boundaries without a second binary rounding step."""
    return Fraction(str(value))


def finding(point: ComparisonPoint, metric: str, pair: Value, rule: Rule | None) -> Finding:
    metadata = METRICS[metric]
    limit = None
    warn = None
    unit = metadata.unit
    missing_calibration = False
    if rule:
        warn = rule.warn_above
        if rule.max_value == "reference_self_variation":
            limit = pair.calibration
            missing_calibration = limit is None
            if (
                limit is not None
                and warn is not None
                and decimal(warn) > pair.number("calibration")
            ):
                raise Invalid("Warning exceeds a resolved calibration limit")
        elif rule.max_value is not None:
            limit = rule.max_value
        else:
            limit = rule.max_loss
            if rule.unit == "relative":
                unit = "relative"
    data: dict[str, Any] = {
        "metric": metric,
        "point": point.point,
        "reference_id": point.reference_id,
        "baseline": pair.baseline,
        "candidate": pair.candidate,
        "value": pair.value,
        "matched": pair.matched,
        "required": pair.required,
        "unit": unit,
        "missing": pair.missing,
        "limit": limit,
        "warn_above": warn,
        "calibration_ids": pair.calibration_ids,
        "evidence": point.evidence,
    }

    def result(status: str, reason: str) -> Finding:
        return Finding.model_validate({**data, "status": status, "reason": reason})

    if not pair.matched:
        return result(
            "inconclusive",
            "mixed_estimators"
            if pair.method == "mixed_estimators"
            else pair.missing or "not_measured",
        )
    if not rule:
        return result("descriptive", "partial_overlap" if pair.missing else "observed")
    if metadata.direct:
        assert pair.value is not None
        measured = pair.number("value")
    else:
        assert pair.baseline is not None and pair.candidate is not None
        left, right = pair.number("baseline"), pair.number("candidate")
        measured = left - right if rule.direction == "higher" else right - left
        if rule.unit == "relative":
            if left == 0:
                return result("inconclusive", "zero_baseline")
            measured /= abs(left)
        data["value"] = float(measured)
    if missing_calibration:
        return result("inconclusive", "missing_calibration")
    assert limit is not None
    boundary = (
        pair.number("calibration")
        if rule.max_value == "reference_self_variation"
        else decimal(limit)
    )
    if measured > boundary:
        return result("failure", "limit_exceeded")
    if pair.matched < pair.required:
        return result("inconclusive", "incomplete_coverage")
    if warn is not None and measured > decimal(warn):
        return result("warning", "warning_limit_exceeded")
    if measured < 0:
        return result("improved", "lower_loss")
    return result("pass", "within_limit")


def evaluate(comparison: Comparison, policy: Policy) -> Evaluation:
    # Validate in-memory callers as strictly as saved records.
    comparison = Comparison.model_validate(comparison.model_dump())
    policy = Policy.model_validate(policy.model_dump())
    results = []
    for metric in policy.metrics or sorted(policy.rules or {}):
        rule = (policy.rules or {}).get(metric)
        rows = [
            finding(p, metric, p.metrics[metric], rule)
            for p in comparison.points
            if metric in p.metrics
        ]
        if rows:
            results.extend(rows)
            continue
        reference = (
            comparison.performance_reference_id
            if METRICS[metric].family == "performance"
            else comparison.baseline_id
        )
        unavailable = Value(required=1, matched=0, missing="not_measured")
        placeholder = ComparisonPoint(
            point="required_metric",
            reference_id=reference,
            conditions={},
            metrics={metric: unavailable},
            evidence=[],
        )
        results.append(finding(placeholder, metric, unavailable, rule))
    status = verdict(results, policy)
    data = {
        "schema_version": 1,
        "comparison_id": comparison.comparison_id,
        "baseline_id": comparison.baseline_id,
        "candidate_id": comparison.candidate_id,
        "policy": policy.model_dump(),
        "policy_sha256": digest(policy.model_dump()),
        "status": status,
        "exit_code": EXIT[status],
        "results": [v.model_dump() for v in results],
        "exclusions": [v.model_dump() for v in comparison.exclusions],
    }
    return Evaluation.model_validate({**data, "evaluation_id": digest(data)})
