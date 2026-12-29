"""Group only like measurements. Keep every observed or excluded sample visible."""

from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

from ..files import digest
from .model import ComparisonPoint, Exclusion, FieldName, Json, Ratio, Value


@dataclass(frozen=True)
class Sample:
    value: float | None = None
    baseline: float | Fraction | None = None
    candidate: float | Fraction | None = None
    calibration: dict[str, float] = field(default_factory=dict)
    method: str | None = None
    missing: Literal["not_measured", "not_comparable"] | None = None
    reason: str | None = None

    @classmethod
    def paired(
        cls,
        left: float | Fraction | None,
        right: float | Fraction | None,
        method: str | None = None,
    ) -> "Sample":
        if left is None or right is None:
            return cls.gap("measurement_unavailable")
        return cls(baseline=left, candidate=right, method=method)

    @classmethod
    def gap(cls, reason: str, incompatible: bool = False) -> "Sample":
        return cls(missing="not_comparable" if incompatible else "not_measured", reason=reason)


def summarize(name: str, readings: list[Sample]) -> Value:
    scores = [r for r in readings if not r.missing]
    unavailable = {r.missing for r in readings if r.missing}
    how = {s.method for s in scores if s.method}
    if len(how) > 1:
        return Value(
            matched=0, required=len(readings), missing="not_comparable", method="mixed_estimators"
        )
    identifiers = set.intersection(*(set(s.calibration) for s in scores)) if scores else set()

    def aggregate(numbers: list[float]) -> Fraction:
        if name == "client_p95_latency_ms":
            return Fraction(str(sorted(numbers)[(95 * len(numbers) - 1) // 100]))
        if name.startswith("max_"):
            return Fraction(str(max(numbers)))
        return sum((Fraction(str(n)) for n in numbers), Fraction()) / len(numbers)

    exact: dict[FieldName, Ratio] = {}

    def retain(field: FieldName, number: Fraction | None) -> float | None:
        if number is None:
            return None
        displayed = float(number)
        if Fraction(str(displayed)) != number:
            exact[field] = Ratio(numerator=number.numerator, denominator=number.denominator)
        return displayed

    maximum = max(
        (aggregate([s.calibration[i] for s in scores]) for i in identifiers), default=None
    )
    limit = retain("calibration", maximum)

    def number(field: FieldName) -> float | None:
        values = [getattr(x, field) for x in scores]
        if not values or None in values:
            return None
        return retain(field, aggregate(values))

    return Value(
        required=len(readings),
        matched=len(scores),
        missing="not_comparable"
        if "not_comparable" in unavailable
        else "not_measured"
        if unavailable
        else None,
        method=next(iter(how), None),
        baseline=number("baseline"),
        candidate=number("candidate"),
        value=number("value"),
        calibration=limit,
        calibration_ids=sorted(identifiers),
        exact=exact,
    )


def label(conditions: Json) -> str:
    prefix = "-".join(
        str(conditions[k])
        for k in ("family", "scenario", "position", "slot", "step")
        if conditions.get(k) is not None
    )
    return (prefix or "point") + "-" + digest(conditions)[:24]


@dataclass
class Group:
    conditions: Json
    readings: dict[str, list[Sample]] = field(default_factory=lambda: defaultdict(list))
    samples: list[Json] = field(default_factory=list)
    evidence: dict[str, None] = field(default_factory=dict)


class Groups:
    def __init__(self, reference_id: str):
        self.reference = reference_id
        self.data: dict[str, Group] = {}
        self.exclusions: list[Exclusion] = []

    def exclude(
        self,
        condition: Json,
        metrics: list[str],
        reason: str,
        evidence: list[str],
        *,
        side: Literal["baseline", "candidate", "both", "calibration"],
        missing: Literal["not_measured", "not_comparable", "not_required"] = "not_required",
        detail: Json | None = None,
    ) -> None:
        self.exclusions.append(
            Exclusion(
                point=label(condition),
                reference_id=self.reference,
                side=side,
                state=missing,
                reason=reason,
                metrics=metrics,
                evidence=evidence,
                detail={"conditions": condition, **(detail or {})},
            )
        )

    def gap(
        self,
        condition: Json,
        metrics: list[str],
        reason: str,
        evidence: list[str],
        *,
        incompatible: bool = False,
        side: Literal["baseline", "candidate", "both", "calibration"] = "baseline",
        detail: Json | None = None,
    ) -> None:
        if not metrics:
            return
        self.add(
            condition,
            {name: Sample.gap(reason, incompatible) for name in metrics},
            evidence,
            detail,
            side=side,
        )

    def add(
        self,
        condition: Json,
        values: dict[str, Sample],
        evidence: list[str],
        data: Json | None = None,
        *,
        side: Literal["baseline", "candidate", "both", "calibration"] = "both",
    ) -> None:
        if not values:
            return
        point = label(condition)
        group = self.data.setdefault(point, Group(condition))
        missing: dict[tuple[str, str], list[str]] = defaultdict(list)
        for key, value in values.items():
            group.readings[key].append(value)
            if value.missing:
                missing[value.reason or "unavailable", value.missing].append(key)
        group.evidence.update(dict.fromkeys(evidence))
        group.samples.append(
            {
                "evidence": evidence,
                "details": data or {},
                "values": {
                    k: {
                        attr: float(v) if isinstance(v, Fraction) else v
                        for attr, v in vars(s).items()
                        if v is not None and v != {}
                    }
                    for k, s in values.items()
                },
            }
        )
        for (reason, state), keys in missing.items():
            self.exclude(
                condition,
                keys,
                reason,
                evidence,
                side=side,
                missing="not_measured" if state == "not_measured" else "not_comparable",
                detail=data,
            )

    def results(self) -> list[ComparisonPoint]:
        points = [
            ComparisonPoint(
                point=key,
                conditions=group.conditions,
                reference_id=self.reference,
                metrics={n: summarize(n, values) for n, values in group.readings.items()},
                evidence=list(group.evidence),
                samples=group.samples,
            )
            for key, group in self.data.items()
        ]
        for point in points:
            mixed = [
                name
                for name, metric in point.metrics.items()
                if metric.method == "mixed_estimators"
            ]
            if mixed and not any(
                e.reason == "mixed_estimators" and e.point == point.point for e in self.exclusions
            ):
                self.exclude(
                    point.conditions,
                    mixed,
                    "mixed_estimators",
                    point.evidence,
                    side="both",
                    missing="not_comparable",
                )
        return points
