"""Versioned offline comparison records. Each measurement remains addressable."""

from fractions import Fraction
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from ..config import Count, Name, Positive, Schema, Text, Versioned
from ..files import digest
from ..metrics import METRICS
from ..protocols import SHA

Json = dict[str, Any]


class Record(Schema):
    id: Name
    manifest_sha256: SHA
    observed_at: Text | None
    plan_finished_at: Text | None = Field(default=None, exclude_if=lambda x: x is None)
    observations: dict[str, Json] = Field(default_factory=dict, exclude_if=lambda x: not x)
    status: Name
    system: Json
    definitions: Json
    dependencies: dict[Name, SHA]
    capabilities: Json = Field(default_factory=dict)


class Difference(Schema):
    reference_id: Name
    compared_id: Name
    field: Text
    baseline: Any
    candidate: Any
    kind: Literal["intentional", "confounder", "capability", "definition", "location", "provenance"]


class Exclusion(Schema):
    point: Text
    side: Literal["baseline", "candidate", "both", "calibration"]
    reference_id: Name
    reason: Text
    state: Literal["not_measured", "not_comparable", "not_required"]
    metrics: list[Name]
    evidence: list[Text] = Field(default_factory=list)
    detail: Json = Field(default_factory=dict)


class Ratio(Schema):
    numerator: int
    denominator: Positive

    def fraction(self) -> Fraction:
        return Fraction(self.numerator, self.denominator)


FieldName = Literal["baseline", "candidate", "value", "calibration"]


class Value(Schema):
    """One aggregation unit. An incomplete unit keeps its matched subset visible."""

    matched: Count
    required: Positive
    baseline: float | None = None
    candidate: float | None = None
    value: float | None = None
    calibration: float | None = Field(default=None, ge=0)
    calibration_ids: list[Name] = Field(default_factory=list)
    missing: Literal["not_measured", "not_comparable"] | None = None
    method: Text | None = None
    exact: dict[FieldName, Ratio] = Field(default_factory=dict, exclude_if=lambda x: not x)

    def number(self, name: FieldName) -> Fraction:
        if name in self.exact:
            return self.exact[name].fraction()
        return Fraction(str(getattr(self, name)))

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if any(float(x.fraction()) != getattr(self, key) for key, x in self.exact.items()):
            raise ValueError("Inconsistent exact measurement")
        if self.matched > self.required or (self.matched < self.required) != (
            self.missing is not None
        ):
            raise ValueError("Invalid metric coverage")
        if (self.calibration is not None) != bool(self.calibration_ids):
            raise ValueError("Calibration requires identified reference observations")
        return self


class ComparisonPoint(Schema):
    point: Text
    reference_id: Name
    conditions: Json
    metrics: dict[Name, Value] = Field(min_length=1)
    evidence: list[Text]
    samples: list[Json] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid(self) -> Self:
        for name, value in self.metrics.items():
            definition = METRICS.get(name)
            if not definition:
                raise ValueError("Unsupported metric")
            if not value.matched:
                continue
            if definition.direct:
                if value.value is None or value.value < 0:
                    raise ValueError("Invalid measured difference")
            elif value.baseline is None or value.candidate is None:
                raise ValueError("Paired measurements required")
            numbers = (value.baseline, value.candidate, value.value)
            if definition.unit == "fraction" and any(
                n is not None and not 0 <= n <= 1 for n in numbers
            ):
                raise ValueError("Invalid measured fraction")
        return self


class Body(Versioned):
    method: Literal["base-observations-v1", "benchmark-items-v1"]
    baseline_id: Name
    candidate_id: Name
    performance_reference_id: Name
    calibration_ids: list[Name]
    records: dict[Name, Record]
    varied: list[Text]
    differences: list[Difference]
    points: list[ComparisonPoint]
    exclusions: list[Exclusion]
    summary: Json


class Comparison(Body):
    comparison_id: SHA

    @classmethod
    def seal(cls, body: Body) -> Self:
        data = body.model_dump()
        return cls(comparison_id=digest(data), **data)

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.comparison_id != digest(self.model_dump(exclude={"comparison_id"})):
            raise ValueError("Comparison checksum mismatch")
        if {
            self.baseline_id,
            self.performance_reference_id,
            self.candidate_id,
            *self.calibration_ids,
        } != set(self.records):
            raise ValueError("Missing or unexpected measurement")
        if self.candidate_id in {self.baseline_id, self.performance_reference_id}:
            raise ValueError("Candidate and reference must be distinct")
        if len({self.baseline_id, self.candidate_id, *self.calibration_ids}) != 2 + len(
            self.calibration_ids
        ):
            raise ValueError("Expected distinct calibration measurements")
        if any(
            self.records[entry].system != self.records[self.baseline_id].system
            for entry in self.calibration_ids
        ):
            raise ValueError("Calibration requires the baseline system declaration")
        if any(record.id != key for key, record in self.records.items()):
            raise ValueError("Changed measurement identity")
        if len({point.point for point in self.points}) != len(self.points):
            raise ValueError("Duplicate comparison point")
        for point in self.points:
            for name, metric in point.metrics.items():
                ref = (
                    self.performance_reference_id
                    if METRICS[name].family == "performance"
                    else self.baseline_id
                )
                if point.reference_id != ref or not set(metric.calibration_ids) <= set(
                    self.calibration_ids
                ):
                    raise ValueError("Unexpected metric reference")
        return self
