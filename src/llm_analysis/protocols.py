"""Versioned contracts for scoring policies, resolved task inventories and attempts."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .config import (
    Count,
    LLMActivity,
    Name,
    Positive,
    Quantity,
    Requirements,
    Scalar,
    Schema,
    Text,
    Versioned,
)

SHA = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class Rule(Schema):
    max_value: Quantity | Literal["reference_self_variation"] | None = None
    max_loss: Quantity | None = None
    warn_above: Quantity | None = None
    direction: Literal["higher", "lower"] | None = None
    unit: Literal["absolute", "relative"] | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.max_value is None) == (self.max_loss is None):
            raise ValueError("specify exactly one of max_value and max_loss")
        if (self.max_loss is None) != (self.direction is None) or (self.max_loss is None) != (
            self.unit is None
        ):
            raise ValueError("only loss rules require direction and unit")
        limit = self.max_value if self.max_loss is None else self.max_loss
        if isinstance(limit, float) and self.warn_above is not None and self.warn_above > limit:
            raise ValueError("warning exceeds failure threshold")
        return self


class Policy(Versioned):
    id: Name
    version: Positive
    mode: Literal["describe", "evaluate"]
    metrics: list[Name] | None = Field(default=None, min_length=1)
    rules: dict[Name, Rule] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def present(self) -> Self:
        describe = self.mode == "describe"
        if describe != (self.metrics is not None) or describe == (self.rules is not None):
            raise ValueError("describe needs metrics, evaluate needs rules")
        from .metrics import METRICS

        requested = self.metrics or list(self.rules or {})
        if len(set(requested)) != len(requested) or set(requested) - METRICS.keys():
            raise ValueError("Unknown or repeated policy metric")
        for name, rule in (self.rules or {}).items():
            metric = METRICS[name]
            if metric.direct != (rule.max_value is not None):
                raise ValueError("Use max_value for differences and max_loss for paired metrics")
            if rule.direction != metric.direction:
                raise ValueError("Metric direction conflicts with its definition")
            if rule.max_value == "reference_self_variation" and not metric.calibrated:
                raise ValueError("This metric has no reference calibration")
            if metric.unit == "fraction" and rule.unit != "relative":
                for boundary in (rule.max_value, rule.max_loss, rule.warn_above):
                    if isinstance(boundary, float) and boundary > 1:
                        raise ValueError("Fraction limits must be between zero and one")
        return self


class Aggregation(Schema):
    precedence: Literal["official"]
    binary_fallback: Literal["successes_over_counted_outcomes"]


class Report(Schema):
    outcome_counts: list[Literal["correct", "incorrect", "counted_failure", "excluded_error"]]
    show_exclusion_reasons: bool
    show_repetition_scores: bool
    repetition_statistics: list[Literal["mean", "sample_standard_deviation", "confidence_interval"]]
    confidence_level: Annotated[float, Field(gt=0, lt=1)]
    interval_method: Literal["student_t_over_independent_repetitions"]


class Prices(Schema):
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    source: Text
    input_per_million: Quantity
    output_per_million: Quantity
    cached_input_per_million: Quantity | None = None


class BenchmarkAnalysis(Versioned):
    aggregation: Aggregation
    report: Report
    prices: dict[Text, Prices] = Field(default_factory=dict, exclude_if=lambda x: not x)


class DatasetRef(Schema):
    id: Text
    revision: Text
    sha256: SHA


class ImageRef(Schema):
    role: Text
    platform: Text
    reference: str = Field(pattern=r"^[^@\s]+@sha256:[a-f0-9]{64}$|^sha256:[a-f0-9]{64}$")


class Artifacts(Schema):
    datasets: list[DatasetRef] = Field(default_factory=list)
    images: list[ImageRef] = Field(default_factory=list)


class Task(Schema):
    id: Text
    checksum: SHA
    llm_activity: LLMActivity = "unknown"
    timed: bool = False
    requirements: Requirements | None = None


class Suite(Versioned):
    """Output of local initialization. The benchmark definition stays short."""

    benchmark: Name
    revision: Text
    harness: Text
    harness_version: Text
    scorer: Text
    tasks: list[Task] = Field(min_length=1)
    artifacts: Artifacts = Field(default_factory=Artifacts)

    @model_validator(mode="after")
    def unique(self) -> Self:
        if len({t.id for t in self.tasks}) != len(self.tasks):
            raise ValueError("duplicate task ID in suite")
        return self


Failure = Literal[
    "model_failure",
    "published_limit",
    "infrastructure_failure",
    "endpoint_unavailable",
    "benchmark_defect",
    "configuration_error",
    "operator_interruption",
    "unknown",
]


class Result(Schema):
    """One native verdict. An empty grade never means zero."""

    grade_validity: Literal["valid", "ungraded", "under_review", "not_applicable"]
    score: float | None = None
    measurements: dict[Name, Scalar] = Field(default_factory=dict)
    category: Failure | None = None
    reason: Name | None = None
    retryable: bool = False
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cached_tokens: Count | None = None
    ttft_seconds: Quantity | None = None
    latency_seconds: Quantity | None = None
    stop_reason: Text | None = None

    @property
    def complete(self) -> bool:
        return self.grade_validity in ("valid", "not_applicable")

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.grade_validity == "not_applicable":
            if not self.measurements or self.score is not None or self.category or self.retryable:
                raise ValueError("unscored base measurements require observations only")
            return self
        if (self.grade_validity == "valid") != (self.score is not None):
            raise ValueError("a score requires a valid grade and vice versa")
        if self.grade_validity != "valid" and not self.category:
            raise ValueError("missing grade needs a failure category")
        if (
            self.category
            in (
                "endpoint_unavailable",
                "operator_interruption",
                "infrastructure_failure",
                "benchmark_defect",
                "configuration_error",
                "unknown",
            )
            and self.score is not None
        ):
            raise ValueError("incidents and disputed grades cannot be scored")
        if self.retryable and (
            self.grade_validity != "ungraded"
            or self.category not in ("infrastructure_failure", "endpoint_unavailable")
        ):
            raise ValueError("only eligible ungraded technical incidents can be retried")
        return self


class FixtureTask(Schema):
    """Small deterministic local workload for exercising scheduler behavior."""

    id: Text
    requirements: Requirements | None = None
    seconds: Annotated[float, Field(ge=0, le=3600)] = 0.05
    attempts: list[Result] = Field(min_length=1)


class Fixture(Schema):
    revision: Text
    tasks: list[FixtureTask] = Field(min_length=1)


class Fixtures(Versioned):
    benchmarks: dict[Name, Fixture] = Field(min_length=1)
