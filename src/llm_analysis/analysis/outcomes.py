"""Scoring units, attempt provenance and the mutually exclusive outcome counts."""

from typing import Literal, Self

from pydantic import Field, model_validator

from ..config import Count, Name, Positive, Quantity, Schema, Text
from ..protocols import SHA
from ..roster import Roster
from .model import Json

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


class Attempt(Schema):
    id: Name
    source: Name
    evidence: Text
    validity: Name
    category: Name | None
    reason: Text | None
    started_at: Text
    finished_at: Text
    elapsed_seconds: Quantity | None
    clock: Name | None
    input_tokens: Count | None
    output_tokens: Count | None
    cached_tokens: Count | None
    llm_seconds: Quantity | None
    stop_reason: Text | None
    tool_calls: Count | None
    network: Json
    runtime_dependencies: dict[Text, Text]
    verifier_resolution: Json | None = Field(default=None, exclude_if=lambda v: v is None)
    calls: list[Json]
    faults: list[Text] = Field(default_factory=list)


class UnitResult(Schema):
    job_id: Name
    benchmark: Name
    task: Text
    repetition: Positive
    requested_identity: SHA
    conditions: Json
    reused: bool
    state: Name
    missing: Text | None = None
    attempts: list[Attempt]
    items: list[Item]
    aggregation: Json
    native_score: float | None
    unknown_size: bool = False

    @property
    def final(self) -> Attempt | None:
        return self.attempts[-1] if self.attempts else None


class Counts(Schema):
    requested: Count
    correct: Count
    incorrect: Count
    counted_failure: Count
    excluded_error: Count
    pending: Count
    cancelled: Count
    under_review: Count
    partial_credit: Count
    native_grade: Count
    denominator: Count
    score: float | None
    source: Literal["native", "fallback", "unavailable"]
    aggregation: Text
    coverage: Literal["complete", "partial", "unknown"]
    counted_failure_reasons: dict[Text, Positive]
    excluded_error_reasons: dict[Text, Positive]
    other_reasons: dict[Text, dict[Text, Positive]]
    unknown_units: list[Text]
    missing_tasks: list[Text]
    reason: Text | None = None
    secondary: Json = Field(default_factory=dict)
    operations: Json = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid(self) -> Self:
        if (self.score is None) != (self.source == "unavailable") or (
            self.score is not None and not self.denominator
        ):
            raise ValueError("Unavailable or empty score")
        if self.denominator != sum(getattr(self, key) for key in GRADED):
            raise ValueError("Graded denominator mismatch")
        if (
            self.requested
            != self.denominator
            + self.excluded_error
            + self.pending
            + self.cancelled
            + self.under_review
        ):
            raise ValueError("Requested count mismatch")
        if self.counted_failure != sum(
            self.counted_failure_reasons.values()
        ) or self.excluded_error != sum(self.excluded_error_reasons.values()):
            raise ValueError("Incident totals do not reconcile")
        if self.source == "fallback" and (
            self.partial_credit
            or self.native_grade
            or self.score != self.correct / self.denominator
        ):
            raise ValueError("Invalid fallback calculation")
        return self


class TrialSet(Schema):
    """Results for one protocol and one measured system."""

    benchmark: Name
    roster: Roster
    jobs: list[UnitResult]
