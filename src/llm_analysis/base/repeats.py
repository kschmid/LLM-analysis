"""Coverage required while using conditionally inherited capacity."""

from dataclasses import dataclass, field

from ..config import Point
from ..transport import Json
from .capacity import Finding
from .checks import Case


@dataclass
class RepeatChecks:
    doubt: str | None = None
    retrieved: set[tuple[int, int]] = field(default_factory=set)
    decode: bool = False
    timed: bool = False

    def observe(self, case: Case, finding: Finding, details: Json) -> None:
        if self.doubt:
            return
        if finding.reason == "concurrent_client_load_unverified":
            self.doubt = "unverified_performance_overlap"
        elif finding.verdict != "confirmed":
            self.doubt = "unconfirmed_" + case.family
        elif case.records and details.get("retrieval_accuracy") != 1:
            # A wrong answer warrants a fresh check and remains a separate observation.
            self.doubt = "incorrect_retrieval_answer"
        elif case.family == "retrieval" and case.records:
            self.retrieved.add((case.parallelism, case.context))
        elif case.family == "numerical" and case.scenario == "decode" and case.parallelism > 1:
            self.decode = True
        elif case.family == "performance" and not case.warmup:
            intervals = details.get("client_intervals_seconds", [])
            if case.parallelism > 1 and (
                len(intervals) != case.parallelism
                or min(b for _, b in intervals) <= max(a for a, _ in intervals)
            ):
                self.doubt = "unverified_performance_overlap"
            elif case.scenario in ("code", "prose"):
                if not details.get("aggregate_tokens_per_second"):
                    self.doubt = "missing_sustained_rate"
                elif case.parallelism > 1:
                    self.timed = True
        elif any(
            details.get(k) is False
            for k in ("valid_tool_call", "expected_arguments", "valid_json_object")
        ):
            self.doubt = "functional_check_failed"

    def complete(self, points: list[Point]) -> str | None:
        if self.doubt:
            return self.doubt
        if any((p.parallelism, p.context) not in self.retrieved for p in points):
            return "missing_long_retrieval"
        if not self.decode or not self.timed:
            return "missing_concurrent_validation"
        return None
