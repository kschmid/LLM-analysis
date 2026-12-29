"""Detect inconsistent server identity and capacity across a measurement attempt."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..files import Invalid, read_json
from ..transport import Reply
from .capacity import Finding
from .checks import Case, client_overlap, residency


def values(fingerprint: Any, packets: list[dict[str, Any]]) -> set[str]:
    found = set()
    for stamp in [fingerprint, *(packet.get("system_fingerprint") for packet in packets)]:
        if stamp is not None and not isinstance(stamp, str):
            raise Invalid("Invalid server fingerprint")
        if stamp:
            found.add(stamp)
    return found


@dataclass
class Fingerprints:
    observed: set[str] = field(default_factory=set)
    problem: str | None = None

    def add(self, fingerprint: Any, packets: list[dict[str, Any]]) -> None:
        try:
            self.observed.update(values(fingerprint, packets))
        except (Invalid, AttributeError, TypeError):
            self.problem = "unverified_server_fingerprint"
        if len(self.observed) > 1:
            self.problem = "server_fingerprint_changed"


@dataclass
class CapacityChecks:
    """Only proven residency can confirm a point. Any request can disprove it."""

    accepted: set[tuple[int, int]] = field(default_factory=set)
    rejected: set[tuple[int, int]] = field(default_factory=set)

    def observe(
        self, case: Case, finding: Finding, *, explicit_rejection: bool, verified: bool
    ) -> None:
        point = (case.parallelism, case.context)
        if explicit_rejection or finding.verdict == "capacity_failure":
            self.rejected.add(point)
        elif (
            verified and case.family in ("capacity", "retrieval") and finding.verdict == "confirmed"
        ):
            self.accepted.add(point)

    @property
    def problem(self) -> str | None:
        if any(not length for _, length in self.rejected):
            return "unknown_length_capacity_rejection"
        if any(p >= q and n >= m for p, n in self.accepted for q, m in self.rejected):
            return "non_monotonic"
        return None


def legacy_gap(folder: Path, index: dict) -> bool:
    """Revalidate older success claims before allowing reuse on an upgraded scheduler."""
    from .evidence import observations
    from .numerical import MissingDistribution, alternatives

    if not any(case["family"] in {"performance", "numerical"} for case in index["cases"]):
        return False
    for i, row in enumerate(observations(folder)):
        case = row["case"]
        if row["finding"]["verdict"] != "confirmed":
            continue
        if case["family"] == "performance" and not client_overlap(
            case["parallelism"], row["details"]
        ):
            return True
        if case["scenario"] == "prefill":
            raw = read_json(folder / f"case-{i:06d}" / "response-0.json")
            try:
                alternatives(raw["raw"], index.get("tokenizer"))
            except MissingDistribution:
                return True
    return False


def archived_problem(folder: Path) -> str | None:
    """Reconstruct evidence from older journals independently of reported uncertainties."""
    from .evidence import observations

    stamps = Fingerprints()
    checks = CapacityChecks()
    for i, record in enumerate(observations(folder)):
        case = Case.model_validate(record["case"])
        finding = Finding.model_validate(record["finding"])
        answers = []
        for j in range(record["requests"]):
            raw = read_json(folder / f"case-{i:06d}" / f"response-{j}.json")
            stamps.add(raw.get("fingerprint"), raw.get("raw", []))
            if stamps.problem:
                return stamps.problem
            answers.append(Reply(**raw))
        verified = (
            case.family in ("capacity", "retrieval")
            and finding.verdict == "confirmed"
            and residency(
                case.model_copy(update={"family": "capacity"}), answers, record["details"]["group"]
            ).verdict
            == "confirmed"
        )
        checks.observe(
            case,
            finding,
            explicit_rejection=any(a.error == "capacity_failure" for a in answers),
            verified=verified,
        )
    return checks.problem
