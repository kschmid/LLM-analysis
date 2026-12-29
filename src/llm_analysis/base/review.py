"""Reviewed capacity reuse for a bounded compute-only engine change."""

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, field_validator, model_validator

from ..config import (
    Count,
    EndpointProfile,
    Generation,
    Name,
    Point,
    Positive,
    Scalar,
    Schema,
    Text,
    Versioned,
)
from ..files import CoreError, Invalid, digest, load_config, now, read_json
from ..monitoring import instant
from ..protocols import SHA
from .settings import BASE, VERSION, MeasurementProfile


class ReviewSource(Schema):
    """Paths are local to the scheduler. No private input filename enters a plan."""

    archive: Text
    review: Text


class ResourcesAtBuild(Schema):
    compiler_report_sha256: SHA
    startup_record_sha256: SHA
    spill_load_bytes: Count
    spill_store_bytes: Count
    local_bytes: Count
    workspace_bytes: Count
    minimum_free_mib: Count


class TargetBuild(Schema):
    engine_version: Text
    build: Scalar | None = None
    kernel_revision: Scalar | None = None


CHECKS = frozenset(
    {
        "device_placement",
        "runtime",
        "model_residency",
        "vision_residency",
        "slot_limits",
        "kv_layout",
        "attention",
        "context_management",
        "scheduling",
        "allocations",
        "workspace",
    }
)


class EngineeringReview(Versioned):
    """Operator attestation. External build checks remain the engine team's responsibility."""

    run_id: Name
    attempt_id: Name
    target: TargetBuild
    reviewer: Name
    reviewed_at: Text
    complete_diff_sha256: SHA
    correctness_sha256: SHA
    compute_only: bool
    unchanged: list[Name]
    startup_verified: bool
    required_free_mib: Positive
    reference: ResourcesAtBuild
    candidate: ResourcesAtBuild

    @field_validator("reviewed_at")
    @classmethod
    def timestamp(cls, value: str) -> str:
        try:
            instant(value)
        except OverflowError:
            raise ValueError("Invalid review timestamp") from None
        return value

    @field_validator("unchanged")
    @classmethod
    def checked_fields(cls, values: list[str]) -> list[str]:
        if not set(values) <= CHECKS or len(values) != len(set(values)):
            raise ValueError("use distinct known resource and execution path names")
        return sorted(values)

    def problem(self) -> str | None:
        if not self.compute_only or set(self.unchanged) != CHECKS:
            return "unconfirmed_change_scope"
        if not self.startup_verified:
            return "unconfirmed_startup_limits"
        left, right = self.reference, self.candidate
        if any(s.spill_load_bytes or s.spill_store_bytes for s in (left, right)):
            return "compiler_spills"
        if left.local_bytes != right.local_bytes or left.workspace_bytes != right.workspace_bytes:
            return "resource_requirements_changed"
        if min(left.minimum_free_mib, right.minimum_free_mib) < self.required_free_mib:
            return "insufficient_headroom"
        return None


class ObservedBoundary(Point):
    input_tokens: Positive
    framing_tokens: Count
    reserved_output: Positive
    case: Name
    observation_sha256: SHA


class CapacityProof(Schema):
    review: EngineeringReview
    manifest_sha256: SHA
    system: dict[str, Any]
    observed_at: Text
    observations: list[ObservedBoundary] = Field(min_length=1)


class CapacityDecision(Schema):
    mode: Literal["conditional", "recheck"]
    reason: Name
    target_sha256: SHA
    proof: CapacityProof | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.mode == "conditional") != (self.proof is not None):
            raise ValueError("only a reviewed change can use capacity evidence")
        return self

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "reason": self.reason,
            "sha256": digest(self.model_dump()),
            **(
                {"source": self.proof.review.run_id, "attempt": self.proof.review.attempt_id}
                if self.proof
                else {}
            ),
        }


def eligibility(profile: EndpointProfile, cfg: MeasurementProfile) -> str | None:
    options = profile.interface
    if not {"retrieval", "performance", "numerical"}.issubset(cfg.categories):
        return "missing_repeat_checks"
    if (
        not options
        or not options.probabilities
        or not options.decode_trace
        or not options.residency_trace
        or options.tokenizer == "unavailable"
    ):
        return "missing_instrumentation"
    points = profile.points()
    if not any(p.context == points[0].context for p in cfg.retrieval.selected(points)):
        return "missing_long_retrieval"
    maximum = max(p.parallelism for p in points)
    if not cfg.numerical.concurrent or not any(
        len(layout) > 1 and max(layout) < maximum for layout in cfg.numerical.layouts
    ):
        return "missing_concurrent_check"
    if not profile.deployment or not profile.deployment.hardware:
        return "missing_hardware_identity"
    return None


def target_problem(before: dict[str, Any], now: dict[str, Any], target: TargetBuild) -> str | None:
    if not before.get("deployment") or not now.get("deployment"):
        return "missing_deployment"
    # Everything else, including operator caps and the tokenizer, must still be identical.
    old = before["deployment"]
    settings = dict(old["serving_settings"])
    for key in ("build", "kernel_revision"):
        value = getattr(target, key)
        if value is not None:
            settings[key] = value
        elif key in settings:
            return "incomplete_target_identity"
    updated = {**old, "engine_version": target.engine_version, "serving_settings": settings}
    if digest({**before, "deployment": updated}) != digest(now):
        return "different_configuration"
    if digest(before) == digest(now):
        return "unchanged_build"
    return None


def _target(profile: EndpointProfile, cfg: MeasurementProfile, generation: Generation) -> str:
    return digest([profile.identity(), cfg.model_dump(), generation.model_dump()])


def _problem(proof: CapacityProof, profile: EndpointProfile, cfg: MeasurementProfile) -> str | None:
    issue = eligibility(profile, cfg) or proof.review.problem()
    if issue:
        return issue
    if instant(proof.observed_at) > instant(proof.review.reviewed_at):
        return "review_predates_measurement"
    if issue := target_problem(proof.system, profile.identity(), proof.review.target):
        return issue
    if not profile.interface or any(
        p.reserved_output != cfg.reserved_output
        or p.framing_tokens != profile.interface.framing_tokens
        or p.input_tokens + p.framing_tokens + p.reserved_output != p.context
        for p in proof.observations
    ):
        return "boundary_reservation_changed"
    needed = {(p.parallelism, p.context) for p in profile.points()}
    found = {(p.parallelism, p.context) for p in proof.observations}
    if (
        needed != found
        or len(needed) != len(proof.observations)
        or len({p.case for p in proof.observations}) != len(needed)
    ):
        return "missing_direct_boundary"
    return None


def validate_decision(
    decision: CapacityDecision,
    profile: EndpointProfile,
    cfg: MeasurementProfile,
    generation: Generation,
) -> None:
    """A trusted worker checks the exact frozen decision against its own declaration."""
    if (
        "capacity" not in cfg.categories
        or decision.target_sha256 != _target(profile, cfg, generation)
        or (decision.proof and _problem(decision.proof, profile, cfg))
    ):
        raise Invalid("The capacity review no longer matches the qualification plan")


def _stamp(path: Path) -> tuple[int, ...]:
    s = path.lstat()
    return s.st_dev, s.st_ino, s.st_ctime_ns, s.st_mtime_ns, s.st_size


class PreparedReview:
    """Do the expensive evidence reads at configuration time, outside the scheduler loop."""

    def __init__(self) -> None:
        self.proof: CapacityProof | None = None
        self.reason: str = "incomplete_evidence"
        self.generation: Generation | None = None
        self.sources: dict[Path, tuple[int, ...]] = {}

    def decision(
        self, profile: EndpointProfile, cfg: MeasurementProfile, generation: Generation
    ) -> CapacityDecision:
        proof = self.proof
        reason = self.reason
        if proof:
            issue = _problem(proof, profile, cfg)
            if generation != self.generation:
                issue = "generation_settings_changed"
            try:
                if not all(_stamp(path) == old for path, old in self.sources.items()):
                    issue = "source_changed"
            except OSError:
                issue = "source_missing"
            if issue:
                reason, proof = issue, None
        return CapacityDecision(
            mode="conditional" if proof else "recheck",
            reason=reason,
            target_sha256=_target(profile, cfg, generation),
            proof=proof,
        )

    @classmethod
    def load(
        cls, root: Path, source: ReviewSource, profile: EndpointProfile, cfg: MeasurementProfile
    ) -> Self:
        instance = cls()
        if issue := eligibility(profile, cfg):
            instance.reason = issue
            return instance
        try:
            path = root / source.review
            stamp = _stamp(path)
            review = load_config(path, EngineeringReview)
            if path.is_symlink() or stamp != _stamp(path):
                instance.reason = "review_changed"
                return instance
            instance.sources[path] = stamp
        except (CoreError, ValueError, OSError):
            instance.reason = "review_unavailable"
            return instance
        if instant(review.reviewed_at) > instant(now()):
            instance.reason = "review_in_future"
            return instance
        if issue := review.problem():
            instance.reason = issue
            return instance
        try:
            instance._inspect(root / source.archive, review, profile, cfg)
        except (
            CoreError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            OverflowError,
        ):
            # Invalid, old, absent or damaged evidence always falls back to measurement.
            instance.reason = "unverified_source"
            instance.proof = None
        return instance

    def _inspect(
        self,
        folder: Path,
        review: EngineeringReview,
        profile: EndpointProfile,
        cfg: MeasurementProfile,
    ) -> None:
        from ..analysis.probes import Series
        from ..analysis.records import Reader

        reader = Reader()
        source = reader.measurement(folder)
        archive = source.run
        if (
            archive.id != review.run_id
            or archive.manifest.status != "completed"
            or not archive.spec.ordered
            or set(archive.spec.protocols) != {BASE}
        ):
            self.reason = "different_or_unfinished_source"
            return
        if issue := target_problem(archive.spec.system, profile.identity(), review.target):
            self.reason = issue
            return
        item = next(
            (s for s in source.jobs if s.receipt and s.receipt.active.id == review.attempt_id), None
        )
        if (
            not item
            or item.status.reused
            or item.status.state != "completed"
            or not item.path
            or not item.receipt
            or item.receipt.result.grade_validity != "not_applicable"
        ):
            self.reason = "missing_original_attempt"
            return
        index = read_json(item.path / "index.json")
        if (
            index["protocol_version"] != VERSION
            or index["uncertainties"]
            or index.get("inherited_points")
        ):
            self.reason = "inconclusive_or_inherited_source"
            return
        boundaries = {(p["parallelism"], p["context"]) for p in index["verified_points"]}
        rows = Series.load(source)
        fingerprints = {
            stamp
            for probe in [*rows.probes, *(p for p, _ in rows.skipped)]
            if probe.attempt == review.attempt_id
            for stamp in probe.fingerprints
        }
        if len(fingerprints) > 1:
            self.reason = "server_fingerprint_changed"
            return
        observed = []
        for probe in rows.probes:
            if probe.attempt != review.attempt_id or probe.case.family != "capacity":
                continue
            case = probe.case
            if (
                not probe.verified
                or not probe.finding.evidence
                or not case.input_tokens
                or case.input_tokens + case.framing_tokens + case.reserved_output != case.context
                or (case.parallelism, case.context) not in boundaries
            ):
                self.reason = "inconclusive_boundary"
                return
            observed.append(
                ObservedBoundary(
                    parallelism=case.parallelism,
                    context=case.context,
                    input_tokens=case.input_tokens,
                    framing_tokens=case.framing_tokens,
                    reserved_output=case.reserved_output,
                    case=probe.finding.evidence,
                    observation_sha256=archive.manifest.files[
                        probe.evidence.removeprefix(archive.id + "/")
                    ],
                )
            )
        if not observed:
            self.reason = "missing_direct_boundary"
            return
        proof = CapacityProof(
            review=review,
            manifest_sha256=archive.checksum,
            system=archive.spec.system,
            observed_at=index["observed_at"],
            observations=observed,
        )
        if issue := _problem(proof, profile, cfg):
            self.reason = issue
            return
        # Stats are local readiness data only. The portable plan carries content hashes.
        for filename in ("manifest.json", *archive.manifest.files):
            path = archive.folder / filename
            self.sources[path] = _stamp(path)
        reader.recheck()
        self.generation = item.job.generation
        self.proof = proof
        self.reason = "reviewed_compute_change"
