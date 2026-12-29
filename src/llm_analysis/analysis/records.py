"""Read the verified source evidence for each requested observation, even after reuse."""

import re
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Storage
from ..files import IntegrityError, Invalid, digest, file_digest, read_json
from ..monitoring import instant
from ..planning import Job, Resolved
from ..state import LivePlan, Progress, Receipt, checked
from ..storage import Manifest, storage_at, verify
from .model import Json, Record


@dataclass(frozen=True)
class ArchiveRecord:
    folder: Path
    manifest: Manifest
    checksum: str
    spec: Resolved
    status: LivePlan

    @property
    def id(self) -> str:
        return self.manifest.run_id

    @classmethod
    def open(cls, path: Path) -> "ArchiveRecord":
        if path.is_symlink() or not path.is_dir():
            raise Invalid(f"No readable archive at {path}")
        checksum = file_digest(path / "manifest.json")
        manifest = verify(path)
        spec = checked(path / "plan.yaml", Resolved, manifest.spec_sha256)
        status = checked(path / "status.json", LivePlan)
        if file_digest(path / "manifest.json") != checksum:
            raise IntegrityError("Measurement changed during verification")
        return cls(path, manifest, checksum, spec, status)

    def history(self, job: Job) -> list[Receipt]:
        return [
            checked(self.folder / "attempts" / (a.id + ".json"), Receipt, a.checksum)
            for a in self.status.jobs[job.id].attempts
        ]


@dataclass(frozen=True)
class Selection:
    """The requested repetition and its original attempts share one analysis unit."""

    job: Job
    status: Progress
    source: ArchiveRecord | None
    original: Job | None
    history: list[Receipt]
    error: str | None = None

    @property
    def receipt(self) -> Receipt | None:
        return self.history[-1] if self.history else None

    @property
    def path(self) -> Path | None:
        if not self.source or not self.receipt or not self.original:
            return None
        return self.source.folder / "native" / self.original.id / self.receipt.active.id

    @property
    def evidence(self) -> str:
        if self.receipt and self.source and self.original:
            return f"{self.source.id}/native/{self.original.id}/{self.receipt.active.id}"
        if self.status.reused:
            return f"{self.status.reused.run_id}/attempts/{self.status.reused.attempt_id}.json"
        assert self.source
        return f"{self.source.id}/status.json#/jobs/{self.job.id}"

    @property
    def missing(self) -> str:
        if self.error:
            return self.error
        if self.receipt:
            result = self.receipt.result
            return result.reason or result.category or result.grade_validity
        return self.status.blocked or self.status.state


@dataclass
class Measurement:
    run: ArchiveRecord
    jobs: list[Selection]
    dependencies: dict[str, str] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.run.id

    def record(self) -> Record:
        plans = self.run.spec
        observations: dict[str, Json] = {
            job.evidence: {
                "source_id": job.source.id,
                "source_manifest_sha256": job.source.checksum,
                "source_plan_finished_at": job.source.manifest.finished_at,
                "attempt": job.receipt.active.id,
                "started_at": job.receipt.started_at,
                "finished_at": job.receipt.finished_at,
                "worker_clock": job.receipt.clock,
                "reused": bool(job.status.reused),
            }
            for job in self.jobs
            if job.source and job.receipt
        }
        return Record(
            id=self.id,
            manifest_sha256=self.run.checksum,
            plan_finished_at=self.run.manifest.finished_at,
            observed_at=max(
                (o["finished_at"] for o in observations.values()), key=instant, default=None
            ),
            observations=observations,
            status=self.run.manifest.status,
            system=plans.system,
            definitions={
                "executor": self.run.status.executor,
                "core": self.run.manifest.core_version,
                "protocols": {k: p.model_dump() for k, p in plans.protocols.items()},
                "selection": plans.plan.model_dump(exclude_none=True),
                "jobs": [
                    {
                        k: v
                        for k, v in j.model_dump().items()
                        if k
                        in (
                            "benchmark",
                            "task",
                            "repetition",
                            "generation",
                            "task_checksum",
                            "timeout_seconds",
                            "timeouts",
                        )
                    }
                    for j in plans.jobs
                ],
            },
            dependencies=self.dependencies,
        )


class Reader:
    """Resolve immutable IDs in explicit stores, with no scheduler or endpoint lookup."""

    def __init__(self, root: Path | None = None, sources: list[Path] | None = None):
        self.stores = list(sources or ())
        if root:
            self.stores.append(root / (storage_at(root) or Storage()).archive)
        self.files: dict[Path, ArchiveRecord] = {}
        self.identities: dict[str, str] = {}
        self.verified: dict[str, ArchiveRecord] = {}

    def include(self, locations: list[Path]) -> None:
        """Index all explicit directories before resolving links, regardless of folder names."""
        for location in locations:
            if location.is_dir():
                self.open(location)

    def open(self, path: Path) -> ArchiveRecord:
        if path.is_symlink():
            raise IntegrityError("Choose the archive directory itself")
        path = path.resolve()
        if path not in self.files:
            archive = ArchiveRecord.open(path)
            if self.identities.setdefault(archive.id, archive.checksum) != archive.checksum:
                raise IntegrityError("Different archives claim the same measurement ID")
            self.files[path] = archive
            self.verified.setdefault(archive.id, archive)
        return self.files[path]

    def by_id(self, identity: str, near: Path | None = None) -> ArchiveRecord | None:
        if not re.fullmatch(r"plan-[a-zA-Z0-9._-]{1,120}", identity):
            raise Invalid("Expected an archive directory or a plan ID")
        stores = ([near] if near else []) + self.stores
        found = self.verified.get(identity)
        for parent in dict.fromkeys(stores):
            path = parent / identity
            if path.exists() or path.is_symlink():
                found = self.open(path)
                if found.id != identity:
                    raise IntegrityError("Source archive has a different ID")
        return found

    def _capacity_source(self, job: Job, near: Path, dependencies: dict[str, str]) -> None:
        decision = job.capacity_review
        if not decision or not decision.proof:
            return
        proof = decision.proof
        pointer = proof.review
        source = self.by_id(pointer.run_id, near)
        if source is None:
            return  # Keep the new observations and label the unverified dependency.
        if (
            source.checksum != proof.manifest_sha256
            or source.manifest.status != "completed"
            or digest(source.spec.system) != digest(proof.system)
        ):
            raise IntegrityError("Capacity source differs from the frozen review")
        for prior in source.spec.jobs:
            progress = source.status.jobs[prior.id]
            if not progress.attempts or progress.attempts[-1].id != pointer.attempt_id:
                continue
            if (
                prior.benchmark != "base-analysis"
                or progress.reused
                or progress.state != "completed"
                or source.history(prior)[-1].result.grade_validity != "not_applicable"
                or prior.generation != job.generation
            ):
                raise IntegrityError("Expected a complete original capacity measurement")
            baseline = f"native/{prior.id}/{pointer.attempt_id}/"
            index = read_json(source.folder / baseline / "index.json")
            if (
                index.get("inherited_points")
                or index.get("uncertainties")
                or index.get("observed_at") != proof.observed_at
            ):
                raise IntegrityError("Invalid capacity source record")
            for point in proof.observations:
                key = baseline + point.case + "/observation.json"
                if source.manifest.files.get(key) != point.observation_sha256:
                    raise IntegrityError("Capacity observation checksum differs")
                row = read_json(source.folder / key)
                if (
                    row["case"]["family"] != "capacity"
                    or row["finding"]["verdict"] != "confirmed"
                    or any(
                        row["case"].get(k) != v
                        for k, v in point.model_dump(exclude={"case", "observation_sha256"}).items()
                    )
                ):
                    raise IntegrityError("Mismatched original capacity point")
            dependencies[pointer.run_id] = source.checksum
            return
        raise IntegrityError("Original capacity attempt is absent")

    def measurement(self, location: Path) -> Measurement:
        if location.is_dir():
            run = self.open(location)
        else:
            resolved = self.by_id(str(location))
            if not resolved:
                raise Invalid("Measurement is unavailable")
            run = resolved
        selections = []
        dependencies = {}
        seen = set()
        jobs_by_run: dict[str, dict[str, Job]] = {}
        for job in run.spec.jobs:
            progress = run.status.jobs[job.id]
            ref = progress.reused
            if not ref:
                history = run.history(job)
                selected = Selection(job, progress, run, job, history)
            else:
                allowed = {"incomplete", "cancelled"} if ref.reassessment else {"completed"}
                if ref.run_id == run.id or progress.attempts or progress.state not in allowed:
                    raise IntegrityError("Invalid reuse chain")
                original = self.by_id(ref.run_id, run.folder.parent)
                if original is None:
                    selections.append(
                        Selection(job, progress, None, None, [], "missing_reuse_source")
                    )
                    continue
                dependencies[original.id] = original.checksum
                if original.id not in jobs_by_run:
                    jobs_by_run[original.id] = {item.id: item for item in original.spec.jobs}
                prior = jobs_by_run[original.id].get(ref.job_id)
                if (
                    not prior
                    or prior.observation != job.observation
                    or original.status.executor != run.status.executor
                    or original.spec.ordered != run.spec.ordered
                ):
                    raise IntegrityError("Source observation does not match the reused job")
                history = original.history(prior)
                if not history:
                    raise IntegrityError("Missing original attempt")
                receipt = history[-1]
                outcome = receipt.result
                claim = receipt.active.claim
                context = claim.context if claim.reserved_parallelism else None
                if (
                    receipt.active.id != ref.attempt_id
                    or not outcome.complete
                    or receipt.finished_at != ref.finished_at
                    or outcome.score != ref.score
                    or outcome.grade_validity != ref.grade_validity
                    or run.spec.effective_identity(job, context) != (ref.identity or job.identity)
                    or original.spec.effective_identity(prior, context)
                    != (ref.identity or job.identity)
                ):
                    raise IntegrityError("Unverified reuse decision")
                if ref.reassessment and ref.reassessment != receipt.recheck(
                    original.folder / "native" / prior.id / receipt.active.id
                ):
                    raise IntegrityError("Unverified reuse reassessment")
                selected = Selection(job, progress, original, prior, history)
            self._capacity_source(job, (selected.source or run).folder.parent, dependencies)
            if selected.receipt:
                identity = selected.receipt.active.id
                if identity in seen:
                    raise IntegrityError("A repetition counted the same evidence twice")
                seen.add(identity)
            selections.append(selected)
        return Measurement(run, selections, dependencies)

    def recheck(self) -> None:
        """Detect replacement, including a concurrent retirement during a long read."""
        for path, archive in self.files.items():
            if file_digest(path / "manifest.json") != archive.checksum:
                raise IntegrityError("An archive changed while reading the selection")
