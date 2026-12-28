"""Portable immutable run directories and a rebuildable, derived CSV catalog."""

import contextlib
import csv
import io
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from . import __version__
from .config import Name, Storage, Text, Versioned
from .files import (
    Conflict,
    IntegrityError,
    Invalid,
    atomic_bytes,
    atomic_file,
    canonical,
    digest,
    lock,
    mkdir,
    read_json,
    sync_dir,
    sync_tree,
    write_json,
)
from .planning import Job, Resolved
from .protocols import SHA
from .state import (
    FINISHED,
    LivePlan,
    Receipt,
    Reuse,
    StateStore,
    checked,
    evidence_files,
)

RESULT_FIELDS = [
    "run_id",
    "endpoint_id",
    "model",
    "model_revision",
    "engine",
    "engine_version",
    "quantization",
    "hardware",
    "job_id",
    "benchmark",
    "revision",
    "task",
    "repetition",
    "identity",
    "reasoning_effort",
    "attempt_id",
    "status",
    "grade_validity",
    "score",
    "category",
    "reason",
    "retry",
    "started_at",
    "finished_at",
    "worker",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "ttft_seconds",
    "latency_seconds",
    "stop_reason",
    "measurements",
    "evidence",
    "source_run_id",
    "source_job_id",
]
RESOURCE_FIELDS = [
    "job_id",
    "attempt_id",
    "worker",
    "started_at",
    "finished_at",
    "reserved_cpu_vcpu",
    "reserved_memory_mib",
    "reserved_disk_mib",
    "phase",
    "component",
    "cpu_vcpu",
    "memory_mib",
    "disk_mib",
    "reliable",
    "impaired",
    "interval_seconds",
    "sampled_at",
    "resident_mib",
    "swap_mib",
    "oom_events",
    "cpu_throttled_seconds",
    "io_pressure",
    "worker_jobs_at_start",
    "endpoint_streams_at_start",
    "runner_cpu_vcpu",
    "runner_memory_mib",
    "runner_disk_mib",
]


class Manifest(Versioned):
    run_id: Name
    core_version: Text
    spec_sha256: SHA
    status: Literal["completed", "cancelled", "incomplete"]
    started_at: Text
    finished_at: Text
    artifacts: dict[str, Any]
    files: dict[str, SHA]


def csv_bytes(fields: list[str], rows: list[dict[str, Any]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _base_row(spec: Resolved, job: Job) -> dict[str, Any]:
    deployment = spec.system.get("deployment") or {}
    return {
        "run_id": spec.id,
        "endpoint_id": spec.endpoint_id,
        "model": spec.system["model"],
        **{
            k: deployment.get(k)
            for k in ("engine", "engine_version", "model_revision", "quantization", "hardware")
        },
        "job_id": job.id,
        "benchmark": job.benchmark,
        "revision": spec.protocols[job.benchmark].definition.revision,
        "task": job.task,
        "repetition": job.repetition,
        "identity": job.identity,
        "reasoning_effort": job.generation.reasoning_effort,
    }


def _rows(spec: Resolved, job: Job, receipt: Receipt, retry: bool) -> tuple[dict, list[dict]]:
    active = receipt.active
    result = receipt.result
    common = {
        "job_id": job.id,
        "attempt_id": active.id,
        "worker": active.claim.worker,
        "started_at": active.started_at,
        "finished_at": receipt.finished_at,
    }
    row = {
        **_base_row(spec, job),
        **common,
        **result.model_dump(exclude={"retryable", "measurements"}),
        "measurements": canonical(result.measurements).decode() if result.measurements else None,
        "retry": retry,
        "status": {"valid": "graded", "not_applicable": "measured"}.get(
            result.grade_validity, "ungraded"
        ),
        "evidence": f"native/{job.id}/{active.id}",
    }
    reservation = {"reserved_" + k: v for k, v in active.claim.incremental.model_dump().items()}
    reservation.update({"runner_" + k: v for k, v in active.claim.fixed.model_dump().items()})
    reservation["worker_jobs_at_start"] = active.claim.worker_jobs_at_start
    reservation["endpoint_streams_at_start"] = active.claim.endpoint_streams_at_start
    resources = [
        {
            **common,
            **reservation,
            **obs.model_dump(exclude={"peak", "impaired"}),
            **obs.peak.model_dump(),
            "impaired": ",".join(sorted(obs.affected())),
        }
        for obs in receipt.observations
    ]
    return row, resources or [{**common, **reservation}]


def verify(folder: Path) -> Manifest:
    """Verify on a different host using only the supplied archive directory."""
    if folder.is_symlink() or not folder.is_dir():
        raise IntegrityError(f"No archive directory: {folder}")
    manifest = checked(folder / "manifest.json", Manifest)
    files = evidence_files(folder)
    files.pop("manifest.json")
    if files != manifest.files:
        changed = sorted(
            k for k in files.keys() | manifest.files.keys() if files.get(k) != manifest.files.get(k)
        )
        raise IntegrityError(f"Archive {manifest.run_id}: changed files {changed[:3]}")
    required = {
        "system.json",
        "plan.yaml",
        "environment.json",
        "results.csv",
        "resources.csv",
        "status.json",
    }
    if not required.issubset(files) or not (folder / "native").is_dir():
        raise IntegrityError("Incomplete run layout")
    plan = checked(folder / "plan.yaml", Resolved, manifest.spec_sha256)
    live = checked(folder / "status.json", LivePlan)
    if (
        manifest.run_id != plan.id
        or live.id != plan.id
        or live.state != manifest.status
        or live.spec_sha256 != manifest.spec_sha256
        or live.started_at != manifest.started_at
        or live.finished_at != manifest.finished_at
        or manifest.artifacts != {k: v.artifacts.model_dump() for k, v in plan.protocols.items()}
    ):
        raise IntegrityError("Manifest conflicts with run records")
    return manifest


def _safe_run(root: Path, run: str) -> Path:
    if not run.startswith("plan-") or "/" in run or "\\" in run:
        raise Invalid("Expected run ID")
    return root / run


def storage_at(root: Path) -> Storage | None:
    marker = root / ".llm-analysis-storage.json"
    return checked(marker, Storage) if marker.exists() else None


def bind_storage(root: Path, storage: Storage) -> None:
    """Bind the layout before locking state. A changed path must not bypass that lock."""
    marker = root / ".llm-analysis-storage.json"
    if not marker.exists():
        # If another startup wins the atomic create, check its layout below.
        with contextlib.suppress(FileExistsError):
            write_json(marker, storage.model_dump(), replace=False)
    if storage_at(root) != storage:
        raise Conflict("Storage configuration differs from the initialized root")


class Archive:
    def __init__(self, root: Path, storage: Storage):
        self.root = root / storage.archive
        self.catalog = root / storage.catalog

    def reconcile_staging(self, store: StateStore, active: set[str]) -> None:
        """Finish cleanup interrupted after dropping a plan from the live snapshot."""
        if not store.owned:
            raise Conflict("Scheduler ownership required for cleanup")
        for path in store.plans.glob("plan-*"):
            if path.name in active or not re.fullmatch(r"plan-[a-f0-9]{32}", path.name):
                continue
            if not self.folder(path.name).exists():
                # Unacknowledged submission files have no committed jobs. Leave them
                # alone. An attempt or evidence without a snapshot needs review.
                if (path / "native").exists() or any(path.glob("jobs/*/attempts/*.json")):
                    raise IntegrityError(f"Unowned attempt in scheduler state: {path.name}")
                continue
            self.clear_staging(store, path.name)

    def clear_staging(self, store: StateStore, run: str) -> None:
        if not store.owned:
            raise Conflict("Scheduler ownership required for cleanup")
        manifest = self.verify(run)
        spec = checked(self.folder(run) / "plan.yaml", Resolved, manifest.spec_sha256)
        jobs = {f"jobs/{job.id}/job.json": digest(job.model_dump()) for job in spec.jobs}
        path = store.plans / run
        for name, checksum in evidence_files(path).items():
            if name in jobs and digest(read_json(path / name)) == jobs[name]:
                continue
            if name == "plan.json":
                key = "plan.yaml"
            elif re.fullmatch(r"jobs/job-[a-f0-9]{32}/attempts/attempt-[a-f0-9]{32}\.json", name):
                key = "attempts/" + Path(name).name
            elif name.startswith("native/"):
                key = name
            else:
                raise IntegrityError(f"Unexpected staging record in {run}")
            if manifest.files.get(key) != checksum:
                raise IntegrityError(f"Unarchived evidence in {run}")
        shutil.rmtree(path)
        sync_dir(store.plans)

    def folder(self, run: str) -> Path:
        return _safe_run(self.root, run)

    def verify(self, run: str) -> Manifest:
        manifest = verify(self.folder(run))
        if run != manifest.run_id:
            raise IntegrityError("Archive stored under the wrong ID")
        return manifest

    def runs(self) -> Iterator[Path]:
        if self.root.exists():
            if not self.root.is_dir():
                raise IntegrityError("Archive root is not a directory")
            yield from sorted(self.root.glob("plan-*"))

    def rows(self) -> Iterator[dict[str, str]]:
        # The CSV is always projected from verified, immutable run directories.
        for folder in self.runs():
            self.verify(folder.name)
            with (folder / "results.csv").open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != RESULT_FIELDS:
                    raise IntegrityError(f"Unexpected result columns in {folder.name}")
                for row in reader:
                    if row["run_id"] != folder.name or None in row or None in row.values():
                        raise IntegrityError(f"Inconsistent catalog row in {folder.name}")
                    if row["status"] != "reused":
                        yield row

    def reuse_index(self) -> dict[tuple[str, int], Reuse]:
        index: dict[tuple[str, int], Reuse] = {}
        for row in self.rows():
            if row["grade_validity"] not in ("valid", "not_applicable"):
                continue
            key = row["identity"], int(row["repetition"])
            old = index.get(key)
            if old is None or old.finished_at < row["finished_at"]:
                index[key] = Reuse(
                    run_id=row["run_id"],
                    job_id=row["job_id"],
                    attempt_id=row["attempt_id"],
                    finished_at=row["finished_at"],
                    score=float(row["score"]) if row["score"] else None,
                    grade_validity="valid" if row["score"] else "not_applicable",
                    category=row["category"] or None,
                )
        return index

    def rebuild(self) -> int:
        """Serialize writers and leave the prior view intact on any read failure."""
        with (
            lock(self.catalog.with_suffix(".csv.lock"), wait=True),
            atomic_file(self.catalog) as raw,
        ):
            stream = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            count = 0
            try:
                writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS, lineterminator="\n")
                writer.writeheader()
                for row in self.rows():
                    writer.writerow(row)
                    count += 1
            finally:
                stream.detach()
            return count

    def validate_sources(self, spec: Resolved, live: LivePlan) -> None:
        """A long-running mixed plan may outlive access to its original reuse sources."""
        sources: dict[str, dict[str, Job]] = {}
        for job in spec.jobs:
            source = live.jobs[job.id].reused
            if source is None:
                continue
            folder = self.folder(source.run_id)
            if source.run_id not in sources:
                manifest = self.verify(source.run_id)
                original = checked(folder / "plan.yaml", Resolved, manifest.spec_sha256)
                sources[source.run_id] = {j.id: j for j in original.jobs}
            item = sources[source.run_id].get(source.job_id)
            receipt = checked(folder / "attempts" / f"{source.attempt_id}.json", Receipt)
            if (
                item is None
                or item.observation != job.observation
                or receipt.active.claim.plan != source.run_id
                or receipt.active.claim.job != source.job_id
                or receipt.active.id != source.attempt_id
                or not receipt.result.complete
                or receipt.result.score != source.score
                or receipt.result.grade_validity != source.grade_validity
                or receipt.finished_at != source.finished_at
            ):
                raise IntegrityError("Source evidence differs from the accepted reuse decision")

    def _stage(self, path: Path, store: StateStore, spec: Resolved, live: LivePlan) -> None:
        mkdir(path / "native")
        write_json(path / "system.json", {"endpoint_id": spec.endpoint_id, **spec.system})
        # JSON is a valid YAML 1.2 document and preserves scalar types on replay.
        # Preserve the accepted bytes across compatible upgrades adding schema defaults.
        original = store.plans / spec.id / "plan.json"
        checked(original, Resolved, live.spec_sha256)
        atomic_bytes(path / "plan.yaml", original.read_bytes())
        write_json(
            path / "environment.json",
            {
                "runtime": spec.submitted_with.model_dump(),
                "protocols": {k: p.model_dump() for k, p in spec.protocols.items()},
            },
        )
        write_json(path / "status.json", live.model_dump())
        results: list[dict] = []
        resources: list[dict] = []
        for job in spec.jobs:
            progress = live.jobs[job.id]
            if progress.active or progress.state not in FINISHED:
                raise IntegrityError("Cannot archive unfinished work")
            if progress.reused:
                source = progress.reused
                results.append(
                    {
                        **_base_row(spec, job),
                        "status": "reused",
                        "source_run_id": source.run_id,
                        "source_job_id": source.job_id,
                        "attempt_id": source.attempt_id,
                        "score": source.score,
                        "grade_validity": source.grade_validity,
                        "category": source.category,
                        "finished_at": source.finished_at,
                    }
                )
            elif not progress.attempts:
                results.append(
                    {
                        **_base_row(spec, job),
                        "status": progress.state,
                        "grade_validity": "ungraded",
                        "reason": progress.blocked,
                    }
                )
            for ref in progress.attempts:
                receipt = store.load_receipt(live.id, job.id, ref.id, ref.checksum)
                row, samples = _rows(spec, job, receipt, ref.retry)
                results.append(row)
                resources.extend(samples)
                write_json(path / "attempts" / f"{ref.id}.json", receipt.model_dump())
                dest = path / row["evidence"]
                shutil.copytree(store.native(receipt.active), dest, symlinks=True)
                if evidence_files(dest) != receipt.files:
                    raise IntegrityError("Native evidence changed during archival")
        atomic_bytes(path / "results.csv", csv_bytes(RESULT_FIELDS, results))
        atomic_bytes(path / "resources.csv", csv_bytes(RESOURCE_FIELDS, resources))
        manifest = Manifest.model_validate(
            {
                "run_id": live.id,
                "status": live.state,
                "started_at": live.started_at,
                "finished_at": live.finished_at,
                "core_version": __version__,
                "spec_sha256": live.spec_sha256,
                "files": evidence_files(path),
                "artifacts": {k: v.artifacts.model_dump() for k, v in spec.protocols.items()},
            }
        )
        write_json(path / "manifest.json", manifest.model_dump())

    def publish(self, store: StateStore, spec: Resolved, live: LivePlan) -> Path:
        """Publish only a complete archive. Recover safely across the final rename."""
        if live.state not in FINISHED or not live.finished_at:
            raise Invalid("Cannot publish an active plan")
        self.validate_sources(spec, live)
        target = self.folder(live.id)
        mkdir(self.root)
        if target.exists():
            self.verify(live.id)
            if read_json(target / "status.json") != live.model_dump():
                raise IntegrityError("Existing archive differs from final scheduler state")
            return target
        tmp = Path(tempfile.mkdtemp(dir=self.root, prefix=f".stage-{live.id}-"))
        try:
            self._stage(tmp, store, spec, live)
            sync_tree(tmp)
            verify(tmp)
            os.rename(tmp, target)
            sync_dir(self.root)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
        return target
