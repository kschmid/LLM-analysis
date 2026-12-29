"""Portable immutable run directories and a rebuildable, derived CSV catalog."""

import contextlib
import csv
import hashlib
import io
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from . import __version__, resource_log
from .config import Name, Storage, Text, Versioned
from .environments import environment
from .files import (
    Conflict,
    IntegrityError,
    Invalid,
    atomic_bytes,
    atomic_file,
    canonical,
    digest,
    directory,
    loads,
    local,
    lock,
    mkdir,
    read_json,
    sync_dir,
    sync_tree,
    write_json,
)
from .item_evidence import accepted_item, captured
from .item_results import ATTEMPT_FIELDS, RESULT_FIELDS, project
from .planning import Job, Resolved, new_id
from .protocols import SHA
from .state import (
    FINISHED,
    Incident,
    LivePlan,
    Progress,
    Receipt,
    Reuse,
    StateStore,
    checked,
    evidence_files,
)

_csv_lock = threading.Lock()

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
    "record_kind",
    "eligible",
    "sample_count",
    "coverage",
]
RESOURCE_FIELDS += [key for key in resource_log.Reading.model_fields if key not in RESOURCE_FIELDS]


class Manifest(Versioned):
    run_id: Name
    core_version: Text
    result_format: Literal["items-v1"] | None = Field(default=None, exclude_if=lambda s: s is None)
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


def _placeholder(spec: Resolved, job: Job, progress: Progress) -> dict:
    if source := progress.reused:
        return {
            **_base_row(spec, job),
            "status": "reused",
            "identity": source.identity or job.identity,
            "source_run_id": source.run_id,
            "source_job_id": source.job_id,
            "attempt_id": source.attempt_id,
            "score": None if source.reassessment else source.score,
            "grade_validity": "under_review" if source.reassessment else source.grade_validity,
            "category": "unknown" if source.reassessment else source.category,
            "reason": progress.blocked if source.reassessment else None,
            "finished_at": source.finished_at,
        }
    return {
        **_base_row(spec, job),
        "status": progress.state,
        "grade_validity": "ungraded",
        "reason": progress.blocked,
    }


def _rows(spec: Resolved, job: Job, receipt: Receipt, retry: bool) -> tuple[dict, list[dict]]:
    active = receipt.active
    result = receipt.result
    common = {
        "job_id": job.id,
        "attempt_id": active.id,
        "worker": active.claim.worker,
        "started_at": receipt.started_at,
        "finished_at": receipt.finished_at,
    }
    metrics = canonical(result.measurements) if result.measurements else b""
    if len(metrics) > 32768:
        # The complete observations already live in the checksummed receipt.
        metrics = canonical({"$ref": f"attempts/{active.id}.json#/result/measurements"})
    row = {
        **_base_row(spec, job),
        **common,
        "identity": spec.effective_identity(
            job, active.claim.context if active.claim.reserved_parallelism else None
        ),
        **result.model_dump(exclude={"retryable", "measurements"}),
        "measurements": metrics.decode() or None,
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
            "record_kind": "sizing",
            "eligible": ",".join(obs.eligible) if obs.eligible is not None else None,
            **obs.model_dump(exclude={"peak", "impaired", "eligible"}),
            **obs.peak.model_dump(),
            "impaired": ",".join(sorted(obs.affected())),
        }
        for obs in receipt.observations
    ]
    return row, resources or [{**common, **reservation, "record_kind": "reservation"}]


def resource_rows(
    path: Path, resources: list[dict], journals: set[tuple[str, str]]
) -> Iterator[dict]:
    pending = journals.copy()
    for row in resources:
        yield row
        key = row["job_id"], row["attempt_id"]
        if key in pending:
            pending.remove(key)
            context = {
                k: row[k]
                for k in [
                    "job_id",
                    "attempt_id",
                    "worker",
                    "started_at",
                    "finished_at",
                    "reserved_cpu_vcpu",
                    "reserved_memory_mib",
                    "reserved_disk_mib",
                    "runner_cpu_vcpu",
                    "runner_memory_mib",
                    "runner_disk_mib",
                    "worker_jobs_at_start",
                    "endpoint_streams_at_start",
                ]
            }
            native = path / "native" / key[0] / key[1]
            count = 0
            for reading in resource_log.records(native):
                yield {**context, **reading}
                count += 1
            if read_json(native / "index.json").get("resource_samples") != {
                "file": resource_log.FILE,
                "rows": count,
            }:
                raise IntegrityError("Resource sample count differs from the native index")
    if pending:
        raise IntegrityError("Resource journal lacks an attempt")


def resource_csv(
    path: Path, resources: list[dict], journals: set[tuple[str, str]], *, legacy: bool = False
) -> Iterator[bytes]:
    fields = RESOURCE_FIELDS[: RESOURCE_FIELDS.index("record_kind")] if legacy else RESOURCE_FIELDS
    yield from chunks(fields, resource_rows(path, resources, journals), legacy=legacy)


def chunks(fields: list[str], rows: Iterator[dict], *, legacy: bool = False) -> Iterator[bytes]:
    out = io.StringIO(newline="")
    writer = csv.DictWriter(
        out, fieldnames=fields, lineterminator="\n", extrasaction="ignore" if legacy else "raise"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
        if out.tell() >= 65536:
            yield out.getvalue().encode()
            out.seek(0)
            out.truncate(0)
    yield out.getvalue().encode()


def write_resources(path: Path, resources: list[dict], journals: set[tuple[str, str]]) -> None:
    """The receipt stays small. Stream the verified sample files one attempt at a time."""
    with atomic_file(path / "resources.csv") as raw:
        raw.writelines(resource_csv(path, resources, journals))


ITEM_FIELDS = [
    "run_id",
    "job_id",
    "attempt_id",
    "benchmark",
    "revision",
    "task",
    "repetition",
    "item_id",
    "fingerprint",
    "metric",
    "score",
    "grade_validity",
    "category",
    "reason",
    "request",
    "evidence",
]


def item_rows(folder: Path, spec: Resolved, live: LivePlan) -> Iterator[dict[str, Any]]:
    """Reproduce the compact secondary table written through version 0.8.0."""
    for job in spec.jobs:
        if "initialization" not in spec.protocols[job.benchmark].network:
            continue
        for attempt in live.jobs[job.id].attempts:
            root = folder / "native" / job.id / attempt.id
            if not (root / "initialization.json").is_file():
                continue
            unit = read_json(root / "initialization.json")["manifest"]["units"][job.task]
            index = read_json(root / "index.json")
            receipt = checked(folder / "attempts" / f"{attempt.id}.json", Receipt, attempt.checksum)
            grade = receipt.result
            entries = {entry["id"]: entry for entry in index["items"]}
            if len(entries) != len(index["items"]):
                raise IntegrityError("Duplicate item in attempt")
            expected = {
                f"{subset}/{key}": unit["native"]["identities"][subset][i]
                for subset, ids in unit.get("samples", {}).items()
                for i, key in enumerate(ids)
            }
            if not expected:
                expected = {job.task: job.task_checksum}
            if grade.complete and set(entries) != set(expected):
                raise IntegrityError("Incomplete native item results for a completed job")
            for key, sha in expected.items():
                entry = entries.get(key, {})
                valid = accepted_item(grade, index, entry)
                if entry.get("fingerprint", sha) != sha:
                    raise IntegrityError("Native result attributed to the wrong sample")
                yield {
                    "run_id": spec.id,
                    "job_id": job.id,
                    "attempt_id": attempt.id,
                    "benchmark": job.benchmark,
                    "revision": spec.protocols[job.benchmark].definition.revision,
                    "task": job.task,
                    "repetition": job.repetition,
                    "item_id": key,
                    "fingerprint": sha,
                    "metric": entry.get("metric"),
                    "score": entry.get("score") if valid else None,
                    "grade_validity": "valid" if valid else grade.grade_validity,
                    "category": grade.category,
                    "reason": grade.reason,
                    "request": entry.get("request"),
                    "evidence": str(root.relative_to(folder) / "index.json"),
                }


def run_executor(folder: Path, manifest: Manifest) -> str:
    path = folder / "status.json"
    data = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(data).hexdigest() != manifest.files["status.json"]:
        raise IntegrityError(f"Changed archive status in {manifest.run_id}")
    return LivePlan.model_validate(loads(data)).executor


@dataclass(frozen=True)
class Tables:
    """Only keep the hashes of sealed projections during scheduling."""

    manifest: str
    results: str
    attempts: str | None = None

    @classmethod
    def from_run(cls, manifest: Manifest) -> "Tables":
        return cls(
            digest(manifest.model_dump()),
            manifest.files["results.csv"],
            manifest.files.get("attempts.csv"),
        )


def attempt_rows(folder: Path, run: str, tables: Tables) -> Iterator[dict[str, str]]:
    filename = "attempts.csv" if tables.attempts else "results.csv"
    yield from table_rows(folder / filename, run, tables.attempts or tables.results, ATTEMPT_FIELDS)


def result_rows(folder: Path, run: str, tables: Tables) -> Iterator[dict[str, str]]:
    if tables.attempts:
        yield from table_rows(folder / "results.csv", run, tables.results, RESULT_FIELDS)
        return
    # Reconstruct the item view of historic runs from their sealed inputs.
    # No migration files, endpoints or framework installation needed.
    manifest = checked(folder / "manifest.json", Manifest)
    if manifest.run_id != run or digest(manifest.model_dump()) != tables.manifest:
        raise IntegrityError(f"Changed archive manifest in {run}")
    spec = checked(folder / "plan.yaml", Resolved, manifest.spec_sha256)
    live = LivePlan.model_validate(captured(folder / "status.json", manifest.files["status.json"]))
    for row in project(folder, spec, live, attempt_rows(folder, run, tables), manifest.files):
        yield {key: "" if row.get(key) is None else str(row[key]) for key in RESULT_FIELDS}


def table_rows(path: Path, run: str, expected: str, fields: list[str]) -> Iterator[dict[str, str]]:

    # Bind the actual byte stream consumed by DictReader to the manifest. A
    # separate digest pass cannot detect a change confined to this read.
    def lines() -> Generator[str, None, None]:
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            for raw in stream:
                checksum.update(raw)
                yield raw.decode("utf-8")
        if expected and (path.is_symlink() or checksum.hexdigest() != expected):
            raise IntegrityError(f"Changed archive results in {run}")

    # Older archives can contain large inline measurements. Restore the process
    # CSV limit between records, even if a caller stops iterating early.
    file_size = path.stat().st_size
    with contextlib.closing(lines()) as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != fields:
            raise IntegrityError(f"Unexpected result columns in {run}")
        while True:
            with _csv_lock:
                previous = csv.field_size_limit()
                try:
                    csv.field_size_limit(max(file_size, previous))
                    row = next(reader, None)
                except (csv.Error, UnicodeError):
                    raise IntegrityError(f"Malformed result CSV in {run}") from None
                finally:
                    csv.field_size_limit(previous)
            if row is None:
                break
            if row["run_id"] != run or None in row or None in row.values():
                raise IntegrityError(f"Inconsistent catalog row in {run}")
            yield row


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
    historic = bool(re.fullmatch(r"0\.(?:[0-7]\.\d+|8\.0)", manifest.core_version))
    if historic != (manifest.result_format is None) or historic == ("attempts.csv" in files):
        raise IntegrityError("Run version conflicts with result tables")
    if not historic and "items.csv" in files:
        raise IntegrityError("Unexpected legacy item table")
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
    if set(live.jobs) != {job.id for job in plan.jobs}:
        raise IntegrityError("Archive job list differs from the accepted plan")
    expected: set[str] = set()
    summaries: list[dict] = []
    resources: list[dict] = []
    journals: set[tuple[str, str]] = set()
    native = {k: v for k, v in files.items() if k.startswith("native/")}
    # The canonical state sorts random job IDs. CSV rows follow the accepted plan.
    for job in plan.jobs:
        job_id = job.id
        progress = live.jobs[job_id]
        if (
            progress.active
            or progress.state not in FINISHED
            or (progress.reused and progress.attempts)
        ):
            raise IntegrityError("Invalid archived job state")
        if not progress.attempts:
            summaries.append(_placeholder(plan, job, progress))
        for ref in progress.attempts:
            receipt = checked(folder / "attempts" / f"{ref.id}.json", Receipt, ref.checksum)
            ref.verify_summary(receipt)
            a = receipt.active
            if (a.id, a.claim.job, a.claim.plan) != (ref.id, job_id, plan.id):
                raise IntegrityError("Archived receipt belongs to a different attempt")
            if ref.id in expected:
                raise IntegrityError("Repeated attempt ID")
            if ref.reassessment and ref.reassessment != receipt.recheck(
                folder / "native" / job.id / ref.id
            ):
                raise IntegrityError("Archived reassessment disagrees with the original evidence")
            summary, observations = _rows(plan, job, receipt.reviewed(ref.reassessment), ref.retry)
            if (
                historic
                and re.fullmatch(r"0\.1\.[01]", manifest.core_version)
                and receipt.result.measurements
            ):
                summary["measurements"] = canonical(receipt.result.measurements).decode()
            summaries.append(summary)
            resources.extend(observations)
            if job.staging_mib and resource_log.FILE in receipt.files:
                journals.add((job.id, ref.id))
            expected.add(ref.id)
            prefix = f"native/{job_id}/{ref.id}/"
            if any(native.pop(prefix + key, None) != value for key, value in receipt.files.items()):
                raise IntegrityError("Archived native evidence differs from the committed receipt")
    if native:
        raise IntegrityError("Unreferenced native evidence")
    if {key for key in files if key.startswith("attempts/")} != {
        f"attempts/{a}.json" for a in expected
    }:
        raise IntegrityError("Receipt set differs from archived attempts")
    attempts = "results.csv" if historic else "attempts.csv"
    if hashlib.sha256(csv_bytes(ATTEMPT_FIELDS, summaries)).hexdigest() != files[attempts]:
        raise IntegrityError("Archive result differs from the committed receipt")
    if not historic:
        items = hashlib.sha256()
        for block in chunks(RESULT_FIELDS, project(folder, plan, live, summaries, files)):
            items.update(block)
        if items.hexdigest() != files["results.csv"]:
            raise IntegrityError("Item results differ from the committed evidence")
        if (folder / "system.json").read_bytes() != canonical(
            {"endpoint_id": plan.endpoint_id, **plan.system}
        ) + b"\n":
            raise IntegrityError("System identity differs from accepted plan")
    checksum = hashlib.sha256()
    legacy = bool(re.fullmatch(r"0\.(?:[0-6]\.\d+|7\.[012])", manifest.core_version))
    for chunk in resource_csv(folder, resources, journals, legacy=legacy):
        checksum.update(chunk)
    if checksum.hexdigest() != files["resources.csv"]:
        raise IntegrityError("Resource CSV differs from committed reservations or measurements")
    if not re.fullmatch(r"0\.[0-7]\.\d+", manifest.core_version) and (
        (folder / "environment.json").read_bytes()
        != canonical(environment(folder, plan, live)) + b"\n"
    ):
        raise IntegrityError("Environment summary differs from committed evidence")
    if "items.csv" in files and (folder / "items.csv").read_bytes() != csv_bytes(
        ITEM_FIELDS, list(item_rows(folder, plan, live))
    ):
        raise IntegrityError("Normalized items differ from the committed native evidence")
    return manifest


def _safe_run(root: Path, run: str) -> Path:
    if not run.startswith("plan-") or "/" in run or "\\" in run:
        raise Invalid("Expected run ID")
    return root / run


def worker_storage(root: Path, layout: Storage) -> None:
    """An incomplete pre-upgrade scheduler snapshot must not become a worker."""
    base = root.resolve()
    local(base, ".llm-worker", "registration.json")
    for marker in ("current.json", "initialized", "plans", "coordinator.json"):
        if local(base, layout.scheduler_state, marker).exists():
            raise Conflict("Use a dedicated worker storage root")


class Authority(Versioned):
    role: Literal["scheduler", "worker"]
    instance: Name


def volumes(
    root: Path,
    layout: Storage,
    role: Literal["scheduler", "worker"] | None = None,
    *,
    publish: bool = False,
    expected: Authority | None = None,
) -> Authority | None:
    """A missing or swapped mount must never look like an empty installation.

    Publish the state identity first and the root record last. A first startup
    interrupted between these writes can retry with the committed state identity.
    """
    base = root.resolve()
    marker = local(base, ".llm-analysis-volumes.json")
    state = local(base, layout.scheduler_state)
    state_id = local(state, ".llm-analysis-volume.json")
    reference = checked(marker, Authority) if marker.exists() else None
    if expected and reference != expected:
        raise IntegrityError("Restore the original registered storage volumes")
    prior = checked(state_id, Authority) if state_id.exists() else None
    identity = reference or prior
    if not identity and not publish:
        if any(
            local(base, name, ".llm-analysis-volume.json").exists()
            for name in (layout.archive, ".llm-worker")
        ):
            raise IntegrityError("Missing state for a previously registered storage volume")
        return None
    if identity and role and identity.role != role:
        raise Conflict("Storage volume belongs to a different scheduler or worker role")
    if not identity:
        assert role
        instance = (
            read_json(local(base, ".llm-worker", "registration.json")).get("instance")
            if role == "worker"
            else new_id("volume")
        )
        if not isinstance(instance, str):
            raise IntegrityError("Missing registration identity")
        identity = Authority(role=role, instance=instance)
    if reference and reference != prior:
        raise IntegrityError("Restore the original scheduler state volume")
    if identity.role == "scheduler":
        peer = local(base, layout.archive)
        if not local(state, "current.json").is_file():
            raise IntegrityError("Missing scheduler snapshot on bound storage")
    else:
        peer = local(base, ".llm-worker")
        if (
            not local(peer, "registration.json").is_file()
            or read_json(peer / "registration.json").get("instance") != identity.instance
        ):
            raise IntegrityError("Missing worker registration on bound storage")
    peer_id = local(peer, ".llm-analysis-volume.json")
    counterpart = checked(peer_id, Authority) if peer_id.exists() else None
    if counterpart != identity and (reference or counterpart or role is None):
        raise IntegrityError("Restore the original archive or worker volume")
    if publish:
        for record in (state_id, peer_id, marker):
            if not record.exists():
                write_json(record, identity.model_dump(), replace=False)
            elif checked(record, Authority) != identity:
                raise Conflict("Conflicting storage volume identity")
    return identity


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

    def persist_incidents(self, incidents: dict[str, Incident]) -> None:
        if not incidents:
            return
        path = self.root / "diagnostics" / "incidents.json"
        payload = {key: event.model_dump() for key, event in incidents.items()}
        record = {"schema_version": 1, "incidents": payload, "sha256": digest(payload)}
        if not path.exists() or read_json(path) != record:
            write_json(path, record)

    def incidents(self) -> dict[str, Incident]:
        path = self.root / "diagnostics" / "incidents.json"
        if not path.exists():
            return {}
        record = read_json(path)
        payload = record.get("incidents")
        if not isinstance(payload, dict) or record.get("sha256") != digest(payload):
            raise IntegrityError("Invalid endpoint diagnostics")
        return {key: Incident.model_validate(value) for key, value in payload.items()}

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
            if re.fullmatch(r"jobs/job-[a-f0-9]{32}/attempts/\.tmp-[a-zA-Z0-9_-]+", name):
                orphan = path / name
                # A crash can leave an extra hard link after atomic publication.
                # Preserve unlinked temporary evidence outside disposable staging.
                if not any(
                    manifest.files.get("attempts/" + other.name) == checksum
                    and other.samefile(orphan)
                    for other in orphan.parent.glob("attempt-*.json")
                ):
                    dest = store.path / "quarantine" / run / name
                    mkdir(dest.parent)
                    if dest.exists() and not dest.samefile(orphan):
                        raise IntegrityError(f"Quarantine collision in {run}")
                    if not dest.exists():
                        os.link(orphan, dest)
                        sync_dir(dest.parent)
                orphan.unlink()
                sync_dir(orphan.parent)
                continue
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
        if directory(self.root):
            yield from sorted(path for path in self.root.iterdir() if path.name.startswith("plan-"))

    def rows(self, executor: str | None = None) -> Iterator[dict[str, str]]:
        # The CSV is always projected from verified, immutable run directories.
        for folder in self.runs():
            manifest = self.verify(folder.name)
            if executor and run_executor(folder, manifest) != executor:
                continue
            for row in attempt_rows(folder, folder.name, Tables.from_run(manifest)):
                if row["status"] != "reused":
                    yield row

    def reuse_index(self, executor: str = "external") -> dict[tuple[str, int], Reuse]:
        index: dict[tuple[str, int], Reuse] = {}
        for row in self.rows(executor):
            self.remember(index, row)
        return index

    def remember(self, index: dict[tuple[str, int], Reuse], row: dict[str, str]) -> None:
        if row["category"] in ("benchmark_defect", "configuration_error", "unknown"):
            return
        if row["grade_validity"] not in ("valid", "not_applicable"):
            return
        if row["benchmark"] == "base-analysis" and row["grade_validity"] == "not_applicable":
            # Older releases could accept conflicting capacity or server evidence.
            from .base.consistency import archived_problem, legacy_gap

            folder = self.folder(row["run_id"]) / "native" / row["job_id"] / row["attempt_id"]
            evidence = read_json(folder / "index.json")
            if not evidence.get("attempt_consistency_checked") and archived_problem(folder):
                return
            if not evidence.get("request_evidence_checked") and legacy_gap(folder, evidence):
                return
        if row["grade_validity"] == "valid" and row["score"]:
            from .bench.termination import legacy_faults

            folder = self.folder(row["run_id"]) / "native" / row["job_id"] / row["attempt_id"]
            if legacy_faults(folder, float(row["score"])):
                return
        key = row["identity"], int(row["repetition"])
        old = index.get(key)
        if (
            old is None
            or old.finished_at < row["finished_at"]
            or (old.finished_at == row["finished_at"] and old.run_id > row["run_id"])
        ):
            index[key] = Reuse(
                identity=row["identity"],
                run_id=row["run_id"],
                job_id=row["job_id"],
                attempt_id=row["attempt_id"],
                finished_at=row["finished_at"],
                score=float(row["score"]) if row["score"] else None,
                grade_validity="valid" if row["score"] else "not_applicable",
                category=row["category"] or None,
            )

    def results(self) -> Iterator[dict[str, str]]:
        """Item observations, excluding references to previously recorded observations."""
        for folder in self.runs():
            manifest = self.verify(folder.name)
            for row in result_rows(folder, folder.name, Tables.from_run(manifest)):
                if row["status"] != "reused":
                    yield row

    def rebuild(self) -> int:
        return self.write_catalog(self.results())

    def write_catalog(self, rows: Iterator[dict[str, str]]) -> int:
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
                for row in rows:
                    writer.writerow(row)
                    count += 1
            finally:
                stream.detach()
            return count

    def validate_sources(self, spec: Resolved, live: LivePlan, *, reassess: bool = False) -> None:
        """A long-running mixed plan may outlive access to its original reuse sources."""
        sources: dict[str, dict[str, Job]] = {}
        for job in spec.jobs:
            source = live.jobs[job.id].reused
            if source is None:
                continue
            folder = self.folder(source.run_id)
            if source.run_id not in sources:
                manifest = self.verify(source.run_id)
                if checked(folder / "status.json", LivePlan).executor != live.executor:
                    raise IntegrityError("Executor changed since the reused observation")
                original = checked(folder / "plan.yaml", Resolved, manifest.spec_sha256)
                sources[source.run_id] = {j.id: j for j in original.jobs}
            item = sources[source.run_id].get(source.job_id)
            receipt = checked(folder / "attempts" / f"{source.attempt_id}.json", Receipt)
            if (
                item is None
                or item.observation != job.observation
                or spec.effective_identity(
                    job,
                    receipt.active.claim.context
                    if receipt.active.claim.reserved_parallelism
                    else None,
                )
                != (source.identity or job.identity)
                or receipt.active.claim.plan != source.run_id
                or receipt.active.claim.job != source.job_id
                or receipt.active.id != source.attempt_id
                or not receipt.result.complete
                or receipt.result.score != source.score
                or receipt.result.grade_validity != source.grade_validity
                or receipt.finished_at != source.finished_at
            ):
                raise IntegrityError("Source evidence differs from the accepted reuse decision")
            if reassess or source.reassessment:
                changes = receipt.recheck(folder / "native" / source.job_id / source.attempt_id)
                if source.reassessment and source.reassessment != changes:
                    raise IntegrityError("Reassessment conflicts with the original reuse source")
                if reassess:
                    source.reassessment = changes

    def _stage(self, path: Path, store: StateStore, spec: Resolved, live: LivePlan) -> None:
        mkdir(path / "native")
        write_json(path / "system.json", {"endpoint_id": spec.endpoint_id, **spec.system})
        # JSON is a valid YAML 1.2 document and preserves scalar types on replay.
        # Preserve the accepted bytes across compatible upgrades adding schema defaults.
        original = store.plans / spec.id / "plan.json"
        checked(original, Resolved, live.spec_sha256)
        atomic_bytes(path / "plan.yaml", original.read_bytes())
        write_json(path / "status.json", live.model_dump())
        results: list[dict] = []
        initializations: dict[str, str] = {}
        resources: list[dict] = []
        journals: set[tuple[str, str]] = set()
        for job in spec.jobs:
            progress = live.jobs[job.id]
            if progress.active or progress.state not in FINISHED:
                raise IntegrityError("Cannot archive unfinished work")
            if not progress.attempts:
                results.append(_placeholder(spec, job, progress))
            for ref in progress.attempts:
                receipt = store.load_receipt(live.id, job.id, ref.id, ref.checksum)
                row, samples = _rows(spec, job, receipt.reviewed(ref.reassessment), ref.retry)
                results.append(row)
                resources.extend(samples)
                if job.staging_mib and resource_log.FILE in receipt.files:
                    journals.add((job.id, ref.id))
                if sha := receipt.files.get("initialization.json"):
                    initializations[row["evidence"] + "/initialization.json"] = sha
                source_file = store.receipt_path(live.id, job.id, ref.id)
                atomic_bytes(path / "attempts" / f"{ref.id}.json", source_file.read_bytes())
                dest = path / row["evidence"]
                shutil.copytree(store.native(receipt.active), dest, symlinks=True)
                if evidence_files(dest) != receipt.files:
                    raise IntegrityError("Native evidence changed during archival")
        write_json(path / "environment.json", environment(path, spec, live))
        atomic_bytes(path / "attempts.csv", csv_bytes(ATTEMPT_FIELDS, results))
        with atomic_file(path / "results.csv") as raw:
            raw.writelines(
                chunks(RESULT_FIELDS, project(path, spec, live, results, initializations))
            )
        write_resources(path, resources, journals)
        manifest = Manifest.model_validate(
            {
                "run_id": live.id,
                "status": live.state,
                "started_at": live.started_at,
                "finished_at": live.finished_at,
                "core_version": __version__,
                "result_format": "items-v1",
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
            if checked(target / "status.json", LivePlan) != live:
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
