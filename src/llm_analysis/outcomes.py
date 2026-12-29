"""Seal and validate worker handoffs for any type of measurement."""

from pathlib import Path

from .execution import Outcome, Work
from .files import IntegrityError, digest, file_digest, read_json, regular, write_json
from .planning import Job
from .protocols import Result
from .resources import Observation
from .state import Active, evidence_files


def commit_outcome(work: Work, result: Result) -> Outcome:
    return seal(work.active, work.job, work.native, result, [])


def seal(
    active: Active, job: Job, native: Path, result: Result, observations: list[Observation]
) -> Outcome:
    files = evidence_files(native)
    record = {
        "attempt_id": active.id,
        "job_id": job.id,
        "identity": job.identity,
        "result": result.model_dump(),
        "index": file_digest(native / "index.json"),
        "files": files,
        "observations": [o.model_dump() for o in observations],
    }
    write_json(native / "outcome.json", {**record, "_sha256": digest(record)}, replace=False)
    return Outcome(
        result, observations, files={**files, "outcome.json": file_digest(native / "outcome.json")}
    )


def recover_outcome(active: Active, job: Job, native: Path) -> Outcome | None:
    path = native / "outcome.json"
    if not regular(path):
        return None
    data = read_json(path)
    checksum = data.pop("_sha256", None)
    files = evidence_files(native)
    files.pop("outcome.json")
    if (
        checksum != digest(data)
        or data["attempt_id"] != active.id
        or data["job_id"] != job.id
        or data["identity"] != job.identity
        or data["index"] != file_digest(native / "index.json")
        or files != data.get("files")
    ):
        raise IntegrityError("Recovered outcome differs from the original job")
    return Outcome(
        Result.model_validate(data["result"]),
        [Observation.model_validate(o) for o in data.get("observations", [])],
        files={**files, "outcome.json": file_digest(path)},
    )
