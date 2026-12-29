"""Summarize role-specific evidence stored under the original native attempts."""

from pathlib import Path
from typing import Any

from .bench.models import Locked
from .files import IntegrityError, digest, read_json
from .planning import Job, Protocol, Resolved
from .state import LivePlan


def verify_repository(folder: Path, protocol: Protocol, job: Job, index: dict, valid: bool) -> None:
    from .bench.mirror import confirmed

    try:
        lock = Locked.model_validate(read_json(folder / "initialization.json"))
        repo = lock.manifest.recipe.verifier_repository
        unit = lock.manifest.units[job.task]
        if (
            not repo
            or lock.sha256 != protocol.network["initialization"]["sha256"]
            or job.task_checksum != digest([lock.sha256, unit.task.checksum])
            or protocol.network["verifier_mirror"]
            != lock.manifest.recipe.environment.verifier_mirror
            or protocol.network["mirror"]
            != {
                **repo.repository.model_dump(),
                "inventory_sha256": digest(repo.model_dump()),
                "permission": lock.manifest.recipe.changes["verifier_mirror"],
            }
            or index["network"] != unit.network
        ):
            raise IntegrityError("Recorded verifier repository differs from the accepted plan")
        states = read_json(folder / "stopped.json")["containers"]
        resolution = confirmed(folder, repo, unit, states)
        if (
            (valid and (not resolution or index["validation"]))
            or index.get("verifier_resolution") != resolution
            or index["runtime_dependencies"]["verifier"]
            != ("dependency_mirror" if resolution else "unknown")
        ):
            raise IntegrityError("Missing or inconsistent verifier dependency evidence")
    except (ValueError, KeyError, TypeError):
        raise IntegrityError("Malformed verifier evidence") from None


def environment(folder: Path, spec: Resolved, live: LivePlan) -> dict[str, Any]:
    """Record actual attempts only. Reuse retains a reference to the original run."""
    attempts = {}
    for job in spec.jobs:
        protocol = spec.protocols[job.benchmark]
        initialization = protocol.network.get("initialization")
        if not initialization:
            continue
        for ref in live.jobs[job.id].attempts:
            path = folder / "native" / job.id / ref.id
            data: dict[str, Any] = {
                "task": job.task,
                "job": job.id,
                "benchmark": job.benchmark,
                "worker": ref.worker,
                "initialization_sha256": initialization["sha256"],
                "evidence": path.relative_to(folder).as_posix(),
            }
            attempts[ref.id] = data
            if not (path / "index.json").is_file():
                if ref.grade_validity == "valid" and protocol.network.get("verifier_mirror"):
                    raise IntegrityError("Missing verifier evidence")
                data["status"] = "missing"
                continue
            index = read_json(path / "index.json")
            if protocol.network.get("verifier_mirror"):
                verify_repository(path, protocol, job, index, ref.grade_validity == "valid")
            if (
                index.get("manifest_sha256") != initialization["sha256"]
                or index.get("unit") != job.task
            ):
                raise IntegrityError("Attempt environment differs from the accepted plan")
            data.update(
                {
                    k: index[k]
                    for k in ("network", "runtime_dependencies", "verifier_resolution")
                    if k in index
                }
            )
    return {
        "runtime": spec.submitted_with.model_dump(),
        "executor": live.executor,
        "protocols": {k: p.model_dump() for k, p in spec.protocols.items()},
        "attempts": attempts,
    }
