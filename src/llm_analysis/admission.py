"""Pure preview and placement logic shared by submissions and the dispatcher."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from .artifacts import DatasetCache
from .files import Invalid
from .installation import Workspace
from .planning import Job, Resolved
from .resources import (
    Calibration,
    Reservation,
    Sample,
    endpoint_blocker,
    incompatible,
    reservation,
    worker_blocker,
    zero,
)
from .state import LivePlan, Reuse


@dataclass(frozen=True)
class Preview:
    spec: Resolved
    jobs: list[dict[str, Any]]
    reuse: dict[str, Reuse]
    problems: list[str]
    active_plan: str | None

    def summary(self) -> dict[str, Any]:
        return {
            "endpoint_id": self.spec.endpoint_id,
            "kind": "A" if self.spec.ordered else "B",
            "jobs": self.jobs,
            "total": len(self.jobs),
            "reusable": len(self.reuse),
            "rerun": self.spec.rerun,
            "blockers": self.problems,
            "active_plan": self.active_plan,
        }


def placements(
    workspace: Workspace,
    spec: Resolved,
    job: Job,
    history: Calibration,
    claims: list[Reservation],
    samples: dict[str, Sample],
    datasets: DatasetCache,
) -> tuple[list[Reservation], list[str]]:
    """One endpoint per plan. Place on the least occupied compatible worker."""
    local = [c for c in claims if c.plan == spec.id]
    reason = endpoint_blocker(spec.system["operating_points"], local, job)
    if reason:
        return [], [reason]
    artifacts = spec.protocols[job.benchmark].artifacts
    for dataset in artifacts.datasets:
        if not datasets.available(dataset):
            return [], [f"missing_or_corrupt_dataset/{dataset.id}/{dataset.sha256}"]
    fits = []
    blockers = []
    for worker in workspace.workers.values():
        failure = incompatible(worker, job)
        if failure is None:
            images = samples[worker.id].images
            for image in artifacts.images:
                if image.reference not in images.get(image.platform, []):
                    failure = f"missing_image/{image.platform}/{image.reference}"
                    break
        if failure is None:
            demand = reservation(worker, spec.id, job, workspace.resources, history)
            failure = worker_blocker(
                worker, workspace.resources, claims, demand, samples[worker.id]
            )
            if not failure:
                fits.append(demand)
                continue
        blockers.append(f"{worker.id}/{failure}")
    fits.sort(key=lambda c: sum(item.worker == c.worker for item in claims))
    return fits, blockers


def preview(
    workspace: Workspace,
    spec: Resolved,
    history: Calibration,
    index: dict[tuple[str, int], Reuse],
    datasets: DatasetCache,
    samples: dict[str, Sample],
    claims: list[Reservation],
    active_plan: str | None = None,
) -> Preview:
    idle = {key: Sample(used=zero(), images=samples[key].images) for key in workspace.workers}
    entries = []
    reused = {}
    problems = []
    if active_plan:
        problems.append(f"Endpoint already assigned to {active_plan}")
    for job in spec.jobs:
        origin = index.get(job.observation) if spec.reusable else None
        if origin:
            reused[job.id] = origin
        entry: dict[str, Any] = {
            "benchmark": job.benchmark,
            "task": job.task,
            "repetition": job.repetition,
            "action": "reuse" if origin else "run",
            "identity": job.identity,
            "source_run_id": origin.run_id if origin else None,
            "parallelism": job.parallelism,
            "requested_parallelism": spec.plan.entries[job.entry].parallelism,
            "endpoint_exclusive": job.requirements.exclusive,
            "isolation_reason": job.isolation_reason,
            "llm_activity": job.sources.get("llm_activity"),
            "streams_per_job": job.requirements.streams,
        }
        if not origin:
            try:
                allowed, reasons = placements(workspace, spec, job, history, [], idle, datasets)
            except Invalid as exc:
                allowed, reasons = [], [str(exc)]
            entry["eligible_workers"] = [c.worker for c in allowed]
            if allowed:
                entry["incremental"] = allowed[0].incremental.model_dump()
                entry["runner_fixed"] = allowed[0].fixed.model_dump()
                ready, held = placements(workspace, spec, job, history, claims, samples, datasets)
                entry["available_workers"] = [c.worker for c in ready]
                if not ready:
                    entry["temporary_blockers"] = held
            else:
                problems.append(f"{job.benchmark}/{job.task}: {', '.join(reasons)}")
        entries.append(entry)
    return Preview(spec, entries, reused, problems, active_plan)


def candidates(spec: Resolved, live: LivePlan) -> Iterator[Job]:
    """Strict ordering for A. B can fill free seats from later entries or repetitions."""
    for job in spec.jobs:
        progress = live.jobs[job.id]
        if progress.state == "pending":
            yield job
        if spec.ordered and progress.state in ("pending", "running"):
            return
