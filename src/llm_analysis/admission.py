"""Pure preview and placement logic shared by submissions and the dispatcher."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from .artifacts import DatasetCache
from .base.settings import BASE
from .files import Invalid
from .installation import Workspace
from .planning import Job, Resolved
from .resources import (
    Calibration,
    Reservation,
    Sample,
    compatible_platform,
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
    unsupported: dict[str, str]

    def summary(self) -> dict[str, Any]:
        return {
            "endpoint_id": self.spec.endpoint_id,
            "kind": "A" if self.spec.ordered else "B",
            "jobs": self.jobs,
            "total": len(self.jobs),
            "reusable": len(self.reuse),
            "rerun": self.spec.rerun,
            "blockers": self.problems,
            "unsupported": len(self.unsupported),
            "active_plan": self.active_plan,
        }


def admit(
    workspace: Workspace,
    spec: Resolved,
    job: Job,
    history: Calibration,
    claims: list[Reservation],
    sample: Sample,
    datasets: DatasetCache,
    *,
    static: bool = False,
) -> tuple[Reservation | None, list[str]]:
    """Check this endpoint and the shared local host before reserving a job."""
    from .host import client_error

    client_issue = (
        client_error(workspace.profile(spec.endpoint_id))
        if (job.benchmark == BASE and not static)
        else None
    )
    if client_issue:
        return None, [client_issue]
    local = [c for c in claims if c.plan == spec.id]
    reason = endpoint_blocker(spec.system["operating_points"], local, job)
    if reason:
        return None, [reason]
    artifacts = spec.protocols[job.benchmark].artifacts
    for dataset in artifacts.datasets:
        if not datasets.available(dataset):
            return None, [f"missing_or_corrupt_dataset/{dataset.id}/{dataset.sha256}"]

    worker = workspace.worker
    failure = incompatible(worker, job)
    if failure is None:
        images = sample.images
        selected = artifacts.images
        if job.benchmark in workspace.prepared:
            frozen = workspace.prepared[job.benchmark][0]
            if frozen.sha256 not in sample.qualified:
                failure = "unverified_installation/" + job.benchmark
                if job.benchmark in sample.qualification_errors:
                    failure += "/" + sample.qualification_errors[job.benchmark]
            if job.task in sample.absent.get(frozen.sha256, {}):
                failure = "missing_image/" + sample.absent[frozen.sha256][job.task]
            if failure is None:
                from .bench.qualification import native_limits
                from .bench.relay import compatible

                try:
                    native_limits(frozen, job.task, job.requirements)
                    compatible(
                        workspace.profile(spec.endpoint_id),
                        job.generation,
                        frozen.manifest,
                        task=job.task,
                        local_credentials=not static,
                    )
                except Invalid as exc:
                    failure = "incompatible_endpoint/" + str(exc)
            selected = frozen.manifest.refs(job.task)
        for image in selected:
            if failure is not None:
                break
            if not compatible_platform(worker, image.platform):
                failure = f"image_platform/{image.platform}"
                break
            if image.reference not in images.get(image.platform, []):
                failure = f"missing_image/{image.platform}/{image.reference}"
                break
    if failure:
        return None, [f"{worker.id}/{failure}"]
    try:
        demand = reservation(worker, spec.id, job, workspace.resources, history)
    except Invalid as exc:
        return None, [f"{worker.id}/{exc}"]
    failure = worker_blocker(worker, workspace.resources, claims, demand, sample)
    return (None, [f"{worker.id}/{failure}"]) if failure else (demand, [])


def forecast(
    workspace: Workspace,
    spec: Resolved,
    jobs: Iterator[Job],
    history: Calibration,
    claims: list[Reservation],
    sample: Sample,
    datasets: DatasetCache,
) -> dict[str, Reservation]:
    """Pack one feasible group under the same rules as the next dispatch."""
    if spec.ordered:
        return {}
    chosen: dict[str, Reservation] = {}
    points = spec.system["operating_points"]
    limit = max(p["parallelism"] for p in points)
    streams = sum(c.streams for c in claims if c.plan == spec.id)
    locks = {k for c in claims for k in c.locks}
    for job in jobs:
        if streams >= limit or (chosen and job.requirements.exclusive):
            break
        if locks.intersection(job.requirements.locks):
            continue
        choice, _ = admit(
            workspace, spec, job, history, [*claims, *chosen.values()], sample, datasets
        )
        if not choice:
            continue
        chosen[job.id] = choice
        streams += choice.streams
        locks.update(choice.locks)
        if choice.exclusive:
            break
    if chosen:
        # Never charge queued or serialized work against this context. Later
        # arrivals must preserve each active reservation until release.
        context = max(p["context"] for p in points if p["parallelism"] >= streams)
        for item in chosen.values():
            item.reserved_parallelism = streams
            item.context = context
    return chosen


def preview(
    workspace: Workspace,
    spec: Resolved,
    history: Calibration,
    index: dict[tuple[str, int], Reuse],
    datasets: DatasetCache,
    sample: Sample,
    claims: list[Reservation],
    active_plan: str | None = None,
) -> Preview:
    idle = Sample(
        used=zero(),
        images=sample.images,
        qualified=sample.qualified,
        absent=sample.absent,
        qualification_errors=sample.qualification_errors,
    )
    entries = []
    reused = {}
    problems = []
    unsupported = {}
    blocked = {}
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
            "timeouts": job.timeouts,
            "request_timeout_kind": job.sources.get("request_timeout"),
            "request_timeout_scope": job.sources.get("request_timeout_scope"),
            "isolation_reason": job.isolation_reason,
            "llm_activity": job.sources.get("llm_activity"),
            "streams_per_job": job.requirements.streams,
            **({"capacity_review": job.capacity_review.summary()} if job.capacity_review else {}),
        }
        if not origin:
            try:
                allowed, reasons = admit(workspace, spec, job, history, [], idle, datasets)
            except Invalid as exc:
                allowed, reasons = None, [str(exc)]
            entry["eligible_workers"] = [allowed.worker] if allowed else []
            if allowed:
                entry["incremental"] = allowed.incremental.model_dump()
                entry["runner_fixed"] = allowed.fixed.model_dump()
                ready, held = admit(workspace, spec, job, history, claims, sample, datasets)
                entry["available_workers"] = [ready.worker] if ready else []
                if not ready:
                    entry["temporary_blockers"] = held
            else:
                entry["reason"] = ", ".join(reasons)
                if any(
                    marker in entry["reason"]
                    for marker in (
                        "missing_image/",
                        "unverified_installation/",
                        "missing_or_corrupt_dataset/",
                        "review_required/",
                        "No fallback",
                    )
                ):
                    blocked[job.id] = entry["reason"]
                    entry["action"] = "blocked"
                else:
                    entry["action"] = "unsupported"
                    unsupported[job.id] = entry["reason"]
        entries.append(entry)
    if not spec.ordered:
        # A solitary item keeps the full profile after reuse or exclusions.
        # Only match a reduced-window observation when that window is planned.
        eligible = {j.id for j in spec.jobs} - reused.keys() - unsupported.keys() - blocked.keys()
        for match in (True, False):
            pending = {
                j.id: (item, j)
                for item, j in zip(entries, spec.jobs, strict=True)
                if j.id in eligible
            }
            while pending:
                group = forecast(
                    workspace, spec, (j for _, j in pending.values()), history, [], idle, datasets
                )
                if not group:
                    raise Invalid("No feasible operating point for validated jobs")
                for job_id, claim in group.items():
                    item, job = pending.pop(job_id)
                    item["reserved_context"] = claim.context
                    identity = spec.effective_identity(job, claim.context)
                    item["identity"] = identity
                    origin = (
                        index.get((identity, job.repetition)) if spec.reusable and match else None
                    )
                    if origin:
                        reused[job.id] = origin
                        item.update(action="reuse", source_run_id=origin.run_id)
            if not eligible.intersection(reused):
                break
            eligible -= reused.keys()
    # Independent B tasks can still complete when some items require a different
    # worker. Reject a wholly unusable plan or a broken ordered sequence.
    refused = {**unsupported, **blocked}
    if spec.ordered or len(refused) == len(entries):
        problems.extend(
            f"{j.benchmark}/{j.task}: {refused[j.id]}" for j in spec.jobs if j.id in refused
        )
    return Preview(spec, entries, reused, problems, active_plan, unsupported)


def candidates(spec: Resolved, live: LivePlan) -> Iterator[Job]:
    """Strict ordering for A. B can fill free seats from later entries or repetitions."""
    for job in spec.jobs:
        progress = live.jobs[job.id]
        if progress.state == "pending":
            yield job
        if spec.ordered and progress.state in ("pending", "running"):
            return
