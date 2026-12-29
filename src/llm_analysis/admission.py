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
    reserved,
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


def placements(
    workspace: Workspace,
    spec: Resolved,
    job: Job,
    history: Calibration,
    claims: list[Reservation],
    samples: dict[str, Sample],
    datasets: DatasetCache,
    *,
    static: bool = False,
) -> tuple[list[Reservation], list[str]]:
    """One endpoint per plan. Place on the least occupied compatible worker."""
    from .remote.checks import client_error, difference

    client_issue = (
        client_error(workspace.profile(spec.endpoint_id))
        if (
            job.benchmark == BASE
            and not static
            and workspace.remotes.keys() != workspace.workers.keys()
        )
        else None
    )
    if client_issue and not workspace.remotes:
        return [], [client_issue]
    local = [c for c in claims if c.plan == spec.id]
    reason = endpoint_blocker(spec.system["operating_points"], local, job)
    if reason:
        return [], [reason]
    artifacts = spec.protocols[job.benchmark].artifacts
    dataset_issue = None
    if workspace.remotes.keys() != workspace.workers.keys():
        for dataset in artifacts.datasets:
            if not datasets.available(dataset):
                dataset_issue = f"missing_or_corrupt_dataset/{dataset.id}/{dataset.sha256}"
                break
    if dataset_issue and not workspace.remotes:
        return [], [dataset_issue]
    fits = []
    blockers = []
    for worker in workspace.workers.values():
        failure = incompatible(worker, job)
        remote = worker.id in workspace.remotes
        if not failure:
            if remote and not static:
                failure = difference(workspace, worker, samples[worker.id], spec, job)
                if failure in (
                    "worker_unreachable",
                    "worker_unavailable",
                    "worker_busy",
                    "worker_recovering",
                ):
                    failure = "unverified_installation/" + failure
            elif not remote:
                failure = client_issue or dataset_issue
        if failure is None:
            images = samples[worker.id].images
            selected = artifacts.images
            if job.benchmark in workspace.prepared:
                frozen = workspace.prepared[job.benchmark][0]
                if frozen.sha256 not in samples[worker.id].qualified:
                    failure = "unverified_installation/" + job.benchmark
                    if job.benchmark in samples[worker.id].qualification_errors:
                        failure += "/" + samples[worker.id].qualification_errors[job.benchmark]
                if job.task in samples[worker.id].absent.get(frozen.sha256, {}):
                    failure = "missing_image/" + samples[worker.id].absent[frozen.sha256][job.task]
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
                            local_credentials=not (remote or static),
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
        if failure is None:
            try:
                demand = reservation(worker, spec.id, job, workspace.resources, history)
            except Invalid as exc:
                blockers.append(f"{worker.id}/{exc}")
                continue
            if remote:
                # The worker's scratch space and images stay on its own host.
                # Reserve a runner's output twice on the coordinator until the
                # exact transfer size is known (staging plus publication).
                demand.coordinator_disk_mib = (
                    2 * workspace.resources.fallbacks["runner_fixed"].disk_mib
                )
            free = samples[worker.id].coordinator_disk_mib
            if free is not None:
                combined = [*claims, demand]
                held = sum(c.coordinator_disk_mib or 0 for c in combined)
                # Budget is expressed as twice the smaller volume when state
                # and archive differ. Each local reservation needs a full
                # allocation on the state volume as well as publication room.
                held += (
                    2
                    * reserved([c for c in combined if c.worker not in workspace.remotes]).disk_mib
                )
                if free < held:
                    blockers.append(f"{worker.id}/coordinator_disk_mib")
                    continue
            failure = worker_blocker(
                worker, workspace.resources, claims, demand, samples[worker.id]
            )
            if not failure:
                fits.append(demand)
                continue
        blockers.append(f"{worker.id}/{failure}")
    fits.sort(key=lambda c: sum(item.worker == c.worker for item in claims))
    return fits, blockers


def forecast(
    workspace: Workspace,
    spec: Resolved,
    jobs: Iterator[Job],
    history: Calibration,
    claims: list[Reservation],
    samples: dict[str, Sample],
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
        options, _ = placements(
            workspace, spec, job, history, [*claims, *chosen.values()], samples, datasets
        )
        if not options:
            continue
        choice = options[0]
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
    samples: dict[str, Sample],
    claims: list[Reservation],
    active_plan: str | None = None,
) -> Preview:
    idle = {
        key: Sample(
            used=zero(),
            images=samples[key].images,
            agent=samples[key].agent,
            connection_error=samples[key].connection_error,
            qualified=samples[key].qualified,
            absent=samples[key].absent,
            qualification_errors=samples[key].qualification_errors,
        )
        for key in workspace.workers
    }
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
