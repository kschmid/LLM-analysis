"""Rebuild affected scheduler decisions once when adopting the stricter grade checks."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from .files import IntegrityError
from .monitoring import instant
from .planning import Job, Resolved
from .resources import Observation, Sizing, rebuild_sizing
from .state import LivePlan, Receipt, Resolution, Snapshot, StateStore, checked
from .storage import Archive


@dataclass
class Entry:
    job: Job
    sizing: list[Sizing]
    at: str
    aid: str
    valid: bool
    readings: list[Observation]


def _prior(
    archive: Archive,
    store: StateStore,
    state: Snapshot,
    specs: dict[str, Resolved],
) -> Iterator[tuple[Resolved, Job, Receipt, bool]]:
    """Only original attempts contribute. A crash can leave two copies of one plan."""
    published: set[str] = set()
    for folder in archive.runs():
        manifest = archive.verify(folder.name)
        published.add(folder.name)
        status = checked(folder / "status.json", LivePlan)
        spec = checked(folder / "plan.yaml", Resolved, manifest.spec_sha256)
        for job in spec.jobs:
            for ref in status.jobs[job.id].attempts:
                receipt = checked(folder / "attempts" / f"{ref.id}.json", Receipt, ref.checksum)
                rejected = ref.reassessment or receipt.recheck(folder / "native" / job.id / ref.id)
                yield spec, job, receipt, bool(rejected)

    for pid, live in state.plans.items():
        if pid in published:
            continue
        spec = specs[pid]
        for job in spec.jobs:
            for ref in live.jobs[job.id].attempts:
                receipt = checked(store.receipt_path(pid, job.id, ref.id), Receipt, ref.checksum)
                yield spec, job, receipt, bool(ref.reassessment)


def restore_decisions(
    archive: Archive,
    store: StateStore,
    state: Snapshot,
    specs: dict[str, Resolved],
) -> None:
    """Keep archived judgments intact while deriving future decisions from verified outcomes."""
    invalid: set[str] = set()
    successes: dict[str, list[Resolution]] = defaultdict(list)
    affected: set[str] = set()
    history: dict[str, list[Entry]] = defaultdict(list)
    seen: set[str] = set()
    for spec, job, receipt, rejected in _prior(archive, store, state, specs):
        aid = receipt.active.id
        if aid in seen:
            raise IntegrityError("Repeated attempt while rebuilding resource history")
        seen.add(aid)
        valid = receipt.result.complete and not rejected
        if receipt.result.complete:
            if rejected:
                affected.add(job.calibration_key)
            if rejected or not spec.uses_endpoint(job):
                invalid.add(aid)
            else:
                successes[spec.endpoint_id].append(
                    Resolution(
                        kind="successful_run",
                        at=receipt.finished_at,
                        evidence=aid,
                        clock=receipt.clock,
                        dispatched_at=receipt.active.started_at,
                    )
                )
        if job.staging_mib or receipt.observations:
            history[job.calibration_key].append(
                Entry(
                    job,
                    receipt.active.claim.sizing,
                    receipt.received_at or receipt.finished_at,
                    aid,
                    valid,
                    receipt.observations,
                )
            )

    for key in affected:
        ordered = sorted(history[key], key=lambda entry: (instant(entry.at), entry.aid))
        if ordered:
            rebuild_sizing(
                state.history,
                ((entry.job, entry.sizing, entry.readings, entry.valid) for entry in ordered),
            )
    for endpoint, prior in list(state.latest_success.items()):
        if prior.evidence in invalid:
            del state.latest_success[endpoint]
            if choices := successes[endpoint]:
                state.latest_success[endpoint] = max(choices, key=lambda event: event.at)
    for incident in state.incidents.values():
        event = incident.resolution
        if event and event.kind == "successful_run" and event.evidence in invalid:
            # Incidents belong to the endpoint that did the work. A different
            # endpoint may have referenced the historical observation.
            incident.resolution = min(
                (choice for choice in successes[incident.endpoint] if incident.precedes(choice)),
                key=lambda choice: choice.at,
                default=None,
            )
