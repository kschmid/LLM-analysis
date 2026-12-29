"""Single-writer scheduler. The coordinator serializes every durable transition."""

import contextlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

from .admission import Preview, candidates, forecast, placements, preview
from .artifacts import DatasetCache
from .catalog import Catalog
from .config import Plan
from .estimates import Durations
from .execution import Outcome, Recover, Usage, Work, interrupted
from .files import Conflict, IntegrityError, Invalid, digest, directory, mkdir, now
from .installation import Workspace
from .monitoring import Activity, Monitors
from .planning import Job, Resolved, new_id, resolve, validate_resume
from .protocols import Result
from .reassessment import restore_decisions
from .resources import Binding, Observation, Reservation, Sample, learn, zero
from .state import (
    FINISHED,
    Active,
    Completed,
    Incident,
    LivePlan,
    Progress,
    Receipt,
    Resolution,
    Snapshot,
    StateStore,
    checked,
)
from .storage import Archive, Authority, bind_storage, storage_at, volumes

Stopped = Callable[[Active], bool]


def _unknown(_: Active) -> bool:
    # Losing a scheduler process is not proof of remote worker termination.
    return False


class Scheduler:
    """One owner, serialized transitions. Every issued Work already has a durable claim."""

    def __init__(
        self,
        workspace: Workspace,
        root: Path,
        usage: Usage,
        *,
        confirmed_stopped: Stopped = _unknown,
        executor: str = "external",
        recover: Recover | None = None,
    ):
        self.workspace = workspace
        self.root = root
        self.store = StateStore(root / workspace.storage.scheduler_state)
        self.archive = Archive(root, workspace.storage)
        self.catalog: Catalog | None = None
        self.authority: Authority | None = None
        self.datasets = DatasetCache(root / workspace.storage.datasets.store)
        self.monitors = Monitors(workspace.endpoints, offline=workspace.fixtures is not None)
        self.activity: dict[str, Activity] = {}
        self.last_samples: dict[str, Sample] = {}
        self.durations = Durations()
        self.coordinator_id: str | None = None
        self.usage = usage
        self.confirmed_stopped = confirmed_stopped
        self.executor = executor
        self.recover = recover
        self.snapshot = Snapshot()
        self.specs: dict[str, Resolved] = {}
        self.jobs: dict[str, Job] = {}
        self.cursor: str | None = None
        self.draining = False
        self.poisoned = False

    @contextlib.contextmanager
    def ownership(self) -> Iterator["Scheduler"]:
        bind_storage(self.root, self.workspace.storage)
        with self.store.ownership():
            if (self.root / ".llm-worker").exists():
                raise Conflict("Dedicated worker roots cannot host the scheduler")
            self.authority = None
            volumes(self.root, self.workspace.storage, "scheduler", publish=False)
            self.snapshot = self.store.read()
            if any(p.executor != self.executor for p in self.plans.values()):
                raise Conflict("Unfinished work belongs to another executor")
            if any(
                a.claim.remote and a.claim.worker not in self.workspace.remotes
                for a in self.running
            ):
                raise Conflict("Restore the worker connection for active remote attempts")
            self.poisoned = False
            self.draining = False
            self.specs.clear()
            self.jobs.clear()
            if not self.store.current.exists():
                self.snapshot.grade_policy_checked = True
                self._save()
            self.authority = volumes(self.root, self.workspace.storage, "scheduler", publish=True)
            assert self.authority
            self.activity.clear()
            self.last_samples.clear()
            self.durations = Durations()
            self._recover()
            catalog = Catalog(self.archive, self.executor)
            catalog.refresh()
            self.durations.restore(self.archive, self.store, self.executor, self.plans, self.specs)
            self.catalog = catalog
            try:
                yield self
            finally:
                self.catalog = None
                self.authority = None

    def _check(self) -> None:
        if not self.store.owned or self.poisoned:
            raise Conflict("Scheduler needs exclusive ownership and recovery")

    def _state_available(self) -> None:
        if self.authority:
            marker = self.store.current.parent / ".llm-analysis-volume.json"
            if (
                marker.is_symlink()
                or not marker.is_file()
                or not self.store.current.is_file()
                or checked(marker, Authority) != self.authority
            ):
                raise IntegrityError("Restore the original scheduler state volume")

    def _volumes(self) -> None:
        volumes(self.root, self.workspace.storage, "scheduler", expected=self.authority)

    def _save(self) -> None:
        self._check()
        try:
            # Even with an unavailable archive, retain the receipt and snapshot
            # on their original volume for replay after the mount is restored.
            self._state_available()
            self.store.save(self.snapshot)
            if self.authority:
                self._volumes()
            self.archive.persist_incidents(self.snapshot.incidents)
        except Exception:
            self.poisoned = True
            raise

    def _attach(self, spec: Resolved) -> None:
        self.specs[spec.id] = spec
        self.jobs.update({job.id: job for job in spec.jobs})

    @property
    def plans(self) -> dict[str, LivePlan]:
        return self.snapshot.plans

    @property
    def running(self) -> list[Active]:
        return [
            p.active
            for plan in self.plans.values()
            for p in plan.jobs.values()
            if p.active is not None
        ]

    def _recover(self) -> None:
        refresh = not self.snapshot.grade_policy_checked
        for live in self.plans.values():
            published = live.state in FINISHED and directory(self.archive.folder(live.id))
            spec = self.store.load_plan(live, reassess=not published)
            self._attach(spec)
            if not published:
                self.archive.validate_sources(spec, live, reassess=True)
                if self._reassess(live):
                    refresh = True
        if refresh:
            # One atomic upgrade across all endpoints. Reconcile history
            # before using it to size, block, or dispatch another job.
            restore_decisions(self.archive, self.store, self.snapshot, self.specs)
            self.snapshot.grade_policy_checked = True
            self._save()
        for live in list(self.plans.values()):
            if live.state in FINISHED:
                self._archive(live)
                continue
            for progress in live.jobs.values():
                active = progress.active
                if active is None:
                    continue
                path = self.store.receipt_path(live.id, active.claim.job, active.id)
                if path.exists():
                    receipt = self.store.load_receipt(live.id, active.claim.job, active.id)
                    if receipt.active.claim != active.claim:
                        raise IntegrityError("Recovered receipt conflicts with reservation")
                    self._consume(progress, receipt)
                elif not active.claim.remote and self.confirmed_stopped(active):
                    self._consume(progress, self._interrupted(active))
                else:
                    progress.blocked = "uncertain_ownership"
            self._validate_recovery(live)
            self._settle(live)
        self.archive.persist_incidents(self.snapshot.incidents)
        self.archive.reconcile_staging(self.store, set(self.plans))

    @staticmethod
    def _reassess(live: LivePlan) -> bool:
        """Quarantine stale decisions without executing a job the user did not request."""
        changed = False
        for progress in live.jobs.values():
            if progress.state != "completed":
                continue
            if progress.reused:
                reasons = progress.reused.reassessment
            elif progress.attempts:
                reasons = progress.attempts[-1].reassessment
            else:
                continue
            if reasons:
                progress.state = (
                    "cancelled" if progress.cancel or live.intent == "cancel" else "incomplete"
                )
                progress.blocked = sorted(reasons.values())[0]
                changed = True
        if changed and live.state == "completed":
            live.state = "incomplete"
        return changed

    def _interrupted(self, active: Active) -> Receipt:
        native = self.store.native(active)
        job = self.jobs[active.claim.job]
        if not native.is_dir() or native.is_symlink():
            raise IntegrityError("Lost in-flight attempt evidence directory")
        recovered = self.recover(active, job, native) if self.recover else None
        if recovered is None:
            protocol = self.specs[active.claim.plan].protocols[job.benchmark]
            recovered = interrupted(job, protocol, operator=bool(active.stop))
        return self._record(active, recovered)

    def lost_runner(self, active: Active) -> None:
        """Hold an unexpectedly cancelled runner's lease until normal reconciliation."""
        self._check()
        live = self.plans[active.claim.plan]
        progress = live.jobs[active.claim.job]
        if active.claim.remote or not progress.active or progress.active.id != active.id:
            raise IntegrityError("Cannot reconcile an unconfirmed worker assignment")
        progress.blocked = live.blocked = "uncertain_ownership"
        self._save()

    def reconcile(self) -> None:
        """A child can outlive the previous scheduler briefly. Its lease is authoritative."""
        self._check()
        for live in list(self.plans.values()):
            if live.blocked != "uncertain_ownership":
                continue
            changed = False
            for progress in live.jobs.values():
                active = progress.active
                if (
                    active
                    and progress.blocked == "uncertain_ownership"
                    and not active.claim.remote
                    and self.confirmed_stopped(active)
                ):
                    self._consume(progress, self._interrupted(active))
                    changed = True
            if changed:
                self._validate_recovery(live)
                self._settle(live)

    def _validate_recovery(self, live: LivePlan) -> None:
        if any(p.blocked == "uncertain_ownership" for p in live.jobs.values()):
            live.blocked = "uncertain_ownership"
            return
        live.blocked = None
        try:
            validate_resume(self.workspace, self.specs[live.id])
        except Invalid:
            live.blocked = "configuration_changed"
            return
        if live.intent == "pause" or self.specs[live.id].ordered:
            return
        # Removing the last matching worker should not strand the other B jobs.
        # Missing evidence, pressure and policy review still require intervention.
        spec = self.specs[live.id]
        for job in spec.jobs:
            progress = live.jobs[job.id]
            if progress.state != "pending":
                continue
            # Static checks use idle hosts and restored artifacts. Do not mark
            # temporary pressure, missing artifacts or review holds as failures.
            images: dict[str, list[str]] = {}
            for image in spec.protocols[job.benchmark].artifacts.images:
                images.setdefault(image.platform, []).append(image.reference)
            idle = {
                key: Sample(
                    used=zero(),
                    images=images,
                    qualified=[v[0].sha256 for v in self.workspace.prepared.values()],
                )
                for key in self.workspace.workers
            }
            possible, reasons = placements(
                self.workspace,
                spec,
                job,
                self.snapshot.history,
                [],
                idle,
                self.datasets,
                static=True,
            )
            if not possible and not any(
                marker in reason
                for reason in reasons
                for marker in ("missing_or_corrupt_dataset/", "review_required/", "No fallback")
            ):
                progress.state = "incomplete"
                progress.blocked = "unsupported_worker_after_restart/" + ", ".join(reasons)

    def prepare(
        self, plan: Plan, endpoint: str, *, rerun: bool = False, effort: str | None = None
    ) -> Preview:
        layout = storage_at(self.root)
        if layout is not None and layout != self.workspace.storage:
            raise Conflict("Storage configuration differs from the initialized root")
        self._volumes()
        current = self.snapshot if self.store.owned else self.store.read()
        if not self.store.owned and current.generation and not current.grade_policy_checked:
            # A preview must use the same calibration as the first dispatch.
            # Inspect only committed receipts in this private in-memory snapshot.
            saved = {
                live.id: self.store.load_plan(live, reassess=True)
                for live in current.plans.values()
            }
            restore_decisions(self.archive, self.store, current, saved)
        spec = resolve(self.workspace, plan, endpoint, rerun=rerun, effort=effort)
        active = next((p.id for p in current.plans.values() if p.endpoint_id == endpoint), None)
        index = {}
        if spec.reusable:
            index = (
                self.catalog.lookup(spec)
                if self.catalog
                else self.archive.reuse_index(self.executor)
            )
        claims = [
            job.active.claim
            for p in current.plans.values()
            for job in p.jobs.values()
            if job.active
        ]
        prepared = preview(
            self.workspace,
            spec,
            current.history,
            index,
            self.datasets,
            self.samples(),
            claims,
            active,
        )
        if self.draining:
            prepared.problems.append("Scheduler draining")
        return prepared

    def submit(
        self, plan: Plan, endpoint: str, *, rerun: bool = False, effort: str | None = None
    ) -> str:
        self._check()
        if self.draining:
            raise Conflict("Scheduler draining")
        current = next((p.id for p in self.plans.values() if p.endpoint_id == endpoint), None)
        if current:
            raise Conflict(f"Endpoint already assigned to {current}")
        prepared = self.prepare(plan, endpoint, rerun=rerun, effort=effort)
        if prepared.problems:
            raise Invalid("; ".join(prepared.problems[:5]))
        try:
            live = self.store.publish(
                prepared.spec, prepared.reuse, self.executor, prepared.unsupported
            )
        except OSError:
            self.poisoned = True
            raise
        self.plans[live.id] = live
        self._attach(prepared.spec)
        self._settle(live)
        return live.id

    def samples(self) -> dict[str, Sample]:
        samples = {}
        for worker in self.workspace.workers.values():
            try:
                samples[worker.id] = self.usage(worker)
            except (OSError, ValueError, TimeoutError):
                samples[worker.id] = Sample(used=zero(), stale=True)
        self.last_samples = samples
        return samples

    def issue(self) -> Work | None:
        """Reserve and persist before handing work to the executor."""
        self._check()
        if self.draining:
            return None
        if self.plans:
            self._volumes()
        ids = sorted(self.plans, key=lambda key: self.plans[key].started_at)
        if self.cursor in ids:
            pos = ids.index(self.cursor) + 1
            ids = ids[pos:] + ids[:pos]
        claims = [a.claim for a in self.running]
        samples = self.samples()
        changed = False
        for pid in ids:
            live = self.plans[pid]
            if live.state != "running" or live.blocked:
                continue
            spec = self.specs[pid]
            profile = self.workspace.endpoints.get(spec.endpoint_id)
            if not profile or profile.identity() != spec.system:
                live.blocked = "configuration_changed"
                changed = True
                continue
            queue = candidates(spec, live)
            for job in queue:
                progress = live.jobs[job.id]
                options, reasons = placements(
                    self.workspace, spec, job, self.snapshot.history, claims, samples, self.datasets
                )
                if not options:
                    reason = ", ".join(reasons)
                    if progress.blocked != reason:
                        progress.blocked = reason
                        changed = True
                    if job.requirements.exclusive and reasons == ["endpoint_exclusive"]:
                        # Drain the endpoint for this job. Filling it with later entries
                        # would keep postponing an otherwise eligible isolated job.
                        break
                    continue
                if job.capacity_review and job.capacity_review.proof:
                    # Each new repetition requires the same evidence approved at submission.
                    binding = self.workspace.capacity_reviews.get(spec.endpoint_id)
                    settings = self.workspace.measurements
                    if (
                        not binding
                        or not settings
                        or binding.decision(profile, settings, job.generation)
                        != job.capacity_review
                    ):
                        live.blocked = "configuration_changed"
                        changed = True
                        break
                self.cursor = pid
                try:
                    choice = options[0]
                    if not spec.ordered:
                        from itertools import chain

                        group = forecast(
                            self.workspace,
                            spec,
                            chain([job], queue),
                            self.snapshot.history,
                            claims,
                            samples,
                            self.datasets,
                        )
                        if job.id not in group:
                            progress.blocked = "placement_changed"
                            changed = True
                            break
                        choice = group[job.id]
                    return self._reserve(spec, job, progress, choice)
                except OSError:
                    self.poisoned = True
                    raise
        if changed:
            self._save()
        return None

    def _reserve(self, spec: Resolved, job: Job, progress: Progress, claim: Reservation) -> Work:
        if claim.worker in self.workspace.remotes:
            agent = self.last_samples[claim.worker].agent
            if not agent or not self.coordinator_id:
                raise Conflict("No verified connection to this worker")
            claim.remote = Binding(
                instance=agent.instance,
                owner=self.coordinator_id,
                resource_policy=digest(self.workspace.resources.model_dump()),
            )
            active = Active(
                id=new_id("attempt"), started_at=now(), claim=claim, runtime=agent.runtime
            )
        else:
            active = Active(id=new_id("attempt"), started_at=now(), claim=claim)
        if job.staging_mib:
            active.claim.assigned_attempt = active.id
        mkdir(self.store.native(active))
        progress.blocked = None
        progress.state = "running"
        progress.active = active
        self._save()
        self.activity[active.id] = Activity(last_activity_at=active.started_at)
        return Work(
            job.model_copy(deep=True),
            spec.protocols[job.benchmark].model_copy(deep=True),
            self.workspace.profile(spec.endpoint_id).model_copy(deep=True),
            self.workspace.workers[claim.worker].model_copy(deep=True),
            active.model_copy(deep=True),
            len(progress.attempts) + 1,
            self.store.native(active),
            self.activity[active.id],
        )

    def finish(self, active: Active, outcome: Outcome) -> bool:
        """Only accept the current attempt. Duplicate or stale reports have no effect."""
        self._check()
        live = self.plans.get(active.claim.plan)
        if not live:
            return False
        progress = live.jobs.get(active.claim.job)
        if not progress or not progress.active or progress.active.id != active.id:
            return False
        if progress.active.claim != active.claim:
            raise IntegrityError("Result does not match the reservation")
        try:
            self._state_available()
            receipt = self._record(progress.active, outcome)
        except Invalid:
            raise
        except Exception:
            self.poisoned = True
            raise
        try:
            self._consume(progress, receipt)
            if live.blocked == "uncertain_ownership":
                self._validate_recovery(live)
            self._settle(live)
        except Exception:
            self.poisoned = True
            raise
        return True

    def _record(self, active: Active, outcome: Outcome) -> Receipt:
        try:
            result = Result.model_validate(outcome.result.model_dump())
            observations = [
                Observation.model_validate(o.model_dump()) for o in outcome.observations
            ]
        except ValueError:
            raise Invalid("Malformed worker report") from None
        if result.grade_validity == "not_applicable" and not self.specs[active.claim.plan].ordered:
            raise Invalid("An unscored measurement cannot satisfy a benchmark job")
        learn({}, self.jobs[active.claim.job], observations, valid=False)
        return self.store.record(
            active, result, observations, expected=outcome.files, interval=outcome.interval
        )

    def _resolve_incidents(self, endpoint: str, event: Resolution) -> None:
        for incident in self.snapshot.incidents.values():
            if (
                incident.endpoint == endpoint
                and event.kind in incident.resolve_on
                and incident.precedes(event)
                and (not incident.resolution or incident.resolution.at > event.at)
            ):
                incident.resolution = event

    def verified_restart(self, endpoint: str, evidence_id: str) -> None:
        """Register a confirmed endpoint restart, never inferred from scheduler startup."""
        self._check()
        self.workspace.profile(endpoint)
        self._resolve_incidents(
            endpoint, Resolution(kind="verified_restart", at=now(), evidence=evidence_id)
        )
        self._save()

    def _consume(self, progress: Progress, receipt: Receipt) -> None:
        active = receipt.active
        live = self.plans[active.claim.plan]
        spec = self.specs[live.id]
        job = self.jobs[active.claim.job]
        changes = receipt.recheck(self.store.native(active))
        effective = receipt.reviewed(changes)
        result = effective.result
        valid = result.complete
        if result.grade_validity == "not_applicable" and not spec.ordered:
            raise IntegrityError("An unscored measurement cannot satisfy a benchmark job")
        learn(
            self.snapshot.history,
            job,
            receipt.observations,
            valid=valid,
            policy=self.workspace.resources,
            decisions=active.claim.sizing,
        )
        endpoint = live.endpoint_id
        prior = self.snapshot.latest_success.get(endpoint)
        if result.category == "endpoint_unavailable":
            self.snapshot.incidents[active.id] = Incident(
                endpoint=endpoint,
                at=receipt.finished_at,
                clock=receipt.clock,
                received_at=receipt.received_at,
                resolve_on=list(self.workspace.recovery.endpoint_unavailable.resolve_on),
            )
            if prior:
                self._resolve_incidents(endpoint, prior)
        elif valid and spec.uses_endpoint(job):
            success = Resolution(
                kind="successful_run",
                at=receipt.finished_at,
                evidence=active.id,
                clock=receipt.clock,
                dispatched_at=active.started_at,
            )
            if prior is None or prior.at < success.at:
                self.snapshot.latest_success[endpoint] = success
            self._resolve_incidents(endpoint, success)
        self.activity.pop(active.id, None)
        self.durations.add(spec, job, effective)
        progress.active = None
        progress.blocked = None
        can_retry = (
            result.retryable
            and job.retry_allowed
            and sum(r.retry for r in progress.attempts) < spec.max_retries
        )
        withheld = bool(
            active.claim.remote
            and result.category == "operator_interruption"
            and result.reason == "withheld_before_start"
        )
        interrupted_by_pause = active.stop == "pause" and (
            result.category == "operator_interruption"
            or (
                result.category == "infrastructure_failure"
                and result.reason == "scheduler_interrupted"
            )
        )
        if valid:
            progress.state = "completed"
        elif live.intent == "cancel" or progress.cancel or active.stop == "cancel":
            progress.state = "cancelled"
        elif withheld or interrupted_by_pause or can_retry:
            progress.state = "pending"
        else:
            progress.state = "incomplete"
            progress.blocked = result.reason or result.category
        progress.attempts.append(
            Completed(
                id=active.id,
                checksum=digest(receipt.model_dump()),
                reassessment=changes,
                staged_bytes=sum(
                    (self.store.native(active) / name).stat().st_size for name in receipt.files
                )
                if self.workspace.remotes
                else None,
                grade_validity=result.grade_validity,
                reason=result.reason,
                stop_requested=active.stop,
                worker=active.claim.worker,
                started_at=receipt.started_at,
                category=result.category,
                finished_at=receipt.finished_at,
                retry=bool(can_retry and progress.state == "pending" and not interrupted_by_pause),
            )
        )

    def control(
        self, action: Literal["pause", "resume", "cancel"], target: str, *, immediate: bool = False
    ) -> None:
        self._check()
        if action == "resume" and self.draining and self.running:
            raise Conflict("Global pause is still draining")
        if action == "resume" and immediate:
            raise Invalid("Resume has no immediate mode")
        if action == "resume" and target == "all":
            paused = [p for p in self.plans.values() if p.intent == "pause"]
            if any(p.state == "pausing" for p in paused):
                raise Conflict("Still draining")
            for plan in paused:
                self._validate_recovery(plan)
                if plan.blocked:
                    raise Conflict(plan.blocked)
            for plan in paused:
                plan.intent = "run"
                self._validate_recovery(plan)
                self._settle(plan)
            self._save()
            self.draining = False
            return
        if action == "pause" and target == "all":
            self.draining = True
            for live in self.plans.values():
                if live.intent != "cancel":
                    self._pause(live, immediate)
            self._save()
            return
        if action == "cancel" and target in self.jobs:
            live = next(p for p in self.plans.values() if target in p.jobs)
            self._cancel(live.jobs[target], immediate)
        else:
            if target not in self.plans:
                raise Conflict("Expected an active plan or cancellable job")
            live = self.plans[target]
            if action == "cancel":
                live.intent = "cancel"
                for progress in live.jobs.values():
                    self._cancel(progress, immediate)
            elif live.intent == "cancel":
                raise Conflict("Cancellation is terminal")
            elif action == "pause":
                self._pause(live, immediate)
            elif action == "resume":
                if live.state == "pausing":
                    raise Conflict("Still draining")
                self._validate_recovery(live)
                if live.blocked:
                    raise Conflict(live.blocked)
                live.intent = "run"
                self._validate_recovery(live)
                self.draining = False
            else:
                raise Invalid("Unknown control")
        self._settle(live)

    @staticmethod
    def _pause(live: LivePlan, immediate: bool) -> None:
        live.intent = "pause"
        live.state = "paused"
        for p in live.jobs.values():
            if p.state == "pending":
                # Dispatch is suspended. Transient placement blockers belong to
                # the previous scheduling pass and are recomputed on resume.
                p.blocked = None
            if p.active:
                live.state = "pausing"
                if immediate and p.active.stop is None:
                    p.active.stop = "pause"

    @staticmethod
    def _cancel(p: Progress, immediate: bool) -> None:
        if p.state in FINISHED:
            return
        p.cancel = True
        if p.active:
            if immediate:
                p.active.stop = "cancel"
        else:
            p.state = "cancelled"
            p.blocked = None

    def _settle(self, live: LivePlan) -> None:
        running = any(p.active for p in live.jobs.values())
        states = {p.state for p in live.jobs.values()}
        if states <= FINISHED:
            if live.intent == "cancel" or "cancelled" in states:
                live.state = "cancelled"
            elif "incomplete" in states:
                live.state = "incomplete"
            else:
                live.state = "completed"
            live.finished_at = now()
        elif live.intent == "pause":
            live.state = "pausing" if running else "paused"
        elif live.intent == "cancel":
            live.state = "cancelling"
        else:
            live.state = "running"
        self._save()
        if live.state in FINISHED:
            self._archive(live)

    def _archive(self, live: LivePlan) -> None:
        spec = self.specs[live.id]
        try:
            self._volumes()
            published = self.archive.folder(live.id)
            if directory(published):
                # If rename succeeded before an interruption, its diagnostic
                # snapshot can predate the latest incident reconciliation.
                live.incidents = checked(published / "status.json", LivePlan).incidents
            else:
                live.incidents = {
                    ref.id: self.snapshot.incidents[ref.id].model_copy(deep=True)
                    for p in live.jobs.values()
                    for ref in p.attempts
                    if ref.id in self.snapshot.incidents
                }
            self.archive.publish(self.store, spec, live)
            self._volumes()
            if self.catalog:
                self.catalog.refresh(live.id)
            self._volumes()
            del self.plans[live.id]
            self._save()
        except Exception:
            self.poisoned = True
            raise
        self.durations.close(live.id)
        del self.specs[live.id]
        for job in spec.jobs:
            del self.jobs[job.id]
        # Only this plan's verified, redundant staging copy is disposable.
        try:
            self._volumes()
            self.archive.clear_staging(self.store, live.id)
        except Exception:
            self.poisoned = True
            raise
