"""Join remote execution and durable worker receipts to the single scheduler."""

import asyncio
import contextlib
import time
from pathlib import Path

from ..application import Execution, executor_id
from ..config import Name, Versioned, Worker
from ..execution import Outcome, Work
from ..files import CoreError, IntegrityError, Invalid, digest, joined, validate, write_json
from ..installation import Workspace
from ..monitoring import Activity
from ..planning import new_id
from ..protocols import Result
from ..provenance import runtime
from ..resources import Binding, Sample, expired, reserved, zero
from ..scheduler import Scheduler
from ..service import SchedulerService
from ..state import Active, LivePlan, Receipt, checked
from .checks import suite_key, verify_host
from .link import Link, LinkError
from .protocol import Dispatch, Request, State, Ticket, seal, ticket
from .transfer import Space, receive


class Coordinator(Versioned):
    id: Name


def transferred_bytes(native: Path, outcome: Outcome) -> int:
    return sum((native / name).stat().st_size for name in outcome.files or {})


def confirmed(engine: Scheduler, key: Ticket, checksum: str) -> bool:
    """Only acknowledge a committed, present, intact copy including all native evidence."""

    def archived() -> Receipt:
        folder = engine.archive.folder(key.plan)
        engine.archive.verify(key.plan)
        completed = checked(folder / "status.json", LivePlan)
        ref = next(r for r in completed.jobs[key.job].attempts if r.id == key.attempt)
        return checked(folder / "attempts" / f"{ref.id}.json", Receipt, ref.checksum)

    try:
        # Capture the atomically published snapshot. It may move to the archive
        # while we read, in which case a later poll will check the archive.
        engine._volumes()
        plan = engine.store.read().plans.get(key.plan)
        if plan:
            ref = next(r for r in plan.jobs[key.job].attempts if r.id == key.attempt)
            receipt = engine.store.load_receipt(key.plan, key.job, ref.id, ref.checksum)
        else:
            receipt = archived()
        proof = seal(
            key, Outcome(receipt.result, receipt.observations, receipt.files, receipt.interval)
        )
        engine._volumes()
        return ticket(receipt.active) == key and proof == checksum
    except (OSError, ValueError, CoreError, KeyError, StopIteration):
        return False


class Cluster(SchedulerService):
    def __init__(self, workspace: Workspace, root: Path):
        locals_ = workspace.workers.keys() - workspace.remotes.keys()
        if len(locals_) > 1:
            raise Invalid("Only one native worker may run on the scheduler machine")
        if locals_:
            verify_host(workspace.workers[next(iter(locals_))])
        self.local = Execution(workspace, root)
        self.links = {
            key: Link(peer, may_launch=self.may_launch) for key, peer in workspace.remotes.items()
        }
        self.latest: dict[str, tuple[float, Sample]] = {}
        self.pollers: list[asyncio.Task] = []
        self.notifying: dict[str, asyncio.Task[None]] = {}
        self.connected: dict[str, str] = {}
        self.transfer = asyncio.Lock()
        self.transferred: dict[str, int] = {}
        self.incoming_extra = 0
        engine = Scheduler(
            workspace,
            root,
            self.sample,
            executor=executor_id(workspace),
            confirmed_stopped=self.local.stopped,
            recover=self.local.recover,
        )
        super().__init__(engine, self.local, startup=self.local.initialize if locals_ else None)

    def space(self, *, transfer: bool = False) -> Space:
        pending = sum(
            r.staged_bytes or 0
            for plan in self.engine.plans.values()
            for progress in plan.jobs.values()
            for r in progress.attempts
        )
        pending += sum(self.transferred.get(a.id, 0) for a in self.engine.running)
        # Admission counts concurrent claims separately, including forecast jobs.
        local = (
            reserved([a.claim for a in self.engine.running if not a.claim.remote]).disk_mib
            if transfer
            else 0
        )
        # Until publication both copies need space. While receiving, replace a
        # low initial estimate with the index's actual size for new admissions.
        extra = (local << 20) if transfer else self.incoming_extra
        return Space(
            self.engine.store.path,
            self.engine.archive.root,
            self.engine.workspace.resources.headroom.disk_percent,
            pending + extra,
            extra,
        )

    def _interrupt(self) -> None:
        super()._interrupt()
        for active in self.engine.running:
            if (
                active.stop
                and active.claim.remote
                and active.id in self.pending
                and active.id not in self.notifying
            ):
                # Best effort now. follow() repeats the durable instruction
                # until it has proof the worker stopped or completed the job.
                task = asyncio.create_task(
                    self._notify(
                        active.claim.worker,
                        Request(action="interrupt", ticket=ticket(active), stop=active.stop),
                    )
                )
                self.notifying[active.id] = task

    async def _notify(self, worker: str, req: Request) -> None:
        with contextlib.suppress(CoreError, OSError, TimeoutError, ValueError):
            await self.links[worker](req)

    async def _harvest(self) -> None:
        await super()._harvest()
        for attempt in self.notifying.keys() - self.pending.keys():
            if self.notifying[attempt].done():
                self.notifying.pop(attempt).result()
        for attempt in self.transferred.keys() - self.pending.keys():
            del self.transferred[attempt]

    def sample(self, worker: Worker) -> Sample:
        available = self.space().admission()
        if worker.id not in self.links:
            return self.local.usage(worker).model_copy(update={"coordinator_disk_mib": available})
        if worker.id in self.latest:
            stamp, data = self.latest[worker.id]
            lifetime = max(5, self.links[worker.id].remote.poll_seconds * 3)
            if time.monotonic() - stamp < lifetime:
                return data.model_copy(
                    update={
                        "coordinator_disk_mib": available,
                        "stale": data.stale or expired(data, lifetime),
                    }
                )
        return Sample(used=zero(), stale=True, connection_error="worker_unreachable")

    def coordinator(self, *, preview: bool) -> None:
        path = self.engine.store.path / "coordinator.json"
        if path.exists():
            self.engine.coordinator_id = checked(path, Coordinator).id
        elif not preview:
            record = Coordinator(id=new_id("scheduler"))
            if any(a.claim.remote for a in self.engine.running):
                raise IntegrityError("Lost coordinator identity for active remote work")
            write_json(path, record.model_dump(), replace=False)
            self.engine.coordinator_id = record.id

    async def ack(self, worker: str, key: Ticket, proof: str) -> None:
        link = self.links[worker]
        response = validate(State, await link(Request(action="ack", ticket=key, checksum=proof)))
        if response.ticket != key or response.state != "acknowledged":
            raise IntegrityError("Worker rejected acknowledgement")

    async def refresh(self, key: str, *, preview: bool = False) -> None:
        link = self.links[key]
        try:
            started = time.monotonic()
            raw = await link(Request(action="sample"))
            sample = validate(Sample, raw["sample"])
            pending = [validate(State, x) for x in raw["pending"]]
            agent = sample.agent
            if not agent or agent.worker.id != key:
                raise LinkError("worker_identity")
            if agent.owner and agent.owner != self.engine.coordinator_id:
                raise LinkError("other_coordinator")
            async with self.serial:
                expected = {
                    a.claim.remote.instance
                    for a in self.engine.running
                    if a.claim.worker == key and a.claim.remote
                }
            if key in self.connected:
                expected.add(self.connected[key])
            if expected - {agent.instance}:
                raise LinkError("worker_instance_changed")
            # Bind a compatible worker before accepting a plan, including work paused
            # before its first dispatch. Preview must never acquire a worker.
            owner = self.engine.coordinator_id
            if (
                not preview
                and not agent.owner
                and owner
                and self.engine.store.owned
                and agent.worker == self.engine.workspace.workers[key]
                and agent.runtime.source_sha256 == runtime().source_sha256
                and agent.resource_policy == digest(self.engine.workspace.resources.model_dump())
                and agent.runtime.core == runtime().core
                and agent.fixture == (self.engine.workspace.fixtures is not None)
                and any(
                    agent.endpoints.get(name) == digest(profile.identity())
                    for name, profile in self.engine.workspace.endpoints.items()
                )
                and any(
                    agent.suites.get(suite) == suite_key(self.engine.workspace, suite)
                    for suite in self.engine.workspace.definitions
                )
            ):
                if pending:
                    raise LinkError("unclaimed_worker_job")
                binding = Binding(
                    instance=agent.instance, owner=owner, resource_policy=agent.resource_policy
                )
                reply = await link(Request(action="sample", registration=binding))
                bound = validate(Sample, reply["sample"])
                if (
                    not bound.agent
                    or bound.agent.owner != owner
                    or bound.agent.instance != agent.instance
                    or bound.agent.worker != agent.worker
                    or reply["pending"]
                ):
                    raise LinkError("worker_identity")
                sample = bound
            async with self.serial:
                active = {a.id: ticket(a) for a in self.engine.running if a.claim.remote}
            for state in pending:
                entry = state.ticket
                if (
                    entry.binding.instance != agent.instance
                    or entry.binding.owner != self.engine.coordinator_id
                ):
                    raise LinkError("worker_identity")
                if entry.attempt in active:
                    if active[entry.attempt] != entry:
                        raise LinkError("assignment_changed")
                    continue
                if preview:
                    continue
                if not state.completion:
                    raise LinkError("unclaimed_worker_job")
                proof = state.completion.seal
                if not await asyncio.to_thread(confirmed, self.engine, entry, proof):
                    raise LinkError("unverified_worker_evidence")
                await self.ack(key, entry, proof)
            self.connected[key] = agent.instance
            self.latest[key] = started, sample
        except (CoreError, ValueError, KeyError, TypeError, OSError) as exc:
            code = str(exc) if isinstance(exc, LinkError) else "worker_unavailable"
            self.latest[key] = (
                time.monotonic(),
                Sample(used=zero(), stale=True, connection_error=code),
            )

    async def monitor(self, worker: str) -> None:
        while True:
            await asyncio.sleep(self.links[worker].remote.poll_seconds)
            await self.refresh(worker)
            self.wake.set()

    async def _initialize(self) -> None:
        self.coordinator(preview=False)
        await super()._initialize()
        await asyncio.gather(*(self.refresh(k) for k in self.links))
        for active in self.engine.running:
            if active.claim.remote:
                activity = Activity(phase="reconciling", last_activity_at=active.started_at)
                self.engine.activity[active.id] = activity
                task = asyncio.create_task(self.follow(active, activity, None))
                task.add_done_callback(lambda _: self.wake.set())
                self.pending[active.id] = active, task
        self.pollers = [asyncio.create_task(self.monitor(k)) for k in self.links]

    async def preview(self) -> dict[str, Sample]:
        self.coordinator(preview=True)
        try:
            await super()._initialize()
            await asyncio.gather(*(self.refresh(k, preview=True) for k in self.links))
            return {
                key: self.sample(w)
                if key in self.links
                else self.local.native.runtime.sample(w, preview=True)
                if self.local.native
                else Sample(used=zero())
                for key, w in self.engine.workspace.workers.items()
            }
        finally:
            await asyncio.gather(*(link.close() for link in self.links.values()))

    async def ownership(self, active: Active, *, known: bool) -> None:
        async with self.serial:
            plan = self.engine.plans[active.claim.plan]
            progress = plan.jobs[active.claim.job]
            if self.closing or (progress.blocked == "uncertain_ownership") != known:
                return

            def change() -> None:
                progress.blocked = None if known else "uncertain_ownership"
                self.engine._validate_recovery(plan)
                self.engine._save()

            if self.writer:
                await self.transaction(change)
            else:
                # A Python caller can also drive follow under manual ownership.
                await joined(change)
            self.wake.set()

    def draining(self, key: Ticket) -> bool:
        live = self.engine.plans.get(key.plan)
        return bool(
            self.stopping
            or self.engine.draining
            or not live
            or live.intent != "run"
            or live.jobs[key.job].cancel
        )

    async def may_launch(self, request: Request) -> bool:
        async with self.serial:
            key = request.ticket
            if not key or self.draining(key) or self.engine.poisoned or self.closing:
                return False
            active = self.engine.plans[key.plan].jobs[key.job].active
            return bool(active and not active.stop and ticket(active) == key)

    async def _execute(self, work: Work) -> Outcome:
        if not work.active.claim.remote:
            return await super()._execute(work)
        async with self.serial:
            launch = Dispatch.from_work(work, self.engine.specs[work.active.claim.plan].ordered)
        return await self.follow(work.active, work.activity, launch)

    async def follow(self, active: Active, activity: Activity, launch: Dispatch | None) -> Outcome:
        key = ticket(active)
        link = self.links[active.claim.worker]
        native = self.engine.store.native(active)
        await self.ownership(active, known=launch is not None)
        rejected = False
        while True:
            async with self.serial:
                current = self.engine.plans[key.plan].jobs[key.job].active
                if not current or ticket(current) != key:
                    raise IntegrityError("Remote reservation changed during execution")
                stop = current.stop
                draining = self.draining(key)
            if stop:
                req = Request(action="interrupt", ticket=key, stop=stop)
            elif launch and not draining:
                req = Request(action="dispatch", launch=launch, ticket=key)
            else:
                req = Request(action="observe", ticket=key)
            try:
                response = validate(State, await link(req))
                if response.ticket != key:
                    raise IntegrityError("Worker reported a different attempt")
                if response.state == "absent":
                    async with self.serial:
                        draining = self.draining(key)
                    if stop or draining:
                        return Outcome(
                            Result(
                                grade_validity="ungraded",
                                category="operator_interruption",
                                reason="withheld_before_start",
                            )
                        )
                    if rejected:
                        return Outcome(
                            Result(
                                grade_validity="ungraded",
                                category="configuration_error",
                                reason="invalid_assignment",
                            )
                        )
                    return Outcome(
                        Result(
                            grade_validity="ungraded",
                            category="infrastructure_failure",
                            reason="assignment_not_received",
                            retryable=True,
                        )
                    )
                if response.state == "waiting" and launch is not None:
                    activity.mark("waiting_for_worker")
                elif response.state == "running":
                    await self.ownership(active, known=True)
                    launch = None
                    if not response.activity:
                        raise LinkError("invalid_worker_reply")
                    activity.remote = response.activity.model_dump()
                    activity.last_activity_at = response.activity.last_activity_at
                    activity.last_activity_source = response.activity.last_activity_source
                elif (
                    response.state == "ready"
                    and response.completion
                    and response.completion.ticket == key
                ):
                    activity.remote = None
                    activity.mark("evidence_transfer")
                    async with self.transfer:

                        async def capacity(size: int, claim=active.claim) -> Space:
                            async with self.serial:
                                estimate = (claim.coordinator_disk_mib or 0) << 19
                                self.incoming_extra = max(0, size - estimate)
                                return self.space(transfer=True)

                        try:
                            outcome = await receive(link, response.completion, native, capacity)
                            size = await joined(transferred_bytes, native, outcome)
                            async with self.serial:
                                self.transferred[key.attempt] = size
                            return outcome
                        finally:
                            async with self.serial:
                                self.incoming_extra = 0
                else:
                    raise LinkError("worker_review_required")
            except (CoreError, OSError, ValueError, KeyError, TypeError) as exc:
                if isinstance(exc, LinkError) and str(exc) in (
                    "invalid_assignment",
                    "assignment_too_large",
                ):
                    rejected = True
                launch = None
                activity.remote = None
                if isinstance(exc, Invalid) and str(exc) == "insufficient_evidence_space":
                    activity.phase = "insufficient_evidence_space"
                else:
                    activity.phase = "reconciling"
                await self.ownership(active, known=False)
            await asyncio.sleep(0.5)

    async def _finalize(self) -> None:
        tasks = [*self.pollers, *self.notifying.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        try:
            await super()._finalize()
            if not self.engine.poisoned and self.pollers:
                with contextlib.suppress(CoreError, OSError):
                    await asyncio.gather(*(self.refresh(k) for k in self.links))
        finally:
            await asyncio.gather(*(link.close() for link in self.links.values()))
