"""Resolve requested selections into stable work and independent observation keys."""

from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field, TypeAdapter

from .base.review import CapacityDecision, validate_decision
from .base.settings import BASE
from .config import (
    Component,
    Definition,
    EndpointProfile,
    Generation,
    Limits,
    LLMActivity,
    Name,
    Plan,
    Positive,
    Quantity,
    Requirements,
    Resources,
    Schema,
    Text,
    Versioned,
    WorkerRequirements,
    architecture,
)
from .deadlines import evalscope_clocks, provenance
from .files import Invalid, digest, read_json
from .installation import Workspace
from .protocols import SHA, Artifacts, Task
from .provenance import Runtime, runtime
from .roster import Roster, snapshot

# Exact aliases are data, independent of any runner and of the transport address.
DEFAULT_ACTIVITY = TypeAdapter(dict[Name, LLMActivity]).validate_python(
    read_json(Path(__file__).with_name("benchmark_defaults.json"))
)


def isolation(
    bm: Definition, task: Task, *, deadline: bool = False
) -> tuple[LLMActivity, str | None]:
    """The strongest evidence wins. Missing timing evidence never implies low activity."""
    activities = (
        bm.llm_activity,
        task.llm_activity,
        DEFAULT_ACTIVITY.get(bm.benchmark.casefold(), "unknown"),
    )
    if "high" in activities:
        return "high", "high_llm_activity"
    if "low" in activities:
        return "low", None
    timed = (
        deadline or bm.timed or task.timed or bm.request_timeout_seconds or bm.task_timeout_seconds
    )
    return "unknown", "timed_unknown_activity" if timed else None


def observed_timeouts(workspace: Workspace, name: str, task: str) -> dict[str, float]:
    """Report the scopes resolved by initialization. Execution stays with the framework."""
    bm = workspace.definitions[name]
    if name == BASE and workspace.measurements:
        return {"request": workspace.measurements.request_timeout_seconds}
    limits: dict[str, Any] = {
        "request": bm.request_timeout_seconds,
        "task": bm.task_timeout_seconds,
    }
    if name in workspace.prepared:
        manifest = workspace.prepared[name][0].manifest
        native = manifest.units[task].native
        limits.pop("task")
        if manifest.recipe.harbor:
            settings = manifest.configuration.get("resolved", {})
            agent = (settings.get("agents") or [{}])[0]
            options = {"agent": agent, "verifier": settings.get("verifier", {})}
            for role, cfg in options.items():
                seconds = cfg.get("override_timeout_sec") or native.get(role, {}).get("timeout_sec")
                if seconds is None:
                    continue
                scale = settings.get(role + "_timeout_multiplier")
                if scale is None:
                    scale = settings.get("timeout_multiplier", 1)
                limits[role] = min(seconds, cfg.get("max_timeout_sec") or seconds) * scale
            for phase, duration in (
                ("agent_setup", agent.get("override_setup_timeout_sec")),
                ("environment_build", native.get("environment", {}).get("build_timeout_sec")),
            ):
                scale = settings.get(phase + "_timeout_multiplier")
                if duration is not None:
                    limits[phase] = duration * (
                        scale if scale is not None else settings.get("timeout_multiplier", 1)
                    )
        else:
            clocks = evalscope_clocks(native)
            if (
                bm.request_timeout_seconds
                and clocks.get("request", bm.request_timeout_seconds) != bm.request_timeout_seconds
            ):
                raise Invalid("Configured and resolved request deadlines differ")
            limits.update(clocks)
    return {
        key: float(value)
        for key, value in limits.items()
        if type(value) in (float, int) and value > 0
    }


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex}"


class Job(Versioned):
    id: Name
    entry: int = Field(ge=0)
    benchmark: Name
    task: Text
    task_checksum: SHA
    repetition: Positive
    parallelism: Positive
    requirements: Requirements
    identity: SHA
    calibration_key: SHA
    capacity_review: CapacityDecision | None = Field(default=None, exclude_if=lambda s: s is None)
    generation: Generation
    sources: dict[str, Name]
    retry_allowed: bool
    timeout_seconds: Positive | None = None
    timeouts: dict[Name, Quantity] = Field(default_factory=dict, exclude_if=lambda d: not d)
    staging_mib: int = Field(default=0, ge=0, exclude_if=lambda n: n == 0)

    @property
    def isolation_reason(self) -> str | None:
        return self.sources.get("endpoint_isolation") or (
            "protocol" if self.requirements.exclusive else None
        )

    @property
    def observation(self) -> tuple[str, int]:
        return self.identity, self.repetition


class Protocol(Schema):
    definition: Definition
    harness: Text
    harness_version: Text
    scorer: Text
    network: dict[str, Any]
    artifacts: Artifacts

    @property
    def prepared(self) -> bool:
        """A third-party suite may name a harness without using our native integration."""
        return "initialization" in self.network


class Resolved(Versioned):
    id: Name
    plan: Plan
    endpoint_id: Name
    system: dict[str, Any]
    protocols: dict[Name, Protocol]
    rosters: dict[Name, Roster] = Field(default_factory=dict, exclude_if=lambda x: not x)
    jobs: list[Job] = Field(min_length=1)
    rerun: bool
    max_retries: int = Field(ge=0)
    submitted_with: Runtime
    replay_run: Name | None = Field(default=None, exclude_if=lambda s: s is None)
    corpus_digest: SHA | None = Field(default=None, exclude_if=lambda s: s is None)
    resource_policy: Resources
    effort_override: Name | None = None

    @property
    def reusable(self) -> bool:
        return not self.rerun and self.system.get("deployment") is not None

    @property
    def ordered(self) -> bool:
        return self.plan.measurements is not None

    def uses_endpoint(self, job: Job) -> bool:
        roster = self.rosters.get(job.benchmark)
        if roster and roster.provider == "harbor":
            return roster.details.get("agent") not in (None, "oracle")
        # A pre-roster native Harbor receipt alone does not establish participation.
        protocol = self.protocols[job.benchmark]
        return not (protocol.prepared and protocol.definition.provider == "harbor")

    def effective_identity(self, job: Job, context: int | None) -> str:
        # The maximum supported window at the workload's required stream
        # count is implicit in the original identity. Any reduction is material.
        if self.ordered or context is None:
            return job.identity
        full = max(
            p["context"]
            for p in self.system["operating_points"]
            if p["parallelism"] >= job.requirements.streams
        )
        return job.identity if context == full else digest([job.identity, "context", context])

    def execution_signature(self) -> str:
        # Keep the location and credentials free to change, even during recovery.
        return digest(
            {
                "system": self.system,
                "jobs": [j.model_dump(exclude={"id", "sources", "timeouts"}) for j in self.jobs],
            }
        )


def _phases(default: Requirements, task: Requirements) -> dict[str, list[Component]]:
    if "phases" not in task.model_fields_set:
        return default.phases
    if "phases" not in default.model_fields_set:
        return task.phases
    result = {
        phase: {item.id: item for item in components}
        for phase, components in default.phases.items()
    }
    for phase, components in task.phases.items():
        merged = result.setdefault(phase, {})
        for item in components:
            previous = merged.get(item.id)
            if previous is None:
                merged[item.id] = item
                continue
            if previous.kind != item.kind:
                raise Invalid("Conflicting resource component kinds")
            bounds = {}
            for name in Limits.model_fields:
                floor = max(getattr(x.minimum, name) or 0 for x in (previous, item))
                highest = [
                    getattr(x.maximum, name) for x in (previous, item) if getattr(x.maximum, name)
                ]
                cap = min(highest) if highest else None
                if cap is not None and floor > cap:
                    raise Invalid("Task resource minimum exceeds a binding limit")
                bounds[name] = (floor or None, cap)
            merged[item.id] = Component(
                id=item.id,
                kind=item.kind,
                dedicated=previous.dedicated or item.dedicated,
                minimum=Limits.model_validate({k: v[0] for k, v in bounds.items()}),
                maximum=Limits.model_validate({k: v[1] for k, v in bounds.items()}),
            )
    return {phase: list(parts.values()) for phase, parts in result.items()}


def _requirements(default: Requirements, task: Requirements | None) -> Requirements:
    if task is None:
        return default
    a, b = default.worker, task.worker
    if (
        (a.os and b.os and a.os != b.os)
        or (a.arch and b.arch and architecture(a.arch) != architecture(b.arch))
        or (a.cpu_vendor and b.cpu_vendor and a.cpu_vendor.casefold() != b.cpu_vendor.casefold())
    ):
        raise Invalid("Conflicting task and benchmark worker requirements")
    return Requirements(
        worker=WorkerRequirements(
            os=a.os or b.os,
            arch=a.arch or b.arch,
            cpu_vendor=a.cpu_vendor or b.cpu_vendor,
            instructions=sorted(set(a.instructions + b.instructions)),
            capabilities=sorted(set(a.capabilities + b.capabilities)),
        ),
        context=max(default.context, task.context),
        streams=max(default.streams, task.streams),
        exclusive=default.exclusive or task.exclusive,
        locks=sorted(set(default.locks + task.locks)),
        phases=_phases(default, task),
    )


def resolved_protocol(workspace: Workspace, name: str) -> Protocol:
    bm = workspace.definitions[name]
    suite = workspace.suites[name]
    return Protocol(
        definition=bm,
        harness=suite.harness,
        harness_version=suite.harness_version,
        scorer=suite.scorer,
        network=workspace.network(bm.benchmark),
        artifacts=suite.artifacts,
    )


def _generation(
    profile: EndpointProfile,
    bm: Definition,
    override: str | None,
    plan: str | None,
    default: str | None,
) -> tuple[Generation, str]:
    layers = {
        "cli": override,
        "plan": plan,
        "endpoint": profile.reasoning_effort,
        "benchmark": bm.generation.reasoning_effort,
        "installation": default,
    }
    source, effort = next(((k, v) for k, v in layers.items() if v), ("unsupported", None))
    if profile.supports_effort and not effort:
        raise Invalid("Set reasoning effort for this endpoint")
    if not profile.supports_effort:
        if override or plan or bm.generation.reasoning_effort or profile.reasoning_effort:
            raise Invalid("Explicit reasoning effort unsupported by this profile")
        effort, source = None, "unsupported"
    generation = Generation.model_validate(
        {**bm.generation.model_dump(), "reasoning_effort": effort}
    )
    for limit in generation.published_token_limits:
        if limit.revision is None:
            limit.revision = bm.revision
    return generation, source


def resolve(
    workspace: Workspace,
    plan: Plan,
    endpoint_id: str,
    *,
    rerun: bool = False,
    effort: str | None = None,
    dispatched_review: CapacityDecision | None = None,
) -> Resolved:
    profile = workspace.profile(endpoint_id)
    system = profile.identity()
    protocols: dict[str, Protocol] = {}
    jobs: list[Job] = []
    selected: set[tuple[str, str, int]] = set()
    for entry, selection in enumerate(plan.entries):
        name = selection.name
        if name not in workspace.definitions:
            raise Invalid(f"Unknown benchmark {name}")
        bm = workspace.definitions[name]
        if (name == BASE and not plan.measurements) or (
            plan.measurements
            and name != BASE
            and (
                workspace.measurements or workspace.suites[name].harness in ("harbor", "evalscope")
            )
        ):
            raise Invalid(
                "Choose base-analysis in measurements and established suites in benchmarks"
            )
        suite = workspace.suites[name]
        tasks = {item.id: item for item in suite.tasks}
        ids = selection.tasks or list(tasks)
        if any(task not in tasks for task in ids):
            raise Invalid(f"Unknown task selection in {name}")
        count = selection.repetitions or bm.required_repetitions or 1
        if bm.required_repetitions and bm.required_repetitions != count:
            raise Invalid(f"{name} requires {bm.required_repetitions} repetitions")
        protocol = resolved_protocol(workspace, name)
        protocols[name] = protocol
        generation, source = _generation(
            profile, bm, effort, selection.reasoning_effort, workspace.reasoning_effort
        )
        if name == BASE and workspace.measurements and not workspace.replay:
            requested_sweep = workspace.measurements.retrieval.sweep_parallelism
            if (
                requested_sweep
                and "retrieval" in workspace.measurements.categories
                and set(requested_sweep) - {pt.parallelism for pt in profile.points()}
            ):
                raise Invalid("Choose retrieval sweep counts from the effective operating points")
        if name == BASE and profile.interface:
            if not profile.interface.send_seed:
                generation.seed = None
            if not profile.interface.send_temperature:
                generation.temperature = None
        decision = dispatched_review
        if decision:
            if name != BASE or not workspace.measurements or workspace.replay:
                raise Invalid("Capacity review requires fresh base measurements")
            validate_decision(decision, profile, workspace.measurements, generation)
        elif name == BASE and workspace.measurements and endpoint_id in workspace.capacity_reviews:
            decision = workspace.capacity_reviews[endpoint_id].decision(
                profile, workspace.measurements, generation
            )
        # Match the effective generation settings, regardless of which layer provided them.
        settings = protocol.model_dump()
        settings["definition"]["generation"] = generation.model_dump()
        if decision:
            settings["capacity_review"] = digest(decision.model_dump())
        if (
            name == BASE
            and workspace.measurements
            and "capacity" not in workspace.measurements.categories
            and set(workspace.measurements.categories).intersection(
                {"retrieval", "performance", "numerical"}
            )
        ):
            settings["prior_capacity_valid"] = profile.prior_verified()
        # The effective sharing restriction affects comparability. Its classification
        # and the source of the declaration are metadata, not additional workload.
        settings["definition"].pop("llm_activity")
        settings["definition"].pop("timed")
        requested = selection.parallelism or max(p.parallelism for p in profile.points())
        for repetition in range(1, count + 1):
            for task_id in ids:
                key = (name, task_id, repetition)
                if key in selected:
                    raise Invalid(f"Overlapping selections for {name} repetition {repetition}")
                selected.add(key)
                task = tasks[task_id]
                req = _requirements(bm.requirements, task.requirements)
                if name == BASE and workspace.measurements:
                    selection_profile = workspace.measurements
                    maximum = max(p.parallelism for p in profile.points())
                    count_streams = 1
                    if {"capacity", "retrieval", "performance"}.intersection(
                        selection_profile.categories
                    ):
                        count_streams = maximum
                    elif (
                        "numerical" in selection_profile.categories
                        and selection_profile.numerical.concurrent
                        and profile.interface
                        and profile.interface.decode_trace
                    ):
                        count_streams = max(
                            (
                                len(slots)
                                for slots in selection_profile.numerical.layouts
                                if max(slots) < maximum
                            ),
                            default=1,
                        )
                    req = req.model_copy(
                        update={
                            "streams": count_streams,
                            "phases": {
                                "execution": [
                                    Component(
                                        id="request" if i == 0 else f"request-{i}",
                                        kind="api_request",
                                    )
                                    for i in range(count_streams)
                                ]
                            },
                        }
                    )
                policy: dict[str, str] = {}
                relay_deadline = None
                timeouts = observed_timeouts(workspace, name, task_id)
                if plan.benchmarks:
                    activity, reason = isolation(bm, task, deadline=bool(timeouts))
                    if timeouts.get("request"):
                        client = name in workspace.prepared and bool(
                            workspace.prepared[name][0]
                            .manifest.units[task_id]
                            .native.get("protocol", {})
                            .get("request_seconds")
                        )
                        origin = provenance(bm, client=client)
                        policy["request_timeout"] = origin["kind"]
                        if name in workspace.prepared:
                            policy["request_timeout_scope"] = "relay_request"
                            relay_deadline = {
                                **origin,
                                "scope": "relay_request",
                                "seconds": timeouts["request"],
                            }
                    policy["llm_activity"] = activity
                    if reason:
                        policy["endpoint_isolation"] = reason
                        req = req.model_copy(update={"exclusive": True})
                    if bm.timed or task.timed or timeouts:
                        policy["timed"] = "yes"
                # Independent of the selected inference server and the assigned worker.
                calibration = digest(
                    {
                        "benchmark": name,
                        "revision": bm.revision,
                        "task": task_id,
                        "checksum": task.checksum,
                        "requirements": req.model_dump(),
                        "harness": suite.harness,
                        "version": suite.harness_version,
                        "artifacts": suite.artifacts.model_dump(),
                        "environment": protocol.network,
                        **{
                            k: v
                            for k, v in {
                                "tool_budget": bm.tool_budget,
                                "request_timeout": bm.request_timeout_seconds,
                                "relay_deadline": relay_deadline,
                                "task_timeout": bm.task_timeout_seconds,
                                "output_limits": [
                                    p.model_dump() for p in generation.published_token_limits
                                ]
                                or None,
                            }.items()
                            if v is not None
                        },
                    }
                )
                identity = digest(
                    {
                        "version": 1,
                        "system": system,
                        "protocol": settings,
                        "task": calibration,
                        "kind": "A" if plan.measurements else "B",
                        "workload_concurrency": req.streams,
                        **({"native_deadline": True} if bm.timed or task.timed else {}),
                    }
                )
                jobs.append(
                    Job(
                        id=new_id("job"),
                        entry=entry,
                        benchmark=name,
                        task=task_id,
                        task_checksum=task.checksum,
                        repetition=repetition,
                        parallelism=1 if req.exclusive else requested,
                        requirements=req,
                        identity=identity,
                        calibration_key=calibration,
                        capacity_review=decision,
                        generation=generation,
                        retry_allowed=bm.retries_allowed,
                        sources={
                            "reasoning_effort": source,
                            **policy,
                            "parallelism": "endpoint_isolation"
                            if req.exclusive
                            else ("plan" if selection.parallelism else "endpoint"),
                            "repetitions": "plan"
                            if selection.repetitions
                            else ("benchmark" if bm.required_repetitions else "default"),
                            "requirements": "task_and_benchmark"
                            if task.requirements
                            else "benchmark",
                        },
                        timeout_seconds=bm.task_timeout_seconds,
                        timeouts=timeouts,
                        # Each native CLI is an independent runner. Reserve the full packed
                        # size as a conservative staging bound, even for one selected task.
                        staging_mib=(workspace.prepared[name][0].manifest.bytes + 1048575)
                        // 1048576
                        if name in workspace.prepared
                        else 0,
                    )
                )
    return Resolved(
        id=new_id("plan"),
        plan=plan,
        endpoint_id=endpoint_id,
        system=system,
        protocols=protocols,
        rosters={
            name: inventory
            for name in protocols
            if plan.benchmarks and (inventory := snapshot(workspace, name)) is not None
        },
        jobs=jobs,
        rerun=rerun,
        effort_override=effort,
        submitted_with=runtime(),
        replay_run=workspace.replay_run if plan.measurements else None,
        corpus_digest=workspace.corpus_digest if plan.measurements else None,
        resource_policy=workspace.resources,
        max_retries=workspace.recovery.infrastructure_retries.max_retries_per_job,
    ).model_copy(deep=True)


def validate_resume(workspace: Workspace, saved: Resolved) -> None:
    updated = resolve(
        workspace, saved.plan, saved.endpoint_id, rerun=saved.rerun, effort=saved.effort_override
    )
    if saved.execution_signature() != updated.execution_signature():
        raise Invalid("Declared measurement identity changed. Submit a separate plan.")
