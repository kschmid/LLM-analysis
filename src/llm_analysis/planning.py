"""Resolve requested selections into stable work and independent observation keys."""

from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field, TypeAdapter

from .config import (
    Definition,
    EndpointProfile,
    Generation,
    LLMActivity,
    Name,
    Plan,
    Positive,
    Requirements,
    Resources,
    Schema,
    Text,
    Versioned,
    WorkerRequirements,
)
from .files import Invalid, digest, read_json
from .installation import Workspace
from .protocols import SHA, Artifacts, Suite, Task
from .provenance import Runtime, runtime

# Exact aliases are data, independent of any runner and of the transport address.
DEFAULT_ACTIVITY = TypeAdapter(dict[Name, LLMActivity]).validate_python(
    read_json(Path(__file__).with_name("benchmark_defaults.json"))
)


def isolation(bm: Definition, task: Task) -> tuple[LLMActivity, str | None]:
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
    timed = bm.timed or task.timed or bm.request_timeout_seconds or bm.task_timeout_seconds
    return "unknown", "timed_unknown_activity" if timed else None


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
    generation: Generation
    sources: dict[str, Name]
    retry_allowed: bool
    timeout_seconds: Positive | None = None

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


class Resolved(Versioned):
    id: Name
    plan: Plan
    endpoint_id: Name
    system: dict[str, Any]
    protocols: dict[Name, Protocol]
    jobs: list[Job] = Field(min_length=1)
    rerun: bool
    max_retries: int = Field(ge=0)
    submitted_with: Runtime
    resource_policy: Resources
    effort_override: Name | None = None

    @property
    def reusable(self) -> bool:
        return not self.rerun and self.system.get("deployment") is not None

    @property
    def ordered(self) -> bool:
        return self.plan.measurements is not None

    def execution_signature(self) -> str:
        # Keep the location and credentials free to change, even during recovery.
        return digest(
            {
                "system": self.system,
                "jobs": [j.model_dump(exclude={"id", "sources"}) for j in self.jobs],
            }
        )


def _requirements(default: Requirements, task: Requirements | None) -> Requirements:
    if task is None:
        return default
    a, b = default.worker, task.worker
    if (a.os and b.os and a.os != b.os) or (a.arch and b.arch and a.arch != b.arch):
        raise Invalid("Conflicting task and benchmark worker requirements")
    return Requirements(
        worker=WorkerRequirements(
            os=a.os or b.os,
            arch=a.arch or b.arch,
            capabilities=sorted(set(a.capabilities + b.capabilities)),
        ),
        context=max(default.context, task.context),
        streams=max(default.streams, task.streams),
        exclusive=default.exclusive or task.exclusive,
        locks=sorted(set(default.locks + task.locks)),
        phases=task.phases if "phases" in task.model_fields_set else default.phases,
    )


def _protocol(workspace: Workspace, bm: Definition, suite: Suite) -> Protocol:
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
    return Generation.model_validate(
        {**bm.generation.model_dump(), "reasoning_effort": effort}
    ), source


def resolve(
    workspace: Workspace,
    plan: Plan,
    endpoint_id: str,
    *,
    rerun: bool = False,
    effort: str | None = None,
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
        suite = workspace.suites[name]
        tasks = {item.id: item for item in suite.tasks}
        ids = selection.tasks or list(tasks)
        if any(task not in tasks for task in ids):
            raise Invalid(f"Unknown task selection in {name}")
        count = selection.repetitions or bm.required_repetitions or 1
        if bm.required_repetitions and bm.required_repetitions != count:
            raise Invalid(f"{name} requires {bm.required_repetitions} repetitions")
        protocol = _protocol(workspace, bm, suite)
        protocols[name] = protocol
        generation, source = _generation(
            profile, bm, effort, selection.reasoning_effort, workspace.reasoning_effort
        )
        # Match the effective generation settings, regardless of which layer provided them.
        settings = protocol.model_dump()
        settings["definition"]["generation"] = generation.model_dump()
        # The effective sharing restriction affects comparability. Its classification
        # and the source of the declaration are metadata, not additional workload.
        settings["definition"].pop("llm_activity")
        settings["definition"].pop("timed")
        requested = selection.parallelism or max(p.parallelism for p in profile.operating_points)
        for repetition in range(1, count + 1):
            for task_id in ids:
                key = (name, task_id, repetition)
                if key in selected:
                    raise Invalid(f"Overlapping selections for {name} repetition {repetition}")
                selected.add(key)
                task = tasks[task_id]
                req = _requirements(bm.requirements, task.requirements)
                policy: dict[str, str] = {}
                if plan.benchmarks:
                    activity, reason = isolation(bm, task)
                    policy["llm_activity"] = activity
                    if reason:
                        policy["endpoint_isolation"] = reason
                        req = req.model_copy(update={"exclusive": True})
                    if (
                        bm.timed
                        or task.timed
                        or bm.request_timeout_seconds
                        or bm.task_timeout_seconds
                    ):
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
                    )
                )
    return Resolved(
        id=new_id("plan"),
        plan=plan,
        endpoint_id=endpoint_id,
        system=system,
        protocols=protocols,
        jobs=jobs,
        rerun=rerun,
        effort_override=effort,
        submitted_with=runtime(),
        resource_policy=workspace.resources,
        max_retries=workspace.recovery.infrastructure_retries.max_retries_per_job,
    ).model_copy(deep=True)


def validate_resume(workspace: Workspace, saved: Resolved) -> None:
    updated = resolve(
        workspace, saved.plan, saved.endpoint_id, rerun=saved.rerun, effort=saved.effort_override
    )
    if saved.execution_signature() != updated.execution_signature():
        raise Invalid("Declared measurement identity changed. Submit a separate plan.")
