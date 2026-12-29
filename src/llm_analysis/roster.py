"""Freeze the requested scoring units before a job can be cancelled or interrupted."""

from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from .config import Name, Schema, Text
from .files import IntegrityError, digest
from .protocols import SHA

if TYPE_CHECKING:
    from .bench.models import Locked
    from .installation import Workspace


class Roster(Schema):
    """The native manifest still owns the settings and individual sample identities."""

    provider: Literal["evalscope", "harbor", "fixture", "unknown"]
    dataset: Text | None = None
    primary: Text | None = None
    aggregation: Literal["fallback", "mean", "max", "min", "sum", "native_only", "unknown"]
    release: Text | None = None
    scale: Literal["binary", "fraction", "native"] = "native"
    units: dict[Text, dict[Text, SHA]]
    tasks: dict[Text, SHA]
    known: bool = True
    details: dict[Name, str] = Field(default_factory=dict)
    configuration: dict[Text, Any] = Field(default_factory=dict, exclude_if=lambda x: not x)


def in_scale(scale: str | None, value: float) -> bool:
    if scale == "binary":
        return value in (0, 1)
    if scale == "fraction":
        return 0 <= value <= 1
    return True


def from_lock(locked: "Locked") -> Roster:
    m = locked.manifest
    recipe = m.recipe
    tasks = {k: digest([locked.sha256, unit.task.checksum]) for k, unit in m.units.items()}
    configuration: dict[str, Any] = {
        "changes": recipe.changes,
        "platform": recipe.platform,
        "packages_sha256": m.packages.files,
        "applications": m.applications,
    }
    if h := recipe.harbor:
        configuration["options_sha256"] = digest(h.agent_options)
        requested = m.configuration["resolved"].get("metrics") or []
        op = "mean"
        if requested:
            op = "native_only"
            if (
                len(requested) == 1
                and not requested[0].get("kwargs")
                and requested[0].get("type") in ("mean", "sum", "min", "max")
            ):
                op = requested[0]["type"]
        return Roster.model_validate(
            {
                "provider": "harbor",
                "scale": h.reward_scale or "native",
                "dataset": recipe.definition.benchmark,
                "release": h.official,
                "configuration": configuration,
                "details": {
                    "agent": h.agent,
                    "origin": "official_config" if h.official else "local_protocol",
                },
                "primary": h.metric,
                "aggregation": op,
                "tasks": tasks,
                "units": {k: {k: v} for k, v in tasks.items()},
            }
        )
    spec = recipe.evalscope
    assert spec
    units = {}
    configuration["episode_memory_mib"] = spec.episode_memory_mib
    configuration["dataset_args_sha256"] = digest(spec.dataset_args)
    commands: dict[str, list[str]] = {}
    for task, unit in m.units.items():
        sandbox = unit.native.get("sandbox") or {}
        command = sandbox.get("settings", {}).get("command")
        if command:
            commands.setdefault(digest(command), []).append(task)
        identities = unit.native["identities"]
        if set(identities) != set(unit.samples):
            raise IntegrityError("Native subsets differ from requested roster")
        pairs = [
            (f"{subset}/{key}", sha)
            for subset, ids in unit.samples.items()
            for key, sha in zip(ids, identities[subset], strict=True)
        ]
        if not pairs or len(dict(pairs)) != len(pairs):
            raise IntegrityError("Ambiguous native sample IDs")
        units[task] = dict(pairs)
    if commands:
        configuration["sandbox_command_sha256"] = {
            k: sorted(v) for k, v in sorted(commands.items())
        }
    definition = m.configuration["definition"]
    primary = definition.get("primary_metric")
    if isinstance(primary, dict):
        primary = primary.get("name")
    if not primary:
        primary = next(iter(definition.get("metric_list") or []), None)
    kind = definition.get("aggregation", "mean")
    mean = kind == "mean" or (
        spec.dataset == "scicode_verified" and primary == "main_problem_pass_rate"
    )
    return Roster(
        provider="evalscope",
        scale="binary"
        if spec.dataset
        in {"gpqa", "gpqa_diamond", "kina", "mmmu_pro", "measure_bench", "scicode_verified"}
        else "fraction"
        if spec.dataset == "loca_bench_256k"
        else "native",
        dataset=spec.dataset,
        primary=primary,
        configuration=configuration,
        aggregation="mean" if mean else "native_only",
        tasks=tasks,
        units=units,
        details={"scope": "configured_subsets" if spec.subsets else "prepared_dataset"},
    )


def snapshot(workspace: "Workspace", name: str) -> Roster | None:
    if name in workspace.prepared:
        return from_lock(workspace.prepared[name][0])
    suite = workspace.suites[name]
    if suite.harness != "llm-analysis-fixture":
        return None
    # In a fixture the scheduler checksum also covers the scripted outcomes.
    # Only the fictional release and task name identify the question.
    return Roster(
        provider="fixture",
        scale="binary",
        aggregation="fallback",
        primary="binary",
        dataset=name,
        tasks={t.id: t.checksum for t in suite.tasks},
        units={t.id: {t.id: digest([name, suite.revision, t.id])} for t in suite.tasks},
    )
