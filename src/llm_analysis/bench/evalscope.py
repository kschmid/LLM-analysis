"""Ask EvalScope for its registered protocol and exact item inventory in a child."""

from pathlib import Path
from typing import Any

from ..config import Requirements, WorkerRequirements
from ..files import Invalid, digest, write_json
from ..protocols import Task
from .host import native_arch, probe
from .models import Recipe, Unit, check_model_options

MODEL = "llm-analysis"
BASE_URL = "http://127.0.0.1:18080/v1"


def options(recipe: Recipe, subsets: list[str] | None = None) -> dict[str, Any]:
    spec = recipe.evalscope
    assert spec
    args = {**spec.dataset_args, "local_path": "data"}
    if subsets or spec.subsets:
        args["subset_list"] = subsets or spec.subsets
    definition = recipe.definition
    opts: dict[str, Any] = {
        "model": MODEL,
        "eval_type": "openai_api",
        "api_url": BASE_URL,
        "api_key": "local-only",
        "datasets": [spec.dataset],
        "dataset_hub": "local",
        "dataset_dir": "cache",
        "dataset_args": {spec.dataset: args},
        "eval_batch_size": 1,
        "work_dir": "results",
        "no_timestamp": True,
    }
    gen = definition.generation
    settings = gen.model_dump(include={"seed", "top_p", "temperature"}, exclude_none=True)
    if settings:
        opts["generation_config"] = settings
    if definition.request_timeout_seconds:
        opts["timeout"] = definition.request_timeout_seconds
    if spec.dataset == "loca_bench_256k":
        if definition.tool_budget != 500:
            raise Invalid("Declare the 500-use LOCA tool budget")
        extra = args.setdefault("extra_params", {}).copy()
        if extra.get("max_tool_uses", 500) != 500:
            raise Invalid("LOCA tool budget cannot be overridden")
        extra["max_tool_uses"] = 500
        duration = definition.task_timeout_seconds or 3600
        if extra.get("harness_timeout", duration) != duration:
            raise Invalid("Conflicting LOCA timeouts")
        extra["harness_timeout"] = duration
        args["extra_params"] = extra
        opts["timeout"] = definition.request_timeout_seconds or 60
        if (duration, opts["timeout"]) != (3600, 60) and not recipe.changes:
            raise Invalid("Document the separate LOCA timing variant")
    elif definition.tool_budget or definition.task_timeout_seconds:
        raise Invalid("Unsupported external budget for this EvalScope adapter")
    return opts


def inventory(recipe: Recipe, venv: Path, stage: Path) -> tuple[dict, dict[str, Unit]]:
    spec = recipe.evalscope
    assert spec

    def resolve(subsets: list[str] | None = None) -> dict:
        requested = options(recipe, subsets)
        write_json(stage / "options.json", requested)
        reply = probe(venv, stage, "evalscope", "options.json")
        settings = reply["settings"]
        if (
            settings.get("datasets") != [spec.dataset]
            or settings.get("api_url") != BASE_URL
            or settings.get("eval_batch_size") != 1
            or settings.get("limit") is not None
            or settings.get("repeats") != 1
            or settings.get("use_cache")
            or settings.get("ignore_errors")
        ):
            raise Invalid("Unexpected EvalScope execution defaults")
        check_model_options(settings.get("generation_config", {}), defaults=True)
        check_model_options(settings.get("model_args", {}))
        actual = settings.get("generation_config", {})
        if (
            any(
                actual.get(key) != value
                for key, value in requested.get("generation_config", {}).items()
            )
            or (requested.get("timeout") and actual.get("timeout") != requested["timeout"])
            or actual.get("n") not in (1, None)
        ):
            raise Invalid("Native runtime changed requested sampling or timeouts")
        if settings.get("model") != MODEL or settings.get("eval_type") != "openai_api":
            raise Invalid("The application changed the model route")
        if (
            not reply["definition"].get("evaluation_version")
            or set(reply["samples"]) != set(reply.get("identities", {}))
            or any(
                len(ids) != len(reply["identities"][subset])
                for subset, ids in reply["samples"].items()
            )
        ):
            raise Invalid("Missing scorer version or per-sample evidence")
        modes = reply["definition"].get("execution_environments")
        if reply["definition"].get("sandbox_config") or (modes and "host" not in modes):
            raise Invalid("This registry entry requires a prepared sandbox")
        reply["requested"] = requested
        return reply

    whole = resolve()
    samples = whole["samples"]
    if not samples or (spec.subsets and set(samples) != set(spec.subsets)):
        raise Invalid("EvalScope did not resolve the requested selection")
    units = {}
    for name in list(samples) if spec.split_subsets else ["all"]:
        data = resolve([name]) if spec.split_subsets else whole
        if spec.split_subsets and (
            data["samples"] != {name: samples[name]}
            or data["identities"] != {name: whole["identities"][name]}
        ):
            raise Invalid("Subset ID mapping changed under selection")
        task = Task(
            id=name,
            checksum=digest(data),
            timed=bool(data["settings"].get("timeout")),
            llm_activity="high" if spec.dataset == "loca_bench_256k" else "unknown",
            requirements=Requirements(
                worker=WorkerRequirements(os="linux", arch=native_arch(recipe.platform))
            ),
        )
        units[name] = Unit(
            task=task,
            native={k: v for k, v in data.items() if k != "samples"},
            samples=data["samples"],
            network={"runner": {"mode": "offline", "source": "network_namespace"}},
        )
    return {
        "dataset": spec.dataset,
        "subsets": list(samples),
        "split_subsets": spec.split_subsets,
        "definition": whole["definition"],
    }, units
