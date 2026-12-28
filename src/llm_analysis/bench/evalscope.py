"""Ask EvalScope for its registered protocol and exact item inventory in a child."""

from pathlib import Path
from typing import Any

from ..config import Requirements, WorkerRequirements
from ..files import Invalid, digest, write_json
from ..protocols import Task
from . import enclave
from .host import native_arch, probe
from .images import Images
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
    if recipe.uses_docker:
        opts["sandbox"] = enclave.options()
        extra = args.get("extra_params", {})
        if (
            extra.get("grading_envs", "or") != "or"
            or extra.get("prompt_mode", "official") != "official"
        ):
            raise Invalid(
                "Only official SciCode prompts and both grading environments are supported"
            )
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


def inventory(
    recipe: Recipe, venv: Path, stage: Path, manager: Images | None = None
) -> tuple[dict, dict[str, Unit]]:
    spec = recipe.evalscope
    assert spec

    def resolve(subsets: list[str] | None = None) -> dict:
        requested = options(recipe, subsets)
        write_json(stage / "options.json", requested)
        return check(requested, probe(venv, stage, "evalscope", "options.json"))

    def check(requested: dict, reply: dict) -> dict:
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
        if not recipe.uses_docker and (
            reply["definition"].get("sandbox_config") or (modes and "host" not in modes)
        ):
            raise Invalid("This registry entry requires a prepared sandbox")
        reply["requested"] = requested
        return reply

    whole = resolve()
    samples = whole["samples"]
    if not samples or (spec.subsets and set(samples) != set(spec.subsets)):
        raise Invalid("EvalScope did not resolve the requested selection")
    units = {}
    groups: dict[str, dict] = {}
    if spec.dataset == "scicode_verified":
        ids = whole.get("problems") or []
        wanted = spec.dataset_args.get("extra_params", {}).get("problem_ids")
        if (
            not ids
            or len(ids) != len(set(ids))
            or set(samples) != {"default"}
            or len(ids) != len(samples["default"])
            or (wanted and set(ids) != set(wanted))
        ):
            raise Invalid("Native SciCode problem selection differs from the request")
        configs = []
        files = []
        for i, problem in enumerate(ids):
            cfg = options(recipe)
            args = cfg["dataset_args"][spec.dataset]
            args["extra_params"] = {**args.get("extra_params", {}), "problem_ids": [problem]}
            filename = f"problem-{i}.json"
            write_json(stage / filename, cfg)
            files.append(filename)
            configs.append(cfg)
        write_json(stage / "selections.json", files)
        replies = probe(venv, stage, "science-units", "selections.json")["units"]
        if len(replies) != len(ids):
            raise Invalid("Incomplete problem roster")
        for i, problem in enumerate(ids):
            data = check(configs[i], replies[i])
            if (
                data.get("problems") != [problem]
                or data.get("sandbox") != whole.get("sandbox")
                or data["identities"] != {"default": [whole["identities"]["default"][i]]}
            ):
                raise Invalid("Single problem selection changed the native input")
            groups[problem] = data
    elif spec.split_subsets:
        for name in samples:
            data = resolve([name])
            if data["samples"] != {name: samples[name]} or data["identities"] != {
                name: whole["identities"][name]
            }:
                raise Invalid("Subset ID mapping changed under selection")
            groups[name] = data
    else:
        groups["all"] = whole
    sandbox = None
    for name, data in groups.items():
        requirements = Requirements(
            worker=WorkerRequirements(os="linux", arch=native_arch(recipe.platform))
        )
        images: dict[str, str] = {}
        network = {"runner": {"mode": "offline", "source": "network_namespace"}}
        if recipe.uses_docker:
            if not manager:
                raise Invalid("Initialize the sandbox with a Docker image inventory")
            if sandbox is None:
                sandbox = enclave.resolve(recipe, data, venv, manager)
            requirements, images, policy = sandbox
            network.update(policy)
        task = Task(
            id=name,
            checksum=digest(data),
            timed=bool(data["settings"].get("timeout")) or bool(images),
            llm_activity="high" if spec.dataset == "loca_bench_256k" else "unknown",
            requirements=requirements,
        )
        units[name] = Unit(
            task=task,
            native={k: v for k, v in data.items() if k != "samples"},
            samples=data["samples"],
            network=network,
            images=images,
        )
    return {
        "dataset": spec.dataset,
        "subsets": list(samples),
        "split_subsets": spec.split_subsets,
        "definition": whole["definition"],
    }, units
