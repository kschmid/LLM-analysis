"""Ask EvalScope for its registered protocol and exact item inventory in a child."""

from pathlib import Path
from typing import Any

from ..config import Requirements, WorkerRequirements
from ..deadlines import evalscope_clocks
from ..files import Invalid, digest, write_json
from ..protocols import Task
from . import enclave, loca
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
    if spec.dataset == loca.NAME:
        policy = loca.protocol(recipe)
        args["extra_params"] = {
            **args.get("extra_params", {}),
            "max_tool_uses": policy["tools"],
            "harness_timeout": policy["episode_seconds"],
        }
        opts["timeout"] = policy["request_seconds"]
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
        sampling = dict(settings.get("generation_config", {}))
        if (
            spec.dataset == loca.NAME
            and requested.get("generation_config", {}).get("max_tokens") == 0
            and sampling.pop("max_tokens", None) != 0
        ):
            raise Invalid("LOCA ignored the zero history reserve")
        check_model_options(sampling, defaults=True)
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
    sandbox = None
    if spec.dataset == loca.NAME:
        if not manager:
            raise Invalid("LOCA requires an initialized Docker sandbox")
        sandbox = loca.resolve(recipe, whole, manager)
        alias = sandbox[1]["agent/main"]
        groups = loca.selections(whole, recipe, venv, stage, alias, check)
    elif spec.dataset == "scicode_verified":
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
            if spec.dataset == loca.NAME:
                requirements = loca.resources(requirements, data)
            network.update(policy)
        task = Task(
            id=name,
            checksum=digest(data),
            timed=bool(evalscope_clocks(data)) or bool(images),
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
