"""Executed by the upstream application's Python in an isolated child process.

Only standard library imports at module scope. No imports across Python environments.
"""

import ast
import asyncio
import base64
import hashlib
import importlib
import io
import json
import math
import random
import re
import sys
import tomllib
from pathlib import Path
from typing import Any


def harbor_inventory() -> dict:
    task_type = importlib.import_module("harbor.models.task.task").Task
    verifier = importlib.import_module("harbor.models.task.verifier_mode")
    packager = importlib.import_module("harbor.publisher.packager").Packager
    policy = importlib.import_module("harbor.trial.network_policy")
    trial = importlib.import_module("harbor.models.trial.config")
    result: dict[str, Any] = {}
    for path in sorted(Path("data").rglob("task.toml")):
        task = task_type(path.parent)
        config = task.config
        if task.name in result or config.steps:
            raise ValueError("duplicate or multi-step task requires its own mapping")
        raw = tomllib.loads(path.read_text())
        definition = verifier.resolve_verifier_environment_definition(config, task.paths)
        resolved = policy.resolve_trial_network_plan(
            config,
            trial.AgentConfig(),
            trial.EnvironmentConfig(),
            trial.VerifierConfig(),
            None,
            verifier_mode=verifier.resolve_task_verifier_mode(config),
        )
        content_hash, _ = packager.compute_content_hash(path.parent)
        entry = {
            "digest": "sha256:" + content_hash,
            "network": {
                "agent_setup": resolved.agent_env_baseline.model_dump(mode="json"),
                "agent": resolved.agent_phase.model_dump(mode="json"),
                "verifier_setup": resolved.verifier_phase_baseline.model_dump(mode="json"),
                "verifier": resolved.verifier_phase.model_dump(mode="json"),
            },
            "path": path.parent.relative_to("data").as_posix(),
            "agent": config.agent.model_dump(mode="json"),
            "verifier": config.verifier.model_dump(mode="json"),
            "environment": config.environment.model_dump(mode="json"),
            "explicit": {k: sorted(raw.get(k, {})) for k in ("environment", "agent", "verifier")},
            "verifier_environment": None,
        }
        if definition is not None:
            entry["verifier_environment"] = {
                "config": definition.config.model_dump(mode="json"),
                "directory": definition.directory.relative_to(task.paths.task_dir).as_posix(),
                "bundled": definition.bundled_tests,
                "explicit": sorted(raw.get("verifier", {}).get("environment", {})),
            }
        result[task.name] = entry
    return result


def network_images() -> dict:
    # Feature detection in the compatibility probe only. No replacement or call of
    # internal methods. Unknown backends must qualify their own helper images.
    docker = importlib.import_module("harbor.environments.docker.docker").DockerEnvironment
    return {
        "probe": getattr(docker, "_EGRESS_CONTROL_KERNEL_PROBE_IMAGE", None),
        "sidecar": getattr(docker, "_EGRESS_CONTROL_SIDECAR_DOCKER_NAME", None),
    }


def sidecar() -> dict:
    # Let the installed application select its own content-addressed alias.
    support = importlib.import_module("harbor.environments.docker")
    utils = importlib.import_module("harbor.environments.docker.utils")
    directory = support.EGRESS_CONTROL_SIDECAR_CONTEXT_PATH

    async def ensure() -> str:
        return await utils.ensure_docker_image_built(
            docker_name=network_images()["sidecar"],
            docker_build_context=directory,
            dockerfile_path=directory / "Dockerfile",
            build_args={},
            platform=await utils.default_docker_platform(),
        )

    return {"image": asyncio.run(ensure()), "directory": str(directory)}


def identity(data: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def native_target(value: Any) -> Any:
    values = value if isinstance(value, list) else [value] if value else []
    return list(dict.fromkeys(t.strip() for t in values if t.strip())) or None


def interval_bounds(pair: list) -> tuple[float, float]:
    if len(pair) != 2:
        raise ValueError("two bounds required")
    if all(type(n) in (float, int) and math.isfinite(n) for n in pair):
        return pair[0], pair[1]
    if not all(
        isinstance(s, str) and re.fullmatch(r"[0-9]{1,2}:[0-5][0-9](?::[0-5][0-9])?", s)
        for s in pair
    ):
        raise ValueError("invalid clock range")

    def seconds(s: str) -> int:
        h, m, *rest = map(int, s.split(":"))
        return h * 3600 + m * 60 + (rest[0] if rest else 0)

    return seconds(pair[0]), seconds(pair[1])


def check_instrument(metadata: dict) -> None:
    """Do not count a malformed evaluator specification as an incorrect answer."""
    spec = json.loads(metadata["evaluator_kwargs"])
    match metadata["evaluator"]:
        case "interval_matching":
            intervals = [spec["interval"]]
        case "multi_interval_matching":
            intervals = spec["intervals"]
        case _:
            raise ValueError("unrecognized MeasureBench evaluator")
    if not isinstance(intervals, list) or not intervals:
        raise ValueError("missing expected intervals")
    for pair in intervals:
        if not isinstance(pair, list):
            raise ValueError("invalid instrument interval")
        low, high = interval_bounds(pair)
        if low > high:
            raise ValueError("reversed instrument range")
    units = spec.get("units", [])
    if not isinstance(units, list) or not (
        all(isinstance(t, str) and t.strip() for t in units)
        or (
            metadata["evaluator"] == "multi_interval_matching"
            and len(units) == len(intervals)
            and all(
                isinstance(u, list) and all(isinstance(t, str) and t.strip() for t in u)
                for u in units
            )
        )
    ):
        raise ValueError("invalid unit annotation")


def decode_media(data: bytes) -> None:
    image_api = importlib.import_module("PIL.Image")
    with image_api.open(io.BytesIO(data)) as image:
        image.verify()
    with image_api.open(io.BytesIO(data)) as image:
        image.load()


def check_media(name: str, record: dict) -> int:
    images: list[str] = []
    for msg in record["input"] if isinstance(record["input"], list) else []:
        content = msg.get("content")
        if isinstance(content, list):
            images.extend(p["image"] for p in content if p["type"] == "image")
    if not images and name in {"measure_bench", "mmmu_pro"}:
        raise ValueError("expected image data in the rendered prompt")
    for image in images:
        header, _, data = image.partition(",")
        if (
            not header.startswith("data:image/")
            or not header.endswith(";base64")
            or not base64.b64decode(data, validate=True)
        ):
            raise ValueError("expected an embedded image in the offline dataset")
        decode_media(base64.b64decode(data, validate=True))
    if name == "measure_bench":
        check_instrument(record["metadata"])
    return len(images)


def raw_media(name: str, benchmark: Any) -> dict[tuple[str, str], int]:
    """Check selected pre-conversion rows as well as EvalScope's rendered prompts."""
    if name not in {"measure_bench", "mmmu_pro"}:
        return {}
    api = importlib.import_module("evalscope.api.dataset")
    hub = api.DatasetHub(
        data_id_or_path=benchmark.dataset_id,
        data_source=benchmark.dataset_hub,
        revision=benchmark.dataset_revision,
        trust_remote=False,
    )
    expected: dict[tuple[str, str], int] = {}
    selected = set(benchmark.subset_list)

    def add(subset: str, item: Any, count: int) -> None:
        key = (subset, str(item))
        if item is None or not key[1].strip() or key in expected or not count:
            raise ValueError("ambiguous vision source identity or missing placeholder")
        expected[key] = count

    if name == "measure_bench":
        for subset in selected:
            with hub.load(subset=benchmark.default_subset, split=subset) as rows:
                for record in rows.select_columns(["question_id"]):
                    add(subset, record["question_id"], 1)
    else:
        vision = benchmark.dataset_format == "vision"
        pattern = importlib.import_module(
            "evalscope.api.benchmark.adapters.vision_language_adapter"
        ).MEDIA_PLACEHOLDER_PATTERN
        fields = ["subject", "id"] if vision else ["subject", "id", "question", "options"]
        with hub.load(subset=benchmark.default_subset, split=benchmark.eval_split) as rows:
            for record in rows.select_columns(fields):
                if record["subject"] not in selected:
                    continue
                count = 1
                if not vision:
                    choices = ast.literal_eval(record["options"])
                    if not isinstance(choices, list):
                        raise ValueError("unexpected option list")
                    parts = [record["question"], *choices]
                    count = sum(
                        1 for part in parts for kind, _ in pattern.findall(part) if kind == "image"
                    )
                add(record["subject"], record["id"], count)
    if not expected or {k[0] for k in expected} != selected:
        raise ValueError("missing vision source records")
    return expected


def match_media(name: str, subset: str, record: dict, expected: dict[tuple[str, str], int]) -> None:
    actual = check_media(name, record)
    if name == "mmmu_pro":
        choices = record.get("choices")
        target = record.get("target")
        if (
            not isinstance(choices, list)
            or not 2 <= len(choices) <= 26
            or not all(isinstance(choice, str) and choice.strip() for choice in choices)
            or not isinstance(target, str)
            or len(target) != 1
            or not "A" <= target <= chr(64 + len(choices))
        ):
            raise ValueError("invalid answer or choices for MMMU-Pro")

    if name in {"measure_bench", "mmmu_pro"}:
        field = "question_id" if name == "measure_bench" else "id"
        key = (subset, str(record["metadata"][field]))
        if expected.pop(key, None) != actual:
            raise ValueError("vision sample or image counts changed during rendering")


def check_steps(metadata: dict, skipped: list[str]) -> None:
    problem = metadata["problem_id"]
    steps = metadata["sub_steps"]
    if not steps or all(step["step_number"] in skipped for step in steps):
        raise ValueError("no scored steps")
    for n, step in enumerate(steps, 1):
        key = step["step_number"]
        if key != f"{problem}.{n}":
            raise ValueError("step IDs disagree with the native cumulative prefix")
        if key not in skipped:
            tests = step.get("test_cases")
            if (
                not isinstance(tests, list)
                or not tests
                or not all(isinstance(t, str) and t.strip() for t in tests)
            ):
                raise ValueError("missing step tests")


def resolve_sandbox(benchmark: Any, config: Any, *, build: bool) -> dict:
    public = importlib.import_module("evalscope.api.sandbox")
    engine = public.resolve_task_engine(config)
    settings = public.resolve_sandbox_config(benchmark.sandbox_config, config.sandbox)
    effective = public.build_sandbox_config(engine, settings).model_dump(mode="json")
    if not (
        config.sandbox.enabled and config.sandbox.pool_size == 1 and str(engine.value) == "docker"
    ):
        raise ValueError("single Docker sandbox required")
    result = {"settings": effective}
    if config.datasets[0] == "loca_bench_256k":
        if "memory_limit" in (benchmark.sandbox_config or {}):
            result["benchmark_memory"] = benchmark.sandbox_config["memory_limit"]
        resources = importlib.import_module("importlib.resources")
        dockerfile = (
            resources.files("evalscope.benchmarks.loca_bench_256k")
            .joinpath("Dockerfile")
            .read_bytes()
        )
        destination = Path("provider-build")
        destination.mkdir(exist_ok=True)
        (destination / "Dockerfile").write_bytes(dockerfile)
        result["dockerfile"] = hashlib.sha256(dockerfile).hexdigest()
    if config.datasets[0] == "scicode_verified":
        spec = benchmark.get_sandbox_image_spec()
        info = importlib.import_module(
            "evalscope.benchmarks.scicode_verified.scicode_verified_adapter"
        )
        result["name_prefix"] = spec.name_prefix
        result["skipped"] = list(info.SKIPPED_STEPS)
        result["environments"] = [label for label, _ in benchmark.grading_envs]
        result["per_environment_seconds"] = info.ENV_TIMEOUT
        result["context"] = str(Path(spec.context_dir).resolve().relative_to(Path.cwd()))
        if (
            spec.build_args
            or spec.force_rebuild
            or Path(spec.dockerfile).resolve() != Path(spec.context_dir).resolve() / "Dockerfile"
        ):
            raise ValueError("unrecognized sandbox image inputs")
        result["context_hash"] = public.hash_build_context(
            spec.context_dir,
            cache_key_parts=[public.DockerImageBuilder().builder_version, *spec.cache_key_parts],
        )
        if build:
            image = public.prepare_docker_image(spec)
            result["built"] = {
                "tag": image.image_tag,
                "context_hash": image.context_hash,
                "reused": image.reused,
            }
    return result


def evalscope(path: Path, *, attest: bool = False, build: bool = False) -> dict:
    module = importlib.import_module("evalscope")
    registry = importlib.import_module("evalscope.api.registry")
    options = json.loads(path.read_text())
    config = module.TaskConfig(**options)
    name = config.datasets[0]
    if len(config.datasets) != 1 or config.limit is not None or config.repeats != 1:
        raise ValueError("selection does not describe one complete native draw")
    benchmark = registry.get_benchmark(name, config=config)
    path_name = options["dataset_args"][name]["local_path"]
    if path_name != "data" and (
        name != "loca_bench_256k" or not re.fullmatch("episode-[0-9]+", path_name)
    ):
        raise ValueError("unexpected local data selection")
    if Path(benchmark.dataset_id).resolve() != Path(path_name).resolve():
        raise ValueError("local dataset argument ignored")
    random.seed(config.seed)
    importlib.import_module("evalscope.utils.model_utils").seed_everything(config.seed)
    data = benchmark.load_dataset()
    sandbox = None
    if name in {"scicode_verified", "loca_bench_256k"}:
        sandbox = resolve_sandbox(benchmark, config, build=build)
        if build:
            return sandbox
    source_media = raw_media(name, benchmark)
    episodes: dict[str, list[dict]] = {}
    raw = {}
    if name == "loca_bench_256k":
        hub = importlib.import_module("evalscope.api.dataset").DatasetHub(
            data_id_or_path=benchmark.dataset_id,
            data_source=benchmark.dataset_hub,
            revision=benchmark.dataset_revision,
            trust_remote=False,
        )
        with hub.load(subset=benchmark.default_subset, split=benchmark.eval_split) as source:
            for row in source:
                if row["name"] not in benchmark.subset_list:
                    continue
                conf = json.loads(row["configuration_json"])
                key = (row["name"], conf["env_params"]["seed"])
                if type(key[1]) is not int or key in raw:
                    raise ValueError("invalid or duplicate LOCA episode")
                raw[key] = row
    samples = {}
    problems: list[str] = []
    identities = {}
    proofs: dict[str, list[dict]] = {}
    for subset, items in data.items():
        ids = [str(item.id) for item in items if item.id is not None]
        if not ids or len(ids) != len(set(ids)) or len(ids) != len(items):
            raise ValueError("expected exact, unique native sample IDs")
        samples[subset] = ids
        fingerprints = []
        for item in items:
            record = item.model_dump(mode="json")
            # Generated message IDs are fresh on each serialization. Retain the semantic
            # metadata including native seeds, answers, item identifiers, tools and media.
            if isinstance(record["input"], list):
                for message in record["input"]:
                    message.pop("id", None)
            record.pop("id", None)
            match_media(name, subset, record, source_media)
            if name == "loca_bench_256k":
                record.pop("group_id", None)
                meta = record["metadata"]
                row = raw.pop((subset, meta["seed"]))
                if json.loads(row["configuration_json"]) != meta["configuration"]:
                    raise ValueError("native environment configuration changed")
                episodes.setdefault(subset, []).append(row)
            if name == "scicode_verified":
                # EvalScope re-numbers both positions when selecting one problem.
                record.pop("group_id", None)
                problem = record["metadata"]["problem_id"]
                if not isinstance(problem, str) or not problem or problem in problems:
                    raise ValueError("invalid or duplicate problem identity")
                assert sandbox is not None
                check_steps(record["metadata"], sandbox["skipped"])
                problems.append(problem)
            encoded = json.dumps(record, sort_keys=True, allow_nan=False).encode()
            fingerprints.append(hashlib.sha256(encoded).hexdigest())
            if attest:
                if not isinstance(item.input, list) or item.tools:
                    raise ValueError("This host adapter requires a single rendered chat request")
                converter = importlib.import_module("evalscope.models.utils.openai")
                messages = converter.openai_chat_messages(
                    item.input,
                    reasoning_format=config.generation_config.reasoning_history
                    or "reasoning_field",
                    base_url=config.api_url,
                )
                target = record["target"]
                proofs.setdefault(subset, []).append(
                    {
                        "id": str(item.id),
                        "identity": fingerprints[-1],
                        "review": identity([record["input"], native_target(target)]),
                        "request": identity(messages),
                        "metadata": identity(record.get("metadata") or {}),
                    }
                )
        identities[subset] = fingerprints
    if raw:
        raise ValueError("LOCA source rows dropped during rendering")
    if source_media:
        raise ValueError("vision records dropped during rendering")
    if attest:
        return {"proofs": proofs, **({"sandbox": sandbox} if sandbox else {})}
    requested = options["dataset_args"][name].get("subset_list")
    if requested and set(samples) != set(requested):
        raise ValueError("native subset selection changed")
    resolved = config.to_dict()
    resolved.pop("api_key", None)
    definition = benchmark.to_dict()
    definition["evaluation_version"] = benchmark.benchmark_meta.evaluation_version
    resolved["generation_config"] = config.generation_config.model_dump(mode="json")
    return {
        "settings": resolved,
        **({"problems": problems} if problems else {}),
        **({"episodes": episodes} if episodes else {}),
        **({"sandbox": sandbox} if sandbox else {}),
        "definition": definition,
        "samples": samples,
        "identities": identities,
    }


def roster(name: str, ref: str) -> dict:
    dataset_type = importlib.import_module("harbor.models.job.config").DatasetConfig
    dataset = dataset_type(name=name, ref=ref)
    tasks = asyncio.run(dataset.get_task_configs())
    return {
        "name": name,
        "digest": dataset.ref,
        "tasks": [{"name": t.name, "digest": t.ref} for t in tasks],
    }


def replay_science(config: Any, source_root: Path) -> dict:
    """Re-render cumulative prompts through the installed adapter, without model or grader traffic."""
    name = "scicode_verified"
    registry = importlib.import_module("evalscope.api.registry")
    messages = importlib.import_module("evalscope.api.messages")
    output = importlib.import_module("evalscope.api.model").ModelOutput
    adapter = registry.get_benchmark(name, config=config)
    importlib.import_module("evalscope.utils.model_utils").seed_everything(config.seed)
    datasets = adapter.load_dataset()
    proofs = {}

    class Answers:
        def __init__(self, history: list):
            self.name = config.model
            self.answers = [
                messages.ChatMessageAssistant.model_validate(m)
                for m in history
                if m["role"] == "assistant"
            ]
            self.called: list[int] = []

        def generate(self, *, input: list, tools: Any) -> Any:
            if tools or len(input) != 1:
                raise ValueError("unexpected step interface")
            step = selected[len(self.called)]
            self.called.append(step)
            return output.from_content(self.name, self.answers[step].text)

    for subset, items in datasets.items():
        source = source_root / "predictions" / config.model / (name + "_" + subset + ".jsonl")
        if not source.exists():
            continue
        rows = {str(row["index"]): row for row in map(json.loads, source.read_text().splitlines())}
        skipped = importlib.import_module(
            "evalscope.benchmarks.scicode_verified.scicode_verified_adapter"
        ).SKIPPED_STEPS
        for item in items:
            if str(item.id) not in rows:
                continue
            row = rows[str(item.id)]
            selected = [
                k
                for k, sub in enumerate(item.metadata["sub_steps"])
                if sub["step_number"] not in skipped
            ]
            answers = Answers(row["messages"])
            state = adapter.run_inference(answers, item, "results")
            if answers.called != selected:
                raise ValueError("unexpected step coverage")
            transcript = [[m.role, m.text] for m in state.messages]
            grading = importlib.import_module(
                "evalscope.benchmarks.scicode_verified.scicode_verified_adapter"
            )
            wrapper = grading.OR_WRAPPER.format(
                b64="PAYLOAD",
                envs=list(adapter.grading_envs),
                timeout=grading.ENV_TIMEOUT,
                workspace=grading.GRADING_WORKSPACE,
            )
            body = {
                "wrapper": identity(wrapper),
                "metadata": identity(item.metadata),
                "history": identity(transcript),
                "scored_steps": selected,
            }
            proofs[identity([subset, str(item.id)])] = body
    return proofs


def replay_episode(path: Path, model: str) -> dict:
    """Ask the installed converter to interpret native calls, errors and reasoning again."""
    trajectory = json.loads(path.read_text())
    history = trajectory["conversation"]["full_messages_history"]
    fingerprint = identity(history)
    for entry in history:
        if entry.get("tool_calls") is None:
            entry.pop("tool_calls", None)
    messages = importlib.import_module("evalscope.models.utils.openai").chat_messages_from_openai(
        model, history
    )
    final = next(m.text for m in reversed(messages) if m.role == "assistant")
    reviews = [m.model_dump(mode="json", exclude={"id"}) for m in messages]
    return {"trajectory": fingerprint, "messages": identity(reviews), "answer": identity(final)}


def main() -> None:
    match sys.argv[1:]:
        case ["roster", name, ref]:
            response = roster(name, ref)
        case ["attest", filename]:
            response = evalscope(Path(filename), attest=True)
        case ["build-sandbox", filename]:
            response = evalscope(Path(filename), build=True)
        case ["loca-replay", trajectory, model]:
            response = replay_episode(Path(trajectory), model)
        case ["science-replay", filename, root]:
            module = importlib.import_module("evalscope")
            response = replay_science(
                module.TaskConfig(**json.loads(Path(filename).read_text())), Path(root)
            )
        case ["science-units" | "loca-units", filename]:
            response = {
                "units": [evalscope(Path(f)) for f in json.loads(Path(filename).read_text())]
            }
        case ["execute", filename]:
            module = importlib.import_module("evalscope")
            options = json.loads(Path(filename).read_text())
            module.run_task(module.TaskConfig(**options))
            return
        case ["binding", folder]:
            task = importlib.import_module("harbor.models.task.task").Task(Path(folder))
            packager = importlib.import_module("harbor.publisher.packager").Packager
            response = {
                "task": task.name,
                "checksum": task.checksum,
                "digest": "sha256:" + packager.compute_content_hash(Path(folder))[0],
            }
        case ["harbor"]:
            response = harbor_inventory()
        case ["network-images"]:
            response = network_images()
        case ["sidecar"]:
            response = sidecar()
        case ["evalscope", filename]:
            response = evalscope(Path(filename))
        case _:
            raise ValueError("unsupported operation")
    print(json.dumps(response, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
