"""Executed by the upstream application's Python in an isolated child process.

Only standard library imports at module scope. No imports across Python environments.
"""

import asyncio
import hashlib
import importlib
import json
import random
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


def evalscope(path: Path, *, attest: bool = False) -> dict:
    module = importlib.import_module("evalscope")
    registry = importlib.import_module("evalscope.api.registry")
    options = json.loads(path.read_text())
    config = module.TaskConfig(**options)
    name = config.datasets[0]
    if len(config.datasets) != 1 or config.limit is not None or config.repeats != 1:
        raise ValueError("selection does not describe one complete native draw")
    benchmark = registry.get_benchmark(name, config=config)
    if Path(benchmark.dataset_id).resolve() != Path("data").resolve():
        raise ValueError("local dataset argument ignored")
    random.seed(config.seed)
    importlib.import_module("evalscope.utils.model_utils").seed_everything(config.seed)
    data = benchmark.load_dataset()
    samples = {}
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
                        "review": identity(
                            [record["input"], target if isinstance(target, list) else [target]]
                        ),
                        "request": identity(messages),
                    }
                )
        identities[subset] = fingerprints
    if attest:
        return {"proofs": proofs}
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


def main() -> None:
    match sys.argv[1:]:
        case ["roster", name, ref]:
            response = roster(name, ref)
        case ["attest", filename]:
            response = evalscope(Path(filename), attest=True)
        case ["execute", filename]:
            module = importlib.import_module("evalscope")
            module.run_task(module.TaskConfig(**json.loads(Path(filename).read_text())))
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
