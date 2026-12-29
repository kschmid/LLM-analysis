"""Resolve Harbor job settings and native tasks. Only initialize may use the registry."""

import copy
import re
from pathlib import Path
from typing import Any

from ..config import Component, Requirements, WorkerRequirements
from ..files import Invalid, digest, loads, write_json
from ..protocols import Task
from . import wheelhouse
from .compose import components
from .evalscope import BASE_URL, MODEL
from .host import external, native_arch, probe
from .images import Images
from .models import Recipe, Unit, check_model_options, check_options, checked_path


def resolve_release(venv: Path, stage: Path, recipe: Recipe) -> dict:
    spec = recipe.harbor
    assert spec and recipe.source.harbor
    name, tag = recipe.source.harbor.split("@")
    official = None
    pattern = r"sha256:[a-f0-9]{64}"
    if spec.official:
        official = print_config(
            venv, stage, {"job_name": "run", "jobs_dir": "jobs", "quiet": True}, spec.official
        )
        if len(official["datasets"]) != 1 or official["tasks"]:
            raise Invalid("A single full official dataset is required")
        subset = official["datasets"][0]
        if subset.get("name") != name or not re.fullmatch(pattern, subset.get("ref") or ""):
            raise Invalid("Official release has no matching content digest")
        if any(
            subset.get(field) is not None
            for field in ("task_names", "exclude_task_names", "n_tasks")
        ):
            raise Invalid("Official item filters cannot be replaced by local enumeration")
        tag = subset["ref"]
    script = Path(__file__).with_name("probe.py")
    raw = external(venv, stage, [str(script), "roster", name, tag], online=True)
    metadata = loads(raw.splitlines()[-1])
    if (
        metadata.get("name") != name
        or not re.fullmatch(pattern, metadata.get("digest") or "")
        or (official and metadata["digest"] != tag)
    ):
        raise Invalid("Dataset resolution disagrees with official release digest")
    tasks = metadata["tasks"]
    if (
        not tasks
        or len({t["name"] for t in tasks}) != len(tasks)
        or any(not t["name"] or not re.fullmatch(pattern, t["digest"] or "") for t in tasks)
    ):
        raise Invalid("Expected a complete registry roster with unique task digests")
    return {"ref": name + "@" + metadata["digest"], "roster": tasks, "official": official}


def check_release(release: dict, entries: dict) -> None:
    if {t["name"]: t["digest"] for t in release["roster"]} != {
        name: info.get("digest") for name, info in entries.items()
    }:
        raise Invalid("Export does not match the full registered task roster")


def export(venv: Path, stage: Path, release: str) -> Path:
    external(
        venv,
        stage,
        [
            str(venv / "bin/harbor"),
            "datasets",
            "download",
            release,
            "--export",
            "--output-dir",
            "release",
        ],
        online=True,
        timeout=7200,
    )
    candidates = list((stage / "release").iterdir())
    if len(candidates) != 1 or not candidates[0].is_dir():
        raise Invalid("Harbor did not export a single release directory")
    return candidates[0]


def print_config(venv: Path, stage: Path, settings: dict, official: str | None = None) -> dict:
    write_json(stage / "job.json", settings)
    argv = [str(venv / "bin/harbor"), "run", "--config", "job.json", "--print-config"]
    if official:
        argv += ["-d", official, "--official-config", "-m", "openai/" + MODEL]
    response = external(venv, stage, argv, online=bool(official))
    result = loads(response)
    if not isinstance(result, dict):
        raise Invalid("Unsupported Harbor configuration format")
    return result


def job_settings(
    recipe: Recipe, venv: Path, stage: Path, representative: str, release: dict | None = None
) -> dict:
    spec = recipe.harbor
    assert spec
    seed: dict[str, Any] = {
        "job_name": "run",
        "jobs_dir": "jobs",
        "n_concurrent_trials": 1,
        "quiet": True,
    }
    agent: dict[str, Any] = {"name": spec.agent, "kwargs": spec.agent_options}
    if spec.agent != "oracle":
        agent.update(
            model_name="openai/" + MODEL, base_url=BASE_URL, model_api_key_name="OPENAI_API_KEY"
        )
    official = None
    if spec.official:
        if not release or not release["official"]:
            raise Invalid("Supply the pinned official configuration")
        official = release["official"]
        if len(official["agents"]) != 1 or official["agents"][0]["name"] != spec.agent:
            raise Invalid("The official agent harness requires a dedicated adapter")
        if spec.agent_options:
            raise Invalid("Cannot replace official agent arguments")
        if (
            official["n_samples"] != 1
            and recipe.definition.required_repetitions != official["n_samples"]
        ):
            raise Invalid("Declare the official number of repetitions")
        seed = copy.deepcopy(official)
        seed["datasets"] = []
        seed.update(job_name="run", jobs_dir="jobs", n_samples=1, n_concurrent_trials=1, quiet=True)
        seed["agents"][0].update(base_url=BASE_URL, model_api_key_name="OPENAI_API_KEY")
    else:
        seed["agents"] = [agent]
    seed["tasks"] = [{"path": representative}]
    env = seed.setdefault("environment", {})
    if env.get("kwargs"):
        raise Invalid("Unsupported official environment overrides")
    env.update(delete=False, kwargs={"keep_containers": True})
    actual = print_config(venv, stage, seed)
    validate_job(actual, representative, spec.agent)
    # Store selection separately. No absolute data locations enter the lock.
    actual["tasks"] = []
    seed["tasks"] = []
    return {"requested": seed, "resolved": actual, "release": release}


def validate_job(settings: dict, task_path: str, agent: str) -> None:
    env = settings["environment"]
    if (
        env["type"] != "docker"
        or env.get("import_path")
        or env["delete"]
        or env["force_build"]
        or env.get("mounts")
        or env.get("extra_docker_compose")
        or env.get("extra_allowed_hosts")
        or env.get("kwargs") != {"keep_containers": True}
        or any(k.startswith("override_") and v is not None for k, v in env.items())
        or settings["verifier"]["disable"]
        or any(
            settings["verifier"].get(k)
            for k in (
                "extra_allowed_hosts",
                "kwargs",
                "import_path",
                "env",
                "include_logs",
                "exclude_logs",
            )
        )
        or settings["install_only"]
        or settings["datasets"]
        or settings.get("source_jobs")
        or settings["n_samples"] != 1
        or settings["n_concurrent_trials"] != 1
        or len(settings["tasks"]) != 1
        or settings["tasks"][0]["path"] != task_path
        or len(settings["agents"]) != 1
        or settings.get("extra_instruction_paths")
    ):
        raise Invalid("Unsupported native execution, verification, environment or selection")
    config = settings["agents"][0]
    if (
        config["name"] != agent
        or config.get("import_path")
        or config.get("extra_allowed_hosts")
        or config.get("mcp_servers")
        or config.get("skills")
        or config.get("load_trajectory")
    ):
        raise Invalid("Unsupported native agent configuration")
    if agent != "oracle" and (
        config.get("base_url") != BASE_URL
        or config.get("model_name") != "openai/" + MODEL
        or config.get("model_api_key_name") != "OPENAI_API_KEY"
    ):
        raise Invalid("Harbor endpoint routing is not explicit")
    check_options(config["kwargs"])
    check_model_options(config["kwargs"])


def network(info: dict, recipe: Recipe, version: str) -> dict[str, dict]:
    result = {}
    for role in ("agent", "verifier"):
        separate = info["verifier_environment"] if role == "verifier" else None
        env = separate["config"] if separate else info["environment"]
        source = (
            "verifier.environment"
            if separate and info["verifier"].get("environment") is not None
            else "environment"
        )
        keys = (
            separate["explicit"]
            if separate and source == "verifier.environment"
            else info["explicit"]["environment"]
        )
        if info[role].get("network_mode"):
            policy = info[role]
            source = role
        else:
            policy = env
            if not set(keys).intersection({"network_mode", "allow_internet"}):
                source = "harbor_default"
        baseline = info["network"][role + "_setup"]
        declared = info["network"][role]
        mode = declared["network_mode"]
        if mode != policy["network_mode"] or (declared["allowed_hosts"] or []) != (
            policy.get("allowed_hosts") or []
        ):
            raise Invalid("Unsupported change in upstream network resolution")
        if mode not in ("no-network", "public", "allowlist"):
            raise Invalid("Unrecognized Harbor network policy")
        if recipe.environment.network[role] == "offline" and (
            mode != "no-network" or baseline["network_mode"] != "no-network"
        ):
            raise Invalid(f"Offline mode conflicts with the effective {role} policy")
        result[role] = {
            "mode": mode,
            "setup": baseline,
            "allowed_hosts": policy.get("allowed_hosts") or [],
            "source": source,
            "framework_version": version,
        }
    return result


def inventory(
    recipe: Recipe,
    venv: Path,
    stage: Path,
    images: Images,
    version: str,
    release: dict | None = None,
) -> tuple[dict, dict[str, Unit]]:
    spec = recipe.harbor
    assert spec
    entries = probe(venv, stage, "harbor")
    if not entries:
        raise Invalid("No native task definitions")
    if release:
        check_release(release, entries)
    repo = recipe.verifier_repository
    plans = {}
    if repo:
        if set(repo.requested) != set(entries):
            raise Invalid("Declare requested verifier packages for exactly the selected tasks")
        plans = wheelhouse.resolve(stage / "data" / repo.directory, repo)
    units = {}
    auxiliary: dict[str, str] = {}
    for name, info in entries.items():
        path = info["path"]
        root = stage / "data" if path == "." else stage / "data" / checked_path(path)
        # Task variables are evaluation data. Do not copy their values to the protocol.
        for settings in (
            info["environment"],
            info["verifier"],
            info["agent"],
            info["verifier"].get("environment") or {},
            (info["verifier_environment"] or {}).get("config", {}),
        ):
            if settings.get("env"):
                if any("$" + "{" in str(v) for v in settings["env"].values()):
                    raise Invalid("Unresolved task environment variable")
                settings["env"] = {k: digest(v) for k, v in settings["env"].items()}
            if settings.get("mcp_servers"):
                raise Invalid("External MCP services require their own dependency inventory")
        policies = network(info, recipe, version)
        if repo:
            wheelhouse.allowed(path, info, policies["verifier"], repo)
            policies["verifier"]["wheelhouse"] = plans[name].model_dump()
        restricted = {
            k: v["mode"] != "public" or v["setup"]["network_mode"] != "public"
            for k, v in policies.items()
        }
        separate = info["verifier_environment"]
        agent_parts, mapping = components(
            root,
            "agent",
            info["environment"],
            "environment",
            images,
            restricted["agent"] or (not separate and restricted["verifier"]),
        )
        verify_parts = agent_parts
        if separate:
            verify_parts, bindings = components(
                root,
                "verifier",
                separate["config"],
                separate["directory"],
                images,
                restricted["verifier"],
                bool(repo),
            )
            if repo and set(bindings) != {"verifier/main"}:
                raise Invalid("A mirrored verifier requires one service")
            mapping.update(bindings)
        if any(restricted.values()):
            if not auxiliary:
                auxiliary = images.auxiliary(venv, spec.network_probe)
            mapping.update(auxiliary)
        requirements = Requirements(
            worker=WorkerRequirements(
                os="linux", arch=native_arch(recipe.platform), capabilities=["docker"]
            ),
            phases={
                "agent": [*agent_parts, Component(id="request", kind="api_request")],
                # A separate verifier can start before the agent container has stopped.
                "verifier": [*(agent_parts if separate else []), *verify_parts],
            },
        )
        task = Task(id=name, checksum=digest(info), requirements=requirements, timed=True)
        units[name] = Unit(task=task, path=path, native=info, network=policies, images=mapping)
    settings = job_settings(
        recipe, venv, stage, str(Path("data") / next(iter(units.values())).native["path"]), release
    )
    return settings, units
