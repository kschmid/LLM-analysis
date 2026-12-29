"""Resolve task-authored Compose services into fresh, offline infrastructure."""

import os
import re
import tomllib
from pathlib import Path
from typing import Any

from ..config import Component, Limits
from ..files import Invalid, digest, loads, read_config, write_json
from .dependencies import task_writer
from .host import command
from .images import ENGINE, Images
from .models import Manifest, Unit, check_options, checked_path


def services(directory: Path, main: str | None, stage: Path) -> dict[str, dict]:
    compose = directory / "docker-compose.yaml"
    if not compose.is_file():
        return (
            {"main": {"image": main}} if main else {"main": {"build": {"context": str(directory)}}}
        )
    raw = read_config(compose)
    if any(key in raw for key in ("include", "configs", "secrets", "name")):
        raise Invalid("Compose imports, shared configuration or fixed names are not portable")
    if set(raw).difference({"services", "networks", "volumes", "version"}):
        raise Invalid("Unsupported Compose extension")
    for group in ("volumes", "networks"):
        if any(
            isinstance(v, dict) and (v.get("external") or v.get("name") or v.get("driver_opts"))
            for v in raw.get(group, {}).values()
        ):
            raise Invalid("Shared or named volumes and networks cannot be reused across trials")
    # Match the prebuilt main service supplied by Harbor. Compose resolves build paths.
    base = stage / "base.json"
    write_json(base, {"services": {"main": {"image": main or "llm-analysis:main"}}})
    result = loads(
        command(
            [
                "docker",
                "compose",
                "--project-directory",
                str(directory),
                "-p",
                "llm-analysis-init",
                "-f",
                str(base),
                "-f",
                str(compose),
                "config",
                "--format",
                "json",
            ],
            directory,
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(stage),
                "DOCKER_HOST": ENGINE,
                "CONTEXT_DIR": str(directory),
                "MAIN_IMAGE_NAME": "llm-analysis:main",
                "PREBUILT_IMAGE_NAME": main or "llm-analysis:main",
            },
        )
    )
    rows = result["services"]
    if set(rows) != {"main", *raw.get("services", {})}:
        raise Invalid("Compose selection contains unverified services or profiles")
    if rows["main"].get("image") == "llm-analysis:main":
        rows["main"].pop("image")
        rows["main"].setdefault("build", {"context": str(directory)})
    for name, row in rows.items():
        spec = raw.get("services", {}).get(name, {})
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,105}", name):
            raise Invalid("Invalid service name")
        if any(
            row.get(k)
            for k in (
                "privileged",
                "devices",
                "extends",
                "cgroup_parent",
                "container_name",
                "network_mode",
                "pid",
                "ipc",
                "volumes_from",
                "profiles",
                "runtime",
            )
        ):
            raise Invalid("Unsupported service isolation, platform or cgroup override")
        if any(
            m.get("type") == "bind"
            and not Path(m["source"]).resolve().is_relative_to(directory.resolve())
            for m in row.get("volumes", [])
        ):
            raise Invalid("Task bind must stay in the trial's private environment tree")
        if name == "main" and set(spec).intersection(
            {
                "cpus",
                "mem_limit",
                "mem_reservation",
                "cpu_period",
                "cpu_quota",
                "gpus",
                "cpuset",
                "scale",
                "deploy",
                "memswap_limit",
            }
        ):
            raise Invalid("Compose cannot silently override task resource limits")
        if set(spec).intersection({"env_file", "extends", "profiles", "pull_policy"}):
            raise Invalid("Unsupported dynamic Compose options")
        if "$" in str(spec):
            raise Invalid("Runtime-dependent Compose inputs must be resolved at initialization")
        if row.get("build") and name == "main" and main:
            raise Invalid("Competing task prebuilt and Compose build settings")
    return rows


def service_image(directory: Path, row: dict, images: Images) -> str:
    if row.get("platform") and row["platform"] != images.target:
        raise Invalid("Compose service targets a different platform")
    build = row.get("build")
    if not build:
        if not row.get("image"):
            raise Invalid("Compose service is missing its image")
        return images.fetch(row["image"])
    if set(build).difference({"context", "dockerfile", "args", "target"}):
        raise Invalid("Build requires unverified inputs")
    path = Path(build["context"]).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise Invalid("Build outside task environment")
    args = build.get("args") or {}
    check_options(args)
    if not all(isinstance(v, str) for v in args.values()):
        raise Invalid("Build arguments must be fixed strings")
    return images.build(
        path, path / checked_path(build.get("dockerfile", "Dockerfile")), args, build.get("target")
    )


def sidecar_component(role: str, name: str, row: dict) -> Component:
    deploy = row.get("deploy", {})
    if (
        set(deploy).difference({"resources", "replicas"})
        or deploy.get("replicas", 1) != 1
        or row.get("scale", 1) != 1
    ):
        raise Invalid("Unsupported service scaling or deployment options")
    resources = deploy.get("resources", {})
    limits = resources.get("limits", {})
    reservations = resources.get("reservations", {})
    if (
        set(resources).difference({"limits", "reservations"})
        or set(limits).union(reservations).difference({"memory", "cpus", "pids"})
        or any(
            row.get(k)
            for k in ("gpus", "devices", "cpu_quota", "cpu_period", "cpuset", "device_cgroup_rules")
        )
    ):
        raise Invalid("Unsupported sidecar device or resource requirement")

    def bound(cpu: object, mem: object) -> Limits:
        return Limits(
            cpu_vcpu=float(str(cpu)) if cpu else None,
            memory_mib=(int(str(mem)) + 1048575) // 1048576 if mem else None,
        )

    return Component(
        id=role + "-" + name,
        kind="sidecar",
        minimum=bound(
            reservations.get("cpus"), row.get("mem_reservation") or reservations.get("memory")
        ),
        maximum=bound(
            row.get("cpus") or limits.get("cpus"), row.get("mem_limit") or limits.get("memory")
        ),
    )


def components(
    root: Path,
    role: str,
    info: dict,
    directory: str,
    images: Images,
    restricted: bool,
    frozen_verifier: bool = False,
) -> tuple[list[Component], dict[str, str]]:
    if info.get("gpus") or info.get("tpu") or info["os"] != "linux":
        raise Invalid("The local CPU worker cannot satisfy this accelerator or OS requirement")
    folder = root / checked_path(directory)
    mapping = {}
    parts = []
    rows = services(folder, info.get("docker_image"), images.stage)
    if frozen_verifier:
        from . import mirror

        if set(rows) != {"main"}:
            raise Invalid("A mirrored verifier requires one service")
        mirror.check_service(rows["main"])
    for name, row in rows.items():
        if restricted and (folder / "docker-compose.yaml").is_file():
            spec = read_config(folder / "docker-compose.yaml").get("services", {}).get(name, {})
            if "networks" in spec:
                raise Invalid("Cannot verify a separate network on a restricted service")
        key = service_image(folder, row, images)
        if frozen_verifier and key in images.items:
            mirror.check_image(images.items[key], optional=images.selection_only)
        mapping[role + "/" + name] = key
        if name == "main":
            limits = Limits(
                cpu_vcpu=info.get("cpus"),
                memory_mib=info.get("memory_mb"),
                disk_mib=info.get("storage_mb"),
            )
            parts.append(Component(id=role, kind="sandbox", maximum=limits))
        else:
            parts.append(sidecar_component(role, name, row))
    if restricted:
        parts.append(Component(id=role + "-network", kind="sidecar"))
    return parts, mapping


def prepared_copy(root: Path, unit: Unit, manifest: Manifest) -> dict[str, Any]:
    """Supply local image bindings on a disposable copy. Leave task code and clocks intact."""
    path = root / "task.toml"
    before = tomllib.loads(path.read_text())
    original = digest(before)
    envs = {"agent": ("environment", before.setdefault("environment", {}))}
    separate = unit.native.get("verifier_environment")
    if separate and separate["directory"] != "environment":
        envs["verifier"] = (separate["directory"], before["verifier"].setdefault("environment", {}))
    for role, (directory, env) in envs.items():
        aliases = {
            k.split("/", 1)[1]: manifest.images[v].alias
            for k, v in unit.images.items()
            if k.startswith(role + "/")
        }
        env["docker_image"] = aliases["main"]
        compose = root / directory / "docker-compose.yaml"
        if compose.is_file():
            doc = read_config(compose)
            for service, spec in doc["services"].items():
                spec.pop("build", None)
                spec.update(image=aliases[service], pull_policy="never")
            write_json(compose, doc)
    dumps = task_writer()
    path.write_text(dumps(before))
    if tomllib.loads(path.read_text()) != before:
        raise Invalid("TOML round trip changed the task")
    return {"original": original, "bound": digest(before), "images": unit.images}
