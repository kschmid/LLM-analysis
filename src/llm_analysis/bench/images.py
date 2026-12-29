"""Docker is the only layer store. Only initialization may build, pull or tag."""

import os
import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from dockerfile_parse import DockerfileParser  # type: ignore[import-untyped]
from dockerfile_parse.parser import image_from  # type: ignore[import-untyped]

from ..files import IntegrityError, Invalid, digest, loads, read_json
from .host import command, environment, probe, python
from .models import Image, Platform
from .snapshots import tree

ENGINE = "unix:///var/run/docker.sock"


def docker_env() -> dict[str, str]:
    return {
        **{
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("DOCKER_", "BUILDX_", "COMPOSE_"))
        },
        "DOCKER_HOST": ENGINE,
        "BUILDX_METADATA_PROVENANCE": "max",
    }


def docker(args: Sequence[str], cwd: Path | None = None, timeout: int = 90) -> str:
    return command(["docker", *args], cwd or Path.cwd(), env=docker_env(), timeout=timeout)


def versions(platform: Platform) -> dict[str, str]:
    data = loads(docker(["version", "--format", "{{json .Server}}"]))
    info = loads(docker(["info", "--format", "{{json .}}"]))
    if f"{data['Os']}/{data['Arch']}" != platform:
        raise Invalid("Docker daemon platform mismatch. Emulation is unsupported")
    if info.get("CgroupDriver") != "systemd" or str(info.get("CgroupVersion")) != "2":
        raise Invalid("Strict containers require Docker systemd on cgroup v2")
    return {
        "docker": data["Version"],
        "compose": docker(["compose", "version", "--short"]),
        "buildx": docker(["buildx", "version"]),
    }


def reference(value: str) -> str:
    if len(value) > 512 or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.:_/@-]*", value):
        raise Invalid("Unsupported dynamic or invalid Docker image reference")
    return value


def inspect(name: str) -> dict[str, Any] | None:
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", reference(name)],
            env=docker_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        raise Invalid("Docker image inspection timed out") from None
    if proc.returncode:
        if b"no such image" in proc.stderr.lower() or b"no such object" in proc.stderr.lower():
            return None
        raise Invalid("Cannot inspect the local image store")
    rows = loads(proc.stdout)
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise Invalid("Unexpected image inspection response")
    return rows[0]


def check(data: dict[str, Any], target: Platform, expected: str | None = None) -> None:
    if f"{data['Os']}/{data['Architecture']}" != target:
        raise Invalid(f"Image must be native {target}")
    if expected and data["Id"] != expected:
        raise IntegrityError("Image identity changed. Keep the old image or initialize a new lock")


def cache_alias(image_id: str) -> str:
    return "llm-analysis:sha256-" + image_id[7:]


def build_alias(content: str) -> str:
    return "llm-analysis:build-" + content


def verify_image(item: Image) -> bool:
    data = inspect(item.alias)
    if data is None:
        return False
    check(data, item.platform, item.id)
    return True


def restore(item: Image) -> bool:
    """Restore content by immutable identity only. Never repair by pulling a moving tag."""
    if verify_image(item):
        return True
    if "@" in item.alias and not item.build:
        if not re.fullmatch(r"[^@]+@sha256:[a-f0-9]{64}", item.alias):
            raise Invalid("Cannot restore an unverified native digest")
        docker(["pull", "--platform", item.platform, item.alias], timeout=3600)
        return verify_image(item)
    existing = inspect(item.id)
    if existing is None and item.registry and not item.build:
        docker(["pull", "--platform", item.platform, item.registry[0]], timeout=3600)
        existing = inspect(item.id)
    if existing is None:
        return False
    check(existing, item.platform, item.id)
    if "@" not in item.alias and item.alias != item.id:
        docker(["tag", item.id, item.alias])
    return verify_image(item)


def parents(path: Path, args: dict[str, str], platform: Platform | None = None) -> list[str]:
    syntax = []
    for line in path.read_text().splitlines():
        # A custom frontend is itself a build image, even for a scratch stage.
        directive = re.fullmatch(r"\s*#\s*syntax\s*=\s*(\S+)\s*", line, re.IGNORECASE)
        if directive:
            name = reference(directive.group(1))
            if not re.fullmatch(r"[^@]+@sha256:[a-f0-9]{64}", name):
                raise Invalid("A custom Dockerfile frontend needs a pinned digest")
            syntax.append(name)
        elif not line.lstrip().startswith("#"):
            break
    if "BUILDKIT_SYNTAX" in args:
        raise Invalid("Use only a declared, immutable Dockerfile frontend")
    with path.open("rb") as stream:
        parsed = DockerfileParser(fileobj=stream, build_args=args, cache_content=True)
        instructions = parsed.structure
        stages = [i for i in instructions if i["instruction"] == "FROM"]
        bases = parsed.parent_images
    if not stages or len(stages) != len(bases):
        raise Invalid("Cannot resolve Dockerfile base images")
    names: set[str] = set()
    count = 0
    for instruction in instructions:
        op = instruction["instruction"]
        value = instruction["value"].strip()
        if op == "FROM":
            first = value.split(maxsplit=1)[0].lower()
            if first.startswith("--") and first != "--platform=" + str(platform):
                raise Invalid("Unsupported cross-platform or dynamic build stage")
            _, alias = image_from(value)
            if alias:
                names.add(alias.lower())
            names.add(str(count))
            count += 1
        if op in ("COPY", "ADD"):
            flags = [arg for arg in value.split() if arg.lower().startswith("--from")]
            if any(
                not arg.lower().startswith("--from=") or arg.partition("=")[2].lower() not in names
                for arg in flags
            ):
                raise Invalid("External copy sources require verified build inputs")
            if op == "ADD" and ("://" in value or "git@" in value or "$" in value):
                raise Invalid("Cannot verify remote ADD sources")
        if op == "RUN" and "--mount=" in value and "from=" in value:
            raise Invalid("Unverified build mount source")
    names.clear()
    ordered = syntax
    for stage, base in zip(stages, bases, strict=True):
        _, alias = image_from(stage["value"])
        if base.lower() != "scratch" and base.lower() not in names:
            ordered.append(reference(base))
        if alias:
            names.add(alias.lower())
    return list(dict.fromkeys(ordered))


class Images:
    def __init__(
        self, target: Platform, stage: Path, apply: bool, prior: dict[str, Image] | None = None
    ):
        # A selection-only replay reads immutable metadata. Worker qualification
        # subsequently checks every service's actual image before placement.
        self.selection_only = False
        self.prior = prior
        self.target = target
        self.stage = stage
        self.apply = apply
        self.recheck: Callable[[], None] = lambda: None
        self.items: dict[str, Image] = {}
        self.missing: set[str] = set()

    def remember(
        self,
        key: str,
        data: dict,
        *,
        alias: str | None = None,
        build: str | None = None,
        bases: list[str] | None = None,
    ) -> str:
        check(data, self.target)
        name = alias or cache_alias(data["Id"])
        if not alias:
            other = inspect(name)
            if other is None:
                if self.apply:
                    docker(["tag", data["Id"], name])
                else:
                    self.missing.add(name)
            else:
                check(other, self.target, data["Id"])
        self.items[key] = Image(
            id=data["Id"],
            alias=name,
            origin=None if build else key,
            registry=sorted(data.get("RepoDigests") or []),
            platform=self.target,
            size=data["Size"],
            build=build,
            bases=bases or [],
        )
        return key

    def fetch(self, name: str, *, native_alias: bool = False) -> str:
        key = reference(name)
        if key in self.items:
            if native_alias and self.items[key].alias != name:
                raise Invalid("Ambiguous native alias")
            return key
        if self.prior is not None:
            locked = self.prior.get(key)
            if not locked or (not self.selection_only and not verify_image(locked)):
                raise IntegrityError("Cannot rebuild from a different or unavailable base")
            self.items[key] = locked
            return key
        data = inspect(name)
        if data is None:
            if not self.apply:
                self.missing.add(name)
                return key
            if name.startswith("sha256:"):
                raise Invalid(f"Missing local image {name}")
            docker(["pull", "--platform", self.target, name], timeout=3600)
            self.recheck()
            data = inspect(name)
        if data is None:
            raise Invalid(f"Image not present after pull: {name}")
        return self.remember(key, data, alias=name if native_alias else None)

    def inputs(self, file: Path, args: dict[str, str]) -> list[str]:
        bases = []
        for base in parents(file, args, self.target):
            key = self.fetch(base)
            if key in self.items:
                if self.selection_only and self.prior is not None:
                    bases.append(f"{base}={self.items[key].id}")
                    continue
                original = (
                    inspect(base) if not self.prior or self.apply else inspect(self.items[key].id)
                )
                if original is None:
                    raise IntegrityError("Original base reference missing for rebuild")
                check(original, self.target, self.items[key].id)
                bases.append(f"{base}={self.items[key].id}")
        return bases

    def build(
        self, context: Path, file: Path, args: dict[str, str], target: str | None = None
    ) -> str:
        if not file.resolve().is_relative_to(context.resolve()) or not file.is_file():
            raise Invalid("Missing Dockerfile or build outside its context")
        bases = self.inputs(file, args)
        content = digest(
            {
                "context": tree(context),
                "file": str(file.relative_to(context)),
                "args": args,
                "target": target,
                "platform": self.target,
                "bases": bases,
            }
        )
        alias = build_alias(content)
        if self.prior is not None and alias not in self.prior:
            raise IntegrityError("Build inputs differ from the saved manifest")
        if alias in self.items:
            return alias
        if self.selection_only and self.prior is not None:
            self.items[alias] = self.prior[alias]
            return alias
        data = inspect(alias)
        if data is None:
            if not self.apply:
                self.missing.add(alias)
                return alias
            meta = self.stage / (content + ".json")
            argv = [
                "buildx",
                "build",
                "--load",
                "--platform",
                self.target,
                "--pull=false",
                "--metadata-file",
                str(meta),
                "--label",
                "org.llm-analysis.build=" + content,
                "--tag",
                alias,
                "--file",
                str(file),
            ]
            for name, value in sorted(args.items()):
                argv.extend(["--build-arg", f"{name}={value}"])
            if target:
                argv.extend(["--target", target])
            docker([*argv, str(context)], timeout=7200)
            self.recheck()
            if bases != self.inputs(file, args):
                raise IntegrityError("Parent images changed during build")
            data = inspect(alias)
            if not data or data["Id"] != read_json(meta).get("containerimage.config.digest"):
                raise IntegrityError("Build output did not match buildx metadata")
        if (data["Config"].get("Labels") or {}).get("org.llm-analysis.build") != content:
            raise IntegrityError("Local image does not identify its build inputs")
        return self.remember(alias, data, alias=alias, build=content, bases=bases)

    def auxiliary(self, venv: Path, probe_image: str | None) -> dict[str, str]:
        helper = probe(venv, self.stage, "network-images")
        actual = helper.get("probe")
        if not (
            actual
            and re.fullmatch(r"[^@\s]+@sha256:[a-f0-9]{64}", actual)
            and helper.get("sidecar")
        ):
            raise Invalid("Cannot verify the network helper images of this Harbor installation")
        if probe_image and probe_image != actual:
            raise Invalid("Configured network_probe differs from the installed application")
        refs = {"infrastructure/probe": self.fetch(actual, native_alias=True)}
        if self.prior is not None and not self.apply:
            known = [
                key
                for key, item in self.prior.items()
                if item.alias.startswith(helper["sidecar"] + "--")
            ]
            if len(known) != 1 or (
                not self.selection_only and not verify_image(self.prior[known[0]])
            ):
                raise Invalid("Cannot verify locked network helper")
            refs["infrastructure/egress"] = known[0]
            return refs
        if not self.apply:
            self.missing.add("inspect Harbor network helper during initialization")
            return refs
        env = environment(venv, self.stage)
        output = command(
            [*python(venv), str(Path(__file__).with_name("probe.py")), "sidecar"],
            self.stage,
            env=env,
            timeout=1200,
        )
        self.recheck()
        reply = loads(output.splitlines()[-1])
        name = reference(reply["image"])
        path = Path(reply["directory"])
        data = inspect(name)
        if data is None:
            raise Invalid("Harbor did not initialize its network helper")
        refs["infrastructure/egress"] = self.remember(
            name, data, alias=name, build=tree(path), bases=self.inputs(path / "Dockerfile", {})
        )
        return refs
