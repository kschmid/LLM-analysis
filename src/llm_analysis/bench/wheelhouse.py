"""Resolve one frozen, file-backed wheel repository without a package index."""

import re
import stat
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

from pydantic import Field

from ..config import Name, Schema, Text
from ..files import Invalid, digest, file_digest
from ..protocols import SHA
from .models import Unit, WheelRepository


class Package(Schema):
    name: Name
    version: Text
    file: Text
    sha256: SHA
    requested: bool


class Plan(Schema):
    inventory_sha256: SHA
    snapshot: Text
    packages: list[Package] = Field(min_length=1)


def normalized(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?", name):
        raise ValueError("invalid distribution name")
    return re.sub(r"[-_.]+", "-", name.lower())


def validate_plan(unit: Unit, repo: WheelRepository) -> Plan:
    """Check a shipped resolution. Offline inspection does not require the packaging library."""
    policy = unit.network.get("verifier", {})
    plan = Plan.model_validate(policy.get("wheelhouse"))
    if (
        not unit.path
        or unit.path == "."
        or unit.path.split("/")[0].casefold() == repo.directory.casefold()
        or not unit.native.get("verifier_environment")
        or {r for r in unit.images if r.startswith("verifier/")} != {"verifier/main"}
        or policy.get("mode") != "no-network"
        or policy.get("setup", {}).get("network_mode") != "no-network"
        or policy.get("allowed_hosts")
        or policy.get("setup", {}).get("allowed_hosts")
        or plan.inventory_sha256 != digest(repo.model_dump())
        or plan.snapshot != repo.repository.snapshot
        or [p.name for p in plan.packages] != sorted({p.name for p in plan.packages})
        or {p.name for p in plan.packages if p.requested}
        != {normalized(n) for n in repo.requested.get(unit.task.id, [])}
    ):
        raise ValueError("unverified offline verifier package plan")
    for p in plan.packages:
        parts = p.file.split("-")
        if (
            repo.wheels.get(p.file) != p.sha256
            or len(parts) not in (5, 6)
            or normalized(parts[0]) != p.name
            or parts[1] != p.version
        ):
            raise ValueError("package differs from verifier snapshot")
    return plan


def managed_variable(value: str) -> bool:
    name = value.split("=", 1)[0].upper()
    return name.startswith("PIP_") or name == "LLM_ANALYSIS_PIP_RECEIPT"


def allowed(path: str, info: dict, policy: dict, repo: WheelRepository) -> None:
    separate = info.get("verifier_environment")
    if (
        path == "."
        or path.split("/")[0].casefold() == repo.directory.casefold()
        or not separate
        or policy["mode"] != "no-network"
        or policy["setup"]["network_mode"] != "no-network"
        or policy.get("allowed_hosts")
        or policy["setup"].get("allowed_hosts")
    ):
        raise Invalid(
            "The package mirror needs a separate offline verifier and a sibling directory"
        )
    for block in (info["verifier"], separate["config"]):
        if any(managed_variable(k) for k in (block.get("env") or {})):
            raise Invalid("Conflicting verifier pip environment")


def check_files(directory: Path, repo: WheelRepository) -> None:
    try:
        if (
            not stat.S_ISDIR(directory.lstat().st_mode)
            or {p.name for p in directory.iterdir()} != repo.wheels.keys()
        ):
            raise Invalid("Missing or unexpected files in verifier wheel snapshot")
        for file, sha in repo.wheels.items():
            path = directory / file
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or file_digest(path) != sha:
                raise Invalid("Unverified wheel in verifier snapshot")
    except (FileNotFoundError, NotADirectoryError):
        raise Invalid("Cannot verify frozen package files") from None


def metadata(path: Path) -> tuple[str, str, list[Any]]:
    """Only unconditional binary distributions. No dynamic resolution or builds."""
    from packaging.metadata import parse_email
    from packaging.requirements import Requirement
    from packaging.utils import parse_wheel_filename

    try:
        name, version, _, _ = parse_wheel_filename(path.name)
        distribution, exact, _ = path.name.split("-", 2)
        prefix = f"{distribution}-{exact}.dist-info/"
        with ZipFile(path) as wheel:
            files = wheel.infolist()
            if (
                len({f.filename for f in files}) != len(files)
                or {f.filename for f in files if f.filename.endswith(".dist-info/METADATA")}
                != {prefix + "METADATA"}
                or not {prefix + "WHEEL", prefix + "RECORD"}.issubset(wheel.namelist())
            ):
                raise Invalid("Ambiguous or incomplete wheel metadata")
            entry = wheel.getinfo(prefix + "METADATA")
            if entry.file_size > 4 * 1024 * 1024:
                raise Invalid("Oversized wheel metadata")
            data, invalid = parse_email(wheel.read(entry))
        if (
            invalid
            or normalized(data.get("name", "")) != name
            or data.get("version") != exact
            or str(version) != exact
        ):
            raise Invalid("Wheel filename and package identity disagree")
        requirements = [Requirement(r) for r in data.get("requires_dist", [])]
        if any(r.url or r.marker or r.extras for r in requirements):
            raise Invalid("Verifier dependencies must be unconditional named packages")
        return str(name), exact, requirements
    except (ValueError, KeyError, BadZipFile, OSError, RuntimeError, EOFError):
        raise Invalid("Unsupported wheel metadata in verifier repository") from None


def resolve(directory: Path, repo: WheelRepository) -> dict[str, Plan]:
    from packaging.utils import canonicalize_name

    check_files(directory, repo)
    packages: dict[str, tuple[str, str, list[Any]]] = {}
    for file in sorted(repo.wheels):
        name, version, requires = metadata(directory / file)
        if name in packages:
            raise Invalid("Use exactly one wheel per distribution in a verifier snapshot")
        packages[name] = file, version, requires
    for _file, _version, requirements in packages.values():
        for requirement in requirements:
            found = packages.get(canonicalize_name(requirement.name))
            if not found or not requirement.specifier.contains(found[1], prereleases=True):
                raise Invalid("Missing or incompatible transitive verifier dependency")
    plans = {}
    for task, requested in repo.requested.items():
        direct = {normalized(n) for n in requested}
        if not direct.issubset(packages):
            raise Invalid("Missing requested verifier package")
        pending = list(direct)
        result: dict[str, Package] = {}
        while pending:
            name = pending.pop()
            if name in result:
                continue
            file, version, requires = packages[name]
            result[name] = Package(
                name=name,
                version=version,
                file=file,
                sha256=repo.wheels[file],
                requested=name in direct,
            )
            pending.extend(canonicalize_name(r.name) for r in requires)
        plans[task] = Plan(
            inventory_sha256=digest(repo.model_dump()),
            snapshot=repo.repository.snapshot,
            packages=[result[k] for k in sorted(result)],
        )
    return plans
