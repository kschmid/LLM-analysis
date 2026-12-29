"""Expose a checked snapshot only to the separate, offline Harbor verifier."""

import hashlib
import re
import stat
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

from ..files import IntegrityError, Invalid, digest, loads, write_json
from . import snapshots, wheelhouse
from .models import Image, Manifest, Unit, WheelRepository

PRIVATE = ".verifier-repository"
MOUNT = "/llm-analysis-wheels"
REPORT = "/llm-analysis-pip-report.json"
ATTESTATION = "verifier-mounts.json"
PROJECTION = "verifier-dependencies.json"
ENVIRONMENT = {
    "PIP_CONFIG_FILE": "/dev/null",
    "PIP_FIND_LINKS": "file://" + MOUNT,
    "PIP_NO_INDEX": "1",
    "PIP_NO_CACHE_DIR": "1",
    "PIP_ONLY_BINARY": ":all:",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    # pip can write a report before installation has completed. Only the
    # trusted verifier publishes its copy after the installer returns success.
    "PIP_REPORT": "/tmp/llm-analysis-pip-report.json",
    "LLM_ANALYSIS_PIP_RECEIPT": REPORT,
}


def materialize(archive: Path, root: Path, manifest: Manifest, unit: Unit) -> None:
    repo = manifest.recipe.verifier_repository
    assert repo
    private = root / PRIVATE
    private.mkdir(mode=0o700)
    snapshots.unpack(archive, private / "snapshot", prefix=repo.directory, max_bytes=manifest.bytes)
    directory = private / "snapshot" / repo.directory
    # The worker may use umask 077. Keep both parents private and grant
    # traversal on the read-only mount itself to the image's configured UID.
    directory.chmod(0o755)
    actual = wheelhouse.resolve(directory, repo)
    if actual[unit.task.id] != wheelhouse.validate_plan(unit, repo):
        raise Invalid("Verifier dependencies changed after initialization")
    report = private / "pip.json"
    report.touch(exist_ok=False)
    # A single new file under the worker's private 0700 directory. A verifier may
    # run as a non-root user. Never grant write access to the snapshot itself.
    report.chmod(0o666)


def mounts(root: Path, repo: WheelRepository) -> dict[str, tuple[Path, bool]]:
    private = root / PRIVATE
    directory = private / "snapshot" / repo.directory
    report = private / "pip.json"
    try:
        if (
            ":" in str(private)
            or private.resolve(strict=True) != private
            or directory.resolve(strict=True) != directory
            or not stat.S_ISDIR(directory.lstat().st_mode)
            or not stat.S_ISREG((info := report.lstat()).st_mode)
            or info.st_nlink != 1
        ):
            raise Invalid("Unverified private repository paths")
    except (FileNotFoundError, NotADirectoryError):
        raise Invalid("Missing private repository paths") from None
    return {MOUNT: (directory, False), REPORT: (report, True)}


def check_overrides(env: list[str]) -> None:
    if any(wheelhouse.managed_variable(key) for key in env):
        raise Invalid("Conflicting pip options on mirrored verifier")


def protected(destination: str) -> bool:
    value = PurePosixPath(destination)
    return (
        not value.is_absolute()
        or value.as_posix() != destination
        or ".." in value.parts
        or value.root != "/"
        or any(
            value.is_relative_to(p) or PurePosixPath(p).is_relative_to(value)
            for p in (MOUNT, REPORT)
        )
    )


def check_service(row: dict) -> None:
    env = row.get("environment") or {}
    check_overrides(list(env))
    paths = [volume["target"] for volume in row.get("volumes", [])]
    tmpfs = row.get("tmpfs") or []
    paths.extend(v.split(":")[0] for v in ([tmpfs] if isinstance(tmpfs, str) else tmpfs))
    if any(protected(path) for path in paths):
        raise Invalid("Compose shadows a verifier mount")


def check_image(image: Image, *, optional: bool) -> None:
    """Check inherited settings at initialization and worker qualification."""
    from . import images

    info = images.inspect(image.id)
    if not info:
        if optional:
            return  # The worker separately blocks all tasks needing this image.
        raise Invalid("The initialized verifier image is unavailable")
    images.check(info, image.platform, image.id)
    config = info.get("Config")
    if not isinstance(config, dict):
        raise Invalid("Cannot verify the pip settings of the verifier image")
    # Docker replaces image variables named explicitly in the create request.
    inherited = [s for s in config.get("Env") or [] if s.split("=", 1)[0] not in ENVIRONMENT]
    check_overrides(inherited)
    if any(protected(dest) for dest in config.get("Volumes") or {}):
        raise Invalid("The verifier image shadows a repository mount")


def configure(root: Path, repo: WheelRepository, role: str, request: dict, cfg: dict) -> None:
    """Reject alternate views of the snapshot, including parent directory binds."""
    binds = list(cfg.get("Binds") or [])
    sources: list[str] = []
    destinations = [*(request.get("Volumes") or {}), *(cfg.get("Tmpfs") or {})]
    for bind in binds:
        pieces = bind.split(":")
        if len(pieces) not in (2, 3):
            raise Invalid("Unrecognized verifier mount")
        sources.append(pieces[0])
        destinations.append(pieces[1])
    for entry in cfg.get("Mounts") or []:
        if entry.get("Type") == "bind":
            sources.append(entry["Source"])
        destinations.append(entry["Target"])
    for source in sources:
        if source.startswith("/"):
            src = Path(source).resolve()
            if src.is_relative_to(root / PRIVATE) or (root / PRIVATE).is_relative_to(src):
                raise Invalid("Repository access is reserved for the verifier")
    if role != "verifier/main":
        return
    if any(protected(path) for path in destinations):
        raise Invalid("Conflicting verifier mount")
    environment = list(request.get("Env") or [])
    check_overrides(environment)
    request["Env"] = [*environment, *(f"{k}={v}" for k, v in ENVIRONMENT.items())]
    for dest, (path, writable) in mounts(root, repo).items():
        binds.append(f"{path}:{dest}:" + ("rw" if writable else "ro"))
    cfg["Binds"] = binds


def proof(plan: wheelhouse.Plan, container: str) -> dict:
    return {
        "container": container,
        "role": "verifier/main",
        "snapshot_read_only": True,
        "pip_environment": ENVIRONMENT,
        "plan_sha256": digest(plan.model_dump()),
    }


def attest(root: Path, repo: WheelRepository, unit: Unit, obj: dict, native: Path) -> None:
    """Inspect Docker's merged image and service settings before allowing start."""
    expected = mounts(root, repo)
    wheelhouse.check_files(expected[MOUNT][0], repo)
    if expected[REPORT][0].stat().st_size != 0:
        raise Invalid("Expected an empty private pip report")
    for item in obj["Mounts"]:
        dest = item["Destination"]
        if dest not in expected:
            if protected(dest):
                raise Invalid("A container mount shadows the verifier snapshot")
            continue
        path, writable = expected.pop(dest)
        if (
            item.get("Type") != "bind"
            or item.get("Source") != str(path)
            or item.get("RW") is not writable
        ):
            raise Invalid("Docker changed a verifier mount")
    actual = [v for v in obj["Config"]["Env"] if wheelhouse.managed_variable(v)]
    if expected or sorted(actual) != sorted(f"{k}={v}" for k, v in ENVIRONMENT.items()):
        raise Invalid("Missing verifier mount or conflicting effective pip options")
    write_json(
        native / ATTESTATION, proof(wheelhouse.validate_plan(unit, repo), obj["Id"]), replace=False
    )


def project(raw: bytes, plan: wheelhouse.Plan) -> dict[str, Any]:
    """Retain the reported resolution, never arbitrary metadata or unwanted URLs."""
    document = loads(raw)
    if (
        not isinstance(document, dict)
        or document.get("version") != "1"
        or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}", document.get("pip_version", ""))
        or not isinstance(document.get("environment"), dict)
        or not document["environment"]
        or not all(isinstance(v, str) for v in document["environment"].values())
        or not isinstance(document.get("install"), list)
    ):
        raise Invalid("Unsupported pip report")
    expected = {p.name: p for p in plan.packages}
    rows = []
    for item in document["install"]:
        name = wheelhouse.normalized(item["metadata"]["name"])
        p = expected.pop(name, None)
        source = item["download_info"]
        archive = source["archive_info"]
        if (
            not p
            or item["metadata"]["version"] != p.version
            or item["requested"] is not p.requested
            or item.get("requested_extras")
            or item["is_direct"] is not False
            or item["is_yanked"] is not False
            or set(source) != {"url", "archive_info"}
            or source["url"] not in {"file://" + MOUNT + "/" + s for s in (p.file, quote(p.file))}
            or archive["hashes"]["sha256"] != p.sha256
            or archive.get("hash", "sha256=" + p.sha256) != "sha256=" + p.sha256
        ):
            raise Invalid("pip resolution differs from the frozen package set")
        rows.append({**p.model_dump(), "source": "file://" + MOUNT + "/" + p.file})
    if expected:
        raise Invalid("Incomplete verifier package resolution")
    return {
        "role": "verifier",
        "method": "pip-report-v1",
        "snapshot": plan.snapshot,
        "inventory_sha256": plan.inventory_sha256,
        "pip_version": document["pip_version"],
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "packages": sorted(rows, key=lambda row: row["name"]),
    }


def capture(root: Path, native: Path, repo: WheelRepository, unit: Unit) -> None:
    """Run after stopping all writers, including on interrupted attempts."""
    try:
        paths = mounts(root, repo)
        wheelhouse.check_files(paths[MOUNT][0], repo)
        with paths[REPORT][0].open("rb") as stream:
            raw = stream.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise Invalid("Oversized pip evidence")
        record = project(raw, wheelhouse.validate_plan(unit, repo))
    except (FileNotFoundError, Invalid, ValueError, TypeError, KeyError, AttributeError):
        record = {"role": "verifier", "status": "unknown"}
    # A worker read failure must propagate through finish(). Never replace a
    # committed observation or discard the original report on a partial read.
    target = native / PROJECTION
    try:
        prior = target.read_bytes()
    except FileNotFoundError:
        write_json(target, record, replace=False)
    else:
        if loads(prior) != record:
            raise IntegrityError("Verifier observation changed during recovery")


def confirmed(native: Path, repo: WheelRepository, unit: Unit, states: list[dict]) -> dict | None:
    """Bind the pip report and the inspected mounts to the same verifier."""
    try:
        plan = wheelhouse.validate_plan(unit, repo)
        actual = loads((native / PROJECTION).read_bytes())
        verifiers = [row for row in states if row["role"] == "verifier/main"]
        if (
            len(verifiers) != 1
            or verifiers[0].get("restarts") != 0
            or loads((native / ATTESTATION).read_bytes()) != proof(plan, verifiers[0]["id"])
            or not re.fullmatch("[a-f0-9]{64}", actual["report_sha256"])
            or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}", actual["pip_version"])
            or actual
            != {
                "role": "verifier",
                "method": "pip-report-v1",
                "snapshot": plan.snapshot,
                "inventory_sha256": plan.inventory_sha256,
                "pip_version": actual["pip_version"],
                "report_sha256": actual["report_sha256"],
                "packages": [
                    {**p.model_dump(), "source": "file://" + MOUNT + "/" + p.file}
                    for p in plan.packages
                ],
            }
        ):
            return None
        return actual
    except (FileNotFoundError, Invalid, ValueError, KeyError, TypeError):
        return None
