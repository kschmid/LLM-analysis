"""Resolve EvalScope's sandbox from installed public interfaces, only at initialization."""

import hashlib
import io
import math
import re
import tarfile
import tempfile
from pathlib import Path

from ..artifacts import DatasetCache
from ..config import Component, Limits, Requirements, WorkerRequirements
from ..files import IntegrityError, Invalid, digest, directory, loads, regular, write_json
from . import host, images
from .models import Locked, Manifest, Recipe, Unit, checked_path
from .snapshots import tree, unpack


def options() -> dict:
    return {
        "enabled": True,
        "engine": "docker",
        "pool_size": 1,
        "default_config": {"network_enabled": False, "remove_on_exit": False},
    }


def limits(config: dict) -> Limits:
    if (
        config.get("network_enabled") is not False
        or config.get("remove_on_exit") is not False
        or any(
            config.get(k)
            for k in (
                "volumes",
                "ports",
                "extra_hosts",
                "privileged",
                "cap_add",
                "env_vars",
                "command",
                "entrypoint",
            )
        )
    ):
        raise Invalid("Unsupported external sandbox defaults")
    size = re.fullmatch(r"([1-9][0-9]*)([kmg]?)b?", str(config.get("memory_limit")).lower())
    cpu = config.get("cpu_limit")
    if (
        not size
        or isinstance(cpu, bool)
        or not isinstance(cpu, (int, float))
        or cpu <= 0
        or not math.isfinite(cpu)
    ):
        raise Invalid("Missing native sandbox CPU or RAM allowance")
    amount = int(size[1]) * 1024 ** (" kmg".index(size[2] or " "))
    if amount % 1048576:
        raise Invalid("Non-integral MiB sandbox limit")
    return Limits(cpu_vcpu=cpu, memory_mib=amount // 1048576)


def workspace(stage: Path, spec: dict) -> tuple[Path, str]:
    """The provider creates this context from this snapshot's test data."""
    path = (stage / checked_path(spec["context"])).resolve()
    if not path.is_relative_to(stage.resolve()) or not (path / "Dockerfile").is_file():
        raise Invalid("Missing verified sandbox context")
    return path, tree(path)


def build(venv: Path, stage: Path) -> dict:
    command = [
        *host.python(venv),
        str(Path(__file__).with_name("probe.py")),
        "build-sandbox",
        "options.json",
    ]
    env = host.environment(venv, stage)
    env["DOCKER_HOST"] = images.ENGINE
    # The CLI only needs the host Docker socket. The daemon may fetch build dependencies.
    result = host.command(["unshare", "-Urn", "--", *command], stage, env=env, timeout=7200)
    return loads(result.splitlines()[-1])


def certificate(
    spec: dict, tag: str, parent_ids: list[str], fingerprint: str, identity: str
) -> str:
    return "llm-analysis:evalscope-" + digest(
        [spec["context_hash"], fingerprint, tag, parent_ids, identity]
    )


def certify(
    spec: dict, output: dict, parents: list[str], fingerprint: str, platform: images.Platform
) -> tuple[str, dict, str]:
    tag = images.reference(output["tag"])
    if (
        tag.partition(":")[0] != spec["name_prefix"]
        or tag.partition(":")[2] != spec["context_hash"][:24]
    ):
        raise IntegrityError("Native build returned an unrelated repository")
    if output["context_hash"] != spec["context_hash"] or not re.fullmatch(
        r"[a-f0-9]{64}", spec["context_hash"]
    ):
        raise IntegrityError("Native build context identity changed")
    inspection = images.inspect(tag)
    if not inspection:
        raise Invalid("The application did not provide its reported image")
    images.check(inspection, platform)
    label = certificate(spec, tag, parents, fingerprint, inspection["Id"])
    existing = images.inspect(label)
    if existing is None:
        if output.get("reused") is not False:
            raise Invalid(
                "Pre-existing EvalScope tag has no verified build record for these parents. Initialize on a fresh builder or use the original lock"
            )
        images.docker(["tag", inspection["Id"], label])
        existing = images.inspect(label)
    if not existing:
        raise IntegrityError("Cannot preserve build identity")
    images.check(existing, platform, inspection["Id"])
    return tag, inspection, label


def scicode(manager: images.Images, venv: Path, spec: dict) -> str:
    location, fingerprint = workspace(manager.stage, spec)
    if not (location / "test_data.h5").is_file():
        raise Invalid("Missing SciCode test data")
    from ..files import file_digest

    if file_digest(location / "test_data.h5") != file_digest(
        manager.stage / "data" / "test_data_cleaned.h5"
    ):
        raise Invalid("SciCode sandbox and selected dataset disagree")
    parents = manager.inputs(location / "Dockerfile", {})
    key = "scicode-" + digest([fingerprint, parents])
    previous = None
    if manager.prior is not None:
        previous = manager.prior.get(key)
        if (
            not previous
            or previous.build != fingerprint
            or previous.bases != parents
            or previous.certificate
            != certificate(spec, previous.alias, parents, fingerprint, previous.id)
        ):
            raise IntegrityError("Changed sandbox build inputs")
        if manager.selection_only or images.verify_image(previous):
            manager.items[key] = previous
            return key
        if not manager.apply:
            raise Invalid("Missing pinned grading image")
    if not manager.apply:
        manager.missing.add("resolve SciCode image with EvalScope during initialization")
        return key
    actual = build(venv, manager.stage)
    manager.recheck()
    output = actual.pop("built")
    if (
        actual != spec
        or tree(location) != fingerprint
        or manager.inputs(location / "Dockerfile", {}) != parents
    ):
        raise IntegrityError("Sandbox build inputs changed during preparation")
    tag, inspection, label = certify(spec, output, parents, fingerprint, manager.target)
    if previous is not None and (tag != previous.alias or inspection["Id"] != previous.id):
        raise IntegrityError("Rebuilt sandbox differs from original")
    manager.remember(key, inspection, alias=tag, build=fingerprint, bases=parents)
    manager.items[key].certificate = label
    return key


def resolve(
    recipe: Recipe, data: dict, venv: Path, manager: images.Images
) -> tuple[Requirements, dict, dict]:
    spec = data.get("sandbox")
    if not spec or "docker" not in data["definition"].get("execution_environments", []):
        raise Invalid("No compatible Docker sandbox")
    if not (
        spec["per_environment_seconds"] == 1800
        and data["definition"].get("review_timeout") == 3660
        and spec["environments"] == ["2024", "2025"]
        and data["definition"].get("extra_params", {}).get("prompt_mode", "official") == "official"
    ):
        raise Invalid("Expected official prompts and the two native grading environments")
    component = Component(id="verifier", kind="sandbox", maximum=limits(spec["settings"]))
    required = Requirements(
        worker=WorkerRequirements(
            os="linux", arch=host.native_arch(recipe.platform), capabilities=["docker"]
        ),
        phases={"verifier": [component, Component(id="request", kind="api_request")]},
    )
    key = scicode(manager, venv, spec)
    policy = {"mode": "offline", "source": "sandbox.default_config.network_enabled"}
    return required, {"verifier/main": key}, {"verifier": policy}


def attest(stage: Path, data: dict, unit: Unit, manifest: Manifest) -> None:
    if not unit.images:
        return
    spec = data["sandbox"]
    if spec != unit.native["sandbox"]:
        raise Invalid("Sandbox settings or grader changed")
    _, fingerprint = workspace(stage, spec)
    if fingerprint != manifest.images[unit.images["verifier/main"]].build:
        raise Invalid("Native build context differs from the prepared image")


def upload(content: bytes) -> dict:
    """Identify a single ms-enclave script without extracting an archive into the runner."""
    try:
        with tarfile.open(fileobj=io.BytesIO(content), mode="r:") as tar:
            first = tar.next()
            if (
                not first
                or not first.isreg()
                or first.size <= 0
                or not re.fullmatch(r"[a-zA-Z0-9._-]+[.]py", first.name)
            ):
                raise Invalid("Unrecognized verification script")
            data = tar.extractfile(first)
            if data is None:
                raise Invalid("Missing verification script")
            sha = hashlib.sha256(data.read()).hexdigest()
            if tar.next() is not None:
                raise Invalid("More than one script in a verifier upload")
            return {"name": first.name, "sha256": sha}
    except tarfile.TarError as exc:
        raise Invalid("Malformed verifier upload") from exc


def replay(
    native: Path, locked: Locked, unit: Unit, cache: DatasetCache, venv: Path, scratch: Path
) -> None:
    from ..state import evidence_files

    m = locked.manifest
    results = native / "results"
    if not directory(results) or not directory(results / "predictions"):
        return
    evidence_files(results)
    expected = {digest([subset, key]) for subset, ids in unit.samples.items() for key in ids}
    folder = results / "attribution"
    if all(regular(folder / (key + ".json")) for key in expected):
        return
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        stage = Path(tmp)
        if host.packages(venv, m.recipe, stage) != m.packages or not cache.available(m.dataset):
            raise Invalid(
                "Cannot verify cumulative prompts without the original dataset and adapter"
            )
        unpack(cache.location(m.dataset), stage / "data", max_bytes=m.bytes)
        write_json(stage / "proof.json", unit.native["requested"])
        proofs = host.probe(venv, stage, "science-replay", "proof.json", str(results.resolve()))
    if set(proofs) - expected:
        raise Invalid("Unexpected problem in replay")
    for key, body in proofs.items():
        path = folder / (key + ".json")
        if not regular(path):
            write_json(path, body, replace=False)
