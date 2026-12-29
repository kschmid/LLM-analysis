"""Docker owns the layer store. Only explicitly selected image IDs may be exported."""

import hashlib
import os
import selectors
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from pydantic import Field

from ..bench import images as runtime
from ..bench.models import Image
from ..config import Count, Text, Versioned
from ..files import (
    CoreError,
    IntegrityError,
    Invalid,
    file_digest,
    loads,
    mkdir,
    sync_dir,
    write_json,
)
from ..protocols import SHA
from ..state import checked
from .inventory import HEX, Inventory, bytes_on_disk, children, local
from .model import Query, action


class Export(Versioned):
    image: Text
    bytes: Count
    sha256: SHA
    registry: list[Text] = Field(default_factory=list)


def margin(folder: Path, percent: float) -> int:
    while not folder.exists():
        if folder == folder.parent:
            raise Invalid("No storage volume")
        folder = folder.parent
    usage = shutil.disk_usage(folder)
    return usage.free - int(usage.total * percent / 100)


def member_digest(tar: tarfile.TarFile, name: str) -> str:
    stream = tar.extractfile(name)
    if stream is None:
        raise IntegrityError("Missing selected image configuration")
    with stream:
        h = hashlib.sha256()
        while data := stream.read(1 << 20):
            h.update(data)
        return h.hexdigest()


def verify_tar(path: Path, key: str) -> None:
    """Check the selected configuration and ensure a load cannot overwrite tags."""
    try:
        with tarfile.open(path, "r:") as tar:
            names = set()
            for item in tar:
                if item.isdir():
                    continue
                if (
                    not item.isreg()
                    or item.name.startswith("/")
                    or ".." in item.name.split("/")
                    or item.name in names
                ):
                    raise IntegrityError("Invalid image export entry")
                names.add(item.name)
            meta = tar.getmember("manifest.json")
            if meta.size > 2**20:
                raise IntegrityError("Unexpected image metadata")
            stream = tar.extractfile(meta)
            if stream is None:
                raise IntegrityError("Missing Docker manifest")
            with stream:
                info = loads(stream.read())
            if not isinstance(info, list) or len(info) != 1 or not isinstance(info[0], dict):
                raise IntegrityError("Expected one image")
            saved = info[0]
            if (
                saved.get("RepoTags")
                or saved["Config"] not in names
                or not isinstance(saved["Layers"], list)
                or not set(saved["Layers"]) <= names
                or "sha256:" + member_digest(tar, saved["Config"]) != key
            ):
                raise IntegrityError("Export is not the selected, untagged image")
    except (KeyError, ValueError, TypeError, tarfile.TarError):
        raise IntegrityError("Invalid Docker image archive") from None


def inspect_export(folder: Path, key: str) -> dict:
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or {p.name for p in children(folder)} != {"image.tar", "manifest.json"}
    ):
        raise IntegrityError("Incomplete image export")
    data = local(folder, "image.tar")
    marker = local(folder, "manifest.json")
    record = checked(marker, Export)
    if (
        record.image != key
        or record.bytes != data.stat().st_size
        or record.sha256 != file_digest(data)
    ):
        raise IntegrityError("Stored image checksum mismatch")
    verify_tar(data, key)
    return {
        **bytes_on_disk([marker, data]),
        "id": key,
        "tar_sha256": record.sha256,
        "registry_references": record.registry,
    }


def pins(catalog: Inventory, key: str) -> dict[str, Image]:
    """Use only the exact aliases created by our initializer for this identity."""
    authorized = {}
    for lock in catalog.installed:
        for image in catalog.versions[lock].manifest.images.values():
            if image.id != key:
                continue
            if image.alias == runtime.cache_alias(key) or (
                image.build and image.alias == runtime.build_alias(image.build)
            ):
                authorized[image.alias] = image
    return authorized


def current(key: str) -> dict[str, Any] | None:
    record = runtime.inspect(key)
    if record and record["Id"] != key:
        raise IntegrityError("Docker returned a different image")
    return record


def resolve_refs(catalog: Inventory, exports: list[dict]) -> dict[str, list[str]]:
    """Docker can expose the same bytes via multiple repository digests and local IDs."""
    identities: dict[str, list[str]] = {}
    for saved in exports:
        for ref in saved["registry_references"]:
            if ref in catalog.refs.images:
                key = saved["id"]
                identities.setdefault(key, []).append(ref)
                catalog.refs.uses("image", key).add(catalog.refs.images[ref])
    names = {ref for ref in catalog.refs.images if "@" in ref}
    for ref in sorted(names):
        try:
            actual = runtime.inspect(ref)
        except (CoreError, OSError):
            continue
        if actual:
            key = actual["Id"]
            if not key.startswith("sha256:") or not HEX.fullmatch(key[7:]):
                raise IntegrityError("Invalid local image ID")
            if ref not in identities.get(key, []):
                identities.setdefault(key, []).append(ref)
            catalog.refs.uses("image", key).add(catalog.refs.images[ref])
    return identities


def image_overview(catalog: Inventory) -> tuple[list[dict], list[dict]]:
    items = []
    exports = []
    for folder in children(catalog.exports):
        if folder.name.startswith(".saving-") or folder.name == ".retiring":
            continue
        if not HEX.fullmatch(folder.name):
            raise IntegrityError("Unrecognized entry in the image export store")
        exports.append(inspect_export(folder, "sha256:" + folder.name))
    names = resolve_refs(catalog, exports)
    resolved = {ref for group in names.values() for ref in group}
    for key in sorted((catalog.images.keys() | catalog.refs.images.keys()) - resolved):
        assets = catalog.images.get(key, {})
        row: dict[str, Any] = {
            "id": key,
            "references": catalog.refs.uses("image", key).model_dump(),
            "registry_references": names.get(key, []),
            "managed_aliases": sorted(pins(catalog, key)),
            "bytes": None,
            "available": None,
        }
        try:
            actual = runtime.inspect(key)
            row["available"] = bool(actual)
            if actual:
                row["bytes"] = actual["Size"]
                row["missing_aliases"] = [
                    name for name, item in assets.items() if not runtime.verify_image(item)
                ]
        except (CoreError, OSError):
            row["unverified"] = True
        items.append(row)
    return items, exports


def save_tar(key: str, path: Path, percent: float) -> None:
    """Bound each write by current headroom, including on compressed layer stores."""
    with subprocess.Popen(
        ["docker", "image", "save", key],
        env=runtime.docker_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as process:
        assert process.stdout
        try:
            with path.open("xb") as target, selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    if not selector.select(timeout=120):
                        raise Invalid("Image export stalled")
                    chunk = os.read(process.stdout.fileno(), 4 << 20)
                    if not chunk:
                        break
                    if margin(path.parent, percent) < len(chunk) + (1 << 20):
                        raise Invalid("Image export exceeds disk headroom")
                    target.write(chunk)
                target.flush()
                os.fsync(target.fileno())
            try:
                code = process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                raise Invalid("Docker image save did not finish") from None
            if code != 0:
                raise Invalid("Docker could not export the image")
        except BaseException:
            if process.poll() is None:
                process.kill()
            raise


def preserve(key: str, folder: Path, percent: float, registry: list[str]) -> None:
    mkdir(folder.parent)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".saving-") as directory:
        stage = Path(directory)
        data = stage / "image.tar"
        save_tar(key, data, percent)
        verify_tar(data, key)
        meta = Export(
            image=key, bytes=data.stat().st_size, sha256=file_digest(data), registry=registry
        )
        write_json(stage / "manifest.json", meta.model_dump(), replace=False)
        sync_dir(stage)
        if folder.exists() or folder.is_symlink():
            raise IntegrityError("An export already exists for this image")
        os.rename(stage, folder)
        sync_dir(folder.parent)


def restore(key: str, assets: dict[str, Image], folder: Path) -> None:
    inspect_export(folder, key)
    if not current(key):
        runtime.docker(["image", "load", "--input", str(folder / "image.tar")], timeout=7200)
    info = current(key)
    if not info:
        raise IntegrityError("Selected image missing after explicit load")
    for item in assets.values():
        runtime.check(info, item.platform, key)
        if not runtime.verify_image(item):
            runtime.docker(["tag", key, item.alias])
            if not runtime.verify_image(item):
                raise IntegrityError("Could not restore the selected alias")


def operate(catalog: Inventory, query: Query, percent: float) -> dict:
    key = query.key
    assert key and query.kind
    refs = catalog.refs.uses(query.kind, key)
    folder = local(catalog.exports, key[7:])
    export = inspect_export(folder, key) if folder.exists() else None
    names = resolve_refs(catalog, [export] if export else [])
    blocked = []
    resolved = {ref for group in names.values() for ref in group}
    if query.operation == "remove" and any(
        "@" in ref and value.active and ref not in resolved
        for ref, value in catalog.refs.images.items()
    ):
        blocked.append("unresolved_active_digest")
    resuming = local(catalog.exports, ".retiring", key[7:] + ".json").exists()
    if query.kind == "export":
        from .removal import retire

        report = action(
            query,
            scope="image_exports",
            refs=refs,
            blockers=blocked if export or resuming else [*blocked, "missing_export"],
        )
        if export or resuming:
            apply = query.apply and not report["blockers"]
            expected = (
                {
                    "manifest.json": file_digest(folder / "manifest.json"),
                    "image.tar": export["tar_sha256"],
                }
                if export
                else None
            )
            report.update(retire(folder, key[7:], apply, expected=expected))
            report["applied"] = apply
        return report
    if resuming:
        blocked.append("finish_export_removal")
    aliases = pins(catalog, key)
    actual = current(key)
    for ref in (actual or {}).get("RepoDigests") or ():
        if ref in catalog.refs.images:
            refs.add(catalog.refs.images[ref])
            if ref not in names.get(key, []):
                names.setdefault(key, []).append(ref)
    if not aliases and query.operation == "remove":
        blocked.append("no_managed_alias")
    if query.operation != "restore" and not actual:
        blocked.append("missing_image")
    if query.operation == "preserve" and not catalog.images.get(key):
        blocked.append("unknown_image")
    present = []
    for item in aliases.values():
        try:
            if runtime.verify_image(item):
                present.append(item.alias)
        except IntegrityError:
            blocked.append("alias_changed")
    tags = sorted(set((actual or {}).get("RepoTags") or []) - set(aliases))
    size = (
        actual["Size"]
        if actual
        else max((a.size for a in catalog.images.get(key, {}).values()), default=0)
    )
    predicted = 0
    upper = 0
    if query.operation == "preserve" and not export:
        predicted = size + max(8 << 20, size // 10)
        if margin(catalog.exports, percent) < predicted:
            blocked.append("insufficient_export_space")
    elif query.operation == "restore":
        if not export:
            blocked.append("missing_export")
        elif not actual:
            volume = Path(runtime.docker(["info", "--format", "{{.DockerRootDir}}"]))
            predicted = export["bytes"] + size
            if (
                not volume.is_absolute()
                or not volume.is_dir()
                or margin(volume, percent) < predicted
            ):
                blocked.append("insufficient_runtime_space")
    elif query.operation == "remove":
        if not present:
            blocked.append("no_installed_alias")
        if actual and runtime.docker(
            ["container", "ls", "--all", "--quiet", "--filter", "ancestor=" + key]
        ):
            blocked.append("container_reference")
        upper = 0 if tags else size
    report = action(
        query,
        scope="docker",
        refs=refs,
        blockers=blocked,
        managed_aliases=sorted(present),
        registry_references=sorted(names.get(key, [])),
        restore_aliases=sorted(aliases),
        unmanaged_aliases=sorted(catalog.images.get(key, {}).keys() - aliases.keys()),
        other_tags=tags,
        bytes=size,
        recoverable_bytes_upper_bound=upper,
        additional_bytes_estimate=predicted,
        saved=export is not None,
    )
    if query.apply and not report["blockers"]:
        if query.operation == "preserve":
            if not export:
                digests = set((actual or {}).get("RepoDigests") or ()) | set(names.get(key, []))
                preserve(key, folder, percent, sorted(digests))
            report["saved"] = True
            report["export"] = inspect_export(folder, key)
        elif query.operation == "restore":
            restore(key, aliases, folder)
            report["restored_by_id_only"] = not aliases
        else:
            for name in sorted(present):
                if not runtime.verify_image(aliases[name]):
                    raise IntegrityError("Image disappeared before retirement")
                runtime.docker(["image", "rm", "--no-prune", name])
                if runtime.inspect(name) is not None:
                    raise IntegrityError("Image alias still present after retirement")
        report["available_by_id"] = bool(current(key))
        report["applied"] = True
    return report
