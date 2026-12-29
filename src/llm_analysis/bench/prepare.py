"""Preview native inputs and atomically publish a portable, immutable manifest."""

import contextlib
import shutil
import tempfile
from pathlib import Path
from typing import Any

from ..artifacts import DatasetCache
from ..config import Storage, path_key
from ..files import (
    Conflict,
    IntegrityError,
    Invalid,
    digest,
    file_digest,
    load_config,
    local,
    lock,
    mkdir,
    write_json,
)
from ..managed import check_directory, output_path
from ..protocols import DatasetRef
from . import evalscope, harbor
from .bindings import prepared as prepared
from .bindings import suite as suite
from .dependencies import require_adapter
from .host import isolated, packages
from .images import Images, restore, verify_image, versions
from .models import Locked, Manifest, Recipe
from .snapshots import download, entries, pack, unpack


def summary(
    locked: Locked, cache: DatasetCache, missing: list[str], operation: str
) -> dict[str, Any]:
    m = locked.manifest
    return {
        "operation": operation,
        "ready": not missing and operation != "preview",
        "manifest": locked.sha256,
        "benchmark": m.recipe.definition.benchmark,
        "dataset": m.dataset.sha256,
        "dataset_bytes": m.bytes,
        "additional_dataset_bytes": 0 if cache.available(m.dataset) else m.bytes,
        "tasks": list(m.units),
        "samples": sum(len(s) for u in m.units.values() for s in u.samples.values()),
        "images": len({i.id for i in m.images.values()}),
        "image_bytes_before_layer_sharing": sum({i.id: i.size for i in m.images.values()}.values()),
        "missing": sorted(missing),
    }


def snapshot(
    recipe: Recipe,
    parent: Path,
    venv: Path,
    stage: Path,
    release: dict | None = None,
    headroom: float = 10,
) -> tuple[DatasetRef, Path]:
    source = recipe.source
    if source.directory:
        root = parent / source.directory
    elif source.harbor:
        assert release
        root = harbor.export(venv, stage, release["ref"])
    else:
        root = download(source, stage, lambda: available(stage, headroom))
    if available(stage, headroom) < estimate(root):
        raise Invalid("Insufficient space to pack the source after download")
    packed = stage / "snapshot.tar"
    pack(root, packed)
    definition = recipe.definition
    return DatasetRef(
        id=source.harbor or definition.benchmark,
        revision=definition.revision,
        sha256=file_digest(packed),
    ), packed


def available(path: Path, headroom: float) -> int:
    while not path.exists():
        path = path.parent
    info = shutil.disk_usage(path)
    return int(info.free - info.total * headroom / 100)


def estimate(path: Path) -> int:
    return 10240 + sum(2048 + info.st_size + len(name.encode()) for name, _, info in entries(path))


def space_report(
    root: Path, recipe: Recipe, headroom: float, prior: Locked | None, parent: Path
) -> dict[str, Any]:
    size = None
    path = parent / recipe.source.directory if recipe.source.directory else None
    if path and path.is_dir():
        # Include tar headers, alignment and extended names, even on tiny inputs.
        size = estimate(path)
    elif prior:
        size = prior.manifest.bytes
    usable = available(root, headroom)
    # Packing, inspecting and atomically publishing can overlap. Docker reports image
    # sizes only once they are local, and layers may be shared across releases.
    peak = 3 * size if size is not None else None
    result: dict[str, Any] = {
        "headroom_percent": headroom,
        "available_after_headroom": max(0, usable),
        "dataset_staging_estimate": peak,
        "sufficient": usable >= peak if peak is not None else (False if usable <= 0 else None),
        "remote_bytes_unknown": not prior and not recipe.source.directory,
        "additional_image_bytes": None if recipe.uses_docker else 0,
    }
    if recipe.uses_docker:
        from .images import docker

        docker_path = Path(docker(["info", "--format", "{{.DockerRootDir}}"]))
        if not docker_path.is_absolute() or not docker_path.exists():
            raise Invalid("Cannot verify Docker storage")
        result["docker_available_after_headroom"] = available(docker_path, headroom)
        if result["docker_available_after_headroom"] <= 0:
            result["sufficient"] = False
        elif not prior and result["sufficient"]:
            result["sufficient"] = None
    return result


def check_native(
    locked: Locked, cache: DatasetCache, venv: Path, stage: Path, *, selection_only: bool = False
) -> None:
    """Re-resolve the exact selection from cache without registry, pull or build access."""
    m = locked.manifest
    with tempfile.TemporaryDirectory(dir=stage) as name:
        work = Path(name)
        unpack(cache.location(m.dataset), work / "data", max_bytes=m.bytes)
        manager = Images(m.recipe.platform, work, False, m.images)
        manager.selection_only = selection_only
        if m.recipe.harbor:
            config, units = harbor.inventory(
                m.recipe,
                venv,
                work,
                manager,
                m.packages.versions["harbor"],
                m.configuration.get("release"),
            )
        else:
            config, units = evalscope.inventory(m.recipe, venv, work, manager)
            # Old locks derived this redundant flag from the legacy timeout alone.
            # Compare the native settings exactly. Scheduling re-reads both clocks.
            for task, unit in units.items():
                prior = m.units.get(task)
                if (
                    prior
                    and unit.task.timed
                    and not prior.task.timed
                    and not unit.images
                    and not unit.native.get("settings", {}).get("timeout")
                ):
                    unit.task.timed = False
        if digest(config) != digest(m.configuration) or units != m.units:
            raise IntegrityError("Effective native protocol, defaults or task selection changed")


def remember(root: Path, locked: Locked) -> None:
    """Retain a local copy of each verified lock, independent of recipe locations."""
    registry = root / ".llm-analysis-locks"
    if registry.is_symlink():
        raise IntegrityError("Initialization registry must be local")
    record = registry / (locked.sha256 + ".json")
    if record.is_symlink():
        raise IntegrityError("Unsafe initialization record")
    if record.exists():
        if load_config(record, Locked) != locked:
            raise IntegrityError("Existing initialization record changed")
        return
    write_json(record, locked.model_dump(), replace=False)


def _cache_destination(root: Path, storage: Storage, ref: DatasetRef) -> None:
    path = local(root.resolve(), storage.datasets.store, ref.sha256[:2], ref.sha256)
    # A missing snapshot must be publishable even during repair. A healthy one can
    # be inspected from a read-only mount. Check the actual hash directory.
    check_directory(path.parent, write=not path.is_file())
    if path.exists() and not path.is_file():
        raise Invalid("Dataset destination must be a regular file")


def preflight(
    root: Path, storage: Storage, output: Path, venv: Path, recipe: Recipe, *, apply: bool
) -> None:
    require_adapter(recipe)
    isolated(venv)
    new = not output.exists()
    check_directory(output.parent, write=new)
    check_directory(root, write=apply or new)
    check_directory(root / storage.datasets.store, write=new)
    if not new:
        _cache_destination(root, storage, load_config(output, Locked).manifest.dataset)
    check_directory(root / ".llm-analysis-locks", write=apply or new)


def initialize(
    path: Path,
    output: Path,
    root: Path,
    storage: Storage,
    *,
    apply: bool = False,
    headroom: float = 10,
) -> dict[str, Any]:
    if not 0 <= headroom < 100:
        raise Invalid("Invalid disk headroom")
    output = output_path(output, root, storage)
    recipe = load_config(path, Recipe)
    parent = path.resolve().parent
    venv = (parent / recipe.venv).resolve()
    preflight(root, storage, output, venv, recipe, apply=apply)
    cache = DatasetCache(root / storage.datasets.store)
    if recipe.source.directory:
        source = (parent / recipe.source.directory).resolve()
        if path_key(output).is_relative_to(path_key(source)) or path_key(
            root.resolve()
        ).is_relative_to(path_key(source)):
            raise Invalid("Keep the cache and manifest outside the dataset source")
    from ..storage import bind_storage, storage_at

    existing = storage_at(root)
    if existing is not None and existing != storage:
        raise Conflict("Storage configuration differs from the initialized root")
    if apply:
        mkdir(root)
        bind_storage(root, storage)
    with (
        lock(root / ".llm-analysis-init.lock") if apply else contextlib.nullcontext(),
        tempfile.TemporaryDirectory(prefix="llm-init-", dir=root if apply else None) as temp,
    ):
        stage = Path(temp).resolve()
        prior = load_config(output, Locked) if output.exists() else None
        if prior and prior.manifest.recipe.identity() != recipe.identity():
            raise Conflict("Changed recipe. Choose a new output to retain the previous manifest")
        space = space_report(root, recipe, headroom, prior, parent)
        if space["sufficient"] is False:
            if apply:
                raise Invalid("Insufficient free disk after initialization headroom")
            return {
                "operation": "preview",
                "ready": False,
                "missing": ["disk headroom"],
                "disk": space,
            }

        def cache_space(ref: DatasetRef | None, size: int | None) -> bool:
            # Cache and staging can be separate filesystems. Check the actual
            # destination again after any build or download.
            if ref:
                _cache_destination(root, storage, ref)
                if cache.location(ref).exists() and not cache.available(ref):
                    raise IntegrityError("Corrupt existing dataset snapshot")
            required = 0 if ref and cache.available(ref) else size
            target = cache.location(ref).parent if ref else cache.path
            usable = available(target if target.exists() else cache.path, headroom)
            space["cache_available_after_headroom"] = max(0, usable)
            space["additional_cache_bytes"] = required
            if (required and usable < required) or (required is None and usable <= 0):
                space["sufficient"] = False
                if apply:
                    raise Invalid("Insufficient free disk after dataset cache headroom")
                return False
            return True

        def recheck() -> None:
            if available(stage, headroom) <= 0:
                raise Invalid("Dataset staging exhausted the disk reserve")
            if recipe.uses_docker:
                from .images import docker

                location = Path(docker(["info", "--format", "{{.DockerRootDir}}"]))
                if available(location, headroom) <= 0:
                    raise Invalid("Docker storage exhausted the disk reserve")

        deps = packages(venv, recipe, stage)
        apps = versions(recipe.platform) if recipe.uses_docker else {}
        if prior and (prior.manifest.packages != deps or prior.manifest.applications != apps):
            raise Conflict("The installed application changed. Validate and initialize a new lock")
        release = prior.manifest.configuration.get("release") if prior else None
        if not prior and recipe.source.harbor and apply:
            release = harbor.resolve_release(venv, stage, recipe)
            recheck()
        dataset: DatasetRef | None = None
        packed: Path | None = None
        if recipe.source.directory and (not prior or (parent / recipe.source.directory).exists()):
            dataset, packed = snapshot(recipe, parent, venv, stage, release, headroom)
        ref = prior.manifest.dataset if prior else dataset
        required = prior.manifest.bytes if prior else packed.stat().st_size if packed else None
        if not cache_space(ref, required):
            return {
                "operation": "preview",
                "ready": False,
                "missing": ["dataset cache headroom"],
                "disk": space,
            }
        if prior:
            m = prior.manifest
            if dataset and dataset != m.dataset:
                raise Conflict("Source content changed. Choose a new manifest path")
            missing = []
            if not cache.available(m.dataset):
                if apply:
                    if not packed:
                        dataset, packed = snapshot(recipe, parent, venv, stage, release, headroom)
                    if available(stage, headroom) < m.bytes:
                        raise Invalid("Insufficient space for cache repair")
                    cache_space(m.dataset, m.bytes)
                    cache.put(packed, m.dataset)
                else:
                    missing.append("dataset")
            for key, item in m.images.items():
                if not (restore(item) if apply else verify_image(item)):
                    missing.append(key)
                if apply and ("@" in item.alias or item.registry):
                    recheck()
            if missing and apply:
                # A local build has no registry digest. Require an exact rebuild, never update
                # a published manifest to whatever a new build happens to produce.
                if recipe.uses_docker and any(m.images[k].build for k in missing):
                    unpack(cache.location(m.dataset), stage / "data", max_bytes=m.bytes)
                    manager = Images(recipe.platform, stage, True, m.images)
                    manager.recheck = recheck
                    if recipe.harbor:
                        harbor.inventory(
                            recipe, venv, stage, manager, deps.versions["harbor"], release
                        )
                    else:
                        evalscope.inventory(recipe, venv, stage, manager)
                    missing = [k for k in missing if not verify_image(m.images[k])]
                if missing:
                    raise IntegrityError("Cannot restore locked images from this installation")
            if not missing:
                check_native(prior, cache, venv, stage)
                if apply:
                    remember(root, prior)
            return {
                **summary(prior, cache, missing, "verified" if not missing else "incomplete"),
                "disk": space,
            }
        if not apply and (not dataset or (recipe.harbor and recipe.harbor.official)):
            return {
                "operation": "preview",
                "disk": space,
                "ready": False,
                "missing": ["resolve published release during --apply"],
                "dataset_bytes": packed.stat().st_size if packed else None,
                "image_bytes_before_layer_sharing": None,
            }
        if not dataset or not packed:
            dataset, packed = snapshot(recipe, parent, venv, stage, release, headroom)
        size = packed.stat().st_size
        if apply:
            cache_space(dataset, size)
        if available(stage, headroom) < size * 2:
            raise Invalid("Insufficient space to inspect the dataset snapshot")
        unpack(packed, stage / "data", max_bytes=size)
        images = Images(recipe.platform, stage, apply)
        images.recheck = recheck
        if recipe.harbor:
            config, units = harbor.inventory(
                recipe, venv, stage, images, deps.versions["harbor"], release
            )
        else:
            config, units = evalscope.inventory(recipe, venv, stage, images)
        if images.missing:
            if apply:
                raise Invalid("Missing infrastructure dependencies")
            return {
                "operation": "preview",
                "disk": space,
                "ready": False,
                "tasks": list(units),
                "missing": sorted(images.missing),
                "dataset_bytes": size,
                "image_bytes_before_layer_sharing": None,
            }
        frozen = Recipe.model_validate({**recipe.identity(), "venv": "external"})
        new = Locked.seal(
            Manifest(
                recipe=frozen,
                dataset=dataset,
                bytes=size,
                packages=deps,
                applications=apps,
                configuration=config,
                images=images.items,
                units=units,
            )
        )
        if apply:
            if available(stage, headroom) < size:
                raise Invalid("Insufficient space to commit dataset cache")
            cache_space(dataset, size)
            cache.put(packed, dataset)
            if any(not verify_image(i) for i in images.items.values()):
                raise IntegrityError("A required image disappeared during initialization")
            recheck()
            write_json(output, new.model_dump(), replace=False)
            remember(root, new)
        return {**summary(new, cache, [], "initialized" if apply else "preview"), "disk": space}
