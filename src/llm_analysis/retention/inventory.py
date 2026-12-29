"""Discover dependencies in saved plans, verified archives and immutable locks."""

import re
import shutil
import stat
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..base.corpus import Corpus
from ..bench.models import Image, Locked
from ..config import Storage
from ..execution import Outcome
from ..files import IntegrityError, digest, file_digest, read_json
from ..files import local as local
from ..planning import Resolved
from ..remote.protocol import Marker, seal, ticket
from ..state import LivePlan, Receipt, StateStore, checked
from ..storage import Archive
from .model import Dependencies, References

HEX = re.compile(r"[a-f0-9]{64}")


def children(path: Path) -> list[Path]:
    if not path.exists():
        return []
    if not path.is_dir() or path.is_symlink():
        raise IntegrityError(f"Invalid managed directory {path}")
    return sorted(path.iterdir())


def bytes_on_disk(paths: Iterable[Path]) -> dict[str, int]:
    size = 0
    reclaim = 0
    allocated = 0
    counts: Counter[tuple[int, int]] = Counter()
    records = {}
    for path in paths:
        data = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(data.st_mode):
            raise IntegrityError("Expected regular file in managed storage")
        size += data.st_size
        counts[(data.st_dev, data.st_ino)] += 1
        records[(data.st_dev, data.st_ino)] = data
    for key, item in records.items():
        amount = item.st_blocks * 512
        allocated += amount
        if counts[key] == item.st_nlink:
            reclaim += amount
    return {"bytes": size, "allocated_bytes": allocated, "recoverable_bytes_upper_bound": reclaim}


def space(path: Path) -> dict[str, int]:
    while not path.exists() and path.parent != path:
        path = path.parent
    disk = shutil.disk_usage(path)
    return {"volume": path.stat().st_dev, "total_bytes": disk.total, "free_bytes": disk.free}


@dataclass
class Inventory:
    root: Path
    storage: Storage
    refs: Dependencies = field(default_factory=Dependencies)
    runs: dict[str, dict] = field(default_factory=dict)
    retirement: dict[str, dict[tuple[str, str, str], dict[str, str]]] = field(default_factory=dict)
    datasets: dict[str, dict] = field(default_factory=dict)
    images: dict[str, dict[str, Image]] = field(default_factory=dict)
    locks: dict[str, str] = field(default_factory=dict)
    versions: dict[str, Locked] = field(default_factory=dict)
    installed: set[str] = field(default_factory=set)

    @property
    def archive(self) -> Archive:
        local(self.root, self.storage.archive)
        catalog = local(self.root, self.storage.catalog)
        local(catalog.parent, catalog.with_suffix(".csv.lock").name)
        return Archive(self.root, self.storage)

    @property
    def store(self) -> StateStore:
        return StateStore(local(self.root, self.storage.scheduler_state))

    @property
    def cache(self) -> Path:
        return local(self.root, self.storage.datasets.store)

    @property
    def exports(self) -> Path:
        return local(self.root, ".llm-analysis-images")

    def assignments(self, spec: Resolved, live: LivePlan, *, active: bool) -> None:
        current = References(active=[spec.id]) if active else References(archives=[spec.id])
        if active:
            self.refs.uses("run", spec.id).add(current)
        if spec.corpus_digest:
            self.refs.uses("dataset", spec.corpus_digest).add(current)
        elif active and spec.ordered:
            # Older A plans do not identify their source run or corpus in the plan.
            self.refs.legacy_measurements.append(spec.id)
        for submitted in spec.jobs:
            review = submitted.capacity_review
            if review and review.proof:
                self.refs.uses("run", review.proof.review.run_id).add(current)
        if spec.replay_run:
            self.refs.uses("run", spec.replay_run).add(current)
        for job in live.jobs.values():
            if job.reused:
                self.refs.uses("run", job.reused.run_id).add(current)
        for protocol in spec.protocols.values():
            for asset in protocol.artifacts.datasets:
                self.refs.uses("dataset", asset.sha256).add(current)
            for image in protocol.artifacts.images:
                self.refs.uses("image", image.reference).add(current)
            init = protocol.network.get("initialization")
            if init:
                self.refs.locks.setdefault(init["sha256"], References()).add(current)

    def schedules(self) -> None:
        store = self.store
        local(store.path, "current.json")
        local(store.path, "plans")
        snapshot = store.read()
        for live in snapshot.plans.values():
            local(store.plans, live.id, "plan.json")
            self.assignments(store.load_plan(live), live, active=True)
        for folder in children(store.plans):
            local(store.plans, folder.name)
            if folder.name in snapshot.plans:
                continue
            if (folder / "native").exists() or any(folder.glob("jobs/*/attempts/*.json")):
                raise IntegrityError("Reconcile pending scheduler evidence before maintenance")
        indexes: dict[str, list[str]] = {}
        replays: dict[str, References] = {}
        for folder in self.archive.runs():
            item = self.archive.verify(folder.name)
            spec = checked(folder / "plan.yaml", Resolved, item.spec_sha256)
            live = checked(folder / "status.json", LivePlan)
            self.assignments(spec, live, active=False)

            by_job = {
                job.id: spec.protocols[job.benchmark]
                .network.get("initialization", {})
                .get("sha256")
                for job in spec.jobs
            }
            for progress in live.jobs.values():
                for attempt in progress.attempts:
                    receipt = checked(
                        folder / "attempts" / (attempt.id + ".json"), Receipt, attempt.checksum
                    )
                    remote = receipt.active.claim.remote
                    if remote:
                        binding = (receipt.active.claim.worker, remote.owner, remote.instance)
                        key = ticket(receipt.active)
                        proof = None
                        if (
                            receipt.interval is not None
                            or receipt.files
                            or receipt.result.reason
                            not in (
                                "assignment_not_received",
                                "invalid_assignment",
                                "withheld_before_start",
                            )
                        ):
                            proof = seal(
                                key,
                                Outcome(
                                    receipt.result,
                                    receipt.observations,
                                    receipt.files,
                                    receipt.interval,
                                ),
                            )
                        marker = Marker(ticket=key, seal=proof)
                        self.retirement.setdefault(spec.id, {}).setdefault(binding, {})[
                            attempt.id
                        ] = digest(marker.model_dump())
            paths = [folder / name for name in item.files]
            self.runs[spec.id] = {
                "id": spec.id,
                "status": item.status,
                "finished_at": item.finished_at,
                **bytes_on_disk([folder / "manifest.json", *paths]),
            }
            if spec.ordered:
                # Earlier versions only recorded exact input/replay identities in
                # native evidence. Match sealed index digests across archives in
                # either directory order, including targets on a newer release.
                archived = References(archives=[spec.id])
                for path, sha in item.files.items():
                    parts = path.split("/")
                    if len(parts) != 4 or parts[0] != "native":
                        continue
                    if parts[3] == "corpus.json":
                        raw = read_json(folder / path)
                        checked(folder / path, Corpus)
                        corpus_id = digest(raw)
                        if spec.corpus_digest and corpus_id != spec.corpus_digest:
                            raise IntegrityError("Archived measurement corpus differs")
                        self.refs.uses("dataset", corpus_id).add(archived)
                    if parts[3] == "index.json":
                        indexes.setdefault(sha, []).append(spec.id)
                        origin = read_json(folder / path).get("replay_index_sha256")
                        if origin is not None:
                            if not isinstance(origin, str) or not HEX.fullmatch(origin):
                                raise IntegrityError("Unsupported replay identity")
                            replays.setdefault(origin, References()).add(archived)
            # Old archives can identify an initialized release even on a new host.
            for name in item.files:
                parts = name.split("/")
                if len(parts) == 4 and parts[0] == "native" and parts[-1] == "initialization.json":
                    locked = checked(folder / name, Locked)
                    if locked.sha256 != by_job.get(parts[1]):
                        raise IntegrityError("Native lock does not match the saved plan")
                    self.versions[locked.sha256] = locked

        for saved_index, peers in replays.items():
            for source_id in indexes.get(saved_index, []):
                self.refs.uses("run", source_id).add(peers)

    def manifests(self, external: Iterable[Locked] = ()) -> None:
        for record in children(local(self.root, ".llm-analysis-locks")):
            if record.name.startswith(".tmp-"):
                continue
            if record.is_symlink() or not record.is_file() or record.suffix != ".json":
                raise IntegrityError("Unexpected initialization registry entry")
            registered = checked(record, Locked)
            if record.stem != registered.sha256:
                raise IntegrityError("Initialization registry identity differs")
            self.versions[registered.sha256] = registered
            self.installed.add(registered.sha256)
        for manifest in external:
            self.versions[manifest.sha256] = manifest
        for identifier, locked in self.versions.items():
            entry = locked.manifest
            self.locks[identifier] = entry.recipe.definition.benchmark
            current = References(locks=[identifier])
            current.add(self.refs.locks.get(identifier, References()))
            self.refs.uses("dataset", entry.dataset.sha256).add(current)
            for item in entry.images.values():
                refs = self.refs.uses("image", item.id)
                refs.add(current)
                for key in [item.alias, *item.registry]:
                    if key in self.refs.images:
                        refs.add(self.refs.images[key])
                self.images.setdefault(item.id, {})[item.alias] = item

    def scan_datasets(self, *, only: str | None = None) -> None:
        for corpus in (False, True):
            base = local(self.cache, "corpora") if corpus else self.cache
            for folder in children(base):
                if not re.fullmatch(r"[a-f0-9]{2}", folder.name):
                    continue
                if only and folder.name != only[:2]:
                    continue
                for path in children(folder):
                    if path.name.startswith(".import-") or path.name.startswith(".tmp-"):
                        continue
                    key = path.stem if corpus else path.name
                    if only and key != only:
                        continue
                    if (
                        not HEX.fullmatch(key)
                        or folder.name != key[:2]
                        or key in self.datasets
                        or path.name != key + (".json" if corpus else "")
                        or path.is_symlink()
                        or not path.is_file()
                    ):
                        raise IntegrityError("Invalid shared dataset entry")
                    if corpus:
                        actual = digest(checked(path, Corpus).model_dump())
                    else:
                        actual = file_digest(path)
                    self.datasets[key] = {
                        "id": key,
                        "type": "corpus" if corpus else "dataset",
                        "path": path.relative_to(self.root).as_posix(),
                        "verified": actual == key,
                        **bytes_on_disk([path]),
                    }

    def overview(self) -> dict[str, Any]:
        from .images import image_overview

        self.scan_datasets()
        datasets = []
        for key in sorted(self.datasets.keys() | self.refs.datasets.keys()):
            record = self.datasets.get(key, {"id": key, "verified": False, "bytes": None})
            datasets.append(
                {
                    **record,
                    "available": bool(record["verified"]),
                    "references": self.refs.uses("dataset", key).model_dump(),
                }
            )
        runs = [
            {**entry, "references": self.refs.uses("run", key).model_dump()}
            for key, entry in self.runs.items()
        ]
        images, exports = image_overview(self)
        pending = [
            p.stem for p in children(local(self.archive.root, ".retiring")) if p.suffix == ".json"
        ]
        return {
            "schema_version": 1,
            "operation": "inventory",
            "volumes": {
                k: space(p)
                for k, p in {
                    "state": self.store.path,
                    "archive": self.archive.root,
                    "datasets": self.cache,
                    "image_exports": self.exports,
                }.items()
            },
            "usage_bytes": {
                "runs": sum(r["bytes"] for r in runs),
                "datasets": sum(d["bytes"] or 0 for d in datasets),
                "image_exports": sum(e["bytes"] for e in exports),
                "images_before_layer_sharing": sum(i["bytes"] for i in images if i["available"]),
            },
            "runs": runs,
            "datasets": datasets,
            "images": images,
            "image_exports": exports,
            "initializations": self.locks,
            "pending_removals": pending,
            "pending_export_removals": [
                "sha256:" + p.stem
                for p in children(local(self.exports, ".retiring"))
                if p.suffix == ".json"
            ],
        }
