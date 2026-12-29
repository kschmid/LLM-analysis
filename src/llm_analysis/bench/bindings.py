"""Read prepared definitions without importing the worker's execution adapters."""

from pathlib import Path

from ..files import digest, load_config
from ..protocols import Artifacts, Suite
from .models import Binding, Locked


def prepared(root: Path, binding: Binding) -> tuple[Locked, Path | None]:
    return load_config(root / binding.lock, Locked), (
        root / binding.venv
    ).resolve() if binding.venv else None


def suite(locked: Locked) -> Suite:
    m = locked.manifest
    bm = m.recipe.definition
    tasks = []
    for unit in m.units.values():
        # Include the lock in the task identity so a library, scorer, source or option change
        # can never inherit a valid grade from a different installation.
        tasks.append(
            unit.task.model_copy(update={"checksum": digest([locked.sha256, unit.task.checksum])})
        )
    return Suite(
        benchmark=bm.benchmark,
        revision=bm.revision,
        harness=bm.provider,
        harness_version=m.packages.versions[bm.provider],
        scorer=bm.protocol,
        tasks=tasks,
        artifacts=Artifacts(datasets=[m.dataset], images=m.refs()),
    )
