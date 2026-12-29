"""Verify independent installations and publish capabilities to admission."""

import tempfile
from pathlib import Path

from ..artifacts import DatasetCache
from ..config import Amount, Requirements, Worker
from ..execution import local_usage
from ..files import CoreError, Invalid
from ..installation import Workspace
from ..resources import Sample, zero
from . import host, images, ownership, prepare
from .dependencies import require_adapter
from .models import Locked


def check_software(locked: Locked, venv: Path, stage: Path) -> None:
    m = locked.manifest
    require_adapter(m.recipe)
    if host.packages(venv, m.recipe, stage) != m.packages:
        raise Invalid("The installed application or its dependencies changed")
    if m.images:
        ownership.require_slice()
        if images.versions(m.recipe.platform) != m.applications:
            raise Invalid("The Docker installation changed")


def native_limits(locked: Locked, task: str, requirements: Requirements) -> None:
    """An operator's tighter host budget cannot silently change a published sandbox."""
    unit = locked.manifest.units[task]
    original = unit.task.requirements
    if not original:
        return
    for phase, components in original.phases.items():
        resolved = {part.id: part for part in requirements.phases.get(phase, [])}
        for part in components:
            if part.kind == "api_request":
                continue
            if part.id not in resolved or part.maximum != resolved[part.id].maximum:
                raise Invalid("The configured limits conflict with the native service " + part.id)


class Qualification:
    """Only sealed, independently re-resolved capabilities are eligible for placement."""

    def __init__(self, workspace: Workspace, root: Path):
        self.workspace = workspace
        self.root = root.resolve()
        self.datasets = DatasetCache(self.root / workspace.storage.datasets.store)
        self.ready: dict[str, dict[str, set[str]]] = {}
        self.problems: dict[str, str] = {}
        self.missing: dict[str, dict[str, str]] = {}
        self.measured: dict[str, Amount] = {}
        self.local = local_usage(root, self.tracked)

    def tracked(self) -> Amount:
        from ..resources import total

        return total(self.measured.copy().values()) if self.measured else zero()

    def verify(self) -> None:
        providers: dict[tuple[int, int] | Path, set[str]] = {}
        for locked, venv in self.workspace.prepared.values():
            if venv:
                try:
                    environment = host.environment_key(venv)
                except OSError:
                    continue
                providers.setdefault(environment, set()).add(
                    locked.manifest.recipe.definition.provider
                )
        for name, (locked, venv) in self.workspace.prepared.items():
            m = locked.manifest
            try:
                if venv is None:
                    raise Invalid("External application runs on a separate worker")
                host.isolated(venv)
                if providers.get(host.environment_key(venv)) != {m.recipe.definition.provider}:
                    raise Invalid(
                        "Use a separate virtual environment for each external application"
                    )
                require_adapter(m.recipe)
                if not self.datasets.available(m.dataset):
                    raise Invalid("Dataset must be restored by initialization")
                with tempfile.TemporaryDirectory(prefix="llm-verify-") as directory:
                    stage = Path(directory)
                    check_software(locked, venv, stage)
                    prepare.check_native(locked, self.datasets, venv, stage, selection_only=True)
                    ready = set()
                    missing = {}
                    for key in {key for u in m.units.values() for key in u.images.values()}:
                        image = m.images[key]
                        try:
                            if images.verify_image(image):
                                ready.add(image.id)
                                continue
                        except CoreError:
                            pass
                        missing[key] = image.alias
                    self.missing[locked.sha256] = {
                        task: missing[key]
                        for task, u in m.units.items()
                        for key in u.images.values()
                        if key in missing
                    }
                    self.ready[locked.sha256] = {m.recipe.platform: ready}
                    self.problems.pop(name, None)
            except (CoreError, ValueError, OSError, KeyError) as exc:
                self.ready.pop(locked.sha256, None)
                self.missing.pop(locked.sha256, None)
                self.problems[name] = str(exc) if isinstance(exc, CoreError) else type(exc).__name__

    def sample(self, worker: Worker, *, preview: bool = False) -> Sample:
        result = Sample(used=zero()) if preview else self.local(worker)
        result.absent = self.missing.copy()
        result.qualification_errors = self.problems.copy()
        for key, platforms in self.ready.copy().items():
            result.qualified.append(key)
            for platform, available in platforms.items():
                result.images.setdefault(platform, []).extend(sorted(available))
        return result
