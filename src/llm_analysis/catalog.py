"""The active scheduler's disposable archive index. Never authorize reuse from a CSV."""

from collections.abc import Iterator
from dataclasses import dataclass

from .files import IntegrityError, digest, file_digest
from .planning import Resolved
from .state import Reuse
from .storage import Archive, result_rows, run_executor

Key = tuple[str, int]


@dataclass(frozen=True)
class VerifiedRun:
    manifest: str
    results: str


def requested(spec: Resolved) -> set[Key]:
    """Include reduced contexts until admission settles the actual peer group."""
    found = {job.observation for job in spec.jobs}
    if not spec.ordered:
        for job in spec.jobs:
            for point in spec.system["operating_points"]:
                if point["parallelism"] >= job.requirements.streams:
                    found.add((spec.effective_identity(job, point["context"]), job.repetition))
    return found


class Catalog:
    """Lifetime is bounded by the scheduler's exclusive lock on its state directory."""

    def __init__(self, archive: Archive, executor: str):
        self.archive = archive
        self.executor = executor
        self.runs: dict[str, VerifiedRun] = {}
        self.latest: dict[Key, Reuse] = {}

    def _record(self, run: str) -> None:
        folder = self.archive.folder(run)
        manifest = self.archive.verify(run)
        self.runs[run] = VerifiedRun(digest(manifest.model_dump()), manifest.files["results.csv"])
        if run_executor(folder, manifest) == self.executor:
            for row in result_rows(folder, run, manifest.files["results.csv"]):
                if row["status"] != "reused":
                    self.archive.remember(self.latest, row)

    def _rows(self) -> Iterator[dict[str, str]]:
        # Check only the sealed projection of unrelated history. The source of
        # any reused grade receives a complete verification before acceptance.
        for run, record in sorted(self.runs.items()):
            folder = self.archive.folder(run)
            source = folder / "results.csv"
            if folder.is_symlink() or source.is_symlink() or file_digest(source) != record.results:
                raise IntegrityError(f"Changed archive results in {run}")
            for row in result_rows(folder, run, record.results):
                if row["status"] != "reused":
                    yield row

    def refresh(self, published: str | None = None) -> None:
        # Startup verifies every run. Only the scheduler can publish while it
        # owns the root. A lost volume must not become an empty results catalog.
        if published:
            if published in self.runs:
                raise IntegrityError("Conflicting archive publication")
            self._record(published)
            self._check_roster()
        else:
            for folder in self.archive.runs():
                self._record(folder.name)
        self.archive.write_catalog(self._rows())

    def _check_roster(self) -> None:
        actual = {f.name for f in self.archive.runs()}
        if actual != self.runs.keys():
            raise IntegrityError("Archive set changed during scheduling. Restore it and restart.")

    def lookup(self, spec: Resolved) -> dict[Key, Reuse]:
        self._check_roster()
        hits = {
            key: self.latest[key].model_copy(deep=True)
            for key in requested(spec)
            if key in self.latest
        }
        verified: dict[Key, Reuse] = {}
        for run in sorted({source.run_id for source in hits.values()}):
            manifest = self.archive.verify(run)
            if digest(manifest.model_dump()) != self.runs[run].manifest:
                raise IntegrityError(f"Archive replaced since initial verification in {run}")
            folder = self.archive.folder(run)
            if run_executor(folder, manifest) != self.executor:
                raise IntegrityError(f"Wrong executor in {run}")
            for row in result_rows(folder, run, self.runs[run].results):
                key = row["identity"], int(row["repetition"])
                if row["status"] != "reused" and key in hits:
                    self.archive.remember(verified, row)
        if verified != hits:
            raise IntegrityError("Reuse index disagrees with the verified grades")
        return verified
