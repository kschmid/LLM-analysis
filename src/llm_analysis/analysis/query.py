"""Read a verified, portable subset of measurements without scheduler access."""

from collections import Counter
from pathlib import Path

from ..base.settings import BASE
from ..config import Storage
from ..files import IntegrityError, Invalid, digest
from ..protocols import BenchmarkAnalysis
from ..storage import storage_at
from .legacy import load_legacy
from .records import Reader
from .report import assemble, settings
from .rows import base_rows, benchmark_rows, historical_rows, unresolved
from .selection import (
    IDENTITY,
    Input,
    QueryBody,
    QueryReport,
    Row,
    SectionScore,
    filters,
    matches,
    summarize,
)


def locations(root: Path, archives: list[Path], stores: list[Path]) -> list[Path]:
    if not stores and not archives:
        stores = [root / (storage_at(root) or Storage()).archive]
    result = list(archives)
    for store in stores:
        if store.is_symlink() or not store.is_dir():
            raise Invalid("Choose an archive parent directory")
        for path in sorted(store.iterdir()):
            if path.name.startswith("plan-"):
                if not path.is_dir() or path.is_symlink():
                    raise Invalid("Expected an archive directory in this store")
                result.append(path)
    return result


def query(
    root: Path,
    archives: list[Path],
    *,
    stores: list[Path] | None = None,
    sources: list[Path] | None = None,
    group_by: list[str] | None = None,
    where: list[str] | None = None,
    missing: list[str] | None = None,
    cfg: BenchmarkAnalysis | None = None,
) -> QueryReport:
    grouped = group_by or []
    absent = missing or []
    config = cfg or settings()
    paths = locations(root, archives, stores or [])
    reader = Reader(
        root, [*(sources or []), *(stores or []), *(p.parent for p in paths if p.is_dir())]
    )
    reader.include(paths)
    inputs: dict[str, Input] = {}
    scanned: dict[str, list[Row]] = {}
    reports = []
    imported: dict[Path, str] = {}
    for path in paths:
        if path.suffix == ".json" and not path.is_dir():
            old = load_legacy(path)
            imported[path] = old.legacy_id
            if old.legacy_id not in scanned:
                scanned[old.legacy_id] = historical_rows(old)
                inputs[old.legacy_id] = Input(
                    kind="historical",
                    checksum=old.source_sha256,
                    historical_format=old.format,
                    rows=len(old.rows),
                    matched=0,
                )
            continue
        m = reader.measurement(path)
        # Reader checks same ID/different manifest. Only collapse true copies.
        if m.id in scanned:
            if inputs[m.id].dependencies != m.dependencies:
                raise IntegrityError("Inconsistent dependencies in duplicate archives")
            continue
        report_id = None
        if not m.run.spec.ordered:
            report = assemble(m, config)
            reports.append(report)
            report_id = report.report_id
            rows = benchmark_rows(m, report)
        elif set(m.run.spec.protocols) == {BASE}:
            rows = base_rows(m)
        else:
            rows = [unresolved(m, entry, entry.error or "no_base_case_journal") for entry in m.jobs]
        scanned[m.id] = rows
        inputs[m.id] = Input(
            kind="base" if m.run.spec.ordered else "benchmark",
            checksum=m.run.checksum,
            dependencies=m.dependencies,
            report_id=report_id,
            rows=len(rows),
            matched=0,
        )
    columns = set(IDENTITY) | {
        "run_id",
        "source_id",
        "job_id",
        "status",
        "attempt_id",
        "reused",
        "score",
        "observed_at",
        "observation_id",
        "reason",
        "evidence",
        "stage",
        "step",
        "legacy_status",
        "legacy_score",
    }
    for rows in scanned.values():
        for row in rows:
            columns.update(row.fields())
    tests = filters(where or [], absent, grouped, columns)
    selected = []
    for name in sorted(scanned):
        for row in scanned[name]:
            if matches(row, tests, absent):
                selected.append(row)
                inputs[name].matched += 1
    counts = Counter(
        (r.run_id, r.dimensions.get("benchmark")) for r in selected if r.unit == "benchmark_item"
    )
    complete = []
    for saved in sorted(reports, key=lambda r: r.measurement.id):
        for bench, section in sorted(saved.benchmarks.items()):
            totals = section.totals
            if (
                totals.coverage == "complete"
                and totals.score is not None
                and counts[saved.measurement.id, bench] == totals.requested
            ):
                complete.append(
                    SectionScore(
                        run_id=saved.measurement.id,
                        report_id=saved.report_id,
                        benchmark=bench,
                        totals=totals,
                    )
                )
    overall, groups = summarize(selected, grouped)
    body = QueryBody(
        where=tests,
        missing=sorted(absent),
        group_by=grouped,
        columns=sorted(columns),
        inputs=inputs,
        rows=selected,
        groups=groups,
        overall=overall,
        complete_sections=complete,
    )
    reader.recheck()
    for path, prior in imported.items():
        if load_legacy(path).legacy_id != prior:
            raise IntegrityError("Historical import changed during selection")
    data = body.model_dump()
    return QueryReport(**data, query_id=digest(data))
