"""Produce a self-contained view of verified offline analysis records."""

from pathlib import Path
from typing import Any

from ..analysis.evaluate import Evaluation
from ..analysis.model import Comparison
from ..analysis.report import BenchmarkReport
from ..analysis.selection import QueryReport
from ..config import Storage
from ..files import Invalid, atomic_bytes, read_config, validate
from ..managed import output_path
from ..storage import storage_at
from . import comparisons, results
from .shell import Page


def load(path: Path) -> dict[str, Any]:
    if path.suffix != ".json" or not path.is_file() or path.is_symlink():
        raise Invalid("Choose a regular JSON analysis record")
    return read_config(path)


def page(record: Path, comparison: Path | None = None) -> Page:
    data = load(record)
    if "evaluation_id" in data:
        decision = validate(Evaluation, data)
        original = None
        if comparison is not None:
            original = validate(Comparison, load(comparison))
            if (
                decision.comparison_id != original.comparison_id
                or decision.baseline_id != original.baseline_id
                or decision.candidate_id != original.candidate_id
            ):
                raise Invalid("The evaluation references a different comparison")
        return comparisons.judgement(decision, original)
    if comparison is not None:
        raise Invalid("Only an evaluation accepts a companion comparison")
    if "query_id" in data:
        return results.selection(validate(QueryReport, data))
    if "report_id" in data:
        return results.benchmarks(validate(BenchmarkReport, data))
    if "comparison_id" in data and "method" in data:
        return comparisons.comparison(validate(Comparison, data))
    raise Invalid("Expected a query, benchmark report, comparison or evaluation")


def publish(
    record: Path, output: Path, root: Path, comparison: Path | None = None
) -> dict[str, Any]:
    dest = output_path(output, root, storage_at(root) or Storage(), suffix=".html")
    try:
        view = page(record, comparison)
        body = view.html().encode("utf-8")
    except (AttributeError, KeyError, IndexError, TypeError, OverflowError, RecursionError):
        raise Invalid("Malformed analysis record") from None
    atomic_bytes(dest, body, replace=False)
    return {
        "schema_version": 1,
        "record_id": view.id,
        "kind": view.kind,
        "output": str(output),
        "bytes": len(body),
    }
