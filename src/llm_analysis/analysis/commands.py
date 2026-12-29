"""Offline commands never construct a workspace or contact a scheduler."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ..config import Storage
from ..files import CoreError, load_config, write_json
from ..managed import output_path
from ..protocols import Policy
from ..storage import storage_at
from .compare import compare
from .evaluate import EXIT, evaluate
from .legacy import FORMATS, read_legacy, verify_legacy
from .model import Comparison
from .query import query
from .records import Reader
from .report import display, report, settings


def arguments(commands: Any) -> None:
    pair = commands.add_parser("compare", help="compare two verified archives offline")
    pair.add_argument("baseline", type=Path)
    pair.add_argument("candidate", type=Path)
    pair.add_argument("--calibration", type=Path, action="append", metavar="REFERENCE_REPEAT")
    pair.add_argument("--performance-reference", type=Path, metavar="ARCHIVE")
    pair.add_argument("--vary", action="append", metavar="DIMENSION")
    pair.add_argument("--sources", type=Path, action="append", metavar="ARCHIVE_PARENT")
    decision = commands.add_parser("evaluate", help="apply a policy to a saved comparison offline")
    decision.add_argument("comparison", type=Path)
    decision.add_argument("--policy", type=Path, required=True)
    summary = commands.add_parser(
        "report", help="report official benchmark scores, counts and repetitions"
    )
    summary.add_argument("archive", type=Path)
    summary.add_argument("--sources", type=Path, action="append", metavar="ARCHIVE_PARENT")
    view = commands.add_parser("render", help="write an offline HTML view of a saved analysis")
    view.add_argument("record", type=Path)
    view.add_argument(
        "--comparison", type=Path, help="include the original comparison for a saved evaluation"
    )
    view.add_argument(
        "--output", type=Path, required=True, help="new .html file, never overwritten"
    )
    view.add_argument("--json", action="store_true", help="use JSON diagnostics")
    legacy = commands.add_parser(
        "import-legacy", help="read predecessor CSV results as historical evidence"
    )
    legacy.add_argument("csv", type=Path)
    legacy.add_argument("--format", choices=sorted(FORMATS), required=True)
    check = commands.add_parser(
        "verify-legacy", help="verify a saved import against its original CSV"
    )
    check.add_argument("record", type=Path)
    check.add_argument("csv", type=Path)
    show = commands.add_parser("query", help="select and group archived observations offline")
    show.add_argument("archives", type=Path, nargs="*", metavar="ARCHIVE_OR_IMPORT")
    show.add_argument("--store", type=Path, action="append", metavar="ARCHIVE_PARENT")
    show.add_argument("--sources", type=Path, action="append", metavar="DEPENDENCY_PARENT")
    show.add_argument("--where", action="append", metavar="FIELD=VALUE")
    show.add_argument("--missing", action="append", metavar="FIELD")
    show.add_argument("--group-by", action="append", metavar="FIELD")
    for sub in (pair, summary, show):
        sub.add_argument("--settings", type=Path, help="benchmark reporting and optional prices")
    for sub in (pair, decision, summary, legacy, show):
        sub.add_argument("--output", type=Path, help="new JSON file, never overwritten")
        sub.add_argument(
            "--json", action="store_true", help="include the full JSON record on stdout"
        )


def save(path: Path, root: Path, record: dict[str, Any]) -> None:
    target = output_path(path, root, storage_at(root) or Storage())
    write_json(target, record, replace=False)


def run_import(args: argparse.Namespace) -> dict[str, Any]:
    check = args.action == "verify-legacy"
    saved = verify_legacy(args.record, args.csv) if check else read_legacy(args.csv, args.format)
    data = saved.model_dump()
    if not check:
        if args.output:
            save(args.output, args.root, data)
        if args.json or not args.output:
            return data
    summary = {
        k: data[k]
        for k in (
            "schema_version",
            "format",
            "legacy_id",
            "source_sha256",
            "eligibility",
            "omitted_columns",
            "unrecognized_columns",
        )
    }
    summary.update(rows=len(saved.rows), redacted_cells=sum(len(r.redacted) for r in saved.rows))
    return summary | ({"verified": True} if check else {"output": str(args.output)})


def run_query(args: argparse.Namespace) -> dict[str, Any]:
    result = query(
        args.root,
        args.archives,
        stores=args.store,
        sources=args.sources,
        group_by=args.group_by,
        where=args.where,
        missing=args.missing,
        cfg=settings(args.settings),
    )
    data = result.model_dump()
    if args.output:
        save(args.output, args.root, data)
        if not args.json:
            return {
                "schema_version": 1,
                "query_id": result.query_id,
                "inputs": len(result.inputs),
                "output": str(args.output),
                "rows": len(result.rows),
                "groups": len(result.groups),
                "distinct_observations": result.overall.distinct_observations
                if result.overall
                else 0,
                "mixed": sorted(result.overall.mixed) if result.overall else [],
                "complete_sections": len(result.complete_sections),
            }
    return data


def run_report(args: argparse.Namespace) -> dict[str, Any]:
    reader = Reader(args.root, args.sources)
    result = report(reader, args.archive, settings(args.settings))
    data = result.model_dump()
    if args.output:
        save(args.output, args.root, data)
        if not args.json:
            return {
                "schema_version": 1,
                "report_id": result.report_id,
                "measurement_id": result.measurement.id,
                "output": str(args.output),
                "benchmarks": display(result),
            }
    return data


def run_compare(args: argparse.Namespace) -> dict[str, Any]:
    reader = Reader(args.root, args.sources)
    result = compare(
        reader,
        args.baseline,
        args.candidate,
        calibration=args.calibration,
        performance_reference=args.performance_reference,
        vary=args.vary,
        benchmark_settings=settings(args.settings) if args.settings else None,
    )
    data = result.model_dump()
    if args.output:
        save(args.output, args.root, data)
        if not args.json:
            return {
                k: data[k]
                for k in (
                    "schema_version",
                    "comparison_id",
                    "baseline_id",
                    "candidate_id",
                    "calibration_ids",
                    "performance_reference_id",
                    "method",
                )
            } | {
                "points": len(result.points),
                "differences": len(result.differences),
                "exclusions": len(result.exclusions),
                "coverage": result.summary["coverage"],
                "output": str(args.output),
            }
    return data


def failure(code: str, ids: dict[str, Any] | None = None) -> int:
    number = EXIT["error"]
    print(
        json.dumps(
            {
                "schema_version": 1,
                "status": "error",
                "exit_code": number,
                "error_code": code,
                **(ids or {}),
            },
            allow_nan=False,
        ),
        flush=True,
    )
    return number


def run_evaluate(args: argparse.Namespace) -> int:
    ids: dict[str, Any] = {}
    stage = "invalid_comparison"
    try:
        pair = load_config(args.comparison, Comparison)
        ids.update(
            comparison_id=pair.comparison_id,
            baseline_id=pair.baseline_id,
            candidate_id=pair.candidate_id,
        )
        stage = "invalid_policy"
        policy = load_config(args.policy, Policy)
        ids["policy"] = {"id": policy.id, "version": policy.version}
        stage = "evaluation_error"
        result = evaluate(pair, policy)
        data = result.model_dump()
        encoded = json.dumps(data, sort_keys=True, allow_nan=False)
        if args.output:
            stage = "output_error"
            save(args.output, args.root, data)
    except Exception as exc:
        # Even unexpected reader failures use the evaluation contract. Never
        # print an untrusted payload or private configuration in diagnostics.
        message = str(exc) if isinstance(exc, (CoreError, OSError)) else type(exc).__name__
        print(stage, message, file=sys.stderr)
        return failure(stage, ids)
    print(encoded, flush=True)
    return result.exit_code
