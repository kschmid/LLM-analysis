"""llm-analysis command line. Submission is read-only unless --apply is given."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from . import __version__
from .analysis import commands as offline
from .analysis.evaluate import EvaluationOutput
from .analysis.legacy import Legacy
from .analysis.model import Comparison
from .analysis.report import BenchmarkReport
from .analysis.selection import QueryReport
from .application import application, executor_id
from .base.settings import MeasurementProfile
from .bench.collection import Collection, initialize_set
from .config import Plan, Resources, Storage
from .execution import simulated_usage
from .files import Conflict, CoreError, Invalid, load_config, loads, validate
from .generation import RequestWindow
from .installation import SCHEMAS, load_maintenance, load_workspace
from .monitoring import Reading
from .planning import Job, Resolved
from .protocols import Artifacts, Result
from .resources import Observation
from .retention.model import Query, WorkerRequest
from .scheduler import Scheduler
from .service import Request, address, request
from .state import FINISHED, LivePlan, Receipt, ReceiptEnvelope, Snapshot
from .status import archived_status
from .storage import Archive, Manifest, storage_at, verify

CONTRACTS: dict[str, type[BaseModel]] = {
    **SCHEMAS,
    "comparison": Comparison,
    "evaluation": EvaluationOutput,
    "benchmark-report": BenchmarkReport,
    "query": QueryReport,
    "legacy": Legacy,
    "init-set": Collection,
    "storage-query": Query,
    "result": Result,
    "job": Job,
    "resolved-plan": Resolved,
    "manifest": Manifest,
    "observation": Observation,
    "artifacts": Artifacts,
    "receipt": ReceiptEnvelope,
    "snapshot": Snapshot,
    "plan-status": LivePlan,
    "request-window": RequestWindow,
    "endpoint-reading": Reading,
}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        if self.prog == "llm-analysis evaluate":
            print(message, file=sys.stderr)
            raise SystemExit(offline.failure("invalid_arguments"))
        if "--json" in sys.argv[1:] and (
            self.prog == "llm-analysis render"
            or (self.prog == "llm-analysis" and "render" in sys.argv[1:])
        ):
            print(json.dumps({"error": message, "kind": "InvalidArguments"}), file=sys.stderr)
            raise SystemExit(2)
        super().error(message)


def parser() -> argparse.ArgumentParser:
    p = Parser(prog="llm-analysis", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("LLM_ANALYSIS_ROOT", "local")),
        help="storage root and scheduler identity (default: local)",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=os.environ.get("LLM_ANALYSIS_CONFIG"),
        help="installation YAML (default: ROOT/installation.yaml)",
    )
    commands = p.add_subparsers(dest="action", required=True)
    s = commands.add_parser("schema", help="print a JSON Schema")
    s.add_argument("kind", choices=CONTRACTS)
    v = commands.add_parser("validate", help="validate a configuration without executing it")
    v.add_argument("kind", choices=CONTRACTS)
    v.add_argument("path", type=Path)
    init = commands.add_parser("init", help="preview or initialize an external benchmark")
    init.add_argument("recipe", type=Path)
    init.add_argument("--output", type=Path, required=True)
    batch = commands.add_parser("init-set", help="preview or initialize a set of benchmark recipes")
    batch.add_argument("collection", type=Path)
    batch.add_argument("--only", action="append", metavar="NAME")
    for initializer in (init, batch):
        initializer.add_argument("--apply", action="store_true")
        initializer.add_argument("--storage", type=Path)
        initializer.add_argument("--resources", type=Path)
        initializer.add_argument("--json", action="store_true")
    corpus = commands.add_parser("corpus", help="materialize a frozen standard corpus")
    corpus.add_argument("profile", type=Path)
    corpus.add_argument("--store", required=True, type=Path)
    update = commands.add_parser(
        "update-profile", help="export verified operating points to a new profile"
    )
    update.add_argument("archive", type=Path)
    update.add_argument("--attempt", required=True)
    update.add_argument("--profile", required=True, type=Path)
    update.add_argument("--output", required=True, type=Path)
    commands.add_parser(
        "serve", help="run the foreground scheduler for the configured installation"
    )
    worker = commands.add_parser(
        "serve-worker", help="execute work for one scheduler on this machine"
    )
    worker.add_argument("--worker", required=True)
    commands.add_parser("worker-channel", help="bridge an SSH connection to the local worker")
    commands.add_parser("worker-storage", help="handle a single offline worker maintenance request")
    maintenance = commands.add_parser(
        "storage", help="inventory storage or preview one targeted action"
    )
    maintenance.add_argument("--worker", metavar="ID")
    maintenance.add_argument("--json", action="store_true")
    maintenance.add_argument("--apply", action="store_true")
    actions = maintenance.add_mutually_exclusive_group()
    for flag in (
        "remove-run",
        "remove-dataset",
        "remove-image",
        "preserve-image",
        "restore-image",
        "remove-export",
    ):
        actions.add_argument("--" + flag, metavar="ID")
    restart = commands.add_parser(
        "verified-restart", help="record an independently confirmed endpoint restart"
    )
    restart.add_argument("--endpoint", required=True)
    restart.add_argument("--evidence", required=True)
    commands.add_parser("shutdown", help="drain running attempts and stop the scheduler")
    sub = commands.add_parser("submit", help="preview a plan, or submit with --apply")
    sub.add_argument("plan", type=Path)
    sub.add_argument("--endpoint", required=True)
    sub.add_argument("--apply", action="store_true")
    sub.add_argument("--rerun", action="store_true")
    sub.add_argument("--effort")
    sub.add_argument("--wait", action="store_true")
    sub.add_argument("--json", action="store_true")
    status = commands.add_parser("status", help="list active plans or inspect a plan or job")
    status.add_argument("target", nargs="?")
    status.add_argument("--watch", action="store_true")
    status.add_argument("--json", action="store_true")
    for action in ("pause", "resume", "cancel"):
        ctl = commands.add_parser(action)
        if action in ("pause", "resume"):
            ctl.add_argument("target", nargs="?")
            ctl.add_argument("--all", action="store_true")
        else:
            ctl.add_argument("target")
        if action != "resume":
            ctl.add_argument("--immediate", action="store_true")
        ctl.add_argument("--wait", action="store_true")
    verify_cmd = commands.add_parser("verify", help="check the integrity of a portable archive")
    verify_cmd.add_argument("directory", type=Path)
    commands.add_parser("catalog", help="rebuild the global results CSV from verified archives")
    offline.arguments(commands)
    return p


def _json(data: dict[str, Any]) -> None:
    print(json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True), flush=True)


def _show_metrics(key: str, metrics: dict) -> None:
    def value(name: str) -> str:
        v = metrics[name]
        return f"{v:.4g}" if v is not None else metrics["unavailable"][name]

    print(
        f"  {key}  {metrics['scope']}  {metrics['source'] or 'no adapter'}  "
        f"{metrics['sampled_at'] or 'no sample'}  requests {value('active_requests')}  "
        f"tokens/s {value('output_tokens_per_second')}  context fraction "
        f"{value('context_utilization_fraction')}"
        + (f"  {metrics['window_seconds']:.2f}s window" if metrics["window_seconds"] else "")
    )


def _show_limits(data: dict[str, Any], indent: str) -> None:
    requested = data.get("requested_parallelism")
    if data.get("isolation_reason"):
        print(
            f"{indent}Exclusive endpoint, one job ({data['isolation_reason']})"
            + (f"  requested {requested}" if requested else "")
        )
    elif requested and requested != data.get("parallelism"):
        print(f"{indent}Parallel jobs {data['parallelism']}  requested {requested}")
    if data.get("timeouts"):
        source = data.get("request_timeout_kind")
        print(
            indent + "Limits in seconds",
            ", ".join(
                f"{key} {sec:g}" + (f" ({source})" if key == "request" and source else "")
                for key, sec in data["timeouts"].items()
            ),
        )


def _show_status(data: dict[str, Any]) -> None:
    if "plans" in data:
        if not data["plans"]:
            print("No active plans")
        for endpoint in data.get("endpoints", []):
            if not endpoint["plan_id"]:
                _show_metrics(endpoint["endpoint_id"], endpoint["telemetry"])
        for plan in data["plans"]:
            _show_status(plan)
    elif "jobs" in data:
        counts = data["jobs"]
        print(
            f"{data['plan_id']}  {data['endpoint_id']}  {data['state']}  "
            f"{counts['completed']}/{counts['total']} completed  {counts['running']} running  "
            f"{counts['blocked']} blocked  {data['reused']} reused  {data['remaining']} remaining  "
            f"{counts['incomplete']} incomplete  {counts['cancelled']} cancelled  {data['retries']} retries"
        )
        if data["blocker"]:
            print("  Blocked", data["blocker"])
        if not data.get("finished_at"):
            estimate = data["eta"]
            bounds = estimate["remaining_seconds_range"]
            if bounds:
                print(
                    f"  Estimated remaining {bounds[0]:.1f} to {bounds[1]:.1f}s"
                    f" at {estimate['observed_at']}  {estimate['basis']}"
                    f"  {estimate['samples']} samples  {estimate['observed_concurrent_jobs']} concurrent jobs"
                )
            else:
                print("  ETA unknown", estimate["reason"])
        for group in data["by_repetition"]:
            print(
                f"  {group['benchmark']}  repetition {group['repetition']}  "
                f"{group['completed']}/{group['total']} completed  {group['running']} running  "
                f"{group['blocked']} blocked  {group['incomplete']} incomplete  {group['cancelled']} cancelled"
            )
        if "items" not in data:
            for reason in dict.fromkeys(b["reason"] for b in data["blockers"]):
                print("  Waiting or incomplete", reason)
        for job in data.get("items", data.get("active_jobs", [])):
            _show_status(job)
    else:
        print(
            f"  {data['job_id']}  {data['benchmark']}/{data['task']}  "
            f"repetition {data['repetition']}  {data['state']}  "
            f"{data.get('blocker') or data.get('worker') or ''}"
        )
        _show_limits(data, "    ")
        if data.get("attempt_id"):
            print(
                f"    {data['attempt_id']}  attempt {data['attempt']}  {data['phase']}  "
                f"{data.get('elapsed_seconds') or 0:.1f}s elapsed  "
                f"last activity {data.get('last_activity_at')}"
                + (
                    f"  task limit {data['timeout_seconds']}s"
                    if data.get("timeout_seconds") and not data.get("timeouts")
                    else ""
                )
                + (
                    f"  request limit {data['request_timeout_seconds']}s"
                    if data.get("request_timeout_seconds") and not data.get("timeouts")
                    else ""
                )
            )
        for previous in data.get("history", []):
            print(
                f"    {previous['id']}  {previous['grade_validity']}  "
                f"{previous['category'] or 'completed'}  {previous['reason'] or ''}  {previous['action']}"
            )
        if data.get("client"):
            _show_metrics(" ", data["client"])
        for name in ("log", "evidence"):
            if data.get(name):
                print("   ", name, data[name])
    for event in data.get("incidents", []):
        print(
            f"  {event['attempt_id']}  {event['category']}  {event['status']}"
            + (f"  {event['resolution']} at {event['resolved_at']}" if event["resolution"] else "")
            + ("  review required" if event["action_required"] else "")
        )
    if data.get("action_required"):
        print("    Operator review required")
    if data.get("telemetry"):
        _show_metrics(data["endpoint_id"], data["telemetry"])
    for worker in data.get("workers", []):
        fields = ["CPU", "RAM MiB", "disk MiB"]
        display = []
        for label, key in zip(fields, ("cpu_vcpu", "memory_mib", "disk_mib"), strict=True):
            m = worker[key]
            display.append(f"{label} {m['used']}/{m['reserved']}/{m['available']}")
        print(
            f"  {worker['id']}  used/reserved/available  "
            + "  ".join(display)
            + ("  stale" if worker["stale"] else "")
            + ("  pressure" if worker["pressure"] else "")
        )
        if report := worker.get("pressure_report"):
            if report["exceeded"] and not worker["stale"]:
                print("    Pressure limiting starts", ", ".join(report["exceeded"]))
            if report["unavailable"]:
                print("    Pressure data unavailable", ", ".join(report["unavailable"]))
    sys.stdout.flush()


async def _wait(root: Path, target: str, action: str) -> dict:
    while True:
        info = await request(
            root, Request(action="status", target=None if target == "all" else target)
        )
        if action == "pause" and target == "all":
            if any(p["blocker"] == "uncertain_ownership" for p in info["plans"]):
                raise Conflict("Cannot confirm that all workers have stopped")
            if not info["draining"]:
                raise Conflict("Global pause was released by another client")
            if all(p["state"] == "paused" for p in info["plans"]) and info["draining"]:
                return {"state": "paused"}
        elif info["state"] in FINISHED or (action == "pause" and info["state"] == "paused"):
            return info
        elif action != "submit" and info.get("blocker") == "uncertain_ownership":
            raise Conflict("Cannot confirm worker ownership")
        elif action == "pause" and info["state"] == "running":
            raise Conflict("Pause was released by another client")
        await asyncio.sleep(0.2)


async def _submit(args: argparse.Namespace, config: Path) -> int:
    if args.wait and not args.apply:
        raise Invalid("--wait requires --apply")
    plan = load_config(args.plan, Plan)
    if not args.apply and not address(args.root).exists():
        workspace = load_workspace(config)
        from functools import partial

        from .execution import Usage

        usage: Usage = simulated_usage
        if workspace.remotes:
            from .remote.coordinator import Cluster

            records = await Cluster(workspace, args.root).preview()

            def available(worker):
                return records[worker.id]

            usage = available
        elif workspace.prepared:
            from .bench.qualification import Qualification

            qualified = Qualification(workspace, args.root)
            qualified.verify()
            usage = partial(qualified.sample, preview=True)
        engine = Scheduler(
            workspace,
            args.root,
            usage,
            executor=executor_id(workspace),
        )
        info = engine.prepare(plan, args.endpoint, rerun=args.rerun, effort=args.effort).summary()
    else:
        info = await request(
            args.root,
            Request(
                action="submit" if args.apply else "preview",
                endpoint=args.endpoint,
                plan=plan,
                rerun=args.rerun,
                effort=args.effort,
            ),
        )
    if args.apply:
        if not args.json:
            print(info["plan_id"], flush=True)
        if args.wait:
            info = await _wait(args.root, info["plan_id"], "submit")
        if args.json:
            _json(info)
        elif args.wait:
            _show_status(info)
        return 0 if not args.wait or info["state"] == "completed" else 1
    if args.json:
        _json(info)
    else:
        print(f"Preview  {info['total']} jobs  {info['reusable']} reusable")
        for job in info["jobs"]:
            print(
                job["action"],
                job["benchmark"],
                job["task"],
                f"#{job['repetition']}",
                job.get("eligible_workers", job["source_run_id"]),
                job.get("incremental", ""),
            )
            if review := job.get("capacity_review"):
                print("  Capacity", review["mode"], review["reason"])
            if job["action"] == "run":
                _show_limits(job, "  ")
            if job.get("reason"):
                print("  Unscored", job["reason"])
            if job.get("temporary_blockers"):
                print("  Waiting for", ", ".join(job["temporary_blockers"]))
        for blocker in info["blockers"]:
            print("Blocked:", blocker, file=sys.stderr)
    return 1 if info["blockers"] else 0


async def run(args: argparse.Namespace) -> int:
    config = args.config or (args.root / "installation.yaml")
    action = args.action
    if action == "evaluate":
        return offline.run_evaluate(args)
    if action == "render":
        from .render import publish

        _json(publish(args.record, args.output, args.root, args.comparison))
    elif action in ("import-legacy", "verify-legacy"):
        _json(offline.run_import(args))
    elif action == "query":
        _json(offline.run_query(args))
    elif action == "report":
        _json(offline.run_report(args))
    elif action == "compare":
        _json(offline.run_compare(args))
    elif action == "schema":
        _json(CONTRACTS[args.kind].model_json_schema())
    elif action == "validate":
        if args.kind == "installation":
            load_workspace(args.path)
        elif args.kind == "receipt":
            from .state import checked

            checked(args.path, Receipt)
        else:
            load_config(args.path, CONTRACTS[args.kind])
        print(f"Valid {args.kind}")
    elif action in {"init", "init-set"}:
        from .bench.prepare import initialize

        layout = storage_at(args.root)
        options = load_config(args.storage, Storage) if args.storage else (layout or Storage())
        if layout and options != layout:
            raise Invalid("Storage layout differs from existing installation")
        margin = (
            load_config(args.resources, Resources).headroom.disk_percent if args.resources else 10
        )
        if action == "init-set":
            _json(
                initialize_set(
                    args.collection,
                    args.root,
                    options,
                    only=args.only,
                    apply=args.apply,
                    headroom=margin,
                )
            )
        else:
            _json(
                initialize(
                    args.recipe, args.output, args.root, options, apply=args.apply, headroom=margin
                )
            )
    elif action == "storage":
        from .retention.manage import manage

        params: dict[str, Any] = {"apply": args.apply}
        for option, value in vars(args).items():
            if option.startswith(("remove_", "preserve_", "restore_")) and value:
                operation, kind = option.split("_", 1)
                params.update(operation=operation, kind=kind, key=value)
        query = validate(Query, params)
        maintenance = load_maintenance(config) if args.config or config.exists() else None
        report = manage(args.root, query, maintenance, worker_id=args.worker)
        _json(report)
        return 1 if report.get("blockers") else 0
    elif action == "worker-storage":
        from .retention.manage import MAX_REQUEST, worker

        raw = sys.stdin.buffer.read(MAX_REQUEST + 1)
        if len(raw) > MAX_REQUEST:
            raise Invalid("Worker maintenance request exceeds limit")
        _json(worker(args.root, validate(WorkerRequest, loads(raw))))
    elif action == "verify":
        manifest = verify(args.directory)
        print(f"Verified {manifest.run_id}  {len(manifest.files)} files")
    elif action == "catalog":
        storage = storage_at(args.root)
        if storage is None:
            storage = (
                load_workspace(config).storage if config.exists() or args.config else Storage()
            )
        archive = Archive(args.root, storage)
        print(f"{archive.rebuild()} rows in {archive.catalog}")
    elif action == "corpus":
        from .base.corpus import generate, preserve

        print(
            preserve(
                generate(load_config(args.profile, MeasurementProfile)),
                args.store,
                export_root=args.root,
            )
        )
    elif action == "update-profile":
        from .base.replay import update_profile

        update_profile(args.archive, args.attempt, args.profile, args.output, root=args.root)
        print(f"Wrote {args.output}")
    elif action == "serve-worker":
        from .remote.agent import Agent

        await Agent(load_workspace(config), args.root, args.worker).serve(signals=True)
    elif action == "worker-channel":
        from .remote.link import bridge

        bridge(args.root)
    elif action == "serve":
        service = application(load_workspace(config), args.root)
        await service.serve(signals=True)
    elif action == "verified-restart":
        _json(
            await request(
                args.root,
                Request(action="verified-restart", endpoint=args.endpoint, evidence=args.evidence),
            )
        )
    elif action == "shutdown":
        await request(args.root, Request(action="shutdown"))
    elif action == "submit":
        return await _submit(args, config)
    elif action == "status":
        while True:
            if args.target and not address(args.root).exists():
                store = storage_at(args.root) or Storage()
                data = archived_status(Archive(args.root, store), args.target)
            else:
                data = await request(args.root, Request(action="status", target=args.target))
            if args.json:
                _json(data)
            else:
                _show_status(data)
            if not args.watch or data.get("state") in FINISHED:
                break
            await asyncio.sleep(1)
    else:
        if action in ("pause", "resume"):
            if bool(args.target) == args.all:
                raise Invalid("Choose a plan ID or --all")
            if args.all:
                args.target = "all"
            if action == "resume" and args.target == "all" and args.wait:
                raise Invalid("Use resume PLAN_ID --wait to wait for one plan")
        response = await request(
            args.root,
            Request(action=action, target=args.target, immediate=getattr(args, "immediate", False)),
        )
        if args.wait:
            response = await _wait(args.root, args.target, action)
        _json(response)
        if args.wait and action == "resume" and response["state"] != "completed":
            return 1
    return 0


def main() -> int:
    main_parser = parser()
    args, extra = main_parser.parse_known_args()
    if extra:
        if args.action == "evaluate":
            print("Unexpected evaluation arguments", file=sys.stderr)
            return offline.failure("invalid_arguments")
        main_parser.error("unrecognized arguments: " + " ".join(extra))
    try:
        return asyncio.run(run(args))
    except (CoreError, ValueError, OSError) as exc:
        msg = str(exc) if isinstance(exc, (CoreError, OSError)) else "Invalid command parameters"
        error = {"error": msg, "kind": type(exc).__name__}
        print(json.dumps(error) if getattr(args, "json", False) else msg, file=sys.stderr)
        return 3 if isinstance(exc, Conflict) else 2
    except KeyboardInterrupt:
        return 130
