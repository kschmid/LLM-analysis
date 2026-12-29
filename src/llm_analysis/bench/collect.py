"""Import evidence and settle an owned attempt. Also used after a hard interruption."""

import shutil
from pathlib import Path
from typing import Any

from .. import resource_log
from ..deadlines import provenance
from ..execution import Outcome
from ..files import (
    CoreError,
    IntegrityError,
    Invalid,
    digest,
    directory,
    load_config,
    read_json,
    regular,
    sync_dir,
    sync_tree,
    write_json,
)
from ..outcomes import recover_outcome, seal
from ..planning import Job
from ..protocols import Result
from ..state import Active, evidence_files
from . import accounting, enclave, episodes, loca, mirror, network, ownership, telemetry, verdict
from .attribution import verify_requests
from .evidence import matching
from .images import docker
from .models import Locked, Manifest, Unit
from .qualification import Qualification
from .relay import requires_model


def quiesce(owner: str, native: Path) -> None:
    """Stop writers before sealing output, keep all objects until grading completes."""
    if regular(native / "stopped.json"):
        return
    states = []
    for ident in ownership.owned("container", owner):
        info = ownership.object_info("container", ident, owner)
        role = info["Config"]["Labels"][ownership.ROLE]
        if info["Id"] != ident:
            raise IntegrityError("Lost trial identity")
        if info["State"]["Running"]:
            docker(["container", "stop", ident])
            info = ownership.object_info("container", ident, owner)
        state = info["State"]
        if state["Running"]:
            raise IntegrityError("A trial service is still running")
        states.append(
            {
                "id": ident,
                "role": role,
                "started_at": state.get("StartedAt"),
                "finished_at": state.get("FinishedAt"),
                "restarts": info.get("RestartCount"),
                "image": info["Image"],
                "oom": state["OOMKilled"],
                "exit_code": state["ExitCode"],
            }
        )
    write_json(native / "stopped.json", {"owner": owner, "containers": states}, replace=False)


def preserve(scratch: Path, native: Path) -> None:
    # Private scratch and staging are on the scheduler filesystem. Move closed
    # directories atomically instead of copying multi-GB trajectories twice.
    for name in ("jobs", "results"):
        tree = scratch / name
        if directory(tree):
            if directory(native / name):
                raise IntegrityError("Ambiguous native output location")
            evidence_files(tree)
            tree.rename(native / name)
            sync_dir(native)
            sync_dir(scratch)


def check_sandboxes(native: Path, m: Manifest, unit: Unit, series: accounting.Series) -> list[str]:
    issues: list[str] = []
    if not m.images:
        return issues
    states = read_json(native / "stopped.json")["containers"]
    for row in states:
        if row["oom"]:
            issues.append("container_oom")
        if row["id"] not in series and row["role"] != "infrastructure/probe":
            issues.append("unverified_container")
    required = {r for r in unit.images if not r.startswith("infrastructure/")}
    actual = set()
    for rows in series.values():
        for observation in rows:
            role = observation["role"]
            if role not in unit.images or observation["image"] != m.images[unit.images[role]].id:
                issues.append("wrong_container_image")
            if observation["ancestor_swap_max"] != 0 or observation["swap_bytes"]:
                issues.append("swap_policy")
            if observation["events"].get("oom") or observation["events"].get("oom_kill"):
                issues.append("container_oom")
            actual.add(role)
    if required - actual:
        issues.append("missing_container")
    audit = read_json(native / "network.json") if regular(native / "network.json") else {}
    if not network.complete(unit, audit.get("bindings", []), audit.get("transitions", [])):
        issues.append("unverified_network")
    return sorted(set(issues))


RESOURCE_ERRORS = frozenset({"EAGAIN", "ENOSPC", "EMFILE", "ENFILE", "ENOMEM", "ENOBUFS", "EDQUOT"})


def blocked_policy(issues: list[str]) -> bool:
    return bool(
        set(issues).difference(
            {"missing_container", "missing_launch", "missing_inference", "unverified_network"}
        )
    )


def classify(
    active: Active,
    job: Job,
    grade: Result,
    m: Manifest,
    summary: dict,
    end: dict,
    issues: list[str],
    *,
    all_items: bool = False,
) -> Result:
    local_shutdown = {"cancelled_request", "client_disconnected", "application_disconnected"}
    timeout = bool(
        m.recipe.harbor
        and grade.category == "published_limit"
        and grade.reason == "native_agent_limit"
    )
    faults = set(summary["faults"])
    if grade.complete and not issues and (not faults or (timeout and faults <= local_shutdown)):
        if end.get("exit_code") not in (0, None):
            return verdict.unknown("application_exit_conflict", review=True).result
        if "published_limit" in summary["limits"] and grade.score == 0 and not grade.category:
            return grade.model_copy(
                update={"category": "published_limit", "reason": "native_published_limit"}
            )
        return grade
    if grade.reason == "pre_agent_environment_timeout" and summary["calls"]:
        return verdict.unknown("disputed_execution_phase", review=True).result
    if "container_oom" in issues:
        return Result(grade_validity="under_review", category="unknown", reason="container_oom")
    if "episode_timeout" in issues:
        return Result(
            grade_validity="ungraded", category="infrastructure_failure", reason="episode_timeout"
        )
    if "request_policy_mismatch" in issues:
        return verdict.unknown("request_policy_mismatch", review=True).result
    # The worker journals a stop separately from the original dispatch.
    # A running remote job still has the original, immutable active claim.
    operator = bool(active.stop or end.get("interruption_source") == "operator")
    if operator and blocked_policy(issues):
        reason = next(issue for issue in issues if blocked_policy([issue]))
        return verdict.unknown(reason, review=True).result
    # A pause recorded after exhaustion cannot authorize a fresh budget.
    if grade.category == "published_limit" and not grade.complete:
        return grade
    exhausted = telemetry.exhaustion(summary)
    if exhausted:
        return exhausted
    service = end.get("interruption_source") == "service"
    if grade.grade_validity == "under_review" and all_items:
        return grade
    if (end.get("interrupted") and not service) or (active.stop and (not end or service)):
        if grade.grade_validity == "under_review":
            return grade
        if operator and (grade.complete or not faults <= local_shutdown):
            return verdict.unknown("disputed_execution_phase", review=True).result
        return Result(grade_validity="ungraded", category="operator_interruption")
    if end.get("setup_error"):
        return Result(
            grade_validity="ungraded", category="configuration_error", reason="native_setup_failed"
        )
    missing = grade.reason in ("missing_trial", "missing_official_report")
    eligible = (
        missing
        and grade.grade_validity == "ungraded"
        and not blocked_policy(issues)
        and not summary["limits"]
        and faults <= local_shutdown
    )
    if (service or not end) and eligible:
        return Result(
            grade_validity="ungraded",
            category="infrastructure_failure",
            reason="scheduler_interrupted",
            retryable=not m.recipe.harbor and job.retry_allowed,
        )
    if end.get("host_error") in RESOURCE_ERRORS and eligible:
        before = (
            end.get("host_error_phase") in ("initialization", "preparation", "launch")
            and not end.get("started_at")
            and "exit_code" not in end
            and not summary["calls"]
            and not faults
        )
        return Result(
            grade_validity="ungraded",
            category="infrastructure_failure",
            reason="prestart_resource_failure" if before else "host_resource_failure",
            retryable=before and not m.recipe.harbor and job.retry_allowed,
        )
    fault = telemetry.issue(job, summary, harbor=bool(m.recipe.harbor))
    if fault:
        if fault.retryable:
            # An unrelated transport fault cannot clear a disputed grade or
            # protocol violation. Only an observed gap may justify a retry.
            if blocked_policy(issues):
                reason = next(issue for issue in issues if blocked_policy([issue]))
                return verdict.unknown(reason, review=True).result
            if not faults <= local_shutdown | {
                "transient",
                "incomplete_response",
                "count_transport",
            }:
                return verdict.unknown("conflicting_request_failures", review=True).result
            if grade.complete or all_items:
                return verdict.unknown("disputed_execution_phase", review=True).result
            if grade.reason not in (
                "missing_official_report",
                "incomplete_official_coverage",
                "missing_official_metric",
            ):
                return grade
        return fault
    if grade.reason == "pre_agent_environment_timeout" and set(issues) <= {
        "missing_container",
        "missing_inference",
        "unverified_network",
    }:
        return grade
    if grade.grade_validity == "under_review":
        return grade
    if issues:
        return Result(grade_validity="under_review", category="unknown", reason=issues[0])
    return grade


def collect(native: Path, active: Active, job: Job, locked: Locked) -> Outcome:
    m = locked.manifest
    unit = m.units[job.task]
    if job.task_checksum != digest([locked.sha256, unit.task.checksum]):
        raise IntegrityError("Attempt manifest differs from the accepted job")
    launch = read_json(native / "launch.json") if regular(native / "launch.json") else {}
    if launch and (
        launch["identity"] != job.identity
        or launch["task"] != job.task
        or launch["attempt"] != active.id
        or launch["lock"] != locked.sha256
    ):
        raise IntegrityError("Execution identity does not match the reservation")
    end = read_json(native / "end.json") if regular(native / "end.json") else {}
    summary = telemetry.usage(native)
    summary["faults"] = sorted(set([*summary["faults"], *end.get("model_failures", [])]))
    series = telemetry.containers(native)
    issues = check_sandboxes(native, m, unit, series)
    if (
        m.recipe.evalscope
        and m.recipe.evalscope.dataset == loca.NAME
        and "container_oom" not in issues
        and episodes.timed_out(native, unit)
    ):
        issues.append("episode_timeout")
    blocked = [
        row for f in matching(native / "docker", "*.json") if "blocked" in (row := read_json(f))
    ]
    if end.get("docker_failures") or blocked:
        issues.append("blocked_docker_operation")
    deadline_mismatches: set[int] = set()
    if requires_model(m) and not summary["calls"]:
        issues.append("missing_inference")
    if not launch:
        issues.append("missing_launch")
    elif summary["calls"]:
        faults = set(summary["faults"])
        episode = bool(m.recipe.evalscope and m.recipe.evalscope.dataset == loca.NAME)
        if not verify_requests(
            native,
            active,
            job,
            launch,
            termination_faults=faults,
            episode=episode,
            tool_configuration=loca.configuration(unit) if episode else None,
            timeout_policy=provenance(m.recipe.definition, client=episode),
            deadline_mismatches=deadline_mismatches,
        ):
            issues.append("request_policy_mismatch")
        summary["faults"] = sorted(faults)
    checksum = launch.get("binding", {}).get("checksum")
    native_verdict = verdict.grade(native, m, unit, checksum)
    imported = (
        verdict.exclude_deadlines(native_verdict, deadline_mismatches)
        if deadline_mismatches
        else native_verdict
    )
    resolution = None
    repo = m.recipe.verifier_repository
    if repo:
        states = read_json(native / "stopped.json")["containers"]
        resolution = mirror.confirmed(native, repo, unit, states)
        if not resolution and (
            imported.result.complete or any(s["role"] == "verifier/main" for s in states)
        ):
            issues.append("unverified_verifier_dependencies")
    all_items = (
        bool(imported.items)
        and len(imported.items) == imported.aggregation.get("denominator")
        and all(item.get("grade_validity") == "valid" for item in imported.items)
    )
    selected = classify(active, job, imported.result, m, summary, end, issues, all_items=all_items)
    selected = Result.model_validate(
        {
            **selected.model_dump(),
            **{
                k: summary[k]
                for k in (
                    "input_tokens",
                    "output_tokens",
                    "cached_tokens",
                    "ttft_seconds",
                    "stop_reason",
                )
            },
            "latency_seconds": summary["llm_seconds"] if summary["calls"] else None,
        }
    )
    phases = accounting.Phases.resolve(job, native)
    host = active.claim.pressure_before
    states = read_json(native / "stopped.json")["containers"] if m.images else []
    observations = accounting.summaries(
        job,
        series,
        complete=selected.complete,
        phases=phases,
        pressure=host.limits if host else None,
        disk=accounting.high_water(native),
        stopped={entry["id"]: entry for entry in states},
    )
    rows = resource_log.publish(native, accounting.report(native, series, phases))
    if m.images:
        observations.extend(telemetry.impairments(job, states, blocked, series))
    index: dict[str, Any] = {
        "schema_version": 1,
        "framework": m.recipe.definition.provider,
        "manifest_sha256": locked.sha256,
        "unit": job.task,
        "execution": end,
        "recovered_before_exit_record": not end,
        "completion_policy_checked": True,
        "usage": summary,
        "network": unit.network,
        "validation": issues,
        "runtime_dependencies": {
            role: "unknown"
            if policy["mode"] in ("public", "allowlist")
            or policy.get("setup", {}).get("network_mode") in ("public", "allowlist")
            else "offline"
            for role, policy in unit.network.items()
        },
        "items": imported.items,
        "aggregation": imported.aggregation,
        "native_result": native_verdict.result.model_dump(),
        "resource_samples": {"file": resource_log.FILE, "rows": rows},
        "result": selected.model_dump(),
    }
    if deadline_mismatches:
        index["request_deadline_mismatches"] = sorted(deadline_mismatches)
        index["native_aggregation"] = native_verdict.aggregation
    if repo:
        index["runtime_dependencies"]["verifier"] = "dependency_mirror" if resolution else "unknown"
        if resolution:
            index["verifier_resolution"] = resolution
    write_json(native / "index.json", index)
    evidence_files(native)
    sync_tree(native)
    return seal(active, job, native, selected, observations)


def finish(
    root: Path,
    active: Active,
    job: Job,
    native: Path,
    scratch: Path,
    runtime: Qualification | None = None,
) -> Outcome | None:
    """A missing or corrupt seal must never release the reservation or trigger deletion."""
    try:
        owner = ownership.owner_id(root, active.id)
        outcome = recover_outcome(active, job, native)
        file = native / "initialization.json"
        if not regular(file):
            if directory(scratch):
                raise IntegrityError("Unknown attempt scratch directory")
            return outcome
        locked = load_config(file, Locked)
        directory(scratch.parent)
        directory(scratch)
        if not outcome:
            if locked.manifest.images:
                network.retry(owner, native)
                quiesce(owner, native)
            preserve(scratch, native)
            repository = locked.manifest.recipe.verifier_repository
            if repository:
                mirror.capture(scratch, native, repository, locked.manifest.units[job.task])
            spec = locked.manifest.recipe.evalscope
            if spec and spec.dataset == loca.NAME:
                loca.collect(native, locked.manifest.units[job.task], owner)
            if runtime and spec and spec.dataset in {"scicode_verified", loca.NAME}:
                pair = runtime.workspace.prepared.get(job.benchmark)
                if pair and pair[1] and pair[0].sha256 == locked.sha256:
                    try:
                        replay = loca.replay if spec.dataset == loca.NAME else enclave.replay
                        replay(
                            native,
                            locked,
                            locked.manifest.units[job.task],
                            runtime.datasets,
                            pair[1],
                            scratch,
                        )
                    except (Invalid, ValueError, KeyError) as error:
                        write_json(native / "replay-error.json", {"reason": type(error).__name__})
            if regular(native / "launch.json") and not regular(native / "final-occupancy.json"):
                from .sampling import disk_usage

                ids = (
                    [item["id"] for item in read_json(native / "stopped.json")["containers"]]
                    if locked.manifest.images
                    else []
                )
                counts = {}
                if runtime and active.id in runtime.executing:
                    counts = runtime.concurrency(runtime.executing[active.id])
                disk_usage(scratch, native, ids, counts, final=True)
            collect(native, active, job, locked)
            outcome = recover_outcome(active, job, native)
            if not outcome:
                raise IntegrityError("Missing sealed outcome")
        if locked.manifest.images:
            ownership.cleanup(owner)
        if directory(scratch):
            shutil.rmtree(scratch)
            sync_dir(scratch.parent)
        return outcome
    except (OSError, ValueError, KeyError, CoreError) as exc:
        # The coordinator must keep the active attempt for startup reconciliation.
        raise IntegrityError("Cannot verify and release the owned benchmark attempt") from exc
