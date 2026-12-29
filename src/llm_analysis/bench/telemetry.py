"""Read the same journal before and after a restart. Missing readings stay unknown."""

import math
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

from ..config import Limits
from ..files import IntegrityError, loads, read_json
from ..planning import Job
from ..protocols import Result
from ..resources import Observation


def usage(path: Path) -> dict[str, Any]:
    rows = []
    for number, file in enumerate(sorted((path / "requests").glob("*.json")), 1):
        row = read_json(file)
        if row.get("call") != number:
            raise IntegrityError("Incomplete inference request sequence")
        rows.append(
            {k: v for k, v in row.items() if k not in ("response", "parameters", "incoming")}
        )

    def total(key: str) -> int | None:
        if not rows or any(r.get(key) is None for r in rows):
            return None
        return sum(r[key] for r in rows)

    return {
        "calls": len(rows),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "cached_tokens": total("cached_tokens"),
        "faults": sorted({v for r in rows for v in r.get("faults", [])}),
        "stop_reason": rows[-1].get("termination") if rows else None,
        "ttft_seconds": rows[0].get("ttft_seconds") if rows else None,
        "llm_seconds": sum(r.get("latency_seconds", 0) for r in rows),
        "limits": [
            r["termination"] for r in rows if r.get("termination") in {"published_limit", "context"}
        ],
    }


def issue(job: Job, summary: dict, *, harbor: bool) -> Result | None:
    faults = summary["faults"]
    if faults:
        if set(faults) == {"tool_budget_exhausted"}:
            return Result(
                grade_validity="ungraded",
                category="published_limit",
                reason="tool_budget_exhausted",
            )
        if set(faults).issubset({"client_disconnected", "cancelled_request"}):
            return Result(
                grade_validity="ungraded",
                category="infrastructure_failure",
                reason="application_disconnected",
            )
        if set(faults).issubset({"content_filter", "response_incomplete"}):
            return Result(grade_validity="ungraded", category="unknown", reason=faults[0])
        endpoint = any(
            f
            in (
                "transient",
                "incomplete_response",
                "count_transport",
            )
            for f in faults
        )
        return Result(
            grade_validity="ungraded",
            category="endpoint_unavailable" if endpoint else "configuration_error",
            reason=faults[0] if faults[0].isidentifier() else "protocol_error",
            retryable=endpoint and job.retry_allowed and not harbor,
        )
    if summary["limits"]:
        return Result(
            grade_validity="ungraded",
            category="published_limit"
            if "published_limit" in summary["limits"]
            else "model_failure",
            reason="no_generation_space",
        )
    return None


def containers(path: Path) -> dict[str, list[dict]]:
    result = {}
    for file in sorted((path / "containers").glob("*.jsonl")):
        with file.open("rb") as stream:
            rows = [loads(line) for line in stream if line.endswith(b"\n")]
        if not rows or any(
            row["container"] != file.stem or row["role"] != rows[0]["role"] for row in rows
        ):
            raise IntegrityError("Container journal identity changed")
        result[rows[0]["container"]] = rows
    return result


def observations(job: Job, series: dict[str, list[dict]], *, complete: bool) -> list[Observation]:
    result = []
    for rows in series.values():
        role = rows[0]["role"]
        if role.startswith("infrastructure/"):
            continue
        origin, name = role.split("/", 1)
        key = origin if name == "main" else origin + "-" + name
        cpu = []
        intervals = []
        for a, b in pairwise(rows):
            interval = (
                datetime.fromisoformat(b["timestamp"]) - datetime.fromisoformat(a["timestamp"])
            ).total_seconds()
            if interval >= 0.1:
                intervals.append(interval)
                cpu.append((b["cpu_usec"] - a["cpu_usec"]) / 1e6 / interval)
        peak = max(r["memory_peak_bytes"] for r in rows)
        capacity = max(cpu, default=0)
        throttling = rows[-1].get("throttled_usec")
        oom = max(r["events"].get(field, 0) for r in rows for field in ("oom", "oom_kill"))
        for phase, components in job.requirements.phases.items():
            if not any(c.id == key for c in components):
                continue
            result.append(
                Observation(
                    phase=phase,
                    component=key,
                    peak=Limits(
                        cpu_vcpu=capacity if capacity > 0 and max(intervals) <= 2 else None,
                        memory_mib=math.ceil(peak / 1048576) if peak else None,
                    ),
                    resident_mib=math.ceil(peak / 1048576),
                    interval_seconds=max(intervals, default=None),
                    sampled_at=rows[-1]["timestamp"],
                    reliable=complete and len(rows) > 1,
                    swap_mib=math.ceil(max(r["swap_bytes"] for r in rows) / 1048576),
                    oom_events=oom,
                    cpu_throttled_seconds=throttling / 1e6 if throttling is not None else None,
                )
            )
    return result


def impairments(job: Job, states: list[dict], blocked: list[dict]) -> list[Observation]:
    """Pressure during shutdown can outlive the cgroup's last readable sample."""
    oom = {row["role"] for row in states if row["oom"]}
    unknown = {row["affected"] for row in blocked if row.get("affected")}
    result = []
    for role in sorted(oom | unknown):
        domain, service = role.split("/", 1)
        if domain == "infrastructure":
            keys = {name + "-network" for name in job.requirements.phases}
        else:
            keys = {domain if service == "main" else domain + "-" + service}
        for phase, components in job.requirements.phases.items():
            for component in components:
                if component.id in keys:
                    result.append(
                        Observation(
                            phase=phase,
                            component=component.id,
                            impaired=["memory_mib", "cpu_vcpu"]
                            if role in unknown
                            else ["memory_mib"],
                            oom_events=1 if role in oom else None,
                        )
                    )
    return result
