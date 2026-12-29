"""Read the same journal before and after a restart. Missing readings stay unknown."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..files import IntegrityError, loads, read_json
from ..planning import Job
from ..protocols import Result
from ..resources import Observation
from . import accounting
from .evidence import matching


def spent_scopes(rows: list[dict]) -> list[str]:
    """The last permitted answer can arrive before a client asks for another turn."""
    spent: set[str] = set()
    for row in rows:
        turn = row.get("loca") or {}
        if (
            isinstance(turn, dict)
            and type(turn.get("after")) is int
            and (type(turn.get("budget")) is int and turn["after"] >= turn["budget"] > 0)
        ):
            spent.add("tools")
        window = row.get("window")
        generated = row.get("output_tokens")
        if not isinstance(window, dict) or type(generated) is not int or generated < 0:
            continue
        allowance = window.get("allowance")
        binding = window.get("binding")
        if type(allowance) is int and generated == allowance and isinstance(binding, list):
            for scope in ("task", "episode"):
                if scope in binding:
                    spent.add(scope)
            if "per_response" in binding and row.get("termination") == "length":
                spent.add("per_response")
    return sorted(spent)


def usage(path: Path) -> dict[str, Any]:
    rows = []
    for number, file in enumerate(sorted(matching(path / "requests", "*.json")), 1):
        row = read_json(file)
        if row.get("call") != number:
            raise IntegrityError("Incomplete inference request sequence")
        rows.append(
            {k: v for k, v in row.items() if k not in ("response", "parameters", "incoming")}
        )

    def total(key: str) -> int | float | None:
        if not rows or any(r.get(key) is None for r in rows):
            return None
        return sum(r[key] for r in rows)

    return {
        "calls": len(rows),
        "spent_scopes": spent_scopes(rows),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "cached_tokens": total("cached_tokens"),
        "faults": sorted({v for r in rows for v in r.get("faults", [])}),
        "stop_reason": next(
            (row.get("termination") for row in reversed(rows) if not row.get("relay_rejection")),
            None,
        ),
        "relay_rejections": sum(bool(row.get("relay_rejection")) for row in rows),
        "ttft_seconds": rows[0].get("ttft_seconds") if rows else None,
        "llm_seconds": total("latency_seconds"),
        "limits": [
            r["termination"] for r in rows if r.get("termination") in {"published_limit", "context"}
        ],
    }


def exhaustion(summary: dict) -> Result | None:
    faults = summary["faults"]
    for kind in ("published", "framework", "local"):
        reason = kind + "_request_deadline"
        if reason in faults:
            return Result(
                grade_validity="ungraded",
                category="published_limit" if kind == "published" else "infrastructure_failure",
                reason=reason,
                retryable=False,
            )
    spent = summary.get("spent_scopes", [])
    if "tool_budget_exhausted" in faults or "tools" in spent:
        return Result(
            grade_validity="ungraded",
            category="published_limit",
            reason="tool_budget_exhausted",
        )
    if spent:
        return Result(
            grade_validity="ungraded",
            category="published_limit",
            reason="output_budget_exhausted",
        )
    if summary.get("limits"):
        return Result(
            grade_validity="ungraded",
            category="published_limit"
            if "published_limit" in summary["limits"]
            else "model_failure",
            reason="no_generation_space",
        )
    return None


def issue(job: Job, summary: dict, *, harbor: bool) -> Result | None:
    if exhausted := exhaustion(summary):
        return exhausted
    faults = summary["faults"]
    if faults:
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
    return None


class ContainerLog:
    """Replay a verified container journal one sample at a time."""

    def __init__(self, file: Path):
        self.file = file

    def __iter__(self) -> Iterator[dict]:
        last = None
        for line in accounting.lines(self.file):
            if not line.endswith(b"\n"):
                if last is not None:
                    last["truncated"] = True
                break
            row = loads(line)
            if row["container"] != self.file.stem or (
                last is not None and row["role"] != last["role"]
            ):
                raise IntegrityError("Container journal identity changed")
            if last is not None:
                yield last
            last = row
        if last is not None:
            yield last


def containers(path: Path) -> accounting.Series:
    result = {}
    for file in sorted(matching(path / "containers", "*.jsonl")):
        rows = ContainerLog(file)
        if next(iter(rows), None) is not None:
            result[file.stem] = rows
        # An empty or torn first sample cannot prove cgroup policy.
        # check_sandboxes retains the failed attempt for review.
    return result


def observations(job: Job, series: accounting.Series, *, complete: bool) -> list[Observation]:
    return accounting.summaries(job, series, complete=complete)


def impairments(
    job: Job, states: list[dict], blocked: list[dict], series: accounting.Series | None = None
) -> list[Observation]:
    """Pressure during shutdown can outlive the cgroup's last readable sample."""

    def affected(row: dict, role: str) -> set[str]:
        if not role.startswith("infrastructure/"):
            return {accounting.binding({"role": role})[1]}
        origin = (series or {}).get(row.get("container") or row.get("id", ""))
        domain = row.get("domain")
        if origin:
            domain = accounting.binding(accounting.first(origin))[0]
        if domain in ("agent", "verifier"):
            return {domain + "-network"}
        return {name + "-network" for name in job.requirements.phases}

    oom = {key for row in states if row["oom"] for key in affected(row, row["role"])}
    unknown = {
        key for row in blocked if row.get("affected") for key in affected(row, row["affected"])
    }
    result = []
    for phase, components in job.requirements.phases.items():
        for component in components:
            if component.id in oom | unknown:
                result.append(
                    Observation(
                        phase=phase,
                        component=component.id,
                        impaired=["memory_mib", "cpu_vcpu"]
                        if component.id in unknown
                        else ["memory_mib"],
                        oom_events=1 if component.id in oom else None,
                    )
                )
    return result
