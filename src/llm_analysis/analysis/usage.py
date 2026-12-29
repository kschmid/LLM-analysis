"""Operational evidence belongs to attempts. Count a batch's usage once."""

from collections import Counter
from fractions import Fraction
from typing import Any

from ..item_evidence import BINARY
from ..protocols import Prices
from .model import Json
from .outcomes import Attempt, UnitResult


def complete_sum(values: list[Any]) -> float | int | None:
    if not values or any(v is None for v in values):
        return None
    if any(isinstance(v, float) for v in values):
        return float(sum((Fraction(str(v)) for v in values), Fraction()))
    return sum(values)


def estimate(rate: Prices, attempt: Attempt) -> Fraction | None:
    if attempt.input_tokens is None or attempt.output_tokens is None:
        return None
    a, b = attempt.input_tokens, attempt.output_tokens
    charge = a * Fraction(str(rate.input_per_million)) + b * Fraction(str(rate.output_per_million))
    if (
        rate.cached_input_per_million is not None
        and rate.cached_input_per_million != rate.input_per_million
    ):
        if attempt.cached_tokens is None or attempt.cached_tokens > a:
            return None
        charge += attempt.cached_tokens * (
            Fraction(str(rate.cached_input_per_million)) - Fraction(str(rate.input_per_million))
        )
    return charge / 1_000_000


def operational(jobs: list[UnitResult], prices: Prices | None, *, binary: bool) -> Json:
    """Compare final graded work. Keep retries and incomplete consumption separately."""
    final = [job.final for job in jobs if job.final]
    retries = [attempt for job in jobs for attempt in job.attempts[:-1]]
    records = [item for job in jobs for item in job.items]
    covered = (
        bool(jobs) and len(final) == len(jobs) and all(j.items and not j.unknown_size for j in jobs)
    )

    def totals(attempts: list[Attempt]) -> Json:
        return {
            k: complete_sum([getattr(a, k) for a in attempts])
            for k in (
                "elapsed_seconds",
                "llm_seconds",
                "input_tokens",
                "output_tokens",
                "cached_tokens",
                "tool_calls",
            )
        }

    summary = totals(final)
    attempts = [*final, *retries]
    solved = sum(i.status == "correct" for i in records)
    timeout = Counter(
        i.reason or "timeout" for i in records if "timeout" in (i.reason or "").lower()
    )
    value = None
    exact = None
    per_solved = None
    if not prices:
        reason = "no_prices"
    elif any(item.selection not in ("complete", "missing") for item in records):
        reason = "partial_attempts"
    elif not covered:
        reason = "unknown_consumption"
    else:
        amounts = [estimate(prices, a) for a in final]
        if None in amounts:
            reason = "missing_tokens"
        else:
            cost = sum((a for a in amounts if a is not None), Fraction())
            value = float(cost)
            exact = {"numerator": cost.numerator, "denominator": cost.denominator}
            if not binary or not all(i.status in BINARY for i in records):
                reason = "requires_complete_binary_outcomes"
            elif not solved:
                reason = "no_solved_items"
            else:
                per_solved = float(cost / solved)
                reason = None
    return {
        "attempts": len(attempts),
        "earlier_attempts": len(retries),
        "unknown_runtime_dependencies": dict(
            Counter(
                role
                for a in attempts
                for role, mode in a.runtime_dependencies.items()
                if mode == "unknown"
            )
        ),
        "reused_jobs": sum(j.reused for j in jobs),
        "jobs_without_attempt": len(jobs) - len(final),
        "totals_observed_attempts": totals(attempts),
        "final_attempts": summary,
        "requests_with_window": sum(c.get("window") is not None for a in final for c in a.calls),
        "recorded_calls": sum(len(a.calls) for a in final),
        "request_terminations": dict(
            Counter(c.get("termination") or "unknown" for a in final for c in a.calls)
        ),
        "reached_limit_sources": dict(
            Counter(
                reason
                for a in final
                for c in a.calls
                if c.get("termination") in ("length", "published_limit", "context")
                for reason in c.get("limit_sources") or (c.get("window") or {}).get("binding", [])
            )
        ),
        "timeout_items": sum(timeout.values()),
        "timeout_reasons": dict(timeout),
        "solved": solved,
        "estimated_cost": value,
        "exact_cost": exact,
        "cost_per_solved": per_solved,
        "currency": prices.currency if prices else None,
        "cost_unavailable": reason,
        "cost_basis": "estimate_on_original_final_attempts",
    }
