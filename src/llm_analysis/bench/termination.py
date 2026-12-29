"""Accept only documented generation outcomes at capture and at recovery."""

from pathlib import Path
from typing import Any

from ..files import read_json
from ..roster import in_scale
from .evidence import matching, present


def completion_fault(
    reason: Any,
    generated: int,
    allowance: int,
    *,
    episode: bool = False,
    packets: list[dict] | None = None,
) -> str | None:
    # Later packets can carry usage only. A second stop must never conceal
    # an earlier abort or truncation in the same stream.
    if packets is not None and not isinstance(packets, list):
        return "response_incomplete"
    for packet in packets or ():
        if not isinstance(packet, dict):
            return "response_incomplete"
        choices = packet.get("choices", [])
        if not isinstance(choices, list):
            return "response_incomplete"
        for choice in choices:
            if not isinstance(choice, dict):
                return "response_incomplete"
            other = choice.get("finish_reason")
            if other is not None and other != reason:
                return "response_incomplete"
    if reason in ("stop", "function_call", "tool_calls"):
        return None
    if reason == "length":
        return None if generated == allowance else "unexplained_output_limit"
    if reason == "content_filter":
        return "content_filter"
    if reason == "error" and episode:
        # The LOCA client discards this attempt. Episode replay independently
        # requires a bounded retry with the exact previous history.
        return None
    return "response_incomplete"


def record_fault(row: dict, *, episode: bool = False) -> str | None:
    window = row.get("window") or {}
    if row.get("status") != 200 or not window.get("allowance"):
        return None
    finish = row.get("termination")
    return completion_fault(
        finish,
        row.get("output_tokens", -1),
        window["allowance"],
        packets=row.get("response"),
        episode=episode and (row.get("loca") or {}).get("discarded") == "error",
    )


def legacy_faults(folder: Path, score: float | None) -> dict[int, str]:
    """Recheck old complete native attempts without changing their archived rows.

    A task-wide fault uses key zero. Positive keys identify the failed request.
    """
    lock = folder / "initialization.json"
    if not present(lock) or not present(folder / "index.json"):
        return {}
    index = read_json(folder / "index.json")
    if index.get("completion_policy_checked") or (score is None and not index.get("items")):
        return {}
    recipe = read_json(lock).get("manifest", {}).get("recipe", {})
    if not recipe:
        return {}
    if (
        score is not None
        and (harbor := recipe.get("harbor"))
        and not in_scale(harbor.get("reward_scale"), score)
    ):
        return {0: "reward_scale_mismatch"}
    loca = (recipe.get("evalscope") or {}).get("dataset") == "loca_bench_256k"
    faults = {}
    for path in matching(folder / "requests", "*.json"):
        row = read_json(path)
        if row.get("faults"):
            # Earlier partial imports already excluded malformed calls. Their
            # raw response need not even have the shape of an inference packet.
            continue
        if reason := record_fault(row, episode=loca):
            faults[row.get("call") or 0] = reason
    return faults
