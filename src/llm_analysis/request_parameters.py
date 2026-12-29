"""Record the effective generation policy without copying prompts or outputs."""

from typing import Any

from .bench.models import LIMIT_FIELDS
from .files import digest
from .roster import Roster

Json = dict[str, Any]

COLUMNS = {
    "seed",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "n",
    "best_of",
    "typical_p",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
    "ignore_eos",
    "do_sample",
}
# History and dynamically remaining output space change as a consequence of an answer.
# The separate window record retains the exact allowance and the conditions that bound it.
IGNORED = LIMIT_FIELDS | {
    "messages",
    "prompt",
    "input",
    "model",
    "user",
    "metadata",
    "request_id",
    "stream",
    "stream_options",
    "cache_control",
    "prompt_cache_key",
}


def sampling(wire: Json) -> Json | None:
    params = wire.get("parameters")
    if not isinstance(params, dict):
        return None
    extras = {k: v for k, v in params.items() if k.lower().replace("-", "_") not in IGNORED}
    effective = {k: v for k, v in extras.items() if k in COLUMNS and type(v) in (float, int, bool)}
    if isinstance(params.get("reasoning_effort"), str):
        effective["reasoning_effort"] = params["reasoning_effort"]
    return {
        "parameters": effective,
        "settings_sha256": digest(extras),
        "route": wire.get("path"),
        "timeout_seconds": wire.get("timeout_seconds"),
        **({"timeout_policy": wire["timeout_policy"]} if wire.get("timeout_policy") else {}),
        **({"timeout_scope": wire["timeout_scope"]} if wire.get("timeout_scope") else {}),
        "omission_policy": wire.get("omission_policy"),
    }


def metric_identity(metric: object, inventory: Roster) -> str | None:
    if inventory.provider != "evalscope":
        return None
    if isinstance(metric, dict):
        return digest({"dimensions": {}, **metric})
    if inventory.aggregation == "mean" and metric and inventory.primary == metric:
        return digest(
            {
                "name": metric,
                "aggregation": "identity" if inventory.dataset == "scicode_verified" else "mean",
                "dimensions": {},
            }
        )
    return None


def settings_for_item(
    calls: dict[int, Json], request: object, aggregate: Json, inventory: Roster, context: int | None
) -> Json:
    """Track ordered changes in controls. A constant policy outlives any number of turns."""
    result: Json = {"context": context}
    if inventory.provider == "fixture":
        return result
    numbers = (
        list(calls) if request is None else request if isinstance(request, list) else [request]
    )
    changes: list[Json] = []
    for turn, number in enumerate(numbers, 1):
        policy = calls.get(number, {}).get("sampling") if type(number) is int else None
        if not changes or policy != changes[-1]["policy"]:
            changes.append({"from_turn": turn, "policy": policy})
    result.update(
        sampling=changes, metric_identity_sha256=metric_identity(aggregate.get("metric"), inventory)
    )
    return result
