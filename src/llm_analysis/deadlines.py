"""Resolve the native framework's clocks independently of the relay deadline."""

import math
from typing import Any

from .config import Definition
from .files import Invalid


def seconds(value: Any) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise Invalid("Unrecognized framework deadline")
    return float(value) if value > 0 else None


def evalscope_clocks(native: dict) -> dict[str, float]:
    settings = native.get("settings", {})
    generation = settings.get("generation_config") or {}
    legacy = seconds(settings.get("timeout"))
    current = seconds(generation.get("timeout"))
    if legacy and current and legacy != current:
        raise Invalid("Conflicting native request deadlines")
    protocol = native.get("protocol") or {}
    request = seconds(protocol.get("request_seconds"))
    if request and (current or legacy) and request != (current or legacy):
        raise Invalid("Client and application deadlines differ")
    clocks = {
        "request": request or current or legacy,
        "review": seconds(native.get("definition", {}).get("review_timeout")),
        "episode": seconds(protocol.get("episode_seconds")),
        "per_environment": seconds((native.get("sandbox") or {}).get("per_environment_seconds")),
    }
    return {k: v for k, v in clocks.items() if v is not None}


def provenance(definition: Definition, *, client: bool = False) -> dict[str, str]:
    if declaration := definition.request_timeout_policy:
        return declaration.model_dump(exclude_none=True)
    if client or not definition.request_timeout_seconds:
        return {"kind": "framework"}
    return {"kind": "local"}
