"""Read-only endpoint sampling and per-attempt client observations.

Only the optional JSON adapter accesses the network. None of these observations
enter the admission, recovery, timing or scoring policies.
"""

import asyncio
import math
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import Field

from .config import Count, EndpointProfile, Monitoring, Positive, Quantity, Text, Versioned
from .files import Invalid, loads, now

UNITS = {
    "active_requests": "requests",
    "output_tokens_per_second": "tokens/second",
    "context_utilization_fraction": "fraction",
}
MAX_RESPONSE = 65536


def instant(stamp: str) -> datetime:
    parsed = datetime.fromisoformat(stamp)
    if parsed.tzinfo is None:
        raise ValueError("Missing UTC offset")
    return parsed.astimezone(UTC)


def elapsed(start: str, end: str) -> float:
    return (instant(end) - instant(start)).total_seconds()


class Reading(Versioned):
    sampled_at: Text
    active_requests: Count | None = None
    output_tokens_per_second: Quantity | None = None
    window_seconds: float | None = Field(default=None, gt=0)
    context_tokens: Count | None = None
    context_capacity_tokens: Positive | None = None


def unavailable(source: str | None, reason: str) -> dict[str, Any]:
    return {
        "source": source,
        "scope": "endpoint",
        "sampled_at": None,
        "window_seconds": None,
        "units": UNITS,
        **dict.fromkeys(UNITS),
        "unavailable": dict.fromkeys(UNITS, reason),
    }


def project(reading: Reading, source: str) -> dict[str, Any]:
    result = unavailable(source, "unsupported")
    result.update(sampled_at=reading.sampled_at, window_seconds=reading.window_seconds)
    values: dict[str, float | int | None] = {"active_requests": reading.active_requests}
    if reading.output_tokens_per_second is not None:
        if reading.window_seconds is None:
            result["unavailable"]["output_tokens_per_second"] = "missing_window"
        else:
            values["output_tokens_per_second"] = reading.output_tokens_per_second
    if reading.context_tokens is not None:
        if reading.context_capacity_tokens is None:
            result["unavailable"]["context_utilization_fraction"] = "unknown_capacity"
        elif reading.context_tokens > reading.context_capacity_tokens:
            result["unavailable"]["context_utilization_fraction"] = "inconsistent_capacity"
        else:
            values["context_utilization_fraction"] = (
                reading.context_tokens / reading.context_capacity_tokens
            )
    for key, value in values.items():
        if value is not None:
            result[key] = value
            del result["unavailable"][key]
    return result


@dataclass
class Poller:
    config: Monitoring = field(repr=False)
    reading: Reading | None = None
    error: str | None = None
    last_poll_at: str | None = None

    async def refresh(self, client: httpx.AsyncClient) -> None:
        cfg = self.config
        self.last_poll_at = now()
        if cfg.adapter != "json-v1":
            self.error = "unsupported_adapter"
            return
        secret = (
            cfg.api_key.get_secret_value() if cfg.api_key else os.getenv(cfg.credential_env or "")
        )
        if cfg.credential_env and not secret:
            self.error = "missing_credential"
            return
        headers = {"Accept": "application/json", "Accept-Encoding": "identity"}
        if secret:
            headers["Authorization"] = "Bearer " + secret
        async with (
            asyncio.timeout(min(cfg.poll_seconds, 5)),
            client.stream("GET", cfg.url, headers=headers) as response,
        ):
            if response.status_code != 200:
                self.error = "http_error"
                return
            if response.headers.get("Content-Encoding", "identity") != "identity":
                self.error = "unexpected_encoding"
                return
            data = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=16384):
                if len(data) + len(chunk) > MAX_RESPONSE:
                    self.error = "response_too_large"
                    return
                data.extend(chunk)
        payload = loads(bytes(data))
        if not isinstance(payload, dict) or "schema_version" not in payload:
            raise Invalid("Missing metric schema version")
        reading = Reading.model_validate(payload)
        # Discard verbatim provider strings, including nonstandard timestamp separators.
        reading.sampled_at = (
            instant(reading.sampled_at).isoformat(timespec="microseconds").replace("+00:00", "Z")
        )
        if elapsed(reading.sampled_at, now()) < 0:
            self.error = "future_sample"
            return
        if self.reading and reading.sampled_at < self.reading.sampled_at:
            self.error = "out_of_order"
            return
        self.reading = reading
        self.error = None

    async def once(self, client: httpx.AsyncClient) -> None:
        try:
            await self.refresh(client)
        except (Invalid, ValueError, OverflowError):
            self.error = "invalid_response"
        except Exception:
            # Raw network and validation errors can include credentials or URLs.
            self.error = "unavailable"

    async def run(self, transport: httpx.AsyncBaseTransport | None) -> None:
        try:
            async with httpx.AsyncClient(
                transport=transport, timeout=5, follow_redirects=False, trust_env=False
            ) as client:
                while True:
                    start = time.monotonic()
                    await self.once(client)
                    await asyncio.sleep(
                        max(0.01, self.config.poll_seconds - (time.monotonic() - start))
                    )
        except Exception:
            self.error = "adapter_unavailable"

    def report(self, stamp: str) -> dict[str, Any]:
        reason = self.error or "awaiting_sample"
        source = self.config.adapter
        reading = self.reading
        if reading is None:
            result = unavailable(source, reason)
        else:
            age = elapsed(reading.sampled_at, stamp)
            if age < 0 or age >= self.config.stale_after_seconds:
                result = unavailable(source, "stale" if age >= 0 else "future_sample")
                result["sampled_at"] = reading.sampled_at
            else:
                result = project(reading, source)
        return {
            **result,
            "last_poll_at": self.last_poll_at,
            "last_poll_error": self.error,
            "stale_after_seconds": self.config.stale_after_seconds,
            "poll_seconds": self.config.poll_seconds,
        }


class Monitors:
    def __init__(self, profiles: dict[str, EndpointProfile], offline: bool):
        self.offline = offline
        self.pollers = {
            key: Poller(value.monitoring)
            for key, value in profiles.items()
            if value.monitoring is not None
        }

    @asynccontextmanager
    async def sampling(self, transport: httpx.AsyncBaseTransport | None = None):
        tasks = (
            []
            if self.offline
            else [asyncio.create_task(p.run(transport)) for p in self.pollers.values()]
        )
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def report(self, key: str, stamp: str) -> dict[str, Any]:
        poller = self.pollers.get(key)
        if not poller:
            return unavailable(None, "not_configured")
        if self.offline:
            return unavailable(poller.config.adapter, "offline_fixture")
        return poller.report(stamp)


@dataclass
class Activity:
    """Volatile progress only. The durable receipt remains the sole authority on grades."""

    phase: str = "dispatch"
    last_activity_at: str = field(default_factory=now)
    last_activity_source: str = "dispatch"
    started: float | None = None
    pending: int = 0
    completed: int = 0
    tokens: int = 0
    missing_usage: bool = False
    timeout: int | float | None = None
    remote: dict[str, Any] | None = None

    def mark(self, phase: str | None = None, source: str = "runner") -> None:
        if phase:
            self.phase = phase
        self.last_activity_at = now()
        self.last_activity_source = source

    def start(self, timeout: int | float | None) -> None:
        self.mark(source="client")
        self.pending += 1
        self.timeout = timeout
        if self.started is None:
            self.started = time.monotonic()

    def end(self, tokens: int | None) -> None:
        self.mark(source="client")
        self.pending -= 1
        self.completed += 1
        if tokens is None or tokens > 2**63 - 1:
            self.missing_usage = True
        else:
            self.tokens += tokens

    def report(self) -> dict[str, Any]:
        if self.remote is not None:
            return self.remote.copy()
        span = None if self.started is None else time.monotonic() - self.started
        missing: dict[str, str] = {"context_utilization_fraction": "unobserved"}
        rate = None
        if self.missing_usage:
            missing["output_tokens_per_second"] = "incomplete_usage"
        elif not self.completed or not span or span <= 0:
            missing["output_tokens_per_second"] = "no_completed_requests"
        elif math.isfinite(self.tokens / span):
            rate = self.tokens / span
        else:
            missing["output_tokens_per_second"] = "invalid_usage"
        return {
            "phase": "inference" if self.pending else self.phase,
            "last_activity_at": self.last_activity_at,
            "last_activity_source": self.last_activity_source,
            "request_timeout_seconds": self.timeout,
            "client": {
                "source": "client",
                "scope": "attempt",
                "sampled_at": now(),
                "window_seconds": span,
                "units": UNITS,
                "active_requests": self.pending,
                "completed_requests": self.completed,
                "output_tokens_per_second": rate,
                "context_utilization_fraction": None,
                "unavailable": missing,
            },
        }
