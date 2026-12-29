"""Asynchronous OpenAI-compatible requests and a small opt-in instrumentation protocol."""

import asyncio
import math
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import httpx

from .config import EndpointProfile, Generation, Interface
from .files import Invalid, canonical, loads, now
from .monitoring import Activity

Json = dict[str, Any]


def authorization(profile: EndpointProfile) -> str | None:
    credentials = profile.endpoint
    if credentials.api_key:
        return credentials.api_key.get_secret_value()
    env = credentials.credential_env
    if env and not os.getenv(env):
        raise Invalid("Missing endpoint credential environment variable")
    return os.environ.get(env) if env else None


def number(value: Any) -> float | None:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


@dataclass
class Reply:
    status: int = 0
    observed_at: str = field(default_factory=now)
    error: str | None = None
    raw: list[Json] = field(default_factory=list)
    text: str = ""
    tool_calls: list[Json] = field(default_factory=list)
    finish: str | None = None
    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    cached_tokens: int | None = None
    ttft_seconds: float | None = None
    last_token_seconds: float | None = None
    latency_seconds: float = 0
    prefill_tokens_per_second: float | None = None
    decode_tokens_per_second: float | None = None
    trace: Json = field(default_factory=dict)
    fingerprint: str | None = None
    batch_offset_seconds: float | None = None

    def add(self, data: Json, elapsed: float, *, streaming: bool) -> None:
        self.raw.append(data)
        if "error" in data:
            self.failure(data)
            return
        if data.get("system_fingerprint"):
            self.fingerprint = data["system_fingerprint"]
        if data.get("llm_analysis"):
            self.trace.update(data["llm_analysis"])
        usage = data.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        for value, key in (
            (usage.get("prompt_tokens"), "prompt_tokens"),
            (usage.get("completion_tokens"), "generated_tokens"),
            (cached, "cached_tokens"),
        ):
            if type(value) is int and value >= 0:
                setattr(self, key, value)
        timings = data.get("timings") or {}
        prompt_rate = number(timings.get("prompt_per_second"))
        decode_rate = number(timings.get("predicted_per_second"))
        if prompt_rate is not None:
            self.prefill_tokens_per_second = prompt_rate
        if decode_rate is not None:
            self.decode_tokens_per_second = decode_rate
        choices = data.get("choices") or []
        if not choices:
            return
        if len(choices) != 1:
            raise ValueError("one result per stream required")
        choice = choices[0]
        message = choice.get("message") or choice.get("delta") or {}
        text = message.get("content") or choice.get("text") or ""
        self.text += text
        calls = message.get("tool_calls") or []
        if streaming and (
            text or calls or message.get("reasoning_content") or message.get("reasoning")
        ):
            if self.ttft_seconds is None:
                self.ttft_seconds = elapsed
            self.last_token_seconds = elapsed
        for i, call in enumerate(calls):
            slot = call.get("index", i)
            if type(slot) is not int or not 0 <= slot <= len(self.tool_calls):
                raise ValueError("non-contiguous tool stream")
            if slot == len(self.tool_calls):
                self.tool_calls.append({"name": "", "arguments": ""})
            fields = call["function"]
            for key in ("name", "arguments"):
                value = fields.get(key)
                if not streaming and key == "arguments" and isinstance(value, dict):
                    value = canonical(value).decode()
                self.tool_calls[slot][key] += value or ""
        self.finish = choice.get("finish_reason") or self.finish

    def failure(self, data: Json) -> None:
        # Only explicit capacity evidence drives discovery. A 400, an overload
        # response or a deadline alone is insufficient.
        failure = data.get("error")
        reason = failure.get("code") or failure.get("type") if isinstance(failure, dict) else None
        if reason in (
            "context_length_exceeded",
            "context_window_exceeded",
            "exceed_context_size_error",
            "parallelism_exceeded",
            "insufficient_kv_capacity",
        ):
            self.error = "capacity_failure"
        elif self.status in (408, 429) or self.status >= 500:
            self.error = "transient"
        elif self.status in (401, 403):
            self.error = "authorization"
        else:
            self.error = (
                "unsupported" if self.status in (400, 404, 405, 422) else "unverified_error"
            )

    def finish_timing(self, elapsed: float) -> None:
        self.latency_seconds = elapsed
        if (
            self.decode_tokens_per_second is None
            and self.ttft_seconds is not None
            and self.last_token_seconds is not None
            and self.last_token_seconds > self.ttft_seconds
            and self.generated_tokens
            and self.generated_tokens > 1
        ):
            self.decode_tokens_per_second = (self.generated_tokens - 1) / (
                self.last_token_seconds - self.ttft_seconds
            )


def parameters(
    profile: EndpointProfile, generation: Generation, output: int, *, stream: bool = False
) -> Json:
    options = profile.interface or Interface()
    values: Json = {"model": profile.endpoint.model, options.output_field: output}
    if options.send_temperature and generation.temperature is not None:
        values["temperature"] = generation.temperature
    if options.send_seed and generation.seed is not None:
        values["seed"] = generation.seed
    if profile.supports_effort:
        if not generation.reasoning_effort:
            raise Invalid("No reasoning effort was resolved")
        values["reasoning_effort"] = generation.reasoning_effort
    if stream and options.stream:
        values.update(stream=True, stream_options={"include_usage": True})
    return values


def route(body: Json) -> str:
    if "streams" in body:
        return "analysis/decode"
    return "chat/completions" if "messages" in body else "completions"


class Connection:
    def __init__(
        self,
        profile: EndpointProfile,
        timeout: int | None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        activity: Activity | None = None,
    ):
        self.activity = activity
        self.profile = profile
        self.options = profile.interface or Interface()
        self.timeout = timeout
        self.count_error: str | None = None
        self._secret = authorization(profile)
        headers = {"Authorization": "Bearer " + self._secret} if self._secret else {}
        self.client = httpx.AsyncClient(
            base_url=profile.endpoint.base_url.rstrip("/") + "/",
            headers=headers,
            follow_redirects=False,
            trust_env=False,
            timeout=timeout,
            transport=transport,
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=64),
        )

    async def close(self) -> None:
        await self.client.aclose()

    def parse(self, raw: bytes) -> Json:
        data = loads(raw)
        if not isinstance(data, dict):
            raise Invalid("Expected JSON response object")

        if self._secret and self._echoed(data):
            raise Invalid("Endpoint echoed a credential")
        return data

    def _echoed(self, value: Any) -> bool:
        if isinstance(value, dict):
            return any(self._echoed(k) or self._echoed(v) for k, v in value.items())
        if isinstance(value, list):
            return any(self._echoed(v) for v in value)
        return isinstance(value, str) and bool(self._secret and self._secret in value)

    def _echoed_stream(self, reply: Reply) -> bool:
        # The provider may split a sensitive value across arbitrary chunk boundaries.
        if self._echoed([reply.text, reply.tool_calls, reply.trace]):
            return True
        parts: dict[str, list[str]] = {}

        def collect(value: Any) -> None:
            if isinstance(value, dict):
                for key, part in value.items():
                    if isinstance(part, str):
                        parts.setdefault(key, []).append(part)
                    else:
                        collect(part)
            elif isinstance(value, list):
                for child in value:
                    collect(child)

        collect(reply.raw)
        return any(self._echoed("".join(parts_for_key)) for parts_for_key in parts.values())

    def _guard_packet(self, data: Any, tails: dict[str, str], key: str = "") -> None:
        """Reject a credential split over SSE events before forwarding its last part."""
        if not self._secret:
            return
        if isinstance(data, dict):
            for name, part in data.items():
                self._guard_packet(part, tails, name)
        elif isinstance(data, list):
            for part in data:
                self._guard_packet(part, tails, key)
        elif isinstance(data, str):
            combined = tails.get(key, "") + data
            if self._secret in combined:
                raise Invalid("Endpoint echoed a credential")
            tails[key] = combined[-len(self._secret) :]

    async def count(self, body: Json) -> int | None:
        """Use a declared non-generating renderer. Do not infer formatted length from text."""
        self.count_error = None
        route = self.options.count_route
        if not route:
            return None
        payload = (
            body
            if route == "analysis/count"
            else {
                k: v
                for k, v in body.items()
                if k
                in (
                    "model",
                    "prompt",
                    "messages",
                    "tools",
                    "tool_choice",
                    "chat_template_kwargs",
                    "add_generation_prompt",
                    "documents",
                    "multimodal_inputs",
                    "response_format",
                    "reasoning_effort",
                )
            }
        )
        try:
            async with asyncio.timeout(self.timeout):
                reply = await self.client.post(route, json=payload)
            if reply.status_code != 200:
                self.count_error = (
                    "count_transport"
                    if reply.status_code in (408, 429) or reply.status_code >= 500
                    else "invalid_count_route"
                )
                return None
            data = self.parse(reply.content)
            length = data.get("prompt_tokens", data.get("count"))
            if type(length) is not int or length < 1:
                return None
            return length
        except (httpx.HTTPError, TimeoutError):
            self.count_error = "count_transport"
            return None
        except Invalid:
            return None

    async def send(
        self,
        payload: bytes,
        endpoint: str,
        *,
        group: str,
        index: int,
        size: int,
        trace: bool,
        stream_packet: Callable[[Json], Awaitable[None]] | None = None,
        batch_start: float | None = None,
        observe: Callable[[Reply], None] | None = None,
        outer_deadline: int | float | None = None,
    ) -> Reply:
        reply = Reply()
        headers = {"Content-Type": "application/json"}
        if trace and self.options.residency_trace:
            headers.update(
                {
                    "X-LLM-Analysis-Group": group,
                    "X-LLM-Analysis-Stream": str(index),
                    "X-LLM-Analysis-Size": str(size),
                }
            )
        start = time.perf_counter()
        if self.activity:
            self.activity.start(self.timeout if outer_deadline is None else outer_deadline)
        try:
            async with (
                asyncio.timeout(self.timeout),
                self.client.stream("POST", endpoint, content=payload, headers=headers) as response,
            ):
                reply.status = response.status_code
                if reply.status != 200:
                    raw = await response.aread()
                    try:
                        packet = self.parse(raw)
                    except Invalid:
                        packet = {}
                    reply.raw.append(packet)
                    reply.failure(packet)
                elif "text/event-stream" in response.headers.get("content-type", ""):
                    tails: dict[str, str] = {}
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        value = line[5:].strip()
                        if value == "[DONE]":
                            break
                        if value:
                            packet = self.parse(value.encode())
                            if self.activity:
                                self.activity.mark(source="client")
                            reply.add(packet, time.perf_counter() - start, streaming=True)
                            if stream_packet and not reply.error:
                                self._guard_packet(packet, tails)
                                await stream_packet(packet)
                else:
                    raw = await response.aread()
                    reply.add(self.parse(raw), time.perf_counter() - start, streaming=False)
                if not reply.error and endpoint != "analysis/decode" and not reply.finish:
                    reply.error = "incomplete_response"
        except (httpx.HTTPError, TimeoutError):
            reply.error = "transient"
        except (
            Invalid,
            KeyError,
            ValueError,
            TypeError,
            AttributeError,
            IndexError,
            OverflowError,
        ):
            reply.error = "malformed_response"
        finally:
            # Even cancellation by the relay's deadline must preserve the safe
            # prefix already delivered. Propagate cancellation after observation.
            if self._secret and self._echoed_stream(reply):
                reply = Reply(status=reply.status, error="sensitive_response_discarded")
            reply.finish_timing(time.perf_counter() - start)
            reply.batch_offset_seconds = start - batch_start if batch_start is not None else None
            if self.activity:
                self.activity.end(
                    reply.generated_tokens if reply.finish and not reply.error else None
                )
            if observe:
                observe(reply)
        return reply

    async def batch(
        self, payloads: list[bytes], endpoints: list[str], *, trace: bool
    ) -> tuple[str, list[Reply], float]:
        group = uuid4().hex
        start = time.perf_counter()
        tasks = []
        async with asyncio.TaskGroup() as jobs:
            for index, (payload, endpoint) in enumerate(zip(payloads, endpoints, strict=True)):
                tasks.append(
                    jobs.create_task(
                        self.send(
                            payload,
                            endpoint,
                            group=group,
                            index=index,
                            size=len(payloads),
                            trace=trace,
                            batch_start=start,
                        )
                    )
                )
        return group, [task.result() for task in tasks], time.perf_counter() - start
