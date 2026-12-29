"""Per-turn protocol enforcement between an isolated application and a single endpoint."""

import asyncio
import time
from pathlib import Path
from typing import Any

import h11
import httpx

from ..config import EndpointProfile, Generation, Interface
from ..deadlines import provenance
from ..execution import Work
from ..files import Invalid, canonical, loads, now, write_json
from ..generation import Consumption, RequestWindow
from ..transport import Connection, Reply, authorization
from . import loca
from .evalscope import MODEL
from .models import LIMIT_FIELDS, Manifest, check_model_options
from .streams import Peer, Server
from .termination import completion_fault


def requires_model(manifest: Manifest) -> bool:
    return not (manifest.recipe.harbor and manifest.recipe.harbor.agent == "oracle")


def compatible(
    profile: EndpointProfile,
    gen: Generation,
    manifest: Manifest,
    *,
    local_credentials: bool = True,
    task: str | None = None,
) -> None:
    if task is not None and task not in manifest.units:
        raise Invalid("Unknown selection for native execution")
    units = [manifest.units[task]] if task else list(manifest.units.values())
    if not requires_model(manifest):
        return
    if manifest.recipe.evalscope and manifest.recipe.evalscope.dataset == "loca_bench_256k":
        if gen.published_token_limits:
            raise Invalid("No generation cap applies to this LOCA revision")
        if not any(
            point.parallelism == 1 and point.context >= loca.CONTEXT for point in profile.points()
        ):
            raise Invalid("LOCA 256K requires a declared 262144-token single stream")
        if any(u.native.get("protocol") != loca.protocol(manifest.recipe) for u in units):
            raise Invalid("Unqualified LOCA policy")
    if (
        manifest.recipe.evalscope
        and manifest.recipe.evalscope.dataset in {"mmmu_pro", "measure_bench"}
        and profile.deployment
        and profile.deployment.serving_settings.get("vision") is False
    ):
        raise Invalid("Vision is disabled in this deployment")
    if local_credentials:
        authorization(profile)
    options = profile.interface or Interface()
    if not options.count_route and (not profile.omitted_output or gen.published_token_limits):
        raise Invalid("Declare a formatted count route or a verified uncapped omission policy")
    if gen.seed is not None and not options.send_seed:
        raise Invalid("This profile cannot send the requested seed")
    if gen.temperature is not None and not options.send_temperature:
        raise Invalid("This profile cannot send the requested temperature")
    if (
        manifest.recipe.evalscope
        and any(p.scope != "per_response" for p in gen.published_token_limits)
        and any(sum(map(len, u.samples.values())) != 1 for u in units)
    ):
        raise Invalid("A cumulative budget requires an unambiguous single native sample")


def routed(work: Work, payload: dict) -> dict:
    # Exclude application defaults from the token policy. Preserve the request's original
    # shape, including tool schemas, history, stop sequences and sampling parameters.
    options = work.profile.interface or Interface()
    if payload.get("model") not in (MODEL, "openai/" + MODEL) or payload.get("n", 1) != 1:
        raise Invalid("Unexpected model or response multiplicity")
    if payload.get("stream") and not options.stream:
        raise Invalid("Endpoint does not support requested streaming")
    if any(
        field in payload
        for field in ("extra_body", "reasoning", "extra_headers", "api_base", "api_key", "base_url")
    ):
        raise Invalid("Unexpected embedded request settings")
    for key, value in payload.items():
        if key in {
            "messages",
            "tools",
            "functions",
            "prompt",
            "response_format",
            "model",
            "reasoning_effort",
        }:
            continue
        if key.lower().replace("-", "_") not in LIMIT_FIELDS:
            check_model_options({key: value}, defaults=True)
    body = {
        k: v
        for k, v in payload.items()
        if k.lower().replace("-", "_") not in LIMIT_FIELDS | {"reasoning_effort"}
    }
    body["model"] = work.profile.endpoint.model
    if work.profile.supports_effort:
        body["reasoning_effort"] = work.job.generation.reasoning_effort
    for key in ("seed", "temperature", "top_p"):
        value = getattr(work.job.generation, key)
        if value is not None:
            body[key] = value
    if not options.send_temperature:
        body.pop("temperature", None)
    if not options.send_seed:
        body.pop("seed", None)
    if body.get("stream"):
        body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
    return body


class Relay:
    def __init__(
        self,
        work: Work,
        root: Path,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        episode: dict | None = None,
    ):
        self.work = work
        self.options = work.profile.interface or Interface()
        self.episode = loca.ToolBudget(episode) if episode is not None else None
        self.timeout = (
            loca.SECONDS
            if self.episode
            else (
                work.protocol.definition.request_timeout_seconds or work.job.timeouts.get("request")
            )
        )
        self.timeout_policy = provenance(work.protocol.definition, client=bool(self.episode))
        self.abort = asyncio.Event()
        # The outer clock includes formatting and counting. Duplicating it on
        # HTTP operations can race the deadline and mislabel it as an outage.
        self.client = Connection(work.profile, None, transport=transport, activity=work.activity)
        self.socket = Server(root / "model.sock", self.handle)
        self.consumed = Consumption()
        self.records: list[dict[str, Any]] = []
        self.turn = asyncio.Lock()
        self.faults: list[str] = []
        self.limit: RequestWindow | None = None

    async def handle(self, peer: Peer, request: h11.Request, raw: bytes) -> None:
        if request.method != b"POST" or request.target not in (
            b"/v1/chat/completions",
            b"/v1/completions",
        ):
            self.faults.append("unsupported_route")
            await peer.json(404, {"error": {"message": "Unsupported application route"}})
            return
        if self.turn.locked():
            self.faults.append("native_concurrency")
            await peer.json(409, {"error": {"message": "Unreserved intra-job parallelism"}})
            return
        async with self.turn:
            record: dict[str, Any] = {
                "at": now(),
                "call": len(self.records) + 1,
                "path": request.target.decode(),
            }
            start = time.perf_counter()
            deadline = asyncio.timeout(self.timeout)
            record["timeout_seconds"] = self.timeout
            if self.timeout is not None:
                record["timeout_policy"] = self.timeout_policy
                record["timeout_scope"] = "relay_request"
            try:
                if self.faults:
                    # The evidence gap is permanent for this trial. A retryable HTTP
                    # conflict can keep the client backing off without doing any work.
                    record.update(
                        relay_rejection="prior_request_failed",
                        client_status=422,
                        latency_seconds=0.0,
                        input_tokens=0,
                        output_tokens=0,
                        cached_tokens=0,
                    )
                    await peer.json(
                        422, {"error": {"message": "Trial request history is incomplete"}}
                    )
                    return
                payload = loads(raw)
                if not isinstance(payload, dict):
                    raise Invalid("Invalid model request")
                async with deadline:
                    await self.respond(peer, payload, record)
            except TimeoutError:
                if deadline.expired():
                    fault = self.timeout_policy["kind"] + "_request_deadline"
                    record["termination"] = fault
                    self.faults.append(fault)
                else:
                    self.faults.append("transient")
                if not peer.sent:
                    await peer.json(504, {"error": {"message": "Model request timed out"}})
            except (Invalid, TypeError, KeyError, ValueError):
                self.faults.append("protocol_error")
                if not peer.sent:
                    await peer.json(
                        400, {"error": {"message": "Request did not meet the locked protocol"}}
                    )
            except ConnectionError:
                if not record.get("relay_rejection"):
                    self.faults.append("client_disconnected")
            except asyncio.CancelledError:
                if not record.get("relay_rejection"):
                    self.faults.append("cancelled_request")
                raise
            finally:
                record.update(elapsed_seconds=time.perf_counter() - start, faults=list(self.faults))
                write_json(
                    self.work.native / "requests" / f"{record['call']:06}.json",
                    record,
                    replace=False,
                )
                if self.episode and (self.faults or self.limit):
                    self.abort.set()
                self.records.append(
                    {
                        k: v
                        for k, v in record.items()
                        if k not in ("response", "parameters", "incoming")
                    }
                )

    async def respond(self, peer: Peer, payload: dict, record: dict) -> None:
        work = self.work
        body = routed(work, payload)
        record["incoming"] = payload
        record["parameters"] = body
        record["reasoning_effort"] = work.job.generation.reasoning_effort
        record["effective_effort"] = body.get("reasoning_effort")
        record["omission_policy"] = work.profile.omitted_output
        if self.episode:
            if self.episode.overflow:
                # The wrapper could have completed a claim in the allowed prefix.
                # A new request proves it did not. Never expose a shortened batch to the model.
                self.faults.append("tool_budget_exhausted")
                await peer.json(409, {"error": {"message": "LOCA tool budget exhausted"}})
                return
            try:
                self.episode.request(payload)
            except Invalid:
                self.faults.append("incomplete_tool_environment")
                await peer.json(409, {"error": {"message": "Unverified LOCA tool environment"}})
                return
        window = None
        if self.options.count_route:
            formatted = await self.client.count(body)
            if formatted is None:
                self.faults.append(self.client.count_error or "count_unavailable")
                await peer.json(
                    502, {"error": {"message": "Could not establish formatted input length"}}
                )
                return
            window = work.request_window(formatted, self.consumed)
            record["window"] = window.model_dump()
            if not window.allowance:
                self.limit = window
                published = bool(
                    set(window.binding).intersection({"per_response", "task", "episode"})
                )
                record["termination"] = "published_limit" if published else "context"
                await peer.json(
                    400,
                    {
                        "error": {
                            "code": "context_length_exceeded",
                            "message": "No generation space remains",
                        }
                    },
                )
                return
            body[self.options.output_field] = window.allowance
        elif not work.profile.omitted_output or work.job.generation.published_token_limits:
            raise Invalid("Unknown omission behavior")
        route = record["path"].removeprefix("/v1/")

        async def emit(packet: dict) -> None:
            if not peer.sent:
                await peer.begin(200, "text/event-stream")
            await peer.data(b"data: " + canonical(packet) + b"\n\n")

        def observe(reply: Reply) -> None:
            record.update(
                response=reply.raw,
                status=reply.status,
                latency_seconds=reply.latency_seconds,
                ttft_seconds=reply.ttft_seconds,
                input_tokens=reply.prompt_tokens,
                output_tokens=reply.generated_tokens,
                cached_tokens=reply.cached_tokens,
                termination=reply.finish,
            )

        reply = await self.client.send(
            canonical(body),
            route,
            group=work.active.id,
            index=0,
            size=1,
            trace=False,
            observe=observe,
            outer_deadline=self.timeout,
            stream_packet=emit if body.get("stream") else None,
        )
        if reply.error:
            self.faults.append(reply.error)
            if not peer.sent:
                await peer.json(
                    reply.status if 400 <= reply.status < 600 else 502,
                    {"error": {"message": "Inference failed", "code": reply.error}},
                )
            else:
                await emit({"error": {"message": "Incomplete model response", "code": reply.error}})
                await peer.finish()
            return
        self.account(reply, window, record)
        if body.get("stream"):
            if not peer.sent:
                raise Invalid("Expected SSE response")
            await peer.data(b"data: [DONE]\n\n")
            await peer.finish()
        else:
            if len(reply.raw) != 1:
                raise Invalid("Unexpected response type")
            packet = reply.raw[0]
            if self.episode:
                forwarded = self.episode.deliver(packet, record)
                if forwarded is None:
                    self.faults.append("tool_budget_exhausted")
                    await peer.json(409, {"error": {"message": "LOCA tool budget exhausted"}})
                    return
                packet = forwarded
            await peer.json(200, packet)

    def account(self, reply: Reply, window: RequestWindow | None, record: dict) -> None:
        if reply.prompt_tokens is None or reply.generated_tokens is None:
            raise Invalid("A benchmark response requires verified usage")
        if window is None:
            window = self.work.request_window(reply.prompt_tokens, self.consumed)
            record["window"] = window.model_dump()
            record["count_source"] = "response_usage"
        else:
            record["count_source"] = self.options.count_route
        if (
            window.formatted_tokens != reply.prompt_tokens
            or reply.generated_tokens > window.allowance
            or not window.allowance
        ):
            self.faults.append("usage_mismatch")
        self.consumed = self.consumed.add(reply.generated_tokens)
        if reply.finish == "length":
            record["limit_sources"] = window.binding
        issue = completion_fault(
            reply.finish,
            reply.generated_tokens,
            window.allowance,
            episode=bool(self.episode),
            packets=reply.raw,
        )
        if issue:
            self.faults.append(issue)
