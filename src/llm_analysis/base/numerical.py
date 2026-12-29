"""Frozen prefix schedules and validation of server-reported decode membership."""

import math
from typing import Any

from ..files import digest
from ..transport import Json, Reply
from .corpus import Codec, Corpus, Document, InsufficientSpace, fill
from .settings import MeasurementProfile


class MissingDistribution(ValueError):
    pass


def distribution(values: list[Json], k: int, codec: Codec | None = None) -> Json:
    """A top-k observation plus its remaining mass. Do not renormalize it to one."""
    if len(values) < k:
        raise MissingDistribution("insufficient_probability_depth")
    ids = set()
    top = []
    for item in values:
        token = item["id"]
        logp = item["logprob"]
        if (
            type(token) is not int
            or token < 0
            or token in ids
            or (codec is not None and not codec.valid_token(token))
            or type(logp) not in (int, float)
            or not math.isfinite(logp)
            or logp > 0
        ):
            raise MissingDistribution("invalid_distribution")
        ids.add(token)
        top.append({"id": token, "logprob": float(logp)})
    top.sort(key=lambda t: -t["logprob"])
    mass = math.fsum(math.exp(t["logprob"]) for t in top)
    if mass > 1.00001:
        raise MissingDistribution("impossible_probability_mass")
    return {
        "first": top[0]["id"],
        "top": top[:k],
        "residual": max(0.0, 1.0 - math.fsum(math.exp(t["logprob"]) for t in top[:k])),
    }


def alternatives(raw: list[Json], kind: str | None) -> list[Json]:
    """Check token byte identity even on readers without the original vocabulary."""
    try:
        logprobs = raw[0]["choices"][0]["logprobs"]
        if "content" in logprobs:
            source = logprobs["content"][0]["top_logprobs"]
        else:
            top = logprobs["top_logprobs"][0]
            source = (
                [{"token": t, "logprob": p} for t, p in top.items()]
                if isinstance(top, dict)
                else top
            )
        if not isinstance(source, list) or not source:
            raise MissingDistribution("token_probabilities_unavailable")
        for item in source:
            if "token_id" in item:
                if type(item["token_id"]) is not int:
                    raise MissingDistribution("invalid_token_id")
                continue
            word = item["token"]
            data = item.get("bytes")
            if data is not None:
                if (
                    not isinstance(data, list)
                    or not data
                    or any(type(b) is not int or not 0 <= b <= 255 for b in data)
                ):
                    raise MissingDistribution("invalid_token_bytes")
                if kind == "bytes" and len(data) == 1:
                    continue
                if bytes(data) != word.encode("utf-8"):
                    raise MissingDistribution("ambiguous_token_bytes")
            elif "\ufffd" in word:
                # A replacement glyph can stand for any one of many byte fragments.
                raise MissingDistribution("ambiguous_token_bytes")
        return source
    except MissingDistribution:
        raise
    except (TypeError, KeyError, IndexError, ValueError, AttributeError):
        raise MissingDistribution("token_probabilities_unavailable") from None


def _token_id(codec: Codec, item: Json) -> int:
    if "token_id" in item:
        return int(item["token_id"])
    word = item["token"]
    if (
        codec.options.tokenizer == "bytes"
        and item.get("bytes") is not None
        and len(item["bytes"]) == 1
    ):
        return int(item["bytes"][0])
    tokens = codec.encode(word)
    if len(tokens) != 1 or codec.decode(tokens) != word:
        raise MissingDistribution("ambiguous_token_id")
    return tokens[0]


def prefill(reply: Reply, codec: Codec, k: int) -> Json:
    """One position from a standard completion. Never claim verified decode here."""
    try:
        source = alternatives(reply.raw, codec.options.tokenizer)
        return distribution(
            [{"id": _token_id(codec, item), "logprob": item["logprob"]} for item in source],
            k,
            codec,
        )
    except MissingDistribution:
        raise
    except (TypeError, KeyError, IndexError, ValueError, InsufficientSpace, AttributeError):
        raise MissingDistribution("token_probabilities_unavailable") from None


def prefix(codec: Codec, doc: Document, n: int) -> list[int]:
    return fill(codec, doc, n)


def stream(
    codec: Codec,
    corpus: Corpus,
    profile: MeasurementProfile,
    logical: int,
    slot: int,
    length: int,
    steps: int,
) -> Json:
    doc = corpus.documents[logical % len(corpus.documents)]
    tag = "" if logical < len(corpus.documents) else f"Stream {logical}\n"
    tokens = fill(codec, doc, length, tag)
    continuation = codec.encode(doc.continuation)
    if not continuation:
        raise InsufficientSpace("empty_continuation")
    forced = (continuation * ((steps + len(continuation) - 1) // len(continuation)))[:steps]
    return {
        "stream": logical,
        "slot": slot,
        "document": doc.id,
        "prefix": tokens,
        "continuation": forced,
    }


def layout(
    codec: Codec, corpus: Corpus, profile: MeasurementProfile, slots: list[int], length: int
) -> list[Json]:
    # The last stream exits one step early. The survivor retains the same
    # continuation relative to its isolated control.
    cfg = profile.numerical
    if length <= max(slots):
        raise InsufficientSpace("insufficient_distinct_prefixes")
    requests = [
        stream(
            codec,
            corpus,
            profile,
            slot,
            slot,
            length - slot,
            cfg.steps - int(len(slots) > 1 and slot == slots[-1]),
        )
        for slot in slots
    ]
    if len({digest(s["prefix"]) for s in requests}) != len(slots):
        raise InsufficientSpace("duplicate_stream_prefix")
    return requests


def decode_samples(request: Json, reply: Reply, codec: Codec | None) -> list[Json]:
    """Accept only a complete trace for the requested physical slots and tokens."""
    streams = request["streams"]
    by_slot = {s["slot"]: s for s in streams}
    expected_steps = max(len(s["continuation"]) for s in streams)
    observations = []
    if reply.error:
        raise MissingDistribution(reply.error)
    try:
        steps = reply.raw[0]["steps"]
        if len(steps) != expected_steps:
            raise MissingDistribution("incomplete_decode_trace")
        for index, event in enumerate(steps):
            members = event["members"]
            expected = {s["slot"] for s in streams if index < len(s["continuation"])}
            if (
                event["path"] != "decode"
                or type(event["step"]) is not int
                or event["step"] != index
                or type(event["batch_id"]) is not str
                or not event["batch_id"]
                or not isinstance(members, list)
                or len(members) != len(expected)
                or any(
                    any(
                        type(m[field]) is not int or m[field] < 0
                        for field in ("slot", "prefix_tokens", "stream", "forced_token")
                    )
                    for m in members
                )
                or {m["slot"] for m in members} != expected
            ):
                raise MissingDistribution("unverified_batch_membership")
            peers = []
            for member in sorted(members, key=lambda m: m["slot"]):
                slot = member["slot"]
                item = by_slot[slot]
                context = item["prefix"] + item["continuation"][:index]
                key = digest(context)
                if (
                    member["stream"] != item["stream"]
                    or member["prefix_sha256"] != key
                    or member["prefix_tokens"] != len(context)
                    or member["forced_token"] != item["continuation"][index]
                    or not isinstance(member["cache_state"], str)
                    or not member["cache_state"]
                ):
                    raise MissingDistribution("unverified_decode_prefix")
                peers.append(
                    {
                        "slot": slot,
                        "stream": item["stream"],
                        "prefix_sha256": key,
                        "prefix_tokens": len(context),
                    }
                )
            for member in members:
                item = by_slot[member["slot"]]
                observations.append(
                    {
                        "path": "decode",
                        "batch_id": event["batch_id"],
                        "slot": item["slot"],
                        "stream": item["stream"],
                        "document": item["document"],
                        "initial_layout": sorted(by_slot),
                        "members": peers,
                        "step": index,
                        "prefix_sha256": member["prefix_sha256"],
                        "prefix_tokens": member["prefix_tokens"],
                        "cache_state": member["cache_state"],
                        "forced_token": member["forced_token"],
                        **distribution(member["top"], request["top_k"], codec),
                    }
                )
    except MissingDistribution:
        raise
    except (KeyError, ValueError, IndexError, TypeError, AttributeError, OverflowError):
        raise MissingDistribution("invalid_decode_trace") from None
    return observations


def trace_body(model: str, streams: list[Json], top_k: int, effort: str | None) -> Json:
    body: dict[str, Any] = {"model": model, "streams": streams, "top_k": top_k, "trace_version": 1}
    if effort:
        body["reasoning_effort"] = effort
    return body
