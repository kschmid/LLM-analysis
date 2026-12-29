"""Interpret a recorded workload without conflating accuracy, capacity and speed."""

from typing import Literal

from pydantic import Field

from ..config import Count, Positive, Text, Versioned
from ..files import IntegrityError, Invalid, digest, loads
from ..transport import Json, Reply
from .capacity import Finding
from .corpus import Codec
from .numerical import MissingDistribution, decode_samples, prefill


class Case(Versioned):
    family: Literal["load", "capacity", "retrieval", "functional", "numerical", "performance"]
    scenario: Text
    context: Count = 0
    input_tokens: Count | None = None
    reserved_output: Positive
    framing_tokens: Count = 0
    parallelism: Positive = 1
    selection: str | None = None
    warmup: bool = False
    retry: Count = 0
    layout: list[Count] = Field(default_factory=list)
    repetition: Count = 0
    cache: Literal["cold", "warm"] | None = None
    records: list[list[Json]] = Field(default_factory=list)
    document: str | None = None
    probability_depth: Positive | None = None

    def key(self) -> Json:
        """Boundary and standalone retrieval can represent exactly the same work."""
        fields = self.model_dump(exclude={"selection", "retry", "records"})
        if self.scenario == "retrieval":
            fields["family"] = "retrieval"
        return fields


def _changed_budget(reply: Reply, case: Case) -> bool:
    for trace in (reply.trace, reply.trace.get("residency", {})):
        if not isinstance(trace, dict) or trace.get("truncated"):
            return True
        value = trace.get("reserved_output", case.reserved_output)
        if type(value) is not int or value != case.reserved_output:
            return True
    return reply.generated_tokens is not None and reply.generated_tokens > case.reserved_output


def residency(case: Case, answers: list[Reply], group: str) -> Finding:
    expected = case.input_tokens
    if expected is None:
        return Finding(verdict="inconclusive", reason="unknown_input_length")
    lengths = [r.prompt_tokens for r in answers]
    if any(n is None for n in lengths):
        return Finding(verdict="inconclusive", reason="input_usage_missing")
    if any(n != expected + case.framing_tokens for n in lengths):
        return Finding(verdict="inconclusive", reason="input_truncated_or_framing_mismatch")
    if any(r.trace.get("truncated") for r in answers):
        return Finding(verdict="inconclusive", reason="server_truncated")
    if any(_changed_budget(r, case) for r in answers):
        return Finding(verdict="inconclusive", reason="output_reservation_changed")
    if case.family == "capacity" and any(
        r.generated_tokens != case.reserved_output
        and r.trace.get("reserved_output") != case.reserved_output
        and r.trace.get("residency", {}).get("reserved_output") != case.reserved_output
        for r in answers
    ):
        return Finding(verdict="inconclusive", reason="output_reservation_unverified")
    if case.parallelism > 1:
        slots = []
        events = []
        for i, answer in enumerate(answers):
            trace = answer.trace.get("residency")
            if (
                not isinstance(trace, dict)
                or trace.get("group") != group
                or type(trace.get("stream")) is not int
                or trace.get("stream") != i
            ):
                return Finding(verdict="inconclusive", reason="concurrent_residency_unverified")
            if (
                trace.get("resident_streams") != list(range(case.parallelism))
                or any(type(n) is not int for n in trace["resident_streams"])
                or type(trace.get("slot")) is not int
                or trace["slot"] < 0
                or type(trace.get("event_id")) is not str
                or not trace.get("event_id")
                or trace.get("reserved_output") != case.reserved_output
            ):
                return Finding(verdict="inconclusive", reason="residency_event_incomplete")
            slots.append(trace["slot"])
            events.append(trace["event_id"])
        if len(set(slots)) != case.parallelism or any(e != events[0] for e in events):
            return Finding(verdict="inconclusive", reason="queued_or_serialized")
    return Finding(verdict="confirmed", reason="accepted_length_and_concurrency")


def check_records(case: Case, answers: list[Reply]) -> list[Json]:
    data = []
    for i, (queries, response) in enumerate(zip(case.records, answers, strict=True)):
        codes = []
        try:
            candidate = loads(response.text)
            if isinstance(candidate, list):
                codes = candidate
        except Invalid:
            pass
        for index, record in enumerate(queries):
            actual = codes[index] if index < len(codes) else None
            data.append(
                {
                    **record,
                    "stream": i,
                    "answer": actual,
                    "correct": actual == record["expected"] if not response.error else None,
                }
            )
    return data


def client_overlap(p: int, info: Json) -> str | None:
    """A positive intersection is necessary for submitted concurrency above one.

    Older archives have only total wall time. If even the two shortest durations
    sum to more than the wall time, all intervals intersect. Never infer GPU
    co-residency or physical batch membership from client-side intervals.
    """
    if info.get("submitted_streams") != p or any(
        len(info[k]) != p
        for k in ("per_stream", "latency_ms", "actual_output_tokens", "cached_tokens")
    ):
        raise IntegrityError("Incomplete performance group")
    if p == 1:
        return "single_request"
    if intervals := info.get("client_intervals_seconds"):
        if len(intervals) != p or any(
            a < 0 or b < a or b > info["wall_seconds"] + 1e-8 for a, b in intervals
        ):
            raise IntegrityError("Invalid request interval")
        if min(b for _, b in intervals) > max(a for a, _ in intervals):
            return "captured_overlap"
        return None
    if sum(sorted(info["latency_ms"])[:2]) > 1000 * info["wall_seconds"]:
        return "overlap_proven_by_durations"
    return None


def _performance(case: Case, answers: list[Reply], wall: float) -> Json:
    metrics: Json = {
        "wall_seconds": wall,
        "actual_output_tokens": [r.generated_tokens for r in answers],
    }
    intervals = [
        [r.batch_offset_seconds, r.batch_offset_seconds + r.latency_seconds]
        for r in answers
        if r.batch_offset_seconds is not None
    ]
    if intervals and len(intervals) == len(answers):
        metrics["client_intervals_seconds"] = intervals
        # The interval intersection proves simultaneous client requests only.
        metrics["client_overlap_seconds"] = max(
            0.0, min(end for _, end in intervals) - max(start for start, _ in intervals)
        )
    complete = all(r.generated_tokens is not None for r in answers)
    if complete and wall > 0:
        metrics["aggregate_tokens_per_second"] = (
            sum(r.generated_tokens or 0 for r in answers) / wall
        )
    for name in ("prefill_tokens_per_second", "decode_tokens_per_second", "ttft_seconds"):
        values = [getattr(a, name) for a in answers]
        metrics[name] = sum(values) / len(values) if all(v is not None for v in values) else None
    metrics["latency_ms"] = [1000 * r.latency_seconds for r in answers]
    delays = sorted(metrics["latency_ms"])
    metrics["latency_percentiles_ms"] = {
        str(q): delays[(q * len(delays) + 99) // 100 - 1] for q in (50, 95, 99)
    }
    metrics["per_stream"] = [
        {
            "prompt_tokens": r.prompt_tokens,
            "generated_tokens": r.generated_tokens,
            "ttft_seconds": r.ttft_seconds,
            "prefill_tokens_per_second": r.prefill_tokens_per_second,
            "decode_tokens_per_second": r.decode_tokens_per_second,
        }
        for r in answers
    ]
    metrics["cached_tokens"] = [r.cached_tokens for r in answers]
    if case.scenario in ("vision", "mixed_vision"):
        image_count = 1 if case.scenario == "mixed_vision" else len(answers)
        metrics["vision_stream_latency_ms"] = metrics["latency_ms"][:image_count]
        if image_count == 1:
            metrics["vision_latency_ms"] = metrics["vision_stream_latency_ms"][0]
    if case.scenario == "lookup":
        metrics["lookup_latency_ms"] = wall * 1000
    metrics["cache_verified"] = (
        all(r.cached_tokens == 0 for r in answers)
        if case.cache == "cold"
        else all(
            r.cached_tokens
            and r.cached_tokens > 0
            and (r.prompt_tokens is None or r.cached_tokens <= r.prompt_tokens)
            for r in answers
        )
        if case.cache == "warm"
        else None
    )
    if case.layout and case.layout != list(range(case.parallelism)):
        metrics["layout_verified"] = (
            all(type(a.trace.get("slot")) is int for a in answers)
            and [a.trace.get("slot") for a in answers] == case.layout
        )
    return metrics


def assess(
    case: Case, bodies: list[Json], answers: list[Reply], wall: float, group: str, codec: Codec
) -> tuple[Finding, Json]:
    details: Json = {}
    if case.records:
        details["retrieval"] = check_records(case, answers)
        scored = [q["correct"] for q in details["retrieval"] if q["correct"] is not None]
        if len(scored) == len(details["retrieval"]) and scored:
            details["retrieval_accuracy"] = sum(scored) / len(scored)
    errors = {r.error for r in answers if r.error}
    if errors:
        if errors == {"capacity_failure"}:
            return Finding(
                verdict="capacity_failure", reason="explicit_capacity_rejection"
            ), details
        if errors == {"transient"}:
            return Finding(verdict="transient", reason="transport_or_overload"), details
        return Finding(verdict="inconclusive", reason=sorted(errors)[0]), details
    if case.family in ("capacity", "retrieval"):
        if (
            len(
                {
                    digest({k: v for k, v in b.items() if k in ("messages", "prompt")})
                    for b in bodies
                }
            )
            != case.parallelism
        ):
            return Finding(verdict="inconclusive", reason="duplicate_stream_input"), details
        return residency(case, answers, group), details
    if case.family == "numerical":
        try:
            if case.scenario == "decode":
                details["distributions"] = decode_samples(bodies[0], answers[0], codec)
            else:
                finding = residency(case, answers, group)
                if finding.verdict != "confirmed":
                    return finding, details
                details["distributions"] = [
                    {
                        "path": "prefill",
                        "step": 0,
                        "slot": None,
                        "stream": 0,
                        "prefix_tokens": case.input_tokens,
                        "prefix_sha256": digest(bodies[0].get("prompt", bodies[0].get("messages"))),
                        "document": case.document,
                        **prefill(answers[0], codec, case.probability_depth or 1),
                    }
                ]
        except MissingDistribution as exc:
            return Finding(verdict="inconclusive", reason=str(exc)), details
    elif case.family == "performance":
        details.update(_performance(case, answers, wall))
        details["submitted_streams"] = case.parallelism
        details["verified_residency"] = 1 if case.parallelism == 1 else None
        if any(_changed_budget(r, case) for r in answers):
            return Finding(verdict="inconclusive", reason="performance_budget_changed"), details
        if case.scenario in ("code", "prose") and any(
            r.generated_tokens != case.reserved_output for r in answers
        ):
            return Finding(verdict="inconclusive", reason="insufficient_sustained_output"), details
        if case.input_tokens is not None and any(
            r.prompt_tokens != case.input_tokens + case.framing_tokens for r in answers
        ):
            return Finding(verdict="inconclusive", reason="performance_length_unverified"), details
        if details.get("layout_verified") is False:
            return Finding(verdict="inconclusive", reason="performance_layout_unverified"), details
        if details.get("cache_verified") is False:
            return Finding(verdict="inconclusive", reason="cache_state_unverified"), details
        if not client_overlap(case.parallelism, details):
            return Finding(
                verdict="inconclusive", reason="concurrent_client_load_unverified"
            ), details
    else:
        first = answers[0]
        if _changed_budget(first, case):
            return Finding(verdict="inconclusive", reason="functional_budget_changed"), details
        details["answer"] = {
            "text": first.text,
            "tool_calls": first.tool_calls,
            "finish": first.finish,
        }
        details["ttft_seconds"] = first.ttft_seconds
        details["latency_ms"] = first.latency_seconds * 1000
        if case.scenario == "tools":
            matched = len(first.tool_calls) == 1 and first.tool_calls[0]["name"] == "check_locker"
            details["tool_name_matches"] = matched
            try:
                args = loads(first.tool_calls[0]["arguments"]) if matched else None
            except Invalid:
                args = None
            details["valid_tool_call"] = bool(
                isinstance(args, dict)
                and set(args) == {"locker", "hall"}
                and all(isinstance(value, str) for value in args.values())
            )
            details["expected_arguments"] = args == {"locker": "B7", "hall": "north"}
        if case.scenario == "structured":
            try:
                details["valid_json_object"] = isinstance(loads(first.text), dict)
            except Invalid:
                details["valid_json_object"] = False
        if not first.text and not first.tool_calls:
            return Finding(verdict="inconclusive", reason="empty_response"), details
    return Finding(verdict="confirmed", reason="observation_recorded"), details
