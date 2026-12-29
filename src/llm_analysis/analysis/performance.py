"""Client overlap and timing boundaries for uninstrumented performance runs."""

from ..files import IntegrityError
from ..metrics import metrics
from .groups import Groups, Sample
from .model import Json
from .probes import Probe

PREFILL = "prefill_tokens_per_second"
DECODE = "decode_tokens_per_second"
AGGREGATE = "aggregate_tokens_per_second"
GPU = "tokens_per_second_per_gpu"
LATENCY = "client_latency_ms"
P95 = "client_p95_latency_ms"
FIRST = "client_ttft_ms"
VISION = "vision_latency_ms"
LOOKUP = "lookup_latency_ms"


def names(probe: Probe) -> list[str]:
    scene = probe.case.scenario
    return [
        n
        for n in metrics("performance")
        if (n != VISION or scene in ("vision", "mixed_vision", "performance", "sweep"))
        and (n != LOOKUP or scene in ("lookup", "performance", "sweep"))
    ]


def overlap(probe: Probe) -> str | None:
    """A positive intersection is necessary for submitted concurrency above one.

    Older archives have only total wall time. If even the two shortest durations
    sum to more than the wall time, all intervals intersect. Never infer GPU
    co-residency or physical batch membership from client-side intervals.
    """
    p = probe.case.parallelism
    info = probe.details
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


def timing(probe: Probe) -> Json:
    fields = (
        "wall_seconds",
        "latency_ms",
        "latency_percentiles_ms",
        "per_stream",
        "cached_tokens",
        "actual_output_tokens",
        "gpu_count",
        "submitted_streams",
        "layout_verified",
        "verified_residency",
        "client_overlap_seconds",
        "client_intervals_seconds",
        "retrieval_accuracy",
    )
    return {
        **{k: probe.details.get(k) for k in fields},
        "overlap": overlap(probe),
        "decode_source": list(probe.decode_sources),
    }


def milli(s: float | None) -> float | None:
    return None if s is None else s * 1000


STREAM_METRICS = [PREFILL, DECODE, LATENCY, FIRST]


def image(probe: Probe, i: int) -> bool:
    return probe.case.scenario == "vision" or (probe.case.scenario == "mixed_vision" and i == 0)


def coordinates(probe: Probe, i: int) -> Json:
    return {**probe.scope, "stream": i, "requested_slot": probe.case.layout[i]}


def units(probe: Probe) -> list[tuple[Json, list[str]]]:
    if len(probe.case.layout) != probe.case.parallelism:
        raise IntegrityError("Incomplete performance layout")
    aggregate = [n for n in names(probe) if n not in STREAM_METRICS and n not in (P95, VISION)]
    items = [(probe.scope, aggregate)]
    for i in range(probe.case.parallelism):
        streams = [*STREAM_METRICS, VISION] if image(probe, i) else STREAM_METRICS
        items.extend([(coordinates(probe, i), streams), (probe.scope, [P95])])
    return items


def compare(groups: Groups, left: Probe, right: Probe) -> None:
    evidence = [left.evidence, right.evidence]
    a, b = left.details, right.details
    detail: Json = {
        "baseline": timing(left),
        "candidate": timing(right),
        "request_sha256": left.inputs,
    }

    def skip(reason: str, side: str = "baseline", incompatible: bool = False) -> None:
        for index, (point, missing) in enumerate(units(left)):
            groups.gap(
                point,
                missing,
                reason,
                evidence,
                incompatible=incompatible,
                side="both" if incompatible else "candidate" if side == "candidate" else "baseline",
                detail=detail if index == 0 else {"request_sha256": left.inputs},
            )

    for side in ("baseline", "candidate"):
        if not detail[side]["overlap"]:
            skip("concurrent_client_load_unverified", side)
            return
    if any(item.get("cache_verified") is not True for item in (a, b)):
        skip("cache_state_unverified")
        return
    case = left.case
    layout = case.layout
    if layout != list(range(case.parallelism)) and any(
        item.get("layout_verified") is not True for item in (a, b)
    ):
        skip("slot_unverified")
        return
    # A peer's prompt or output size changes the load seen by all streams.
    # Preserve prefill when only output lengths changed on a single stream.
    if a["cached_tokens"] != b["cached_tokens"]:
        skip("different_cached_lengths", incompatible=True)
        return
    lens = [
        [x[k] for x in d["per_stream"]]
        for k in ("prompt_tokens", "generated_tokens")
        for d in (a, b)
    ]
    prompt_changed = lens[0] != lens[1]
    output_changed = lens[2] != lens[3]
    if prompt_changed or any(n is None for v in lens[:2] for n in v):
        skip(
            "different_prompt_lengths" if prompt_changed else "prompt_lengths_unknown",
            incompatible=prompt_changed,
        )
        return
    output_unknown = any(n is None for v in lens[2:] for n in v)
    output_gap = Sample.gap(
        "different_generated_lengths" if output_changed else "generated_lengths_unknown",
        output_changed,
    )
    if case.parallelism > 1 and (output_changed or output_unknown):
        skip(output_gap.reason or "generated_lengths_unknown", incompatible=output_changed)
        return
    group = {
        k: Sample.paired(a.get(k), b.get(k), "client_group_wall_time") for k in (AGGREGATE, GPU)
    }
    if left.tokenizer != right.tokenizer:
        group = {k: Sample.gap("tokenizer_mismatch", True) for k in group}
    if case.scenario == "lookup":
        group[LOOKUP] = Sample.paired(a.get(LOOKUP), b.get(LOOKUP), "client_group_wall_time")
    if output_changed or output_unknown:
        group = {name: output_gap for name in group}
    groups.add(left.scope, group, evidence, detail)
    for i in range(case.parallelism):
        # Contiguous layouts with no slot trace are ordered client streams.
        # Irregular layouts require explicit slot placement.
        point = coordinates(left, i)
        currents = {k["per_stream"][i]["prompt_tokens"] for k in (a, b)}
        x, y = a["per_stream"][i], b["per_stream"][i]
        decode = Sample.paired(x[DECODE], y[DECODE], left.decode_sources[i])
        if left.decode_sources[i] != right.decode_sources[i] and not decode.missing:
            decode = Sample.gap("different_decode_clock", True)
        prefill = Sample.paired(x[PREFILL], y[PREFILL], "server")
        if len(currents) > 1 or None in currents:
            prefill = Sample.gap("prefill_work_unverified", len(currents) > 1)
        if left.tokenizer != right.tokenizer:
            decode = prefill = Sample.gap("tokenizer_mismatch", True)
        values = {
            PREFILL: prefill,
            DECODE: decode,
            LATENCY: Sample.paired(a["latency_ms"][i], b["latency_ms"][i], "client"),
            FIRST: Sample.paired(
                milli(x["ttft_seconds"]), milli(y["ttft_seconds"]), "client_stream"
            ),
        }
        p95 = Sample.paired(a["latency_ms"][i], b["latency_ms"][i], "nearest_rank_p95")
        if output_changed or output_unknown:
            values[DECODE] = values[LATENCY] = p95 = output_gap
        if image(left, i):
            values[VISION] = values[LATENCY]
        groups.add(point, values, evidence, {"request_sha256": left.inputs, "stream": i})
        groups.add(left.scope, {P95: p95}, evidence, {"stream": i})
