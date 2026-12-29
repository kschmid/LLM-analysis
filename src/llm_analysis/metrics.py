"""Metric names, units and direction are part of the public policy contract."""

from dataclasses import dataclass
from typing import Literal

Direction = Literal["higher", "lower"]
Family = Literal["numerical", "functional", "capacity", "performance", "benchmark"]


@dataclass(frozen=True)
class Metric:
    family: Family
    unit: str
    direction: Direction | None = None
    calibrated: bool = False

    @property
    def direct(self) -> bool:
        return self.direction is None


METRICS = {
    "first_choice_mismatch_rate": Metric("numerical", "fraction"),
    "mean_estimated_kl": Metric("numerical", "nats", calibrated=True),
    "max_abs_logprob_change": Metric("numerical", "nats", calibrated=True),
    "max_abs_margin_change": Metric("numerical", "nats", calibrated=True),
    "deterministic_mismatch_rate": Metric("functional", "fraction"),
    "tool_name_mismatch_rate": Metric("functional", "fraction"),
    "argument_mismatch_rate": Metric("functional", "fraction"),
    "functional_accuracy": Metric("functional", "fraction", "higher"),
    "valid_tool_call_rate": Metric("functional", "fraction", "higher"),
    "valid_json_rate": Metric("functional", "fraction", "higher"),
    "vision_accuracy": Metric("functional", "fraction", "higher"),
    "retrieval_accuracy": Metric("capacity", "fraction", "higher"),
    "verified_capacity": Metric("capacity", "fraction", "higher"),
    "prefill_tokens_per_second": Metric("performance", "tokens/s", "higher"),
    "decode_tokens_per_second": Metric("performance", "tokens/s", "higher"),
    "aggregate_tokens_per_second": Metric("performance", "tokens/s", "higher"),
    "tokens_per_second_per_gpu": Metric("performance", "tokens/s/GPU", "higher"),
    "client_latency_ms": Metric("performance", "ms", "lower"),
    "client_p95_latency_ms": Metric("performance", "ms", "lower"),
    "client_ttft_ms": Metric("performance", "ms", "lower"),
    "vision_latency_ms": Metric("performance", "ms", "lower"),
    "lookup_latency_ms": Metric("performance", "ms", "lower"),
    "benchmark_accuracy": Metric("benchmark", "fraction", "higher"),
    "benchmark_score": Metric("benchmark", "native", "higher"),
    "cost_per_solved": Metric("benchmark", "currency/solution", "lower"),
}


def metrics(family: Family) -> list[str]:
    return [name for name, options in METRICS.items() if options.family == family]
