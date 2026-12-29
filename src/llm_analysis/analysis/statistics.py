"""Descriptive uncertainty across independent repetitions of the same selection."""

import math
import statistics
from functools import lru_cache

from ..config import Count, Schema, Text
from ..protocols import Report


class Statistics(Schema):
    n: Count
    included: list[str]
    excluded: dict[str, str]
    mean: float | None
    sample_standard_deviation: float | None
    confidence_interval: list[float] | None
    confidence_level: float
    interval_method: Text
    unavailable: dict[str, str]
    warnings: list[str]


def cosine_area(theta: float, exponent: int) -> float:
    """Integrate cos(x)**exponent from zero to theta by parts."""
    odd = exponent % 2
    sine, cosine = math.sin(theta), math.cos(theta)
    area = sine if odd else theta
    endpoint = sine * (cosine ** (1 + odd))
    for k in range(2 + odd, exponent + 1, 2):
        area = (endpoint + (k - 1) * area) / k
        endpoint *= cosine * cosine
    return area


@lru_cache(maxsize=256)
def critical_t(df: int, level: float) -> float:
    """Two-sided Student interval. t = sqrt(df) tan(theta) cancels the scale.

    After substitution the density on the angle is proportional to
    cos(theta)**(df-1). The positive half is enough by symmetry.
    """
    if not 0 < level < 1 or df < 1:
        raise ValueError("Invalid confidence level or degrees of freedom")
    if df == 1:
        return math.tan(level * math.pi / 2)
    if df == 2:
        return level * math.sqrt(2 / (1 - level**2))
    low, high = 0.0, math.pi / 2
    target = level * cosine_area(high, df - 1)
    for _ in range(64):
        middle = (low + high) / 2
        if cosine_area(middle, df - 1) < target:
            low = middle
        else:
            high = middle
    return math.sqrt(df) * math.tan((low + high) / 2)


def describe(
    repetitions: dict[str, float], excluded: dict[str, str], settings: Report, warnings: list[str]
) -> Statistics:
    """The native score remains separate, regardless of optional display statistics."""
    values = list(repetitions.values())
    n = len(values)
    available = set(settings.repetition_statistics)
    level = settings.confidence_level
    center = statistics.mean(values) if n else None
    std = statistics.stdev(values) if n >= 2 else None
    interval = None
    if "confidence_interval" in available and center is not None and std is not None:
        half = critical_t(n - 1, level) * std / math.sqrt(n)
        interval = [center - half, center + half]
    return Statistics(
        n=n,
        included=list(repetitions),
        excluded=excluded,
        mean=center if "mean" in available else None,
        sample_standard_deviation=std if "sample_standard_deviation" in available else None,
        confidence_interval=interval,
        confidence_level=level,
        interval_method=settings.interval_method,
        unavailable={
            measure: "no_eligible_scores" if not n else "requires_multiple_repetitions"
            for measure in sorted(available)
            if n < 1 or (measure != "mean" and n < 2)
        },
        warnings=warnings,
    )
