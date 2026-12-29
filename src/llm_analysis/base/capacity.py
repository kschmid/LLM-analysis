"""Bounded two-axis capacity discovery with a durable record of every decision."""

from collections.abc import Awaitable, Callable
from typing import Literal

from pydantic import Field

from ..config import INVALID_CAPACITY, Point, Schema, Text
from ..files import joined
from .settings import Search, supported

Verdict = Literal["confirmed", "capacity_failure", "transient", "inconclusive", "unsupported"]


class Finding(Schema):
    verdict: Verdict
    reason: Text
    evidence: str | None = None


class Decision(Schema):
    point: Point
    selection: str
    retry: int
    finding: Finding


class Discovery(Schema):
    declared: list[Point]
    decisions: list[Decision] = Field(default_factory=list)
    confirmed: list[Point] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)

    @property
    def maxima(self) -> list[Point]:
        if INVALID_CAPACITY.intersection(self.uncertainties):
            return []
        best: dict[int, Point] = {}
        for point in self.confirmed:
            if point.parallelism not in best or point.context > best[point.parallelism].context:
                best[point.parallelism] = point
        return [best[p] for p in sorted(best)]


Probe = Callable[[Point, str, int], Awaitable[Finding]]
Save = Callable[[Discovery], None]


def _ignore(_: Discovery) -> None:
    pass


async def discover(
    points: list[Point],
    search: Search,
    probe: Probe,
    *,
    minimum_context: int = 1,
    save: Save = _ignore,
) -> Discovery:
    """Test the declared boundaries, then bracket only demonstrated failures."""
    data = Discovery(declared=points)
    found: dict[tuple[int, int], Verdict] = {}
    stopped = False

    async def uncertainty(text: str) -> None:
        if text not in data.uncertainties:
            data.uncertainties.append(text)
        await joined(save, data)

    async def check(p: int, c: int, reason: str) -> Verdict:
        nonlocal stopped
        if (p, c) in found:
            return found[p, c]
        if stopped:
            return "inconclusive"
        if c < minimum_context or c > supported(points, p) or p < 1:
            await uncertainty(f"outside_budget/{p}/{c}")
            return "unsupported"
        point = Point(parallelism=p, context=c)
        for retry in range(search.retries + 1):
            if len(data.decisions) >= search.max_probes:
                stopped = True
                await uncertainty("probe_budget_exhausted")
                return "inconclusive"
            outcome = await probe(point, reason, retry)
            data.decisions.append(
                Decision(point=point, selection=reason, retry=retry, finding=outcome)
            )
            await joined(save, data)
            if outcome.verdict != "transient":
                break
        result = outcome.verdict
        if result == "confirmed":
            data.confirmed.append(point)
        if result not in ("confirmed", "capacity_failure"):
            await uncertainty(f"{result}/{p}/{c}/{outcome.reason}")
        else:
            for (prev_p, prev_c), verdict in found.items():
                if (
                    result == "confirmed"
                    and verdict == "capacity_failure"
                    and prev_p <= p
                    and prev_c <= c
                ) or (
                    result == "capacity_failure"
                    and verdict == "confirmed"
                    and prev_p >= p
                    and prev_c >= c
                ):
                    stopped = True
                    await uncertainty("non_monotonic")
        found[p, c] = result
        await joined(save, data)
        return result

    async def refine(axis: Literal["context", "parallelism"], bound: Point) -> None:
        is_context = axis == "context"
        maximum = bound.context if is_context else bound.parallelism
        minimum = minimum_context if is_context else 1
        resolution = search.resolution if is_context else 1
        if maximum <= minimum:
            return

        async def sample(v: int, why: str) -> Verdict:
            p, c = (bound.parallelism, v) if is_context else (v, bound.context)
            return await check(p, c, axis + "_" + why)

        high = maximum
        n = min(maximum, max(minimum, search.start_context if is_context else 1))
        answer = await sample(n, "start")
        while answer == "capacity_failure" and n > minimum:
            high = n
            n = max(minimum, n // 2)
            answer = await sample(n, "step_down")
        if answer != "confirmed":
            return
        low = n
        while low < high:
            n = min(high, low * 2)
            answer = await sample(n, "double")
            if answer == "capacity_failure":
                high = n
                break
            if answer != "confirmed":
                return
            low = n
        while high - low > resolution:
            mid = (low + high) // 2
            answer = await sample(mid, "bisect")
            if answer == "confirmed":
                low = mid
            elif answer == "capacity_failure":
                high = mid
            else:
                return

    failed = []
    await joined(save, data)
    for boundary in points:
        if await check(boundary.parallelism, boundary.context, "boundary") == "capacity_failure":
            failed.append(boundary)
    for boundary in failed:
        if stopped:
            break
        await refine("context", boundary)
        await refine("parallelism", boundary)
    await joined(save, data)
    return data
