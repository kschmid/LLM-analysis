"""Versioned, public controls for one standard measurement protocol."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from ..config import Count, Name, Point, Positive, Schema, Versioned

BASE = "base-analysis"
VERSION = "1"
Category = Literal["load", "capacity", "retrieval", "functional", "numerical", "performance"]
Kind = Literal["prose", "code", "structured", "mathematics", "multilingual", "tools"]
KINDS: list[Kind] = ["prose", "code", "structured", "mathematics", "multilingual", "tools"]


class Search(Schema):
    start_context: Positive = 32768
    resolution: Positive = 1024
    retries: Count = 1
    max_probes: Positive = 96


class Retrieval(Schema):
    records: Positive = 5
    positions: list[Annotated[float, Field(gt=0, lt=1)]] | None = None

    @property
    def fractions(self) -> list[float]:
        return self.positions or [(2 * i + 1) / (2 * self.records) for i in range(self.records)]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.positions is not None and (
            len(self.positions) != self.records or sorted(set(self.positions)) != self.positions
        ):
            raise ValueError("supply one increasing distinct position per record")
        return self


class Numerical(Schema):
    offsets: list[int] = Field(default=[-1, 0, 1], min_length=1)
    top_k: Positive = 50
    steps: Annotated[int, Field(ge=2)] = 3
    concurrent: bool = True
    layouts: list[list[Count]] = Field(
        default=[[0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 2], [0, 1, 3]], min_length=1
    )
    # Empty selects the first and last shared length at each layout.
    concurrent_lengths: list[Positive] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if any(not slots or slots != sorted(set(slots)) for slots in self.layouts):
            raise ValueError("layouts require increasing unique slots")
        if len({tuple(x) for x in self.layouts}) != len(self.layouts):
            raise ValueError("duplicate layout")
        return self


class Performance(Schema):
    lengths: list[Positive] = Field(default_factory=list)
    outputs: Positive = 256
    repetitions: Positive = 1
    cache: list[Literal["cold", "warm"]] = Field(default=["cold", "warm"], min_length=1)
    irregular: bool = True
    mixed_vision: bool = True


class MeasurementProfile(Versioned):
    id: Name = "standard"
    categories: list[Category] = Field(
        default=["load", "capacity", "retrieval", "functional", "numerical"], min_length=1
    )
    seed: Count = 1907
    additional_documents: Count = 0
    classes: list[Kind] = Field(default=KINDS, min_length=1)
    minimum_length: Positive = 2048
    reserved_output: Positive = 128
    request_timeout_seconds: Positive = 3600
    search: Search = Field(default_factory=Search)
    retrieval: Retrieval = Field(default_factory=Retrieval)
    numerical: Numerical = Field(default_factory=Numerical)
    performance: Performance = Field(default_factory=Performance)
    vision: bool = True
    tools: bool = True
    structured_output: bool = True

    @model_validator(mode="after")
    def consistent(self) -> Self:
        for items in (self.categories, self.classes, self.performance.cache):
            if len(items) != len(set(items)):
                raise ValueError("duplicate category or setting")
        if self.performance.cache == ["warm", "cold"]:
            raise ValueError("cold must precede warm to preserve the starting cache state")
        if "capacity" in self.categories:
            later = [c for c in self.categories if c not in ("capacity", "load")]
            if any(self.categories.index(c) < self.categories.index("capacity") for c in later):
                raise ValueError("capacity must precede measurements using its results")
        return self


def grid(limit: int, start: int = 2048) -> list[int]:
    if start < 1:
        raise ValueError("positive grid start required")
    if limit < 1:
        return []
    values = []
    current = start
    while current < limit:
        values.append(current)
        current *= 2
    return [*values, limit]


def positions(limit: int, start: int = 2048, offsets: tuple[int, ...] = (-1, 0, 1)) -> list[int]:
    return sorted(
        {n + offset for n in grid(limit, start) for offset in offsets if 1 <= n + offset <= limit}
    )


def supported(points: list[Point], streams: int) -> int:
    return max((p.context for p in points if p.parallelism >= streams), default=0)


def boundaries(declared: list[Point], restrictions: list[Point]) -> list[Point]:
    """Intersect the two staircases, without inventing performance measurements."""
    if not restrictions:
        return sorted(declared, key=lambda p: p.parallelism)
    counts = {p.parallelism for p in declared + restrictions}
    result = []
    for p in sorted(counts):
        context = min(supported(declared, p), supported(restrictions, p))
        if context:
            result.append(Point(parallelism=p, context=context))
    return result
