"""Portable dependency summaries. Queries never accept a filesystem deletion path."""

import re
from typing import Literal, Self

from pydantic import Field, model_validator

from ..config import Name, Schema, Text, Versioned
from ..files import Invalid
from ..protocols import SHA

Kind = Literal["run", "dataset", "image", "export"]
Operation = Literal["inventory", "remove", "preserve", "restore"]


class Query(Versioned):
    operation: Operation = "inventory"
    kind: Kind | None = None
    key: Text | None = None
    apply: bool = False

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.operation == "inventory":
            if self.apply or self.kind or self.key:
                raise ValueError("Select exactly one explicit action for --apply")
            return self
        if not self.kind or not self.key:
            raise ValueError("A storage action needs an explicit target")
        if self.operation != "remove" and self.kind != "image":
            raise ValueError("Expected an image ID")
        pattern = {
            "run": r"plan-[a-zA-Z0-9._-]{1,120}",
            "dataset": r"[0-9a-f]{64}",
            "image": r"sha256:[0-9a-f]{64}",
            "export": r"sha256:[0-9a-f]{64}",
        }
        if not re.fullmatch(pattern[self.kind], self.key):
            raise ValueError("Use the full run ID or immutable content identity")
        return self


class References(Schema):
    active: list[Name] = Field(default_factory=list)
    archives: list[Name] = Field(default_factory=list)
    locks: list[SHA] = Field(default_factory=list)

    def add(self, other: "References") -> None:
        self.active = sorted(set(self.active + other.active))
        self.archives = sorted(set(self.archives + other.archives))
        self.locks = sorted(set(self.locks + other.locks))


class Dependencies(Schema):
    runs: dict[Text, References] = Field(default_factory=dict)
    datasets: dict[Text, References] = Field(default_factory=dict)
    images: dict[Text, References] = Field(default_factory=dict)
    locks: dict[SHA, References] = Field(default_factory=dict)
    legacy_measurements: list[Name] = Field(default_factory=list)

    def uses(self, kind: Kind, key: str) -> References:
        source = {
            "run": self.runs,
            "dataset": self.datasets,
            "image": self.images,
            "export": self.images,
        }[kind]
        return source.setdefault(key, References())


class Retirement(Schema):
    instance: Name
    attempts: dict[Name, SHA]


class WorkerRequest(Versioned):
    worker: Name
    owner: Name | None
    source_sha256: SHA
    query: Query
    retirement: Retirement | None = None
    dependencies: Dependencies
    disk_percent: float = Field(ge=0, lt=100)


def action(query: Query, *, scope: str, refs: References, blockers: list[str], **details) -> dict:
    if query.key is None or query.kind is None:
        raise Invalid("No selected storage target")
    if query.operation in ("remove", "restore") and refs.active:
        blockers.append("active_or_paused_plan")
    return {
        "schema_version": 1,
        "operation": query.operation,
        "kind": query.kind,
        "key": query.key,
        "scope": scope,
        "applied": False,
        "references": refs.model_dump(),
        "blockers": sorted(set(blockers)),
        **details,
    }
