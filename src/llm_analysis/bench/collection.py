"""Initialize a set of independently sealed releases on one worker."""

from pathlib import Path
from typing import Any

from pydantic import Field

from ..config import Name, Schema, Storage, Text, Versioned
from ..files import Conflict, Invalid, load_config
from .models import Locked, Recipe
from .prepare import initialize, output_path


class Entry(Schema):
    recipe: Text
    output: Text


class Collection(Versioned):
    entries: dict[Name, Entry] = Field(min_length=1)


def initialize_set(
    path: Path,
    root: Path,
    storage: Storage,
    *,
    only: list[str] | None = None,
    apply: bool = False,
    headroom: float = 10,
) -> dict[str, Any]:
    collection = load_config(path, Collection)
    if only and (set(only) - collection.entries.keys() or len(set(only)) != len(only)):
        raise Invalid("Select distinct entries from the initialization set")
    selected = []
    destinations: set[Path] = set()
    sources = []
    for name, entry in collection.entries.items():
        descriptor = path.parent / entry.recipe
        output = output_path(path.parent / entry.output, root, storage)
        if output in destinations:
            raise Invalid("Each initialization requires its own regular JSON output")
        if any(
            other.is_relative_to(output.resolve()) or output.resolve().is_relative_to(other)
            for other in destinations
        ):
            raise Invalid("Overlapping initialization outputs")
        destinations.add(output.resolve())
        recipe = load_config(descriptor, Recipe)
        if recipe.source.directory:
            sources.append((descriptor.resolve().parent / recipe.source.directory).resolve())
        if only and name not in only:
            continue
        if (
            output.exists()
            and load_config(output, Locked).manifest.recipe.identity() != recipe.identity()
        ):
            raise Conflict("Changed recipe for " + name + ". Select a new output path")
        selected.append((name, descriptor, output))
    if any(
        (out.is_relative_to(source) or root.resolve().is_relative_to(source))
        for source in sources
        for out in destinations
    ):
        raise Invalid("Keep all set outputs and cache paths outside the source datasets")
    reports = {}
    for name, descriptor, output in selected:
        reports[name] = initialize(
            descriptor, output, root, storage, apply=apply, headroom=headroom
        )
    return {
        "operation": "initialize" if apply else "preview",
        "ready": all(row.get("ready") for row in reports.values()),
        "entries": reports,
    }
