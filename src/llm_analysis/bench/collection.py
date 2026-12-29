"""Initialize a set of independently sealed releases on one worker."""

from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import Field

from ..config import Name, Schema, Storage, Text, Versioned, path_key
from ..files import Conflict, Invalid, load_config
from ..managed import output_path
from .models import Locked, Recipe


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
    from .host import environment_key
    from .prepare import initialize, preflight

    collection = load_config(path, Collection)
    if only and (set(only) - collection.entries.keys() or len(set(only)) != len(only)):
        raise Invalid("Select distinct entries from the initialization set")
    selected = []
    destinations: set[PurePosixPath] = set()
    sources = []
    providers: dict[tuple[int, int] | Path, str] = {}
    for name, entry in collection.entries.items():
        descriptor = path.parent / entry.recipe
        output = output_path(path.parent / entry.output, root, storage)
        key = path_key(output)
        if key in destinations:
            raise Invalid("Each initialization requires its own regular JSON output")
        if any(other.is_relative_to(key) or key.is_relative_to(other) for other in destinations):
            raise Invalid("Overlapping initialization outputs")
        destinations.add(key)
        recipe = load_config(descriptor, Recipe)
        if recipe.source.directory:
            sources.append(
                path_key((descriptor.resolve().parent / recipe.source.directory).resolve())
            )
        if only and name not in only:
            continue
        if (
            output.exists()
            and load_config(output, Locked).manifest.recipe.identity() != recipe.identity()
        ):
            raise Conflict("Changed recipe for " + name + ". Select a new output path")
        venv = (descriptor.resolve().parent / recipe.venv).resolve()
        preflight(root, storage, output, venv, recipe, apply=apply)
        provider = recipe.definition.provider
        if providers.setdefault(environment_key(venv), provider) != provider:
            raise Invalid("Use a separate virtual environment for each external application")
        selected.append((name, descriptor, output))
    if any(
        (out.is_relative_to(source) or path_key(root.resolve()).is_relative_to(source))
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
