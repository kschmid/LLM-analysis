"""Identify the code and dependencies used for an attempt, including editable installs."""

import platform
from functools import cache
from importlib.metadata import version
from pathlib import Path

from . import __version__
from .config import Schema, Text
from .files import digest, file_digest
from .protocols import SHA


class Runtime(Schema):
    core: Text
    source_sha256: SHA
    inventory_sha256: SHA | None
    lock_sha256: SHA | None
    python: Text
    system: Text
    architecture: Text
    dependencies: dict[str, Text]


@cache
def runtime() -> Runtime:
    directory = Path(__file__).parent
    modules = {p.name: file_digest(p) for p in directory.glob("*.py")}
    modules["benchmark_defaults.json"] = file_digest(directory / "benchmark_defaults.json")

    def shipped_file(name: str) -> str | None:
        for folder in (directory, directory.parent.parent):
            path = folder / name
            if path.is_file():
                return file_digest(path)
        return None

    return Runtime(
        core=__version__,
        source_sha256=digest(modules),
        inventory_sha256=shipped_file("ACKNOWLEDGMENTS.md"),
        lock_sha256=shipped_file("uv.lock"),
        python=platform.python_version(),
        system=platform.system(),
        architecture=platform.machine(),
        dependencies={name: version(name) for name in ("pydantic", "PyYAML", "psutil")},
    )
