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
    modules = {
        p.relative_to(directory).as_posix(): file_digest(p)
        for p in directory.rglob("*")
        if p.is_file() and p.suffix in (".py", ".json", ".css", ".js")
    }

    def shipped_file(name: str) -> str | None:
        for folder in (directory, directory.parent.parent):
            path = folder / name
            if path.is_file():
                return file_digest(path)
        return None

    from importlib.util import find_spec

    packages = ["pydantic", "PyYAML", "psutil", "httpx", "tomli-w", "h11", "dockerfile-parse"]
    if find_spec("tokenizers"):
        packages.append("tokenizers")
    return Runtime(
        core=__version__,
        source_sha256=digest(modules),
        inventory_sha256=shipped_file("ACKNOWLEDGMENTS.md"),
        lock_sha256=shipped_file("uv.lock"),
        python=platform.python_version(),
        system=platform.system(),
        architecture=platform.machine(),
        dependencies={name: version(name) for name in packages},
    )
