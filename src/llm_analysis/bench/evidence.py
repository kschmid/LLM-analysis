"""Read the closed trial tree without hiding transient filesystem errors."""

from collections.abc import Iterator
from fnmatch import fnmatchcase
from pathlib import Path
from stat import S_ISDIR, S_ISREG

from ..files import regular as present

__all__ = ["matching", "present"]


def matching(root: Path, pattern: str) -> Iterator[Path]:
    """The grader uses only one or two local components. Glob suppresses I/O errors."""
    first, separator, rest = pattern.partition("/")
    try:
        children = list(root.iterdir())
    except FileNotFoundError:
        return
    for path in children:
        if not fnmatchcase(path.name, first):
            continue
        mode = path.lstat().st_mode
        if separator:
            if S_ISDIR(mode):
                yield from matching(path, rest)
        elif S_ISREG(mode):
            yield path
