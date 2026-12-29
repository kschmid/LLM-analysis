"""Load only worker-side helpers used by the selected external application."""

from collections.abc import Callable
from typing import Any

from ..files import Invalid
from .models import Recipe


def dockerfile_tools(extra: str = "bench") -> tuple[Callable[..., Any], Callable[..., Any]]:
    try:
        from dockerfile_parse import DockerfileParser  # type: ignore[import-untyped]
        from dockerfile_parse.parser import image_from  # type: ignore[import-untyped]

        if not callable(DockerfileParser) or not callable(image_from):
            raise ImportError
    except Exception:
        raise Invalid(
            f"Missing Dockerfile parser. Install llm-analysis[{extra}] on this worker"
        ) from None
    return DockerfileParser, image_from


def task_writer() -> Callable[..., str]:
    try:
        from tomli_w import dumps

        if not callable(dumps):
            raise ImportError
    except Exception:
        raise Invalid("Missing TOML writer. Install llm-analysis[harbor] on this worker") from None
    return dumps


def require_adapter(recipe: Recipe) -> None:
    if recipe.uses_docker:
        dockerfile_tools(recipe.definition.provider)
    if recipe.harbor:
        task_writer()
    if recipe.verifier_repository:
        try:
            from packaging.requirements import Requirement
            from packaging.utils import parse_wheel_filename

            if not callable(Requirement) or not callable(parse_wheel_filename):
                raise ImportError
        except Exception:
            raise Invalid(
                "Missing packaging. Install llm-analysis[harbor] on this worker"
            ) from None
