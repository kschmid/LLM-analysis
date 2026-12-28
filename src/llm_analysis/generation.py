"""Request accounting for B, independent of the model server or request library."""

from typing import Literal, Self

from pydantic import Field, model_validator

from .config import (
    Count,
    EndpointProfile,
    Generation,
    Name,
    Positive,
    PublishedLimit,
    Schema,
    Versioned,
)
from .files import Invalid


class Consumption(Schema):
    """Output tokens already charged by the protocol, across calls in each scope."""

    task: Count = 0
    episode: Count = 0

    def add(self, generated: int) -> Self:
        if type(generated) is not int or generated < 0:
            raise Invalid("Expected a nonnegative generated-token count")
        return type(self)(task=self.task + generated, episode=self.episode + generated)


class RequestWindow(Versioned):
    parallelism: Positive
    context: Positive
    formatted_tokens: Count
    endpoint_ceiling: Positive | None
    reasoning_effort: Name | None
    published_limits: list[PublishedLimit]
    consumed: Consumption
    allowance: Count
    binding: list[Literal["context", "endpoint_ceiling", "task", "episode", "per_response"]] = (
        Field(min_length=1)
    )

    @model_validator(mode="after")
    def consistent(self) -> Self:
        choices = _choices(
            self.context,
            self.formatted_tokens,
            self.endpoint_ceiling,
            self.published_limits,
            self.consumed,
        )
        lowest = min(choices.values())
        if self.allowance != lowest or self.binding != [
            k for k, v in choices.items() if v == lowest
        ]:
            raise ValueError("inconsistent output budget")
        return self


def _choices(
    context: int,
    formatted: int,
    ceiling: int | None,
    limits: list[PublishedLimit],
    used: Consumption,
) -> dict[str, int]:
    choices = {"context": max(0, context - formatted)}
    if ceiling is not None:
        choices["endpoint_ceiling"] = ceiling
    for limit in limits:
        spent = 0 if limit.scope == "per_response" else getattr(used, limit.scope)
        choices[limit.scope] = max(0, limit.tokens - spent)
    return choices


def request_window(
    profile: EndpointProfile,
    generation: Generation,
    *,
    formatted_tokens: int,
    parallelism: int,
    consumed: Consumption | None = None,
) -> RequestWindow:
    """Use a declared operating point. The caller counts all formatted input, including tools."""
    if type(parallelism) is not int or parallelism < 1:
        raise Invalid("Expected a positive parallelism")
    if type(formatted_tokens) is not int or formatted_tokens < 0:
        raise Invalid("Expected a nonnegative formatted token count")
    if profile.supports_effort != (generation.reasoning_effort is not None):
        raise Invalid("Resolve reasoning effort before preparing a request")
    contexts = [p.context for p in profile.operating_points if p.parallelism >= parallelism]
    if not contexts:
        raise Invalid("Requested concurrency exceeds the declared profile")
    context = max(contexts)
    used = consumed or Consumption()
    limits = generation.published_token_limits
    choices = _choices(context, formatted_tokens, profile.output_ceiling, limits, used)
    allowance = min(choices.values())
    return RequestWindow.model_validate(
        {
            "parallelism": parallelism,
            "context": context,
            "formatted_tokens": formatted_tokens,
            "endpoint_ceiling": profile.output_ceiling,
            "reasoning_effort": generation.reasoning_effort,
            "published_limits": limits,
            "consumed": used,
            "allowance": allowance,
            "binding": [k for k, v in choices.items() if v == allowance],
        }
    )
