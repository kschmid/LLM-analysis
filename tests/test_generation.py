import pytest
from conftest import EP
from pydantic import ValidationError

from llm_analysis.config import Generation, PublishedLimit
from llm_analysis.files import Invalid
from llm_analysis.generation import Consumption, RequestWindow, request_window
from llm_analysis.planning import resolve


@pytest.mark.parametrize("effort", ["low", "high"])
@pytest.mark.parametrize("tokens", [100, 16000])
def test_uncapped(workspace, single, effort, tokens):
    job = resolve(workspace, single, EP, effort=effort).jobs[0]
    w = request_window(
        workspace.profile(EP), job.generation, formatted_tokens=tokens, parallelism=2
    )
    assert w.context == 16384
    assert w.allowance == 16384 - tokens
    assert w.binding == ["context"]
    assert w.reasoning_effort == effort
    assert job.sources["reasoning_effort"] == "cli"


def test_cumulative_budget_and_server_ceiling(workspace, single):
    ep = workspace.profile(EP)
    ep.output_ceiling = 400
    job = resolve(workspace, single, EP).jobs[0]
    job.generation.published_token_limits = [
        PublishedLimit.model_validate(
            {
                "scope": scope,
                "tokens": tokens,
                "source": "https://example.invalid/rev1",
                "revision": "1",
            }
        )
        for scope, tokens in [("task", 700), ("episode", 900), ("per_response", 500)]
    ]
    used = Consumption()
    for expected, binding in [(400, "endpoint_ceiling"), (300, "task"), (0, "task")]:
        w = request_window(ep, job.generation, formatted_tokens=2000, parallelism=1, consumed=used)
        assert w.allowance == expected and w.binding == [binding]
        used = used.add(expected)
    # A new task in the same episode restores only its task budget.
    w = request_window(
        ep,
        job.generation,
        formatted_tokens=2000,
        parallelism=1,
        consumed=Consumption(episode=used.episode),
    )
    assert w.allowance == 200 and w.binding == ["episode"]
    with pytest.raises(ValidationError):
        RequestWindow.model_validate({**w.model_dump(), "allowance": 300})


def test_boundaries_and_precedence(workspace, single):
    ep = workspace.profile(EP)
    ep.reasoning_effort = "high"
    job = resolve(workspace, single, EP).jobs[0]
    assert (
        job.generation.reasoning_effort == "high" and job.sources["reasoning_effort"] == "endpoint"
    )
    assert request_window(ep, job.generation, formatted_tokens=65536, parallelism=1).allowance == 0
    with pytest.raises(Invalid):
        request_window(ep, job.generation, formatted_tokens=3, parallelism=7)
    with pytest.raises(Invalid):
        request_window(ep, Generation(), formatted_tokens=3, parallelism=1)
    with pytest.raises(Invalid):
        Consumption().add(-1)
    with pytest.raises(ValidationError):
        Generation.model_validate({"max_tokens": 4096})
