"""The framework cannot silently introduce a shorter output allowance."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
from conftest import EP

from llm_analysis.bench import relay, telemetry
from llm_analysis.config import Generation, Interface, PublishedLimit
from llm_analysis.files import canonical, loads, read_json


@pytest.fixture
def work(engine, single, monkeypatch):
    monkeypatch.setenv("EXAMPLE_API_KEY", "private-for-test")
    with engine.ownership():
        engine.submit(single, EP)
        item = engine.issue()
        item.profile.interface = Interface(input_mode="chat", count_route="analysis/count")
        item.job.generation = Generation(reasoning_effort="high", temperature=0.25)
        yield item


def question(**kw):
    return {
        "model": "llm-analysis",
        "messages": [{"role": "user", "content": "read the request"}],
        "reasoning_effort": "low",
        "tools": [{"type": "function", "function": {"name": "answer"}}],
        **kw,
    }


def answer(count=100, generated=10, finish="stop"):
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": "answer"},
            }
        ],
        "usage": {"prompt_tokens": count, "completion_tokens": generated},
    }


def run(work, bodies, *, count=100, reply=None, route="chat/completions"):
    traffic = []

    def handler(req):
        traffic.append(loads(req.content))
        assert req.headers["authorization"] == "Bearer private-for-test"
        if req.url.path.endswith("analysis/count"):
            return httpx.Response(200, json={"prompt_tokens": count})
        return reply() if reply else httpx.Response(200, json=answer(count))

    async def case(path):
        instance = relay.Relay(work, path, transport=httpx.MockTransport(handler))
        transport = httpx.AsyncHTTPTransport(uds=str(instance.socket.path))
        async with (
            instance.socket,
            httpx.AsyncClient(transport=transport, base_url="http://local/v1/") as client,
        ):
            results = [await client.post(route, json=q) for q in bodies]
        await instance.client.close()
        assert instance.socket.failures == []
        return results

    with TemporaryDirectory(dir="/tmp") as tmp:
        responses = asyncio.run(case(Path(tmp)))
    return responses, traffic, telemetry.usage(work.native)


@pytest.mark.parametrize("stream", [True, False])
def test_native_request_keeps_tools_lifts_hidden_limit_and_records_effort(work, stream):
    def respond():
        packet = answer()
        if not stream:
            return httpx.Response(200, json=packet)
        part = packet["choices"][0]
        part["delta"] = part.pop("message")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"data: " + canonical(packet) + b"\n\ndata: [DONE]\n\n",
        )

    payload = question(stream=stream, max_tokens=1, max_completion_tokens=2, max_new_tokens=3)
    response, traffic, summary = run(work, [payload], reply=respond)
    assert response[0].status_code == 200 and len(traffic) == 2
    count, call = traffic
    assert count["tools"] == payload["tools"] and count["messages"] == call["messages"]
    assert call["temperature"] == 0.25 and call["model"] == "example-text"
    assert (
        call["reasoning_effort"] == "high" and call["max_tokens"] == work.active.claim.context - 100
    )
    assert (
        "max_tokens" not in count
        and "max_completion_tokens" not in call
        and "max_new_tokens" not in call
    )
    if stream:
        assert "[DONE]" in response[0].text and call["stream_options"] == {"include_usage": True}
    else:
        assert response[0].json() == answer()
    assert summary["calls"] == 1 and summary["output_tokens"] == 10 and not summary["faults"]
    file = work.native / "requests" / "000001.json"
    assert read_json(file)["incoming"] == payload and b"private-for-test" not in file.read_bytes()


def test_published_cumulative_cap_with_ceiling(work):
    work.profile.output_ceiling = 15
    work.job.generation.published_token_limits = [
        PublishedLimit(tokens=20, scope="task", source="https://example.invalid/protocol")
    ]
    responses, calls, summary = run(work, [question() for _ in range(3)])
    assert [r.status_code for r in responses] == [200, 200, 400]
    assert [c["max_tokens"] for c in calls if "max_tokens" in c] == [15, 10]
    final = read_json(work.native / "requests" / "000003.json")
    assert final["window"]["consumed"]["task"] == 20
    assert summary["limits"] == ["published_limit"]
    assert telemetry.issue(work.job, summary, harbor=False).category == "published_limit"


def test_omission_requires_explicit_declaration(work):
    work.profile.interface.count_route = None
    work.profile.omitted_output = "uses_remaining_context"
    _, calls, summary = run(work, [question(max_tokens=30)])
    assert len(calls) == 1 and "max_tokens" not in calls[0]
    assert read_json(work.native / "requests" / "000001.json")["count_source"] == "response_usage"
    assert summary["faults"] == []


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"count": 102}, "usage_mismatch"),
        ({"generated": 99999}, "usage_mismatch"),
        ({"finish": "length"}, "unexplained_output_limit"),
        ({"finish": "error"}, "response_incomplete"),
        ({"finish": None}, "incomplete_response"),
    ],
)
def test_usage_mismatch_and_unexplained_truncation_cannot_be_scored(work, change, reason):
    _, _, summary = run(
        work, [question()], reply=lambda: httpx.Response(200, json=answer(**change))
    )
    assert reason in summary["faults"]
    assert not telemetry.issue(work.job, summary, harbor=True).complete


@pytest.mark.parametrize(
    "options",
    [
        {"model": "other"},
        {"n": 2},
        {"extra_body": {"max_tokens": 20}},
        {"extra_headers": {"Authorization": "bad"}},
    ],
)
def test_unauthorized_overrides_never_reach_server(work, options):
    r, traffic, s = run(work, [question(**options)])
    assert r[0].status_code == 400 and not traffic and s["faults"] == ["protocol_error"]


def test_endpoint_error_is_diagnostic_with_no_harbor_agent_retry(work):
    work.job.retry_allowed = True
    _, _, summary = run(
        work, [question()], reply=lambda: httpx.Response(503, json={"error": "offline"})
    )
    assert summary["faults"] == ["transient"]
    assert not telemetry.issue(work.job, summary, harbor=True).retryable
    assert telemetry.issue(work.job, summary, harbor=False).retryable


def test_split_credential_is_never_delivered_or_archived(work):
    def respond():
        chunks = [
            {"choices": [{"delta": {"content": s}, "finish_reason": None}]}
            for s in ["private-", "for-test"]
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"".join(b"data: " + canonical(part) + b"\n\n" for part in chunks)
            + b"data: [DONE]\n\n",
        )

    r, _, summary = run(work, [question(stream=True)], reply=respond)
    assert summary["faults"]
    assert "for-test" not in r[0].text
    assert b"for-test" not in (work.native / "requests" / "000001.json").read_bytes()


@pytest.mark.parametrize("name", sorted(relay.LIMIT_FIELDS))
def test_no_alternate_limit_key_is_forwarded(work, name):
    assert name not in relay.routed(work, question(**{name: 1}))


@pytest.mark.parametrize(
    "failure",
    [
        "invalid_count_route",
        "count_unavailable",
        "content_filter",
        "client_disconnected",
        "response_incomplete",
    ],
)
def test_no_endpoint_retry_on_unattributed_failure(work, failure):
    work.job.retry_allowed = True
    report = telemetry.issue(work.job, {"faults": [failure]}, harbor=False)
    assert not report.retryable and report.category != "endpoint_unavailable"
