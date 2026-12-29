import pytest
from base_helpers import configuration, run_base
from conftest import EXAMPLES
from synthetic_endpoint import SyntheticEndpoint, local_server

from llm_analysis.application import application
from llm_analysis.base.numerical import MissingDistribution, distribution
from llm_analysis.base.replay import update_profile
from llm_analysis.config import EndpointProfile, Plan
from llm_analysis.execution import simulated_usage
from llm_analysis.files import IntegrityError, Invalid, digest, load_config, read_json
from llm_analysis.installation import load_workspace


def test_standard_run_and_combined_boundary(tmp_path):
    api = SyntheticEndpoint(wrong_answers=True)
    folder, path, rows, result = run_base(tmp_path, api)
    assert result.complete, [
        (r["case"]["family"], r["finding"]) for r in rows if r["finding"]["verdict"] != "confirmed"
    ]
    assert api.max_batch == 4
    assert {x["case"]["family"] for x in rows} == {
        "capacity",
        "retrieval",
        "functional",
        "numerical",
        "load",
    }
    assert all(r["reasoning_effort"] == "medium" for r in api.seen)
    searches = read_json(path / "discovery.json")
    assert len(searches["decisions"]) == 2 and len(searches["confirmed"]) == 2
    measured = [r for r in rows if r["case"]["scenario"] == "retrieval"]
    assert len(measured) == 3
    assert all(r["details"]["retrieval_accuracy"] == 0.8 for r in measured)
    assert {(r["case"]["parallelism"], r["case"]["input_tokens"]) for r in measured} == {
        (1, 2944),
        (1, 2048),
        (4, 1920),
    }
    fixed = {
        r["case"]["scenario"]: r["details"]["answer"]
        for r in rows
        if r["case"]["family"] == "functional"
    }
    assert fixed["tools"]["tool_calls"][0] == {
        "name": "check_locker",
        "arguments": '{"locker":"B7","hall":"north"}',
    }
    assert fixed["structured"]["text"] == '{"count":3}'
    assert fixed["vision"]["text"] == "red"
    assert not any(
        b"temporary-secret-value" in p.read_bytes() for p in folder.rglob("*") if p.is_file()
    )
    prefill = [r for r in rows if r["case"]["scenario"] == "prefill"]
    assert len(prefill) == 4 and all(
        len(r["details"]["distributions"][0]["top"]) == 5 for r in prefill
    )
    full = next(r for r in rows if r["case"]["layout"] == [0, 1, 2, 3])
    samples = full["details"]["distributions"]
    assert len(samples) == 11
    assert {m["slot"] for m in samples[-1]["members"]} == {0, 1, 2}
    assert [s["prefix_tokens"] for s in samples if s["slot"] == 0] == [1500, 1501, 1502]
    control = next(
        r for r in rows if r["case"]["layout"] == [0] and r["case"]["input_tokens"] == 1500
    )
    assert [r["prefix_sha256"] for r in control["details"]["distributions"]] == [
        s["prefix_sha256"] for s in samples if s["slot"] == 0
    ]


def test_serialized_and_truncated_are_inconclusive(tmp_path):
    api = SyntheticEndpoint(serialized=True)
    _, path, rows, result = run_base(tmp_path / "serial", api, categories=["capacity", "retrieval"])
    assert not result.complete
    assert len(read_json(path / "index.json")["verified_points"]) == 1
    assert rows[1]["finding"]["verdict"] == "inconclusive"
    assert rows[1]["details"]["retrieval_accuracy"] == 1
    api.truncate = 1
    _, path, rows, result = run_base(tmp_path / "short", api, categories=["capacity", "numerical"])
    assert not result.complete and not read_json(path / "index.json")["verified_points"]
    assert rows[-1]["finding"]["reason"] == "no_verified_operating_point"


def test_api_without_instrumentation(tmp_path):
    interface = {"tokenizer": "bytes", "probabilities": False}
    _, path, rows, result = run_base(tmp_path, endpoint={"interface": interface})
    assert not result.complete
    assert "concurrent_residency_unverified" in [r["finding"]["reason"] for r in rows]
    assert rows[-1]["finding"]["reason"] == "probabilities_or_exact_tokenizer_unavailable"
    assert len(read_json(path / "index.json")["verified_points"]) == 1


def test_server_error_and_budget(tmp_path):
    api = SyntheticEndpoint()
    api.status = 503
    _, _, rows, result = run_base(tmp_path, api, categories=["capacity"])
    assert result.category == "endpoint_unavailable" and not result.complete
    assert len(rows) == 4 and all(r["finding"]["verdict"] == "transient" for r in rows)


def test_runtime_capacity_failure_and_export(tmp_path):
    api = SyntheticEndpoint()
    api.cutoff = 2389
    folder, path, _rows, result = run_base(
        tmp_path, api, categories=["capacity"], settings={"search": {"resolution": 1}}
    )
    assert result.complete
    exported = tmp_path / "verified.json"
    before = (tmp_path / "endpoint.json").read_bytes()
    update_profile(folder, path.name, tmp_path / "endpoint.json", exported)
    profile = load_config(exported, EndpointProfile)
    assert [(p.parallelism, p.context) for p in profile.operating_points] == [(1, 2389), (4, 2048)]
    assert profile.capacity_evidence.deployment_sha256 == digest(profile.identity())
    assert b"temporary-secret-value" not in exported.read_bytes()
    with pytest.raises(Invalid):
        update_profile(folder, path.name, tmp_path / "endpoint.json", exported)
    assert before == (tmp_path / "endpoint.json").read_bytes()


def test_replay_exact_no_new_search(tmp_path):
    origin, path, before, _ = run_base(
        tmp_path / "a", categories=["capacity", "retrieval", "functional"]
    )
    _, out, after, result = run_base(
        tmp_path / "b",
        categories=["capacity", "retrieval", "functional"],
        model="updated",
        replay=(origin, path.name),
    )
    assert result.complete and not (out / "discovery.json").exists()
    assert [r["input_sha256"] for r in before] == [r["input_sha256"] for r in after]
    assert read_json(out / "case-000000/request-0.json")["model"] == "updated"
    target = {"operator_limits": [{"parallelism": 1, "context": 3072}]}
    _, _, partial, result = run_base(
        tmp_path / "c",
        categories=["capacity", "retrieval", "functional"],
        model="limited",
        endpoint=target,
        replay=(origin, path.name),
    )
    assert not result.complete and partial[1]["finding"]["reason"] == "outside_target_profile"
    assert partial[1]["requests"] == 0
    (path / "case-000000/request-0.json").write_text("{}")
    with pytest.raises(IntegrityError):
        run_base(
            tmp_path / "broken",
            categories=["capacity", "retrieval", "functional"],
            replay=(origin, path.name),
        )


def test_performance_opt_in(tmp_path):
    from test_comparison import Overlap

    _, _, rows, result = run_base(tmp_path, Overlap(), categories=["capacity", "performance"])
    assert result.complete, [
        (r["case"]["scenario"], r["finding"])
        for r in rows
        if r["finding"]["verdict"] != "confirmed"
    ]
    speeds = [r for r in rows if r["case"]["family"] == "performance"]
    assert {r["case"]["scenario"] for r in speeds} == {
        "code",
        "prose",
        "vision",
        "mixed_vision",
        "lookup",
    }
    assert {r["case"]["parallelism"] for r in speeds} == {1, 2, 3, 4}
    assert {r["case"]["cache"] for r in speeds} == {"cold", "warm"}
    assert all(r["details"]["prefill_tokens_per_second"] == 300 for r in speeds)
    assert all(r["details"]["decode_tokens_per_second"] == 12 for r in speeds)
    assert any("lookup_latency_ms" in r["details"] for r in speeds)
    assert any(r["case"]["layout"] == [0, 2] and r["details"]["layout_verified"] for r in speeds)


def test_archive_recovery_crash_after_measurement(tmp_path):
    import asyncio

    import httpx

    from llm_analysis.base.runner import BaseRunner

    config = configuration(tmp_path, categories=["load"])
    workspace = load_workspace(config)
    plan = load_config(EXAMPLES / "base-plan.yaml", Plan)
    service = application(workspace, tmp_path)
    service.engine.usage = simulated_usage
    with service.engine.ownership() as engine:
        pid = engine.submit(plan, "sample")
        work = engine.issue()
        asyncio.run(
            BaseRunner(workspace, tmp_path, transport=httpx.MockTransport(SyntheticEndpoint()))(
                work
            )
        )
    with application(workspace, tmp_path).engine.ownership() as engine:
        assert not engine.issue()
        assert engine.archive.verify(pid).status == "completed"


def test_real_loopback_streaming(tmp_path):
    api = SyntheticEndpoint()
    with local_server(api) as url:
        _, path, rows, result = run_base(
            tmp_path,
            categories=["load", "functional"],
            wire=True,
            endpoint={"endpoint": {"model": "demo", "base_url": url}},
        )
    assert result.complete
    assert rows[0]["details"]["ttft_seconds"] >= 0
    assert read_json(path / "case-000000/response-0.json")["text"] == "ready"
    assert len(api.seen) == 5


@pytest.mark.parametrize(
    "top",
    [
        [{"id": 1, "logprob": -0.1}, {"id": 1, "logprob": -2}],
        [{"id": 1, "logprob": 0}, {"id": 2, "logprob": 0}],
        [{"id": 1, "logprob": -0.5}],
        [{"id": 1, "logprob": 0.1}, {"id": 2, "logprob": -2}],
    ],
)
def test_bad_distribution(top):
    with pytest.raises(MissingDistribution):
        distribution(top, 2)
