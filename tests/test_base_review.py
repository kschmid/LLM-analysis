"""Independent review regressions for measurement, recovery and replay."""

import asyncio
import json

import httpx
import pytest
from base_helpers import configuration, run_base
from conftest import EXAMPLES
from synthetic_endpoint import SyntheticEndpoint

from llm_analysis.application import application
from llm_analysis.base.replay import update_profile
from llm_analysis.base.runner import BaseRunner
from llm_analysis.config import Plan
from llm_analysis.execution import simulated_usage
from llm_analysis.files import IntegrityError, Invalid, digest, load_config, read_config, read_json
from llm_analysis.installation import load_workspace


def interface(**changes):
    return {**read_config(EXAMPLES / "base-endpoint.yaml")["interface"], **changes}


def test_no_generation_beyond_restriction(tmp_path):
    api = SyntheticEndpoint()
    _, _, rows, result = run_base(
        tmp_path,
        api,
        categories=["functional"],
        endpoint={"operator_limits": [{"parallelism": 1, "context": 129}]},
    )
    assert not api.seen and not result.complete
    assert {r["finding"]["reason"] for r in rows} == {"formatted_request_exceeds_context"}


def test_unbounded_input_with_restrictions_needs_renderer(tmp_path):
    async def renderer(request):
        if request.url.path.endswith("analysis/count"):
            assert b"messages" in request.content
            return httpx.Response(200, json={"prompt_tokens": 20})
        return await synthetic(request)

    synthetic = SyntheticEndpoint()
    _, _, rows, result = run_base(
        tmp_path / "ok",
        renderer,
        categories=["functional"],
        endpoint={"interface": interface(count_route="analysis/count", fixed_input_bounds={})},
    )
    assert result.complete and len(synthetic.seen) == 4
    assert all(r["details"]["input_accounting"]["source"] == "endpoint_renderer" for r in rows)
    _, _, _, result = run_base(
        tmp_path / "no",
        synthetic,
        categories=["functional"],
        endpoint={"interface": interface(fixed_input_bounds={})},
    )
    assert not result.complete and len(synthetic.seen) == 4


def test_single_missing_answer_makes_run_incomplete(tmp_path):
    synthetic = SyntheticEndpoint()

    async def occasional(request):
        if "tools" in json.loads(request.content):
            return httpx.Response(503, json={})
        return await synthetic(request)

    _, _, _, result = run_base(tmp_path, occasional, categories=["functional"])
    assert not result.complete and result.measurements["transient"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"reasoning_effort": "high"},
        {"interface": interface(send_seed=False)},
        {"interface": interface(send_temperature=False)},
        {"interface": interface(stream=False)},
    ],
)
def test_control_changes_make_replay_incompatible(tmp_path, changes):
    origin, path, _, _ = run_base(tmp_path / "source", categories=["load"])
    api = SyntheticEndpoint()
    _, _, _, result = run_base(
        tmp_path / "target", api, categories=["load"], replay=(origin, path.name), endpoint=changes
    )
    assert not result.complete and not api.seen


def test_split_sensitive_stream_is_discarded(tmp_path):
    async def leak(request):
        chunks = [
            {"choices": [{"delta": {"content": s}, "finish_reason": "stop" if i else None}]}
            for i, s in enumerate(["temporary-sec", "ret-value"])
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks),
        )

    folder, _, rows, result = run_base(tmp_path, leak, categories=["load"])
    assert not result.complete and rows[0]["finding"]["reason"] == "sensitive_response_discarded"
    assert not any(b"temporary-sec" in p.read_bytes() for p in folder.rglob("*") if p.is_file())


def test_capture_tampering_across_restart(tmp_path):
    workspace = load_workspace(configuration(tmp_path, categories=["load"]))
    service = application(workspace, tmp_path)
    service.engine.usage = simulated_usage
    with service.engine.ownership() as engine:
        engine.submit(load_config(EXAMPLES / "base-plan.yaml", Plan), "sample")
        work = engine.issue()
        asyncio.run(
            BaseRunner(workspace, tmp_path, transport=httpx.MockTransport(SyntheticEndpoint()))(
                work
            )
        )
        (work.native / "case-000000/response-0.json").write_text("{}")
    with pytest.raises(IntegrityError), application(workspace, tmp_path).engine.ownership():
        pass


def test_replay_rejects_non_monotonic_and_blocks_followers(tmp_path):
    points = [{"parallelism": p, "context": 2048} for p in (1, 4)]
    options = {"categories": ["capacity", "functional"], "endpoint": {"operating_points": points}}
    origin, path, _, _ = run_base(tmp_path / "source", **options)
    api = SyntheticEndpoint()

    async def fail_at_one(request):
        if request.headers.get("x-llm-analysis-size") == "1":
            return httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
        return await api(request)

    folder, target, _, result = run_base(
        tmp_path / "target", fail_at_one, replay=(origin, path.name), **options
    )
    assert not result.complete and len(api.seen) == 4
    assert "non_monotonic" in read_json(target / "index.json")["uncertainties"]
    with pytest.raises(Invalid):
        update_profile(
            folder, target.name, tmp_path / "target/endpoint.json", tmp_path / "updated.json"
        )


def test_historical_points_are_separate_and_target_must_be_verified(tmp_path):
    first = load_workspace(configuration(tmp_path / "init")).profile("sample")
    evidence = {
        "run_id": "prior-run",
        "attempt_id": "prior-attempt",
        "observed_at": "2026-01-03",
        "deployment_sha256": digest(first.identity()),
    }
    origin, path, _, result = run_base(
        tmp_path / "source", categories=["retrieval"], endpoint={"capacity_evidence": evidence}
    )
    index = read_json(path / "index.json")
    assert result.complete and not index["verified_points"] and index["prior_points"]
    assert index["prior_capacity"]["attempt_id"] == "prior-attempt"
    api = SyntheticEndpoint()
    _, _, _, result = run_base(
        tmp_path / "target", api, categories=["retrieval"], replay=(origin, path.name)
    )
    assert not result.complete and not api.seen


def test_coarse_capacity_resolution_exports_actual_envelope(tmp_path):
    api = SyntheticEndpoint()
    api.cutoff = 2500
    points = [{"parallelism": 1, "context": 3072}, {"parallelism": 4, "context": 2400}]
    origin, path, _, _ = run_base(
        tmp_path, api, categories=["capacity"], endpoint={"operating_points": points}
    )
    updated = tmp_path / "updated.json"
    update_profile(origin, path.name, tmp_path / "endpoint.json", updated)
    result = read_json(updated)
    assert result["operating_points"] == [points[1]]
    assert len(read_json(path / "index.json")["verified_points"]) > 1


def test_first_phase_crash_retries_and_reserves_one_stream(tmp_path):
    workspace = load_workspace(
        configuration(
            tmp_path,
            categories=["load"],
            endpoint={
                "operator_limits": [],
                "operating_points": [{"parallelism": 32, "context": 1048576}],
            },
        )
    )
    service = application(workspace, tmp_path)
    service.engine.usage = simulated_usage
    with service.engine.ownership() as engine:
        engine.submit(load_config(EXAMPLES / "base-plan.yaml", Plan), "sample")
        first = engine.issue()
        assert first.active.claim.streams == 1
    with service.engine.ownership() as engine:
        second = engine.issue()
        assert first.job.id == second.job.id and second.attempt_number == 2


def test_missing_credentials_only_block_new_work(tmp_path, monkeypatch):
    monkeypatch.delenv("PRIVATE_DEMO_KEY", raising=False)
    workspace = load_workspace(
        configuration(
            tmp_path,
            categories=["load"],
            endpoint={
                "endpoint": {
                    "model": "demo",
                    "credential_env": "PRIVATE_DEMO_KEY",
                    "base_url": "https://demo.invalid/v1",
                }
            },
        )
    )
    service = application(workspace, tmp_path)
    service.engine.usage = simulated_usage
    plan = load_config(EXAMPLES / "base-plan.yaml", Plan)
    with service.engine.ownership() as engine:
        assert "missing_endpoint_credentials" in str(engine.prepare(plan, "sample").problems)
        monkeypatch.setenv("PRIVATE_DEMO_KEY", "temporary-secret-value")
        engine.submit(plan, "sample")
        work = engine.issue()
        outcome = asyncio.run(
            BaseRunner(workspace, tmp_path, transport=httpx.MockTransport(SyntheticEndpoint()))(
                work
            )
        )
        engine.finish(work.active, outcome)
        monkeypatch.delenv("PRIVATE_DEMO_KEY")
        assert engine.prepare(plan, "sample").reuse


@pytest.mark.parametrize("issue", ["slot", "batch", "token", "stream", "step"])
def test_malformed_trace_never_confirms(tmp_path, issue):
    class BadTrace(SyntheticEndpoint):
        def trace(self, body):
            reply = super().trace(body)
            event = reply["steps"][0]
            m = event["members"][0]
            if issue == "batch":
                event["batch_id"] = ["invalid"]
            elif issue == "token":
                m["top"][0]["id"] = 512
            elif issue == "step":
                event["step"] = False
            else:
                m[issue] = False
            return reply

    _, _, rows, result = run_base(
        tmp_path,
        BadTrace(),
        categories=["capacity", "numerical"],
        settings={
            "classes": ["prose"],
            "numerical": {"top_k": 5, "offsets": [0], "concurrent": False},
        },
    )
    assert not result.complete
    assert all(
        r["finding"]["verdict"] == "inconclusive" for r in rows if r["case"]["scenario"] == "decode"
    )


def test_reservations_in_single_nested_trace(tmp_path):
    class BadSample(SyntheticEndpoint):
        def respond(self, body, headers):
            code, reply = super().respond(body, headers)
            reply["llm_analysis"]["residency"]["reserved_output"] = 1
            return code, reply

    _, _, rows, result = run_base(tmp_path, BadSample(), categories=["capacity"])
    assert not result.complete and rows[0]["finding"]["reason"] == "output_reservation_changed"


def test_no_numerical_slots_never_passes(tmp_path):
    _, _, rows, result = run_base(
        tmp_path,
        categories=["capacity", "numerical"],
        settings={"numerical": {"offsets": [9000], "concurrent": False}},
    )
    assert not result.complete and rows[-1]["finding"]["reason"] == "no_valid_positions"


@pytest.mark.parametrize("failure", ["short", "truncated", "wrong_reservation"])
def test_sustained_speed_cannot_hide_missing_work(tmp_path, failure):
    class Damaged(SyntheticEndpoint):
        def respond(self, body, headers):
            code, reply = super().respond(body, headers)
            if "x-llm-analysis-group" not in headers:
                if failure == "short":
                    reply["usage"]["completion_tokens"] = 2
                elif failure == "truncated":
                    reply["llm_analysis"]["truncated"] = True
                else:
                    reply["llm_analysis"]["reserved_output"] = 1
            return code, reply

    _, _, rows, result = run_base(
        tmp_path,
        Damaged(),
        categories=["capacity", "performance"],
        endpoint={"operating_points": [{"parallelism": 1, "context": 2048}]},
        settings={
            "vision": False,
            "performance": {"outputs": 40, "lengths": [1500], "cache": ["cold"]},
        },
    )
    assert not result.complete
    assert all(
        r["finding"]["verdict"] == "inconclusive"
        for r in rows
        if r["case"]["scenario"] in ("prose", "code")
    )


def test_tool_name_does_not_validate_arguments(tmp_path):
    class InvalidArgs(SyntheticEndpoint):
        def respond(self, body, headers):
            code, reply = super().respond(body, headers)
            if body.get("tools"):
                reply["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{}"
            return code, reply

    _, _, rows, result = run_base(tmp_path, InvalidArgs(), categories=["functional"])
    tools = next(row for row in rows if row["case"]["scenario"] == "tools")
    assert result.complete and tools["details"]["tool_name_matches"]
    assert not tools["details"]["valid_tool_call"] and not tools["details"]["expected_arguments"]


def test_warm_cannot_precede_cold():
    from pydantic import ValidationError

    from llm_analysis.base.settings import MeasurementProfile

    with pytest.raises(ValidationError):
        MeasurementProfile.model_validate({"performance": {"cache": ["warm", "cold"]}})


def test_seal_applies_at_normal_handoff(tmp_path):
    workspace = load_workspace(configuration(tmp_path, categories=["load"]))
    service = application(workspace, tmp_path)
    service.engine.usage = simulated_usage
    with service.engine.ownership() as engine:
        engine.submit(load_config(EXAMPLES / "base-plan.yaml", Plan), "sample")
        work = engine.issue()
        outcome = asyncio.run(
            BaseRunner(workspace, tmp_path, transport=httpx.MockTransport(SyntheticEndpoint()))(
                work
            )
        )
        (work.native / "case-000000/response-0.json").write_text("{}")
        with pytest.raises(IntegrityError):
            engine.finish(work.active, outcome)
        assert not engine.store.receipt_path(
            work.active.claim.plan, work.job.id, work.active.id
        ).exists()


def test_retrieval_cannot_be_vacuously_complete(tmp_path):
    points = [{"parallelism": 1, "context": 120}]
    first = load_workspace(
        configuration(tmp_path / "initial", endpoint={"operating_points": points})
    ).profile("sample")
    evidence = {
        "run_id": "prior-run",
        "attempt_id": "prior-attempt",
        "observed_at": "2026-01-03",
        "deployment_sha256": digest(first.identity()),
    }
    _, _, rows, result = run_base(
        tmp_path / "target",
        categories=["load", "retrieval"],
        endpoint={"operating_points": points, "capacity_evidence": evidence},
    )
    assert rows[-1]["finding"]["reason"] == "insufficient_space" and not result.complete


def test_rejected_functional_truncation(tmp_path):
    class BadSample(SyntheticEndpoint):
        def respond(self, body, headers):
            code, reply = super().respond(body, headers)
            reply["llm_analysis"].update(truncated=True, reserved_output=1)
            return code, reply

    _, _, rows, result = run_base(tmp_path, BadSample(), categories=["load", "functional"])
    assert not result.complete and all(r["finding"]["verdict"] == "inconclusive" for r in rows)


def test_warm_only_vision_and_code(tmp_path):
    _, _, rows, result = run_base(
        tmp_path,
        categories=["capacity", "performance"],
        endpoint={"operating_points": [{"parallelism": 1, "context": 2048}]},
        settings={"performance": {"lengths": [1500], "outputs": 40, "cache": ["warm"]}},
    )
    assert result.complete
    assert {q["case"]["scenario"] for q in rows if q["case"]["warmup"]} == {
        "vision",
        "code",
        "prose",
        "lookup",
    }


@pytest.mark.parametrize("defect", ["slot", "cache"])
def test_unverified_cache_or_slot(tmp_path, defect):
    class Damaged(SyntheticEndpoint):
        def respond(self, body, headers):
            code, reply = super().respond(body, headers)
            if "slot_id" in body:
                if defect == "cache":
                    reply["usage"]["prompt_tokens_details"]["cached_tokens"] = 999999
                elif body["slot_id"] == 0:
                    reply["llm_analysis"]["slot"] = False
            return code, reply

    _, _, rows, result = run_base(
        tmp_path,
        Damaged(),
        categories=["capacity", "performance"],
        settings={
            "vision": False,
            "numerical": {"layouts": [[0, 2]]},
            "performance": {"lengths": [1500], "outputs": 40, "cache": ["warm"]},
        },
    )
    assert not result.complete
    assert any(
        r["finding"]["reason"] in ("performance_layout_unverified", "cache_state_unverified")
        for r in rows
    )


def test_source_inputs_survive_generator_update(tmp_path, monkeypatch):
    folder, path, _, _ = run_base(tmp_path / "a", categories=["capacity", "retrieval"])

    def prohibited(*args):
        raise AssertionError("replay may not generate new documents")

    monkeypatch.setattr("llm_analysis.installation.generate", prohibited)
    monkeypatch.setattr("llm_analysis.base.runner.generate", prohibited)
    _, new, _, result = run_base(
        tmp_path / "b", categories=["capacity", "retrieval"], replay=(folder, path.name)
    )
    assert (
        result.complete
        and (new / "corpus.json").read_bytes() == (path / "corpus.json").read_bytes()
    )


def test_replay_does_not_invent_missing_generation_controls(tmp_path):
    folder, path, _, _ = run_base(
        tmp_path / "a",
        categories=["load"],
        endpoint={"interface": interface(send_seed=False, send_temperature=False)},
    )
    api = SyntheticEndpoint()
    _, _, _, result = run_base(tmp_path / "b", api, categories=["load"], replay=(folder, path.name))
    assert not result.complete and not api.seen


@pytest.mark.parametrize(
    "reason",
    [
        "non_monotonic",
        "unknown_length_capacity_rejection",
        "server_fingerprint_changed",
        "unverified_server_fingerprint",
    ],
)
def test_reject_inconsistent_prior_verification(tmp_path, reason):
    first = load_workspace(configuration(tmp_path / "init")).profile("sample")
    evidence = {
        "run_id": "prior-run",
        "attempt_id": "prior-attempt",
        "observed_at": "2026-01-03",
        "deployment_sha256": digest(first.identity()),
        "uncertainties": [reason],
    }
    api = SyntheticEndpoint()
    _, _, _, result = run_base(
        tmp_path / "target", api, categories=["retrieval"], endpoint={"capacity_evidence": evidence}
    )
    assert not result.complete and not api.seen


def test_output_reservation_needs_positive_evidence(tmp_path):
    class Missing(SyntheticEndpoint):
        def respond(self, body, headers):
            code, reply = super().respond(body, headers)
            reply.pop("llm_analysis")
            reply["usage"].pop("completion_tokens")
            return code, reply

    _, path, rows, result = run_base(tmp_path, Missing(), categories=["capacity"])
    assert not result.complete and not read_json(path / "index.json")["verified_points"]
    assert rows[0]["finding"]["reason"] == "output_reservation_unverified"
