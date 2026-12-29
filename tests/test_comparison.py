"""True archive-to-archive analysis using only exact, synthetic requests."""

import asyncio
import json
import math
import shutil
import subprocess
import sys

import pytest
from base_helpers import run_base
from conftest import EXAMPLES
from synthetic_endpoint import SyntheticEndpoint, top

from llm_analysis.analysis.compare import compare
from llm_analysis.analysis.evaluate import evaluate
from llm_analysis.analysis.model import Comparison
from llm_analysis.analysis.numerical import delta, divergence
from llm_analysis.analysis.records import Reader
from llm_analysis.application import application
from llm_analysis.base.numerical import distribution
from llm_analysis.config import Plan
from llm_analysis.files import CoreError, Invalid, load_config, read_config, read_json
from llm_analysis.installation import load_workspace
from llm_analysis.protocols import Policy

CONFIG = read_config(EXAMPLES / "base-endpoint.yaml")
SPEED = ["capacity", "performance"]


class Overlap(SyntheticEndpoint):
    async def __call__(self, request):
        await asyncio.sleep(0)  # let every client start
        return await super().__call__(request)


class Changed(Overlap):
    def respond(self, body, headers):
        code, data = super().respond(body, headers)
        if body.get("tools"):
            data["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
                '{"hall":"north", "locker":"B7"}'
            )
        if body.get("response_format"):
            data["choices"][0]["message"]["content"] = '{"count":3.0}'
        if isinstance(body.get("messages", [{}])[0].get("content"), list):
            data["choices"][0]["message"]["content"] = "purple"
        return code, data


def policy(name="implementation"):
    return load_config(EXAMPLES / f"policies/{name}.yaml", Policy)


def fixed():
    return Policy(
        id="answers",
        version=1,
        mode="evaluate",
        rules={"deterministic_mismatch_rate": {"max_value": 0}},
    )


def join(left, right, *rest, **kw):
    return compare(Reader(), left, right, calibration=list(rest), **kw)


@pytest.fixture(scope="module")
def histories(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("base")
    return {
        key: run_base(tmp / key, server)[0]
        for key, server in {
            "original": SyntheticEndpoint(),
            "repeat": SyntheticEndpoint(),
            "equal": SyntheticEndpoint(),
            "drift": SyntheticEndpoint(corrupt_after_exit=True),
            "wrong": SyntheticEndpoint(wrong_answers=True),
            "serial": SyntheticEndpoint(serialized=True),
        }.items()
    }


@pytest.fixture(scope="module")
def correct(histories):
    return join(histories["original"], histories["equal"], histories["repeat"])


def test_complete_incremental_policy(correct):
    result = evaluate(correct, policy())
    assert result.status == "pass"
    assert not result.exclusions
    assert {r.status for r in result.results} == {"pass"}
    assert all(r.matched == r.required > 0 for r in result.results)
    assert all(
        r.limit == 0 and r.calibration_ids == correct.calibration_ids
        for r in result.results
        if r.metric == "mean_estimated_kl"
    )
    assert all(
        set(r.definitions["protocols"]) == {"base-analysis"} for r in correct.records.values()
    )
    assert "temporary-secret" not in correct.model_dump_json()
    assert "example.invalid" not in correct.model_dump_json()


def test_calibrated_drift_in_one_slot_only_after_exit(histories):
    pair = join(histories["original"], histories["drift"], histories["repeat"])
    result = evaluate(pair, policy())
    assert result.status == "failure"
    failed = [r for r in result.results if r.status == "failure"]
    assert {r.metric for r in failed} == {"max_abs_logprob_change", "mean_estimated_kl"}
    assert all(r.limit == 0 and r.calibration_ids == [histories["repeat"].name] for r in failed)
    cases = [p for p in pair.points if p.point in {r.point for r in failed}]
    assert {p.conditions["scenario"] for p in cases} == {"decode", "layout_sensitivity"}
    assert all(p.conditions["slot"] == 2 and p.conditions["step"] == 2 for p in cases)
    assert all(
        len(p.conditions["active_slots"]) < 4 and p.conditions["layout"] == [0, 1, 2, 3]
        for p in cases
    )
    sample = next(p for p in cases if p.conditions["scenario"] == "decode").samples[0]["details"]
    assert sample["baseline_k"] == sample["candidate_k"] == 5
    assert sample["baseline_residual"] == pytest.approx(0.05)
    assert all(r.value == 0 for r in result.results if r.metric == "first_choice_mismatch_rate")
    assert evaluate(pair, policy("quantization")).status == "pass"


def test_repeated_drift_and_missing_calibration_are_distinct(histories):
    left, right = histories["original"], histories["equal"]
    uncalibrated = evaluate(join(left, right), policy())
    assert uncalibrated.status == "inconclusive"
    assert any(r.reason == "missing_calibration" for r in uncalibrated.results)
    observed = join(left, right, histories["repeat"], histories["drift"])
    decision = evaluate(observed, policy())
    assert decision.status == "pass"
    assert any(
        r.metric == "max_abs_logprob_change" and r.limit > 0 and len(r.calibration_ids) == 2
        for r in decision.results
    )


def test_each_retrieval_position_and_stream(histories):
    result = join(histories["original"], histories["wrong"], histories["repeat"])
    decision = evaluate(result, policy())
    failed = [r for r in decision.results if r.status == "failure"]
    assert len(failed) == 6 and {x.metric for x in failed} == {"retrieval_accuracy"}
    coords = [p.conditions for p in result.points if p.point in {r.point for r in failed}]
    assert all(q["fraction"] == 0.1 for q in coords)
    assert {q["stream"] for q in coords} == set(range(4))
    assert {q["input_tokens"] for q in coords} == {1920, 2048, 2944}
    assert result.summary["coverage"]["retrieval_accuracy"] == {"matched": 30, "required": 30}


def test_serialization_is_not_batching(histories):
    pair = join(histories["original"], histories["serial"], histories["repeat"])
    decision = evaluate(pair, policy())
    assert decision.status == "inconclusive"
    assert any(r.metric == "verified_capacity" and not r.matched for r in decision.results)
    assert any(e.reason == "residency_event_incomplete" for e in pair.exclusions)
    assert any(c["status"] == "unverified" for c in pair.summary["quality"]["capacity"]["changes"])


def test_functional_exactness_vs_meaning(tmp_path, histories):
    updated = run_base(tmp_path, Changed(), categories=["functional"])[0]
    pair = join(histories["original"], updated)
    assert evaluate(pair, fixed()).status == "failure"

    def measurements(scene):
        return next(
            p.metrics
            for p in pair.points
            if p.conditions["scenario"] == scene and p.metrics.get("deterministic_mismatch_rate")
        )

    tools = measurements("tools")
    assert tools["deterministic_mismatch_rate"].value == tools["argument_mismatch_rate"].value == 1
    assert tools["tool_name_mismatch_rate"].value == 0
    assert tools["functional_accuracy"].candidate == tools["valid_tool_call_rate"].candidate == 1
    obj = measurements("structured")
    assert obj["functional_accuracy"].candidate == 0 and obj["valid_json_rate"].candidate == 1
    assert measurements("vision")["vision_accuracy"].candidate == 0


def test_changed_server_partial_coverage_and_no_probabilities(tmp_path, histories):
    old = histories["original"]
    ep = {
        "deployment": dict(CONFIG["deployment"], engine_version="2", hardware="another host"),
        "interface": dict(CONFIG["interface"], probabilities=False, decode_trace=False),
    }
    new = run_base(tmp_path, endpoint=ep)[0]
    pair = join(old, new, histories["repeat"], vary=["engine_version"])
    assert evaluate(pair, fixed()).status == "pass"
    assert evaluate(pair, policy()).status == "inconclusive"
    assert evaluate(pair, policy("alternative")).status == "descriptive"
    assert pair.summary["coverage"]["mean_estimated_kl"]["matched"] == 0
    changes = {d.field: d.kind for d in pair.differences}
    assert changes["deployment.engine_version"] == "intentional"
    assert changes["deployment.hardware"] == "confounder"
    assert changes["interface.probabilities"] == "capability"
    with pytest.raises(Invalid, match="dimension"):
        join(old, new, vary=["engine_typo"])
    with pytest.raises(Invalid, match="baseline system"):
        join(old, histories["equal"], new)


def test_matching_endpoint_address_irrelevant(tmp_path):
    a = run_base(tmp_path / "a", categories=["functional"])[0]
    url = {"endpoint": {"model": "demo", "base_url": "https://elsewhere.example.invalid:9321/v1"}}
    b = run_base(tmp_path / "b", categories=["functional"], endpoint=url)[0]
    pair = join(a, b)
    assert not pair.differences and evaluate(pair, fixed()).status == "pass"
    assert "elsewhere" not in pair.model_dump_json()


def test_unseeded_answers_not_deterministic(tmp_path):
    options = {"interface": dict(CONFIG["interface"], send_temperature=False, send_seed=False)}
    a, b = [
        run_base(tmp_path / n, categories=["load", "functional"], endpoint=options)[0]
        for n in ("a", "b")
    ]
    pair = join(a, b)
    assert evaluate(pair, fixed()).status == "inconclusive"
    assert {e.reason for e in pair.exclusions} == {
        "sampling_not_frozen",
        "deterministic_sampling_unavailable",
    }
    assert pair.summary["coverage"]["functional_accuracy"] == {"matched": 1, "required": 5}


def test_shorter_scope_and_disjoint_categories(tmp_path, histories):
    shortened = run_base(
        tmp_path / "smaller", endpoint={"operating_points": [{"parallelism": 1, "context": 2048}]}
    )[0]
    pair = join(histories["original"], shortened, histories["repeat"])
    assert evaluate(pair, policy()).status == "inconclusive"
    assert {"baseline_only", "candidate_only"} <= {e.reason for e in pair.exclusions}
    first = run_base(tmp_path / "a", categories=["load"])[0]
    second = run_base(tmp_path / "b", categories=["functional"])[0]
    empty = join(first, second)
    assert all(not data["matched"] for data in empty.summary["coverage"].values())
    assert evaluate(empty, policy("alternative")).status == "inconclusive"
    assert evaluate(empty, fixed()).status == "inconclusive"
    assert evaluate(join(second, histories["original"]), fixed()).status == "pass"


def test_rejection_loses_a_previously_confirmed_capacity(tmp_path):
    cap = ["capacity", "retrieval"]
    original = run_base(tmp_path / "a", categories=cap)[0]
    cutoff = SyntheticEndpoint()
    cutoff.cutoff = 2500
    smaller = run_base(tmp_path / "b", cutoff, categories=cap)[0]
    comparison = join(original, smaller)
    assert any(x["status"] == "lost" for x in comparison.summary["quality"]["capacity"]["changes"])
    assert any(
        result.metric == "verified_capacity" and result.status == "failure"
        for result in evaluate(comparison, policy()).results
    )
    rev = join(smaller, original)
    assert any(e.reason == "rejected_search_bound" for e in rev.exclusions)
    assert any(x["status"] == "gained" for x in rev.summary["quality"]["capacity"]["changes"])


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"seed": 9999}, "generation_settings_changed"),
        ({"retrieval": {"records": 4}}, "different_input_or_sampling"),
    ],
)
def test_sampling_or_exact_input_difference(tmp_path, change, reason):
    categories = ["capacity", "retrieval"]
    a = run_base(tmp_path / "a", categories=categories)[0]
    b = run_base(tmp_path / "b", categories=categories, settings=change)[0]
    changed = join(a, b)
    assert {item.reason for item in changed.exclusions} == {reason}
    assert {item.state for item in changed.exclusions} == {"not_comparable"}


def test_performance_separate_reference_and_cold_warm(tmp_path, histories):
    ep = {"deployment": dict(CONFIG["deployment"], serving_settings={"gpu_count": 2})}
    a, b = [run_base(tmp_path / n, Overlap(), categories=SPEED, endpoint=ep)[0] for n in ("a", "b")]
    pair = join(histories["original"], b, performance_reference=a)
    throughput = [p for p in pair.points if "aggregate_tokens_per_second" in p.metrics]
    # One single-stream layout and four concurrent layouts, each cold and warm.
    assert len(throughput) == 2 * (4 + 4 * 5) and {p.conditions["cache"] for p in throughput} == {
        "cold",
        "warm",
    }
    assert {p.reference_id for p in throughput} == {a.name}
    for point in throughput:
        values = point.metrics
        assert (
            values["aggregate_tokens_per_second"].baseline
            == 2 * values["tokens_per_second_per_gpu"].baseline
            > 0
        )
        assert values["client_p95_latency_ms"].matched == point.conditions["parallelism"]
    speeds = [p for p in pair.points if "decode_tokens_per_second" in p.metrics]
    assert all(p.metrics["decode_tokens_per_second"].candidate == 12 for p in speeds)
    assert all(p.metrics["prefill_tokens_per_second"].baseline == 300 for p in speeds)
    assert {
        m.reference_id
        for m in evaluate(pair, policy("performance")).results
        if m.metric == "vision_latency_ms"
    } == {a.name}
    assert "mixed_vision" in {p.conditions["scenario"] for p in speeds}
    serial = run_base(tmp_path / "serial", categories=SPEED, endpoint=ep)[0]
    gap = join(a, serial)
    assert any(x.reason == "concurrent_client_load_unverified" for x in gap.exclusions)


def test_verified_reuse_cannot_supply_a_new_repetition(tmp_path):
    folder = run_base(tmp_path, categories=["functional"])[0]
    workspace = load_workspace(tmp_path / "installation.json")
    service = application(workspace, tmp_path)
    plan = load_config(EXAMPLES / "base-plan.yaml", Plan)
    with service.engine.ownership() as engine:
        plan_id = engine.submit(plan, "sample")
        again = engine.archive.folder(plan_id)
    pair = join(folder, again)
    assert evaluate(pair, fixed()).status == "inconclusive"
    assert {e.reason for e in pair.exclusions} == {"same_observation"}
    assert folder.name in pair.records[pair.candidate_id].dependencies
    saved = pair.records[pair.candidate_id]
    assert saved.observed_at == pair.records[pair.baseline_id].observed_at
    assert saved.plan_finished_at != saved.observed_at
    assert next(iter(saved.observations.values()))["reused"]
    native = next(folder.rglob("index.json")).parent
    original_time = read_json(native / "case-000000" / "observation.json")["finished_at"]
    assert next(iter(saved.observations.values()))["case_times"]["case-000000"] == original_time
    assert (
        next(iter(saved.capabilities.values()))["observed_at"]
        == read_json(native / "index.json")["observed_at"]
    )
    isolated = tmp_path / "copied"
    shutil.copytree(again, isolated)
    assert join(folder, isolated) == pair
    separate = run_base(tmp_path / "independent", categories=["functional"])[0]
    missing = join(separate, isolated)
    assert any(e.reason == "missing_reuse_source" for e in missing.exclusions)
    assert evaluate(missing, fixed()).status == "inconclusive"
    resolved = compare(Reader(sources=[folder.parent]), folder, isolated)
    assert resolved == pair


def test_corrupt_portable_copy_is_rejected(tmp_path, histories):
    copied = tmp_path / "copied"
    shutil.copytree(histories["original"], copied)
    assert join(copied, histories["equal"]) == join(histories["original"], histories["equal"])
    next(copied.rglob("response-0.json")).write_text("{}")
    with pytest.raises(CoreError):
        join(copied, histories["equal"])


def test_coarse_kl_and_omissions():
    logs = {1: math.log(0.5), 2: math.log(0.4)}
    other = {1: math.log(0.4), 3: math.log(0.4)}
    assert divergence(logs, logs) == 0
    assert divergence(logs, other) == pytest.approx(
        0.5 * math.log(0.5 / 0.4) + 0.5 * math.log(0.5 / 0.6)
    )
    assert divergence(logs, {4: -1}) is None
    assert divergence(logs, {1: 0}) is None
    assert 0 < divergence({2: -2}, {2: -2.00000001}) < 1e-14
    p = distribution(top(3), 3)
    q = distribution([{**t, "id": t["id"] + 1} for t in top(3)], 3)
    change = delta(p, q)
    assert change["logprob_change"] is None
    assert (
        change["first_choice_mismatch"]
        and change["baseline_only"] == [33]
        and change["candidate_only"] == [36]
    )


def test_two_policies_after_removing_all_measurements(tmp_path):
    folders = [run_base(tmp_path / key, categories=["functional"])[0] for key in ("old", "new")]
    file = tmp_path / "saved.json"
    call = [sys.executable, "-m", "llm_analysis", "--root", str(tmp_path / "old")]

    def execute(*args, code=0):
        proc = subprocess.run([*call, *map(str, args)], capture_output=True, text=True, timeout=90)
        assert proc.returncode == code, proc.stderr
        return json.loads(proc.stdout)

    comparison = execute("compare", folders[0].name, folders[1], "--output", file)
    assert comparison["comparison_id"] == load_config(file, Comparison).comparison_id
    location = folders[0] / "sub" / "output.json"
    blocked = subprocess.run(
        [*call, "compare", *folders, "--output", location], capture_output=True, timeout=90
    )
    assert blocked.returncode != 0 and not location.parent.exists()
    for folder in folders:
        shutil.rmtree(folder.parent.parent)
    for name, rc in [("implementation", 3), ("alternative", 4)]:
        result = execute("evaluate", file, "--policy", EXAMPLES / f"policies/{name}.yaml", code=rc)
        assert result["comparison_id"] == comparison["comparison_id"]
    assert not (tmp_path / "old").exists()


def denominator(pair):
    return {
        (point.point, name): metric.required
        for point in pair.points
        for name, metric in point.metrics.items()
    }


def test_missing_cases_keep_baseline_denominators(tmp_path, histories, correct):
    old = histories["original"]
    expected = denominator(correct)
    for newer in [
        histories["serial"],
        run_base(tmp_path / "answers", categories=["functional"])[0],
        run_base(
            tmp_path / "smaller",
            endpoint={"operating_points": [{"parallelism": 1, "context": 2048}]},
        )[0],
        run_base(
            tmp_path / "probs",
            endpoint={"interface": dict(CONFIG["interface"], probabilities=False)},
        )[0],
        run_base(tmp_path / "different", settings={"seed": 66})[0],
    ]:
        actual = join(old, newer)
        assert denominator(actual) == expected
        coverage = actual.summary["coverage"]
        assert coverage["first_choice_mismatch_rate"]["required"] == 65
        assert coverage["mean_estimated_kl"]["required"] == 102
        assert coverage["retrieval_accuracy"]["required"] == 30


class OtherAmount(Overlap):
    def respond(self, body, headers):
        code, data = super().respond(body, headers)
        usage = data.get("usage")
        if usage and body.get("stream"):
            if usage["prompt_tokens_details"]["cached_tokens"]:
                usage["prompt_tokens_details"]["cached_tokens"] = usage["prompt_tokens"]
            if usage["completion_tokens"] == 2:
                usage["completion_tokens"] = 30
        return code, data


def test_timing_estimators_need_matching_cache_and_actual_work(tmp_path):
    ep = {"operating_points": [{"parallelism": 1, "context": 3072}]}
    a, b, c = [
        run_base(tmp_path / n, server, endpoint=ep, categories=SPEED)[0]
        for n, server in [("a", Overlap()), ("b", Overlap()), ("c", OtherAmount())]
    ]
    pair = join(a, c)
    assert denominator(pair) == denominator(join(a, b))
    assert denominator(pair) == denominator(
        join(a, run_base(tmp_path / "empty", categories=["load"])[0])
    )
    assert {"different_generated_lengths", "different_cached_lengths"} <= {
        e.reason for e in pair.exclusions
    }
    for point in pair.points:
        if point.conditions["family"] != "performance":
            continue
        if point.conditions["cache"] == "warm":
            assert not any(v.matched for v in point.metrics.values())
        elif point.conditions["scenario"] in ("vision", "lookup"):
            for name, data in point.metrics.items():
                if name == "prefill_tokens_per_second":
                    assert data.matched == 1
                elif name != "client_ttft_ms":
                    assert data.matched == 0


class ObjectAnswers(Overlap):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def respond(self, body, headers):
        code, data = super().respond(body, headers)
        if body.get("tools"):
            function = data["choices"][0]["message"]["tool_calls"][0]["function"]
            function["arguments"] = (
                json.loads(function["arguments"])
                if self.mode == "object"
                else '{"hall":"north","locker":"B7"}'
            )
        return code, data


def test_object_arguments_cannot_certify_exact_serialization(tmp_path):
    a, b, c = [
        run_base(tmp_path / str(i), ObjectAnswers(form), categories=["functional"])[0]
        for i, form in enumerate(["string", "object", "object"])
    ]
    for left, status in ((a, "failure"), (c, "inconclusive")):
        pair = join(left, b)
        assert evaluate(pair, fixed()).status == status
        point = next(p for p in pair.points if p.conditions["scenario"] == "tools")
        assert point.metrics["valid_tool_call_rate"].candidate == 1
        assert point.metrics["functional_accuracy"].candidate == 1
        assert point.metrics["argument_mismatch_rate"].value == (1 if left == a else None)
        assert point.samples[0]["details"]["candidate_arguments"] == ["object"]


class Sensitivity(SyntheticEndpoint):
    def __init__(self, solo, batch, changed=False):
        super().__init__()
        self.solo = solo
        self.batch = batch
        self.changed = changed

    def trace(self, body):
        response = super().trace(body)
        alone = len(body["streams"]) == 1
        response["system_fingerprint"] = "other" if self.changed and alone else "fixture-v1"
        for step in response["steps"]:
            for stream in step["members"]:
                stream["top"] = top(body["top_k"], self.solo if alone else self.batch)
        return response


def test_solo_fingerprint_cannot_widen_layout_limits(tmp_path):
    old, new, matching, changed = [
        run_base(
            tmp_path / str(i),
            server,
            categories=["capacity", "numerical"],
            settings={
                "numerical": {
                    "top_k": 5,
                    "offsets": [0],
                    "layouts": [[0, 1]],
                    "concurrent_lengths": [1500],
                }
            },
        )[0]
        for i, server in enumerate(
            (
                Sensitivity(0, 0),
                Sensitivity(-0.02, 0.02),
                Sensitivity(0.02, 0.02),
                Sensitivity(-0.1, 0.02, True),
            )
        )
    ]
    p = Policy(
        id="limits",
        version=1,
        mode="evaluate",
        rules={"max_abs_logprob_change": {"max_value": "reference_self_variation"}},
    )
    for pair in [join(old, new, matching), join(old, new, matching, changed)]:
        result = evaluate(pair, p)
        assert result.status == "failure"
        affected = [r for r in result.results if "layout_sensitivity" in r.point]
        assert affected and all(
            r.status == "failure" and r.limit == 0 and r.calibration_ids == [matching.name]
            for r in affected
        )
    assert any(
        e.side == "calibration" and e.reason == "server_fingerprint_changed"
        for e in pair.exclusions
    )
    assert any(
        e.reason == "server_fingerprint_changed" for e in join(old, changed, matching).exclusions
    )


def test_short_retrieval_cannot_confirm_capacity(tmp_path):
    class MissingReservation(SyntheticEndpoint):
        def respond(self, body, headers):
            code, data = super().respond(body, headers)
            if data.get("usage", {}).get("prompt_tokens") == 2048:
                trace = data["llm_analysis"]
                trace.pop("reserved_output", None)
                trace.get("residency", {}).pop("reserved_output", None)
            return code, data

    def trial(name, context, server):
        return run_base(
            tmp_path / name,
            server,
            categories=["capacity", "retrieval"],
            endpoint={"operating_points": [{"parallelism": 1, "context": context}]},
        )[0]

    old = trial("short", 2176, SyntheticEndpoint())
    new = trial("long", 3072, MissingReservation())
    pair = join(old, new)
    check = Policy(
        id="cap",
        version=1,
        mode="evaluate",
        rules={"verified_capacity": {"direction": "higher", "max_loss": 0, "unit": "absolute"}},
    )
    assert evaluate(pair, check).status == "inconclusive"
    assert pair.summary["coverage"]["retrieval_accuracy"] == {"matched": 5, "required": 5}
    assert pair.summary["quality"]["capacity"]["changes"][0]["status"] == "unverified"
    assert any(e.reason == "output_reservation_unverified" for e in pair.exclusions)


def test_all_vision_streams_are_in_scope_but_only_first_for_mixed(tmp_path):
    ep = {"operating_points": [{"parallelism": 2, "context": 3072}]}
    old, new = [
        run_base(tmp_path / n, Overlap(), endpoint=ep, categories=SPEED)[0] for n in ("a", "b")
    ]
    pair = join(old, new)
    for scenario, expected in [("vision", {0, 1}), ("mixed_vision", {0})]:
        streams = [
            p
            for p in pair.points
            if p.conditions.get("scenario") == scenario
            and p.conditions.get("parallelism") == 2
            and "vision_latency_ms" in p.metrics
        ]
        assert {p.conditions.get("stream") for p in streams} == expected
        assert all(
            p.metrics["vision_latency_ms"] == p.metrics["client_latency_ms"] for p in streams
        )


def test_server_decode_source_rejects_placeholder(tmp_path):
    from llm_analysis.analysis.probes import replies
    from llm_analysis.files import write_json

    for i, rate in enumerate([-1, "", False, None, 12]):
        write_json(
            tmp_path / f"response-{i}.json",
            {"decode_tokens_per_second": 12, "raw": [{"timings": {"predicted_per_second": rate}}]},
        )
    assert replies(tmp_path, 5)[1] == ("client_stream",) * 4 + ("server",)


def test_inconclusive_concurrency_preserves_other_comparisons(tmp_path, histories):
    class AbsentTelemetry(SyntheticEndpoint):
        def respond(self, body, headers):
            code, data = super().respond(body, headers)
            if int(headers.get("x-llm-analysis-size", 1)) > 1:
                data.pop("llm_analysis", None)
            return code, data

    candidate = run_base(tmp_path, AbsentTelemetry())[0]
    pair = join(histories["original"], candidate, histories["repeat"])
    assert evaluate(pair, fixed()).status == "pass"
    assert evaluate(pair, policy()).status == "inconclusive"
    assert any(e.reason == "output_reservation_unverified" for e in pair.exclusions)


def test_ranked_logprob_margin_and_layout_width_at_decimal_limit():
    from llm_analysis.analysis.numerical import values

    def point(a, b):
        return distribution([{"id": 1, "logprob": a}, {"id": 2, "logprob": b}], 2)

    a = point(-1.0, -2.0)
    b = point(-1.1, -2.2)
    prior = delta(a, b)
    assert prior["logprob_change"] == -0.1 and prior["margin_change"] == 0.1
    assert prior["candidate_margin"] == 1.1
    after = delta(a, point(-1.2, -2.4))
    change = values(after, prior)
    assert change["max_abs_logprob_change"] == change["max_abs_margin_change"] == 0.1


@pytest.mark.parametrize(
    "data",
    [
        {"fingerprint": {"unexpected": 1}},
        {"raw": [{"system_fingerprint": {"unexpected": 1}}]},
    ],
)
def test_bad_fingerprint_is_a_controlled_error(tmp_path, data):
    from llm_analysis.analysis.probes import replies
    from llm_analysis.files import write_json

    write_json(tmp_path / "response-0.json", data)
    with pytest.raises(Invalid, match="fingerprint"):
        replies(tmp_path, 1)


def test_changed_cache_in_one_repeat_is_reported(tmp_path, histories):
    class StateChange(SyntheticEndpoint):
        def trace(self, body):
            reply = super().trace(body)
            reply["steps"][0]["members"][0]["cache_state"] = "different"
            return reply

    extra = run_base(tmp_path, StateChange())[0]
    for repeats, status in [((extra,), "inconclusive"), ((histories["repeat"], extra), "pass")]:
        pair = join(histories["original"], histories["equal"], *repeats)
        assert evaluate(pair, policy()).status == status
        reported = [
            e
            for e in pair.exclusions
            if e.side == "calibration" and e.reason == "prefix_or_batch_changed"
        ]
        assert reported and {e.detail["calibration_id"] for e in reported} == {extra.name}
        assert any("layout_sensitivity" in e.point for e in reported)
