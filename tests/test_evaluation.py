"""Policy contract, including machine output when no process can reach the endpoint."""

import json
import subprocess
import sys

import jsonschema
import pytest
from conftest import EXAMPLES
from pydantic import ValidationError

from llm_analysis.analysis.evaluate import Evaluation, evaluate
from llm_analysis.analysis.model import Body, Comparison, ComparisonPoint, Value
from llm_analysis.files import Invalid, load_config, read_json, write_json
from llm_analysis.protocols import Policy

SAMPLE = EXAMPLES / "comparison.json"
POLICIES = EXAMPLES / "policies"
HIGH = "retrieval_accuracy"
LOW = "client_latency_ms"
MEAN = "mean_estimated_kl"
RATE = "first_choice_mismatch_rate"


def rule(direction="higher", limit=0.01, unit="absolute", **opts):
    return {"direction": direction, "max_loss": limit, "unit": unit, **opts}


def policy(checks=None, show=None):
    if show:
        return Policy(id="demo", version=1, mode="describe", metrics=show)
    return Policy(id="demo", version=1, mode="evaluate", rules=checks)


def value(left, right, **kwargs):
    return Value(
        baseline=left,
        candidate=right,
        required=kwargs.pop("required", 1),
        matched=kwargs.pop("matched", 1),
        **kwargs,
    )


def pair(*rows):
    data = read_json(SAMPLE)
    data.pop("comparison_id")
    data["points"] = [
        ComparisonPoint(
            point=f"p-{i}",
            reference_id=data["baseline_id"],
            conditions={},
            metrics=metrics,
            evidence=[],
        )
        for i, metrics in enumerate(rows)
    ]
    return Comparison.seal(Body(**data))


@pytest.mark.parametrize("name,model", [("comparison", Comparison), ("evaluation", Evaluation)])
def test_example_contracts(name, model):
    path = EXAMPLES / (name + ".json")
    jsonschema.validate(read_json(path), model.model_json_schema())
    real = load_config(path, model)
    assert real.model_dump() == read_json(path)


@pytest.mark.parametrize(
    "name,direction,left,right,limit,warn,unit,expected",
    [
        (HIGH, "higher", 0.95, 0.94, 0.01, 0.01, "absolute", "pass"),
        (HIGH, "higher", 0.95, 0.94, 0.01, 0.009, "absolute", "warning"),
        (HIGH, "higher", 0.95, 0.9399999999, 0.01, 0.01, "absolute", "failure"),
        (HIGH, "higher", 0.8, 0.76, 0.05, 0.05, "relative", "pass"),
        (HIGH, "higher", 0.8, 0.81, 0, 0, "relative", "pass"),
        (HIGH, "higher", 0.8, 0.759999, 0.05, None, "relative", "failure"),
        (LOW, "lower", 100, 110, 0.1, 0.1, "relative", "pass"),
        (LOW, "lower", 100, 110, 0.1, 0.099, "relative", "warning"),
        (LOW, "lower", 100, 110.0000001, 0.1, None, "relative", "failure"),
        (LOW, "lower", 3.1, 3.2, 0.1, None, "absolute", "pass"),
        (LOW, "lower", 100, 90, 0, None, "absolute", "pass"),
        (LOW, "lower", 0, 10, 1, None, "relative", "inconclusive"),
        (HIGH, "higher", 0, 0.1, 1, None, "relative", "inconclusive"),
    ],
)
def test_exact_boundaries(name, direction, left, right, limit, warn, unit, expected):
    result = evaluate(
        pair({name: value(left, right)}),
        policy({name: rule(direction, limit, unit, warn_above=warn)}),
    )
    assert result.status == expected
    if expected == "inconclusive":
        assert result.results[0].reason == "zero_baseline"
    if result.results[0].status == "improved":
        assert result.results[0].value < 0


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"typo": rule()},
        {RATE: rule()},
        {LOW: rule()},
        {HIGH: rule("lower")},
        {HIGH: rule(unit="wrong")},
        {HIGH: rule(limit=1.1)},
        {RATE: {"max_value": 1.1}},
        {RATE: {"max_value": "reference_self_variation"}},
        {HIGH: {"max_value": 0.01}},
        {RATE: {"max_value": -1}},
        {HIGH: rule(warn_above=0.02)},
        {LOW: rule(limit=True)},
        {MEAN: {"max_value": 0.01, "warn_above": 0.02}},
        {MEAN: {"max_value": float("inf")}},
    ],
)
def test_invalid_rules(config):
    with pytest.raises(ValidationError):
        policy(config)


def test_description_requires_known_unique_metrics():
    for metrics in ([LOW, LOW], ["unrecognized"]):
        with pytest.raises(ValidationError):
            policy(show=metrics)


def test_basic_contract_and_partial_data():
    checks = {HIGH: rule(), LOW: rule("lower", 1, warn_above=0.1)}
    record = pair({HIGH: value(0.9, 0.95, required=2, missing="not_measured"), LOW: value(10, 11)})
    incomplete = evaluate(record, policy(checks))
    assert incomplete.status == "inconclusive"
    results = {r.metric: r for r in incomplete.results}
    assert results[HIGH].status == "inconclusive" and results[LOW].status == "warning"
    assert results[HIGH].matched == 1 and results[HIGH].required == 2
    assert evaluate(record, policy(show=[HIGH])).results[0].reason == "partial_overlap"
    assert evaluate(record, policy(show=[MEAN])).exit_code == 3
    assert evaluate(record, policy(show=[MEAN, HIGH])).exit_code == 4
    assert evaluate(pair(), policy(checks)).status == "inconclusive"
    assert evaluate(pair(), policy(show=[HIGH])).status == "inconclusive"
    assert (
        evaluate(pair({HIGH: value(0.9, 0.8)}, {HIGH: value(0.5, 1)}), policy(checks)).status
        == "failure"
    )


def test_repeated_calibration_and_contradiction():
    record = pair({MEAN: Value(required=1, matched=1, value=0.01)})
    check = policy({MEAN: {"max_value": "reference_self_variation"}})
    assert evaluate(record, check).results[0].reason == "missing_calibration"
    data = record.model_dump(exclude={"comparison_id"})
    identifier = "repeated"
    data["records"][identifier] = {**data["records"][record.baseline_id], "id": identifier}
    data["calibration_ids"] = [identifier]
    data["points"][0]["metrics"][MEAN].update(calibration=0.01, calibration_ids=[identifier])
    record = Comparison.seal(Body(**data))
    assert evaluate(record, check).status == "pass"
    with pytest.raises(Invalid):
        evaluate(
            record, policy({MEAN: {"max_value": "reference_self_variation", "warn_above": 0.02}})
        )


def test_changed_checksum_or_metric_rejected():
    record = load_config(SAMPLE, Comparison)
    check = load_config(POLICIES / "quantization.yaml", Policy)
    decision = evaluate(record, check)
    assert decision == load_config(EXAMPLES / "evaluation.json", Evaluation)
    decision.results[0].status = "pass"
    with pytest.raises(ValidationError):
        Evaluation.model_validate(decision.model_dump())
    record.points[0].metrics[RATE].value = 0
    with pytest.raises(ValidationError):
        evaluate(record, check)


def run(*args):
    process = subprocess.run(
        [sys.executable, "-m", "llm_analysis", "evaluate", *map(str, args)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.stdout.count("\n") == 1, process.stderr
    record = json.loads(process.stdout)
    assert record["exit_code"] == process.returncode
    assert bool(process.stderr) == (process.returncode == 64)
    return record


@pytest.mark.parametrize(
    "version,rc,status",
    [
        (0.03, 0, "pass"),
        (0.05, 1, "warning"),
        (0.02999, 2, "failure"),
        (None, 3, "inconclusive"),
        ("show", 4, "descriptive"),
    ],
)
def test_offline_process_codes(tmp_path, version, rc, status):
    if version is None:
        p = policy({LOW: rule("lower")})
    elif version == "show":
        p = policy(show=[RATE, HIGH])
    else:
        p = policy({RATE: {"max_value": version, "warn_above": 0.02 if rc == 1 else None}})
    file = tmp_path / "policy.json"
    write_json(file, p.model_dump())
    saved = tmp_path / "result.json"
    output = run(SAMPLE, "--policy", file, "--output", saved)
    assert output["status"] == status and output["exit_code"] == rc
    assert output == read_json(saved)
    assert Evaluation.model_validate(output).policy == p


@pytest.mark.parametrize(
    "args,code",
    [
        ([], "invalid_arguments"),
        ([SAMPLE, "--nope", "--policy", POLICIES / "performance.yaml"], "invalid_arguments"),
        ([SAMPLE, "--policy", SAMPLE], "invalid_policy"),
        ([POLICIES / "performance.yaml", "--policy", SAMPLE], "invalid_comparison"),
    ],
)
def test_process_errors(args, code):
    from llm_analysis.cli import CONTRACTS

    result = run(*args)
    jsonschema.validate(result, CONTRACTS["evaluation"].model_json_schema())
    CONTRACTS["evaluation"].model_validate(result)
    assert (
        result["status"] == "error" and result["exit_code"] == 64 and result["error_code"] == code
    )
    if code == "invalid_policy":
        assert result["candidate_id"] == "demo-quantized"


def test_existing_output_collision_yields_64(tmp_path):
    destination = tmp_path / "decision.json"
    destination.write_text("unchanged")
    result = run(SAMPLE, "--policy", POLICIES / "quantization.yaml", "--output", destination)
    assert result["error_code"] == "output_error" and result["exit_code"] == 64
    assert result["policy"] == {"id": "quantization", "version": 1}
    assert destination.read_text() == "unchanged"


def test_mixed_clocks_give_explicit_exclusions_and_decimal_means():
    from llm_analysis.analysis.groups import Groups, Sample

    groups = Groups("demo-original")
    meta = {"scenario": "mixed"}
    for x, method in [(0.2, "server"), (0.1, "client_stream")]:
        groups.add(
            meta,
            {LOW: Sample.paired(0.1, x), "decode_tokens_per_second": Sample.paired(22, 22, method)},
            ["test"],
        )
    summary = groups.results()[0].metrics
    assert summary[LOW].candidate == 0.15
    assert evaluate(pair(summary), policy({LOW: rule("lower", 0.05)})).status == "pass"
    assert groups.exclusions[0].reason == "mixed_estimators"
    assert (
        evaluate(pair(summary), policy({"decode_tokens_per_second": rule()})).results[0].reason
        == "mixed_estimators"
    )


def test_rule_order_does_not_change_decision():
    check = {LOW: rule("lower"), HIGH: rule()}
    evidence = pair({HIGH: value(0.9, 0.91), LOW: value(10, 9)})
    assert evaluate(evidence, policy(check)) == evaluate(
        evidence, policy(dict(reversed(check.items())))
    )


def test_same_reference_rejected_even_with_new_digest():
    data = read_json(SAMPLE)
    data.pop("comparison_id")
    data["records"].pop(data["candidate_id"])
    data["candidate_id"] = data["baseline_id"]
    with pytest.raises(ValidationError, match="distinct"):
        Comparison.seal(Body(**data))


@pytest.mark.parametrize("n", [7, 9, 13, 17])
def test_relative_limit_exact_after_repeating_fractions(n):
    from llm_analysis.analysis.groups import Sample, summarize

    fractions = summarize(HIGH, [Sample.paired(float(i < 5), float(i < 4)) for i in range(n)])
    saved = pair({HIGH: fractions})
    assert "exact" in saved.points[0].metrics[HIGH].model_dump()
    restored = Comparison.model_validate_json(saved.model_dump_json())
    output = evaluate(restored, policy({HIGH: rule(limit=0.2, unit="relative")}))
    assert output.status == "pass" and output.results[0].value == 0.2
    assert (
        evaluate(restored, policy({HIGH: rule(limit=0.1999999, unit="relative")})).status
        == "failure"
    )
