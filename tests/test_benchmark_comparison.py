"""Independent repeats, strict coverage and unrounded policies for B."""

import json
import subprocess
import sys
from fractions import Fraction
from itertools import combinations, product
from random import Random

import pytest
from conftest import EP, EXAMPLES, PASS, ZERO
from test_benchmark_report import ERROR, NAME, PRICES, TIMEOUT, make_suite, obtain, run

from llm_analysis.analysis.compare import compare
from llm_analysis.analysis.evaluate import evaluate
from llm_analysis.analysis.model import Comparison
from llm_analysis.analysis.pairs import Observation, variation
from llm_analysis.analysis.records import Reader
from llm_analysis.analysis.report import BenchmarkReport, settings
from llm_analysis.config import Plan, PublishedLimit
from llm_analysis.execution import Outcome
from llm_analysis.files import Invalid, read_json
from llm_analysis.protocols import Policy, Result


def join(a, b, *controls, **kwargs):
    record = compare(Reader(), a, b, calibration=list(controls), **kwargs)
    assert record.method == "benchmark-items-v1"
    assert Comparison.model_validate_json(record.model_dump_json()) == record
    return record


def metric(pair, name="benchmark_accuracy"):
    return next(p.metrics[name] for p in pair.points if name in p.metrics)


def policy(limit=0, metric="benchmark_accuracy"):
    return Policy(
        id="demo",
        version=1,
        mode="evaluate",
        rules={metric: {"direction": "higher", "max_loss": limit, "unit": "absolute"}},
    )


def test_four_reference_passes_and_one_candidate(engine):
    # The first question flips twice against the new answer, the second loses once.
    runs = [[PASS, ZERO], [ZERO, PASS], [PASS, TIMEOUT], [ZERO, ZERO]]
    a = run(engine, runs)
    b = run(engine, [[PASS, ZERO]])
    pair = join(a, b)
    share = metric(pair)
    assert share.matched == share.required == 2
    assert (share.baseline, share.candidate) == (0.375, 0.5)
    assert metric(pair, "benchmark_score").baseline == 0.375
    state = pair.summary["benchmarks"][NAME]
    assert state["reference_pairs"] == 12
    assert state["reference_score_changes"] == 7
    assert state["reference_verdict_changes"] == 9
    assert state["candidate_pairs"] == 8
    assert (state["gains"], state["losses"], state["ties"]) == (2, 1, 5)
    assert state["reference_disagreement"] == 7 / 12
    assert state["candidate_disagreement"] == 3 / 8
    assert state["candidate_verdict_changes"] == 4
    official = pair.summary["reports"][a.name]["benchmarks"][NAME]["totals"]
    assert official["operations"]["timeout_items"] == 1
    assert official["operations"]["cost_unavailable"] == "no_prices"
    assert evaluate(pair, policy()).status == "pass"
    assert evaluate(pair, policy()).results[0].status == "improved"


def test_extra_references_for_variation_only(engine):
    a = run(engine, [[PASS, PASS]])
    b = run(engine, [[ZERO, PASS]])
    c = run(engine, [[ZERO, ZERO], [ZERO, ZERO], [PASS, PASS]])
    pair = join(a, b, c)
    assert pair.summary["benchmarks"][NAME]["reference_pairs"] == 12
    assert pair.summary["benchmarks"][NAME]["candidate_pairs"] == 8
    assert metric(pair).baseline == 1
    assert metric(pair).candidate == 0.5
    assert evaluate(pair, policy(0.5)).status == "pass"
    assert evaluate(pair, policy(0.49)).status == "failure"
    assert len(pair.points[0].samples[0]["details"]["calibration"]) == 3
    assert pair.records[c.name].manifest_sha256


def test_repeated_outages_do_not_inflate_reference_variation(engine):
    a = run(engine, [[PASS, PASS]], retry=True)
    b = run(engine, [[ZERO, PASS]])
    pair = join(a, b)
    state = pair.summary["benchmarks"][NAME]
    assert state["reference_disagreement"] is None
    assert state["candidate_pairs"] == 2
    assert state["reference_pairs"] == 0


def test_no_self_comparison_via_reuse(engine):
    a = run(engine, [[PASS, ZERO]])
    reused = run(engine, [[ZERO, PASS]], reusing=True)
    b = run(engine, [[ZERO, ZERO]])
    e = join(a, reused)
    assert evaluate(e, policy(1)).status == "inconclusive"
    assert metric(e).matched == metric(e, "benchmark_score").matched == 0
    assert e.summary["benchmarks"][NAME]["candidate_pairs"] == 0
    pair = join(a, b, reused)
    assert pair.summary["benchmarks"][NAME]["reference_pairs"] == 0
    assert any(
        v.side == "calibration" and v.reason == "reused_observation" for v in pair.exclusions
    )
    assert metric(pair).baseline == 0.5


@pytest.mark.parametrize(
    "changed",
    [
        "effort",
        "timeout",
        "limit",
        "scope",
        "revision",
        "version",
        "image",
        "context",
        "ceiling",
        "tool",
        "seed",
    ],
)
def test_protocol_mismatch_is_never_a_pass(engine, changed):
    a = run(engine, [[PASS, ZERO]])
    suite = engine.workspace.suites[NAME]
    definition = engine.workspace.definitions[NAME]
    profile = engine.workspace.endpoints[EP]
    if changed == "effort":
        definition.generation.reasoning_effort = "high"
    elif changed == "timeout":
        definition.request_timeout_seconds = 60
    elif changed in ("limit", "scope"):
        definition.generation.published_token_limits = [
            PublishedLimit(
                tokens=120,
                scope="task" if changed == "scope" else "per_response",
                source="https://protocol.example.invalid/v1",
                revision="v1",
            )
        ]
    elif changed == "version":
        suite.harness_version = "2"
    elif changed == "revision":
        definition.protocol = "https://protocol.example.invalid/v2"
    elif changed == "seed":
        definition.generation.seed = 7
    elif changed == "context":
        profile.operating_points[0].context = 70000
    elif changed == "image":
        from llm_analysis.protocols import ImageRef

        suite.artifacts.images.append(
            ImageRef(role="main", platform="linux/amd64", reference="sha256:" + "4" * 64)
        )
        # Supply exactly the declared synthetic image to the scheduler.
        from llm_analysis.execution import simulated_usage

        def availability(worker):
            sample = simulated_usage(worker)
            sample.images = {"linux/amd64": ["sha256:" + "4" * 64]}
            return sample

        engine.usage = availability
    elif changed == "ceiling":
        profile.output_ceiling = 1500
    elif changed == "tool":
        definition.tool_budget = 500
    b = run(engine, [[PASS, ZERO]])
    pair = join(a, b)
    assert metric(pair).matched == 0
    assert metric(pair).missing == "not_comparable"
    assert pair.summary["benchmarks"][NAME]["incompatible"] == 2
    assert any(e.reason == "different_item_or_protocol" for e in pair.exclusions)
    assert evaluate(pair, policy(1)).status == "inconclusive"


def test_addresses_ignored_and_engine_change_explicit(engine):
    a = run(engine, [[PASS, ZERO]])
    ep = engine.workspace.endpoints[EP]
    ep.endpoint.base_url = "https://another.example.invalid:9999/v1"
    ep.deployment.engine_version = "1.4"
    b = run(engine, [[PASS, ZERO]])
    pair = join(a, b, vary=["engine_version"])
    assert metric(pair).matched == 2
    assert "another.example" not in pair.model_dump_json()
    assert any(
        d.field == "deployment.engine_version" and d.kind == "intentional" for d in pair.differences
    )
    c = run(engine, [[PASS, ZERO]])
    with pytest.raises(Invalid, match="baseline system"):
        join(a, b, c)


def test_missing_items_and_partial_repetitions_do_not_pass(engine):
    a = run(engine, [[PASS, ZERO]])
    b = run(engine, [[PASS]], selected=["short-answer"])
    pair = join(a, b)
    assert metric(pair).matched == 1 and metric(pair).required == 2
    assert metric(pair, "benchmark_score").matched == 0
    assert evaluate(pair, policy()).status == "inconclusive"
    pair = join(b, a)
    assert metric(pair).matched == metric(pair).required == 1
    assert pair.summary["benchmarks"][NAME]["candidate_only"] == 1
    assert evaluate(pair, policy()).status == "pass"
    c = run(engine, [[PASS, ZERO], [PASS, ERROR]])
    gap = join(a, c)
    assert metric(gap).matched == 1
    assert evaluate(gap, policy()).status == "inconclusive"
    assert any(e.reason == "incomplete_repetitions" for e in gap.exclusions)
    assert gap.summary["benchmarks"][NAME]["candidate_pairs"] == 3


def test_unrounded_binary_mean_and_cost_per_solution(engine):
    make_suite(engine, 3)
    one = Outcome(Result(grade_validity="valid", score=1, input_tokens=100, output_tokens=25))
    zero = Outcome(Result(grade_validity="valid", score=0, input_tokens=100, output_tokens=25))
    a = run(engine, [[one, one, zero]] * 3)
    b = run(engine, [[zero, one, zero]])
    cfg = settings()
    cfg.prices[NAME] = PRICES
    result = join(a, b, benchmark_settings=cfg)
    for name in ("benchmark_accuracy", "benchmark_score"):
        assert metric(result, name).number("baseline") == Fraction(2, 3)
        assert metric(result, name).number("candidate") == Fraction(1, 3)
        assert evaluate(result, policy(0.3333333333333333, name)).status == "failure"
        assert evaluate(result, policy(0.3333333333333334, name)).status == "pass"
    cost = metric(result, "cost_per_solved")
    assert cost.baseline == 0.000525 and cost.candidate == 0.00105
    cfg.prices[b.name] = PRICES.model_copy(update={"currency": "USD"})
    conflict = join(a, b, benchmark_settings=cfg)
    assert metric(conflict, "cost_per_solved").missing == "not_comparable"


def test_pair_counts_match_independent_enumeration(engine):
    rng = Random(8)
    result = obtain(run(engine, [[PASS, ZERO]]))
    unit = result.jobs[0]

    def event():
        grade = rng.choice([0.2, 0.3, 0.75, 1, 0, 0, 1.3, -4])
        return Observation(
            "run", unit, unit.items[0].model_copy(update={"score": grade, "status": "native_grade"})
        )

    for _ in range(90):
        a, b = (
            [event() for _ in range(rng.randrange(35))],
            [event() for _ in range(rng.randrange(12))],
        )
        out = variation(a, b)
        assert (
            sum(t.item.score != s.item.score for t, s in combinations(a, 2))
            == out["reference_score_changes"]
        )
        assert sum(t.item.score < s.item.score for t, s in product(a, b)) == out["gains"]
        assert sum(t.item.score > s.item.score for t, s in product(a, b)) == out["losses"]


def test_mixed_and_invalid_references(engine):
    a = run(engine, [[PASS, ZERO]])
    b = run(engine, [[ZERO, PASS]])
    with pytest.raises(Invalid, match="performance reference"):
        join(a, b, performance_reference=a)
    with engine.ownership():
        pid = engine.submit(Plan.model_validate({"measurements": [{"name": NAME}]}), EP)
        while work := engine.issue():
            engine.finish(work.active, PASS)
        with pytest.raises(Invalid, match="base archives"):
            join(a, engine.archive.folder(pid))


def test_offline_cli_unchanged_files_and_machine_decision(engine, tmp_path):
    a = run(engine, [[PASS, PASS]])
    b = run(engine, [[PASS, ZERO]])
    target = tmp_path / "report.json"
    cfg = EXAMPLES / "benchmark-analysis.yaml"

    def command(*args, status=0):
        proc = subprocess.run(
            [sys.executable, "-m", "llm_analysis", "--root", str(tmp_path), *map(str, args)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == status, proc.stderr
        return json.loads(proc.stdout)

    result = command("report", a.name, "--settings", cfg, "--output", target)
    assert BenchmarkReport.model_validate(read_json(target)).report_id == result["report_id"]
    out = tmp_path / "pair.json"
    summary = command("compare", a, b.name, "--settings", cfg, "--output", out)
    assert summary["method"] == "benchmark-items-v1"
    assert Comparison.model_validate(read_json(out)).comparison_id == summary["comparison_id"]
    rule = tmp_path / "policy.json"
    rule.write_text(policy().model_dump_json())
    decision = command("evaluate", out, "--policy", rule, status=2)
    assert decision["status"] == "failure" and decision["results"][0]["value"] == 0.5
    assert decision["results"][0]["matched"] == 2


@pytest.mark.parametrize("change", ["mandatory_repetitions", "official_deadline"])
def test_protocol_controls_separate_from_optional_repeat_counts(engine, change):
    bm = engine.workspace.definitions[NAME]
    bm.llm_activity = "high"
    bm.required_repetitions = 2
    a = run(engine, [[PASS, ZERO]] * 2)
    if change == "mandatory_repetitions":
        bm.required_repetitions = 1
    else:
        bm.timed = True
    b = run(engine, [[PASS, ZERO]] * bm.required_repetitions)
    result = join(a, b)
    for name in ("benchmark_accuracy", "benchmark_score"):
        assert metric(result, name).missing == "not_comparable"
        assert evaluate(result, policy(1, name)).exit_code == 3


def test_repetition_weights_must_be_proportional_for_totals(engine):
    def selection(counts):
        names = ["short-answer", "extract-date"]
        plan = Plan.model_validate(
            {
                "benchmarks": [
                    {"name": NAME, "tasks": [k], "repetitions": n, "parallelism": 1}
                    for k, n in zip(names, counts, strict=True)
                ]
            }
        )
        with engine.ownership():
            pid = engine.submit(plan, EP, rerun=True)
            while job := engine.issue():
                score = int(job.job.task == names[0])
                engine.finish(
                    job.active,
                    Outcome(
                        Result(
                            grade_validity="valid", score=score, input_tokens=100, output_tokens=1
                        )
                    ),
                )
            return engine.archive.folder(pid)

    cfg = settings()
    cfg.prices[NAME] = PRICES
    a = selection((1, 3))
    b = selection((3, 1))
    result = join(a, b, benchmark_settings=cfg)
    assert obtain(a).totals.score == 0.25 and obtain(b).totals.score == 0.75
    assert metric(result).baseline == metric(result).candidate == 0.5
    assert any(e.reason == "different_question_weights" for e in result.exclusions)
    for name in ("benchmark_score", "cost_per_solved"):
        assert metric(result, name).missing == "not_comparable"
    assert evaluate(result, policy(0, "benchmark_score")).status == "inconclusive"
    c = selection((2, 6))
    result = join(a, c, benchmark_settings=cfg)
    assert (
        metric(result, "benchmark_score").baseline
        == metric(result, "benchmark_score").candidate
        == 0.25
    )
    assert metric(result, "cost_per_solved").matched == 1
