"""Independent review regressions using original synthetic framework files and real archives."""

from fractions import Fraction

import pytest
from conftest import EP, PASS, ZERO
from test_benchmark_comparison import join, metric, policy
from test_benchmark_report import NAME, obtain, run
from test_initialization import prepared  # noqa: F401
from test_native_execution import emit_evalscope, native, stage  # noqa: F401

from llm_analysis.analysis.aggregate import tally
from llm_analysis.analysis.evaluate import evaluate
from llm_analysis.analysis.pairs import value
from llm_analysis.analysis.parameters import sampling, settings_for_item
from llm_analysis.analysis.records import Reader
from llm_analysis.analysis.report import report, settings
from llm_analysis.config import Plan
from llm_analysis.execution import Outcome
from llm_analysis.files import read_json, write_json
from llm_analysis.protocols import Policy, Prices, Result


def recover(case, *, cancel=False):
    *_, make, pid = case
    with make().ownership() as engine:
        if cancel:
            engine.control("cancel", pid)
        engine.archive.verify(pid)
        return engine.archive.folder(pid)


def repeat(case):
    runner, _, lock, make, _ = case
    plan = Plan.model_validate({"benchmarks": [{"name": "suite"}]})
    with make().ownership() as engine:
        pid = engine.submit(plan, "test", rerun=True)
        return runner, engine.issue(), lock, make, pid


def fail_from(case, start, score=0):
    root = stage(case)
    emit_evalscope(root, score)
    next((root / "results/reports").rglob("*.json")).unlink()
    for i in range(start, 5):
        path = case[1].native / "requests" / f"{i:06}.json"
        write_json(path, {"call": i, "status": 503, "faults": ["transient"]})


@pytest.mark.parametrize("final", ["cancel", "contradiction", "complete"])
def test_verify_each_earlier_item_and_count_once(request, final):
    case = request.getfixturevalue("native")
    runner, work, lock, make, pid = case
    fail_from(case, 4)
    with make().ownership() as engine:
        current = engine.issue()
        assert current.job.id == work.job.id
    again = runner, current, lock, make, pid
    if final == "complete":
        emit_evalscope(stage(again), 1)
    else:
        fail_from(again, 2, int(final == "contradiction"))
    path = recover(again, cancel=final != "complete")
    sec = report(Reader(), path).benchmarks["suite"]
    items = {it.id: it for it in sec.jobs[0].items}
    assert sec.totals.requested == 4
    assert sec.totals.operations["attempts"] == 2
    assert all(
        v.score == 0
        for k, it in items.items()
        for v in it.other_grades
        if v.attempt_id == work.active.id
    )
    if final == "complete":
        assert sec.totals.score == 1 and sec.totals.correct == 4
        assert sec.totals.secondary["retry_disagreements"] == 3
        assert all(
            it.selection == "complete" and it.attempt_id == current.active.id
            for it in items.values()
        )
        assert len(items["blue/0"].other_grades) == 1
    else:
        assert sec.totals.cancelled == 1 and sec.totals.score is None
        assert items["blue/0"].selection == "first_verified"
        assert items["blue/0"].attempt_id == work.active.id
        assert work.active.id in items["red/1"].evidence
        if final == "cancel":
            assert sec.totals.denominator == sec.totals.incorrect == 3
            assert items["red/0"].other_grades[0].attempt_id == current.active.id
        else:
            assert sec.totals.denominator == sec.totals.incorrect == 2
            assert items["red/0"].status == "under_review"
            assert items["red/0"].score is None
            assert items["red/0"].conditions == {}
            assert [g.score for g in items["red/0"].other_grades] == [0, 1]


@pytest.mark.parametrize(
    "field", ["seed", "temperature", "top_p", "stop", "dimensions", "tools", "functions"]
)
def test_native_effective_sampling_and_metric_dimensions(request, field):
    case = request.getfixturevalue("native")
    stage(case)
    original = recover(case)
    new = repeat(case)
    scratch = stage(new)
    if field == "dimensions":
        path = next((scratch / "results/reports").rglob("*.json"))
        obj = read_json(path)
        for group in (obj["primary_metric_identity"], obj["metrics"][0]["identity"]):
            group["dimensions"] = {"subset": "changed"}
        write_json(path, obj)
    else:
        for path in (new[1].native / "requests").glob("*.json"):
            obj = read_json(path)
            obj["parameters"][field] = {
                "seed": 123,
                "temperature": 1,
                "top_p": 0.9,
                "stop": ["PRIVATE TEXT"],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "calculator", "description": "PRIVATE TEXT"},
                    }
                ],
                "functions": [{"name": "calculator", "description": "PRIVATE TEXT"}],
            }[field]
            write_json(path, obj)
    updated = recover(new)
    pair = join(original, updated)
    result = report(Reader(), updated).benchmarks["suite"]
    assert result.totals.score == 0
    assert result.totals.operations["final_attempts"]["llm_seconds"] is None
    assert "PRIVATE TEXT" not in pair.model_dump_json()
    assert "PRIVATE TEXT" not in result.model_dump_json()
    for name in ("benchmark_accuracy", "benchmark_score"):
        assert metric(pair, name).matched == 0
        assert evaluate(pair, policy(1, name)).status == "inconclusive"


def test_changes_within_an_episode_and_varying_response_lengths(request):
    case = request.getfixturevalue("native")
    stage(case)
    roster = report(Reader(), recover(case)).benchmarks["suite"].roster

    def call(temp, n):
        return {
            "sampling": sampling(
                {
                    "parameters": {
                        "temperature": temp,
                        "max_tokens": n,
                        "messages": [{"role": "user", "content": str(n)}],
                    }
                }
            )
        }

    same = {1: call(0.4, 123), 2: call(0.4, 27), 3: call(0.4, 11)}

    def trace(calls):
        return settings_for_item(calls, None, {}, roster, 500)

    assert trace(same) == trace({1: same[1]})
    changed = trace({**same, 3: call(1, 11)})
    assert changed != trace(same)
    assert changed["sampling"][1]["from_turn"] == 3


def test_partial_binary_results_are_distinct_from_the_official_aggregate(request):
    case = request.getfixturevalue("native")

    def missing(case):
        root = stage(case)
        next((root / "results/reports").rglob("*.json")).unlink()
        return recover(case)

    a = missing(case)
    b = missing(repeat(case))
    pair = join(a, b)
    assert evaluate(pair, policy()).status == "pass"
    assert evaluate(pair, policy(0, "benchmark_score")).status == "inconclusive"
    assert metric(pair).matched == metric(pair).required == 4


def test_native_unequal_subset_means_survive_provider_normalization(request):
    case = request.getfixturevalue("native")
    stage(case)
    result = report(Reader(), recover(case)).benchmarks["suite"]
    a = result.jobs[0]
    a.items.pop()
    a.aggregation["denominator"] = 3
    a.items[0].score = 1
    a.items[0].status = "correct"
    a.native_score = 0.3333
    b = a.model_copy(deep=True)
    b.task = "another"
    b.items = b.items[:1]
    b.native_score = 1
    b.aggregation["denominator"] = 1
    result.roster.tasks["another"] = "f" * 64
    result.jobs = [a, b]
    result.totals = tally(result.roster, result.jobs)
    assert result.totals.score == 0.5
    assert value(result) == Fraction(1, 2)
    assert result.jobs[0].native_score == 0.3333


def test_cancellation_of_an_undispatched_extra_pass(engine):
    original = run(engine, [[PASS, ZERO]])
    with engine.ownership():
        pid = engine.submit(
            Plan.model_validate(
                {"benchmarks": [{"name": NAME, "parallelism": 1, "repetitions": 2}]}
            ),
            EP,
            rerun=True,
        )
        for answer in (PASS, ZERO):
            engine.finish(engine.issue().active, answer)
        engine.control("cancel", pid)
        incomplete = engine.archive.folder(pid)
    assert obtain(incomplete).totals.cancelled == 2
    pair = join(original, incomplete)
    for name in ("benchmark_accuracy", "benchmark_score"):
        assert evaluate(pair, policy(1, name)).status == "inconclusive"
    assert pair.summary["benchmarks"][NAME]["candidate_pairs"] == 2


def test_mixed_effort_prevents_pooled_score(engine):
    plan = Plan.model_validate(
        {
            "benchmarks": [
                {"name": NAME, "tasks": [t.id], "reasoning_effort": effort, "parallelism": 1}
                for t, effort in zip(
                    engine.workspace.suites[NAME].tasks, ["low", "high"], strict=True
                )
            ]
        }
    )
    results = []
    with engine.ownership():
        for _ in range(2):
            pid = engine.submit(plan, EP, rerun=True)
            while w := engine.issue():
                engine.finish(w.active, PASS)
            archive = engine.archive.folder(pid)
            assert obtain(archive).totals.reason == "incompatible_task_conditions"
            results.append(archive)
    pair = join(*results)
    assert metric(pair, "benchmark_score").matched == 0
    assert len(evaluate(pair, policy()).results) == 2


def test_unknown_scales_do_not_imply_binary_accuracy(engine):
    engine.workspace.suites[NAME].harness = "custom"
    a, b = run(engine, [[PASS, ZERO]]), run(engine, [[ZERO, PASS]])
    sec = obtain(a)
    assert sec.totals.native_grade == 2 and sec.totals.score is None
    pair = join(a, b)
    assert evaluate(pair, policy()).status == "inconclusive"


def test_no_loss_from_currency_round_trip(engine):
    cfg = settings()
    cfg.prices[NAME] = Prices(
        currency="EUR",
        input_per_million=0.3333333333333333,
        output_per_million=0,
        source="synthetic unit price",
    )

    def job(n):
        billed = Outcome(Result(grade_validity="valid", score=1, input_tokens=n, output_tokens=0))
        return run(engine, [[billed]], selected=["short-answer"])

    pair = join(job(2), job(3), benchmark_settings=cfg)
    rule = Policy(
        id="cost",
        version=1,
        mode="evaluate",
        rules={
            "cost_per_solved": {
                "direction": "lower",
                "unit": "absolute",
                "max_loss": 3.333333333333333e-7,
            }
        },
    )
    decision = evaluate(pair, rule)
    assert decision.status == "pass"
    assert decision.results[0].value == decision.results[0].limit


def test_canonical_evidence_and_selected_display_options(engine):
    from test_benchmark_report import ERROR

    from llm_analysis.analysis.report import display

    cfg = settings()
    cfg.report.show_exclusion_reasons = False
    cfg.report.show_repetition_scores = False
    cfg.report.outcome_counts = ["incorrect"]
    result = report(Reader(), run(engine, [[ZERO, ERROR]]), cfg)
    brief = display(result)[NAME]
    assert brief["incorrect"] == 1 and brief["denominator"] == 1
    assert {
        "correct",
        "repetitions",
        "excluded_error_reasons",
        "other_reasons",
        "reason",
    }.isdisjoint(brief)
    assert result.benchmarks[NAME].totals.excluded_error == 1
    assert result.benchmarks[NAME].repetitions["1"].excluded_error_reasons


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        ("per_response", True),
        ("task", True),
        ("episode", True),
        ("endpoint_ceiling", False),
        ("context", False),
    ],
)
@pytest.mark.parametrize("single", [True, False])
def test_length_termination_observed_per_question(scope, expected, single):
    from llm_analysis.analysis.trials import attribution

    grade = Result(grade_validity="valid", score=0)
    calls = {
        1: {
            "termination": "length",
            "output_tokens": 5,
            "limit_sources": [scope],
            "window": {"allowance": 5, "binding": [scope]},
        },
        2: {"termination": "stop"},
    }
    event = attribution({"request": 1}, calls, grade, 0, single)
    assert (event[0] == "published_limit") == expected
    for request, score in [(1, 1), (2, 0), ([1, 2], 0)]:
        assert attribution({"request": request}, calls, grade, score, single) == (None, None)


def test_no_execution_has_no_observed_protocol_difference(engine):
    original = run(engine, [[PASS, ZERO]])
    with engine.ownership():
        pid = engine.submit(Plan.model_validate({"benchmarks": [{"name": NAME}]}), EP, rerun=True)
        engine.control("cancel", pid)
        cancelled = engine.archive.folder(pid)
    for a, b in [(original, cancelled), (cancelled, original)]:
        joined = join(a, b)
        assert metric(joined).missing == "not_measured"
        assert metric(joined, "benchmark_score").missing == "not_measured"
        details = joined.summary["benchmarks"][NAME]
        assert details["incompatible"] == details["candidate_only"] == details["baseline_only"] == 0


def test_native_partial_missing_is_no_observation(request):
    case = request.getfixturevalue("native")
    stage(case)
    before = recover(case)
    another = repeat(case)
    fail_from(another, 4)
    after = recover(another, cancel=True)
    pair = join(before, after)
    assert metric(pair).matched == 3 and metric(pair).missing == "not_measured"
    assert pair.summary["benchmarks"]["suite"]["candidate_only"] == 0


def test_deadline_on_task_while_already_isolated(engine):
    bm = engine.workspace.definitions[NAME]
    bm.llm_activity = "high"
    a = run(engine, [[PASS, ZERO]])
    engine.workspace.suites[NAME].tasks[0].timed = True
    b = run(engine, [[PASS, ZERO]])
    pair = join(a, b)
    assert metric(pair).matched == 1
    assert metric(pair).missing == "not_comparable"
    assert evaluate(pair, policy(1)).status == "inconclusive"


@pytest.mark.parametrize(("scale", "score"), [("binary", 0.75), ("fraction", 3)])
def test_invalid_harbor_scale_blocks_provider_score(engine, scale, score):
    result = obtain(run(engine, [[PASS, ZERO]]))
    result.roster.provider = "harbor"
    result.roster.primary = "reward"
    result.roster.aggregation = "mean"
    result.roster.scale = scale
    for job in result.jobs:
        job.native_score = score
        job.items[0].score = score
        job.items[0].status = "native_grade"
        job.aggregation = {"source": "harbor", "metric": "reward"}
    totals = tally(result.roster, result.jobs)
    assert totals.score is None and totals.reason == "reward_scale_mismatch"
    assert all(j.native_score == score for j in result.jobs)


def test_timing_aggregation_is_portable_between_python_versions():
    from llm_analysis.analysis.usage import complete_sum

    assert complete_sum([0.001] * 25) == 0.025
    assert complete_sum([0.001, None]) is None
    assert complete_sum([0.0, 0.0]) == 0.0
