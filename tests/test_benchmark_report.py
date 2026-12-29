"""Benchmark scores, archived inputs and uncertainty without any inference."""

import shutil

import pytest
from conftest import EP, EXAMPLES, OUTAGE, PASS, ZERO
from test_initialization import prepared, recipe_data  # noqa: F401
from test_native_execution import native, stage  # noqa: F401

from llm_analysis.analysis.aggregate import summarize, tally
from llm_analysis.analysis.records import Reader
from llm_analysis.analysis.report import BenchmarkReport, report, settings
from llm_analysis.analysis.statistics import critical_t
from llm_analysis.config import Plan
from llm_analysis.execution import Outcome
from llm_analysis.files import CoreError, IntegrityError, Invalid, digest, read_json
from llm_analysis.protocols import Prices, Result, Task

NAME = "example-text"
TIMEOUT = Outcome(
    Result(grade_validity="valid", score=0, category="published_limit", reason="published_timeout")
)
ERROR = Outcome(Result(grade_validity="ungraded", category="infrastructure_failure"))
REVIEW = Outcome(Result(grade_validity="under_review", category="benchmark_defect"))
PRICES = Prices(currency="EUR", source="illustrative", input_per_million=2, output_per_million=6)


def make_suite(engine, n):
    engine.workspace.suites[NAME].tasks = [
        Task(id=f"q-{i}", checksum=digest([i])) for i in range(n)
    ]


def run(engine, rows, *, retry=False, reusing=False, selected=None, effort=None, endpoint=EP):
    suite = engine.workspace.suites[NAME]
    names = [t.id for t in suite.tasks]
    expected = selected or names
    plan = Plan.model_validate(
        {
            "benchmarks": [
                {"name": NAME, "parallelism": 1, "repetitions": len(rows), "tasks": selected}
            ]
        }
    )
    with engine.ownership():
        pid = engine.submit(plan, endpoint, rerun=not reusing, effort=effort)
        while pid in engine.plans:
            work = engine.issue()
            assert work, "Synthetic work should be immediately admissible"
            item = work.job
            action = rows[item.repetition - 1][expected.index(item.task)]
            if retry:
                action = OUTAGE
                retry = False
            engine.finish(work.active, action)
        return engine.archive.folder(pid)


def obtain(path, cfg=None):
    ref = report(Reader(), path, cfg)
    assert BenchmarkReport.model_validate_json(ref.model_dump_json()) == ref
    return ref.benchmarks[NAME]


def test_documented_four_pass_example(engine):
    assert settings() == settings(EXAMPLES / "benchmark-analysis.yaml")
    make_suite(engine, 10)
    example = read_json(EXAMPLES / "benchmark-results.json")
    rows = [
        [PASS] * v["correct"] + [ZERO] * v["incorrect"] + [TIMEOUT] + [ERROR] * v["excluded_error"]
        for v in example["repetitions"]
    ]
    result = obtain(run(engine, rows))
    assert result.totals.requested == 40
    assert result.totals.denominator == 38
    assert result.totals.score == 27 / 38
    for key, value in example["totals"].items():
        if key != "score":
            assert getattr(result.totals, key) == value
    for info in example["repetitions"]:
        rep = result.repetitions[str(info["id"])]
        assert rep.score == info["score"]
    stats = result.repetition_statistics
    assert stats.n == 4
    assert stats.mean == 0.7125
    assert stats.sample_standard_deviation == pytest.approx(0.085391, abs=1e-6)
    assert stats.confidence_interval == pytest.approx([0.576623, 0.848377], abs=1e-6)
    assert set(stats.warnings) == {"possible_selection_bias", "different_graded_sets"}
    assert result.totals.operations["timeout_items"] == 4


@pytest.mark.parametrize(
    ("df", "level", "expected"),
    [
        (1, 0.95, 12.7062047364321),
        (2, 0.95, 4.30265272975),
        (3, 0.95, 3.18244630528),
        (4, 0.9, 2.13184678633),
        (10, 0.99, 3.16927267262),
        (100, 0.95, 1.98397151845),
        (1000, 0.95, 1.96233908083),
    ],
)
def test_student_quantiles(df, level, expected):
    assert critical_t(df, level) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(("df", "level"), [(0, 0.95), (1, 0), (2, 1), (3, -0.25)])
def test_bad_student_arguments(df, level):
    with pytest.raises(ValueError):
        critical_t(df, level)


def test_one_final_zero_after_outage(engine):
    result = obtain(run(engine, [[ZERO, PASS]], retry=True))
    assert result.totals.score == 0.5
    assert result.totals.incorrect == 1 and result.totals.excluded_error == 0
    assert result.totals.operations["earlier_attempts"] == 1
    assert result.jobs[0].attempts[0].category == "endpoint_unavailable"
    assert result.jobs[0].final.category == "model_failure"
    stats = result.repetition_statistics
    assert stats.n == 1 and stats.mean == 0.5
    assert stats.confidence_interval is None and stats.sample_standard_deviation is None
    assert stats.unavailable["confidence_interval"] == "requires_multiple_repetitions"


def test_empty_denominator_and_unknown_credit(engine):
    result = obtain(run(engine, [[ERROR, REVIEW]]))
    assert result.totals.excluded_error == 1
    assert result.totals.under_review == 1
    assert result.totals.denominator == 0
    assert result.totals.score is None and result.totals.reason == "no_graded_items"
    assert result.repetition_statistics.n == 0
    assert result.repetition_statistics.excluded == {"1": "no_graded_items"}
    result = obtain(
        run(engine, [[Outcome(Result(grade_validity="valid", score=x)) for x in [0.75, -4]]])
    )
    assert result.totals.score is None and result.totals.denominator == 2
    assert result.totals.native_grade == 1 and result.totals.partial_credit == 1
    assert result.totals.correct == result.totals.incorrect == 0
    assert result.totals.reason == "no_binary_fallback_for_native_credit"


def test_attempt_charges_and_distinct_cached_prices(engine):
    def item(n, cache):
        return Outcome(
            Result(
                grade_validity="valid",
                score=n,
                input_tokens=100,
                output_tokens=50,
                cached_tokens=cache,
            )
        )

    cfg = settings()
    cfg.prices[NAME] = PRICES.model_copy(update={"cached_input_per_million": 1})
    path = run(engine, [[item(0, 40), item(1, 60)]], retry=True)
    ops = obtain(path, cfg).totals.operations
    assert ops["currency"] == "EUR"
    assert ops["estimated_cost"] == ops["cost_per_solved"] == 0.0009
    assert ops["final_attempts"]["input_tokens"] == 200
    assert ops["totals_observed_attempts"]["input_tokens"] is None
    cfg.prices[path.name] = PRICES
    assert obtain(path, cfg).totals.operations["estimated_cost"] == 0.001
    assert obtain(path).totals.operations["cost_unavailable"] == "no_prices"
    for row, reason in [
        ([item(0, 10), item(0, 100)], "no_solved_items"),
        ([item(1, None), item(1, 0)], "missing_tokens"),
        ([item(1, 120), item(0, 10)], "missing_tokens"),
    ]:
        result = obtain(run(engine, [row]), cfg)
        assert result.totals.operations["cost_unavailable"] == reason


def test_referenced_original_and_missing_source(engine, tmp_path):
    path = run(engine, [[PASS, ZERO]])
    new = run(engine, [[ZERO, PASS]], reusing=True)
    result = obtain(new)
    assert result.totals.operations["reused_jobs"] == 2
    assert all(j.final.source == path.name for j in result.jobs)
    assert result.jobs[0].items[0].status == "correct"
    copy = tmp_path / "independent" / "portable"
    shutil.copytree(new, copy)
    incomplete = obtain(copy)
    assert incomplete.totals.denominator == 0
    assert incomplete.totals.excluded_error_reasons == {"missing_reuse_source": 2}
    assert report(Reader(sources=[path.parent]), copy).benchmarks[NAME] == result


def test_undispatched_cancellation_is_accounted_for(engine, mixed):
    with engine.ownership():
        pid = engine.submit(mixed, EP)
        engine.control("cancel", pid)
        path = engine.archive.folder(pid)
    result = report(Reader(), path)
    assert sum(s.totals.cancelled for s in result.benchmarks.values()) == 12
    assert result.benchmarks[NAME].totals.cancelled == 8
    assert all(b.totals.score is None for b in result.benchmarks.values())


def test_settings_clocks_and_distinct_selection(engine):
    section = obtain(run(engine, [[PASS, ZERO], [ZERO, ZERO]]))
    section.jobs[2].conditions["context"] = 123
    totals, reps, stats = summarize(section, settings().report, None)
    assert totals.score is None and totals.reason == "incompatible_task_conditions"
    assert [v.score for v in reps.values()] == [0.5, 0]
    assert stats.n == 0 and stats.warnings == ["incompatible_task_conditions"]
    section.jobs = section.jobs[:2] + section.jobs[-1:]
    _, _, stats = summarize(section, settings().report, None)
    assert stats.n == 0 and "different_selections" in stats.warnings
    with pytest.raises(IntegrityError, match="Repeated task"):
        tally(section.roster, [section.jobs[0], section.jobs[0]])


def test_native_roster_before_and_after_cancellation(request):
    scenario = request.getfixturevalue("native")
    *_, make, pid = scenario
    stage(scenario)
    with make().ownership() as engine:
        directory = engine.archive.folder(pid)
        result = report(Reader(), directory)
        section = result.benchmarks["suite"]
        assert section.totals.score == 0
        assert section.totals.source == "native"
        assert section.totals.requested == section.totals.incorrect == 4
        assert section.totals.operations["final_attempts"]["input_tokens"] == 44
        assert section.totals.operations["recorded_calls"] == 4
        assert section.jobs[0].attempts[0].calls[0]["window"]["allowance"] == 32757
        assert "messages" not in result.model_dump_json()
        nextid = engine.submit(
            Plan.model_validate({"benchmarks": [{"name": "suite"}]}), "test", rerun=True
        )
        engine.control("cancel", nextid)
        cancelled = report(Reader(), engine.archive.folder(nextid)).benchmarks["suite"]
        assert cancelled.totals.cancelled == cancelled.totals.requested == 4
        assert cancelled.totals.score is None and cancelled.roster == section.roster


def test_official_precedence_and_no_substitute(request):
    scenario = request.getfixturevalue("native")
    *_, make, pid = scenario
    scratch = stage(scenario)
    (scratch / "results/reports/llm-analysis/gpqa_diamond.json").unlink()
    with make().ownership() as engine:
        section = report(Reader(), engine.archive.folder(pid)).benchmarks["suite"]
    totals = section.totals
    assert totals.source == "unavailable" and totals.score is None
    assert totals.reason == "missing_native_aggregate"
    assert totals.incorrect == totals.denominator == 4 and not totals.excluded_error
    unit = section.jobs[0]
    # Exercise an opaque nonuniform provider weighting independent of the binary count.
    unit.items[0].status = "correct"
    unit.items[0].score = 1
    unit.native_score = 0.8
    unit.aggregation = {
        "source": "evalscope",
        "mode": "native",
        "denominator": 4,
        "metric": {"name": "accuracy", "aggregation": "custom"},
    }
    section.roster.aggregation = "native_only"
    # The missing report still bars the synthesized score until there is an
    # attributable final receipt, even with one verified grade per item.
    assert tally(section.roster, [unit]).reason == "unverified_native_aggregate"
    unit.final.validity = "valid"
    for item in unit.items:
        item.selection = "complete"
    weighted = tally(section.roster, [unit])
    assert weighted.source == "native" and weighted.score == 0.8
    assert weighted.correct / weighted.denominator == 0.25
    clone = unit.model_copy(deep=True, update={"repetition": 2})
    assert tally(section.roster, [unit, clone]).reason == "provider_aggregate_required"
    unit.aggregation["denominator"] = 3
    with pytest.raises(IntegrityError, match="denominator"):
        tally(section.roster, [unit])


def test_provider_task_aggregation(engine):
    sec = obtain(run(engine, [[PASS, ZERO]]))
    sec.roster.provider = "harbor"
    sec.roster.primary = "reward"
    for j in sec.jobs:
        j.native_score = j.items[0].score
        j.aggregation = {"source": "harbor", "metric": "reward"}
    for kind, expected in [
        ("sum", 1),
        ("mean", 0.5),
        ("min", 0),
        ("max", 1),
        ("native_only", None),
    ]:
        sec.roster.aggregation = kind
        score = tally(sec.roster, sec.jobs)
        assert score.score == expected
    sec.roster.aggregation = "mean"
    partial = tally(sec.roster, sec.jobs[:1])
    assert partial.reason == "partial_task_selection"
    assert partial.secondary["selected_only"] == {"score": 1, "denominator": 1}
    sec.jobs[1].native_score = 1
    with pytest.raises(IntegrityError, match="reward"):
        tally(sec.roster, sec.jobs)


def test_unsupported_archive_and_checksum(engine, tmp_path):
    with engine.ownership():
        pid = engine.submit(Plan.model_validate({"measurements": [{"name": NAME}]}), EP)
        while work := engine.issue():
            engine.finish(work.active, PASS)
        with pytest.raises(Invalid, match="established"):
            report(Reader(), engine.archive.folder(pid))
    path = run(engine, [[PASS, PASS]])
    result = report(Reader(), path).model_dump()
    result["benchmarks"][NAME]["totals"]["correct"] = 0
    with pytest.raises(ValueError):
        BenchmarkReport.model_validate(result)
    (path / "results.csv").write_bytes(b"bad")
    with pytest.raises(CoreError):
        report(Reader(), path)


@pytest.mark.parametrize(
    ("request_id", "grade", "expected"),
    [
        (1, 0, ("published_limit", "native_published_limit")),
        (2, 0, (None, None)),
        ([2, 1], 0, ("published_limit", "native_published_limit")),
        (1, 1, (None, None)),
        (None, 0, (None, None)),
    ],
)
def test_published_limit_is_per_answer(request_id, grade, expected):
    from llm_analysis.item_evidence import attribution

    calls = {1: {"termination": "published_limit"}, 2: {"termination": "stop"}}
    official = Result(
        grade_validity="valid", score=0, category="published_limit", reason="native_published_limit"
    )
    assert attribution({"request": request_id}, calls, official, grade, False) == expected
    if request_id is not None:
        assert attribution({"request": request_id}, calls, official, grade, True) == expected


def test_private_framework_metadata_stays_in_source_archive(request):
    import json

    from llm_analysis.analysis.trials import aggregate_fields

    scenario = request.getfixturevalue("native")
    *_, make, pid = scenario
    scratch = stage(scenario)
    file = scratch / "results/reviews/llm-analysis/gpqa_diamond_red.jsonl"
    reviews = [json.loads(line) for line in file.read_text().splitlines()]
    secret = "UNRELATED PRIVATE FRAMEWORK OUTPUT"
    reviews[0]["sample_score"]["score"]["value"]["arbitrary"] = {"messages": [secret]}
    file.write_text("".join(json.dumps(row) + "\n" for row in reviews))
    with make().ownership() as engine:
        result = report(Reader(), engine.archive.folder(pid))
        assert result.benchmarks["suite"].totals.score == 0
        assert secret not in result.model_dump_json()
    assert aggregate_fields(
        {
            "summary": {"logs": [secret]},
            "source": "harbor",
            "native_metrics": [secret],
            "metric": "reward",
            "mode": "mean",
        }
    ) == {"source": "harbor", "metric": "reward", "mode": "mean"}
