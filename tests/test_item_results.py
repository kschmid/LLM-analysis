"""The item view is derived evidence. Only a complete attempt authorizes reuse."""

import csv

import pytest
from conftest import EP, EXAMPLES, OUTAGE, ZERO
from test_benchmark_review import fail_from, recover
from test_initialization import prepared  # noqa: F401
from test_native_execution import emit_evalscope, native, stage  # noqa: F401
from test_storage import run_one

from llm_analysis.analysis.records import Reader
from llm_analysis.analysis.report import report
from llm_analysis.config import Plan
from llm_analysis.execution import Outcome
from llm_analysis.files import IntegrityError, file_digest, load_config, read_json, write_json
from llm_analysis.item_results import ATTEMPT_FIELDS, RESULT_FIELDS
from llm_analysis.planning import Resolved
from llm_analysis.protocols import Result
from llm_analysis.state import LivePlan
from llm_analysis.storage import ITEM_FIELDS, csv_bytes, item_rows, verify


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def rehash(folder, filename):
    data = read_json(folder / "manifest.json")
    data["files"][filename] = file_digest(folder / filename)
    write_json(folder / "manifest.json", data)


def historical(folder):
    """Make the two original 0.8.0 tables from captured evidence."""
    spec = Resolved.model_validate(read_json(folder / "plan.yaml"))
    live = LivePlan.model_validate(read_json(folder / "status.json"))
    legacy = list(item_rows(folder, spec, live))
    data = read_json(folder / "manifest.json")
    data.pop("result_format")
    data["core_version"] = "0.8.0"
    (folder / "attempts.csv").replace(folder / "results.csv")
    data["files"]["results.csv"] = data["files"].pop("attempts.csv")
    if legacy:
        (folder / "items.csv").write_bytes(csv_bytes(ITEM_FIELDS, legacy))
        data["files"]["items.csv"] = file_digest(folder / "items.csv")
    write_json(folder / "manifest.json", data)


@pytest.mark.parametrize(
    "filename,field",
    [
        *(
            ("results.csv", key)
            for key in [
                "attempt_id",
                "plan_id",
                "repetition",
                "item_id",
                "fingerprint",
                "metric",
                "grade_validity",
                "score",
                "reason",
                "category",
                "worker",
                "outcome",
                "identity",
                "finished_at",
                "started_at",
                "evidence",
                "selected",
                "selection",
                "retry_disagreement",
                "retry",
                "attempt_category",
                "request",
                "timing_scope",
                "attempt_number",
            ]
        ),
        *(
            ("attempts.csv", key)
            for key in [
                "endpoint_id",
                "model",
                "attempt_id",
                "score",
                "started_at",
                "status",
                "repetition",
                "worker",
                "input_tokens",
                "measurements",
                "reason",
                "source_run_id",
                "retry",
            ]
        ),
    ],
)
def test_resealed_changed_column_is_detected(engine, single, filename, field):
    folder = engine.archive.folder(run_one(engine, single))
    rows = table(folder / filename)
    rows[0][field] = "changed"
    fields = RESULT_FIELDS if filename == "results.csv" else ATTEMPT_FIELDS
    (folder / filename).write_bytes(csv_bytes(fields, rows))
    rehash(folder, filename)
    previous = engine.archive.catalog.read_bytes()
    with pytest.raises(IntegrityError, match="committed"):
        engine.archive.rebuild()
    assert engine.archive.catalog.read_bytes() == previous


def test_new_table_shape_cannot_be_downgraded(engine, single):
    folder = engine.archive.folder(run_one(engine, single))
    data = read_json(folder / "manifest.json")
    assert data.pop("result_format") == "items-v1"
    write_json(folder / "manifest.json", data)
    with pytest.raises(IntegrityError, match="version"):
        verify(folder)


def test_native_scores_and_attempt_totals_remain_separate(request):
    case = request.getfixturevalue("native")
    stage(case)
    folder = recover(case)
    assert not (folder / "items.csv").exists()
    attempts = table(folder / "attempts.csv")
    assert len(attempts) == 1 and float(attempts[0]["score"]) == 0
    rows = table(folder / "results.csv")
    assert len(rows) == 4
    assert {row["request"] for row in rows} == {"1", "2", "3", "4"}
    assert sorted(row["item_id"] for row in rows) == ["blue/0", "blue/1", "red/0", "red/1"]
    for row in rows:
        assert row["run_id"] == row["plan_id"] == folder.name
        assert row["outcome"] == "incorrect" and row["grade_validity"] == "valid"
        assert (
            row["job_id"] == attempts[0]["job_id"]
            and row["attempt_id"] == attempts[0]["attempt_id"]
        )
        assert row["selection"] == "complete" and row["selected"] == "True"
        assert row["started_at"] and row["finished_at"] and row["timing_scope"] == "attempt"
        assert row["attempt_number"] == "1" and (folder / row["evidence"]).is_file()
        assert row["score"] == "0.0" and "input_tokens" not in row


@pytest.mark.parametrize("end", ["complete", "cancel", "contradiction"])
def test_retry_attribution_is_identical_in_report_and_rebuild(request, end):
    case = request.getfixturevalue("native")
    runner, _, lock, make, pid = case
    fail_from(case, 4)
    with make().ownership() as engine:
        retry = engine.issue()
    second = runner, retry, lock, make, pid
    if end == "complete":
        emit_evalscope(stage(second), 1)
    else:
        fail_from(second, 2, int(end == "contradiction"))
    folder = recover(second, cancel=end != "complete")
    rows = table(folder / "results.csv")
    assert len(rows) == 8 and len(table(folder / "attempts.csv")) == 2
    assert {v["repetition"] for v in rows} == {"1"}
    assert {v["attempt_number"] for v in rows} == {"1", "2"}
    assert all(v["retry"] == "True" for v in rows[:4])
    sec = report(Reader(), folder).benchmarks["suite"]
    for item in sec.jobs[0].items:
        candidates = [r for r in rows if r["item_id"] == item.id]
        assert len(candidates) == 2
        assert all(r["selection_outcome"] == item.status for r in candidates)
        if key := next(
            (r for r in candidates if r["attempt_number"] == "1" and r["score"] == ""), None
        ):
            assert key["outcome"] == "excluded_error"
        assert all(
            r["selection"] == item.selection and r["retry_disagreement"] == str(item.disagreement)
            for r in candidates
        )
        chosen = [r for r in candidates if r["selected"] == "True"]
        if item.score is None:
            assert not chosen
        else:
            assert len(chosen) == 1
            assert chosen[0]["attempt_id"] == item.attempt_id
            assert float(chosen[0]["score"]) == item.score and chosen[0]["outcome"] == item.status
    assert len([r for r in rows if r["selected"] == "True"]) == sec.totals.denominator
    previous = engine.archive.catalog.read_bytes()
    historical(folder)
    snapshot = read_json(folder / "manifest.json")
    with make().ownership() as new:
        assert list(new.archive.results()) == rows
        assert new.archive.rebuild() == 8
        assert new.archive.catalog.read_bytes() == previous
        assert bool(new.archive.reuse_index(new.executor)) == (end == "complete")
    assert snapshot == read_json(folder / "manifest.json")
    assert not (folder / "attempts.csv").exists()


def test_reference_does_not_duplicate_a_zero_or_complete_earlier_retry(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.finish(engine.issue().active, OUTAGE)
        engine.finish(engine.issue().active, ZERO)
        folder = engine.archive.folder(pid)
        first, second = table(folder / "results.csv")
        assert first["score"] == "" and first["selected"] == "False"
        assert first["outcome"] == "excluded_error"
        assert second["score"] == "0.0" and second["selected"] == "True"
        reference = engine.submit(single, EP)
        [link] = table(engine.archive.folder(reference) / "results.csv")
        assert link["record_kind"] == "reference" and link["source_job_id"] == second["job_id"]
        assert link["source_run_id"] == pid and link["attempt_id"] == second["attempt_id"]
        assert link["score"] == link["grade_validity"] == "" and link["selected"] == "False"
        assert (folder / link["evidence"]).is_file()
        assert list(engine.archive.results()) == [first, second]
        assert table(engine.archive.catalog) == [first, second]


@pytest.mark.parametrize("new", [True, False])
def test_cancel_before_dispatch_retains_requested_item(engine, single, new):
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.control("cancel", pid)
        folder = engine.archive.folder(pid)
        [row] = table(folder / "results.csv")
    if not new:
        historical(folder)
    assert row["status"] == "ungraded" and row["outcome"] == "cancelled"
    assert row["item_id"] == "short-answer" and row["reason"] == "cancelled"
    assert row["attempt_id"] == row["score"] == row["started_at"] == ""
    assert row["evidence"] == "status.json"
    job = report(Reader(), folder).benchmarks["example-text"].jobs[0]
    assert job.items[0].evidence == f"{pid}/status.json#/jobs/{job.job_id}"
    assert read_json(folder / "status.json")["jobs"][job.job_id]["state"] == "cancelled"
    assert list(engine.archive.results()) == [row]


def test_native_pre_dispatch_cancel_retains_every_sample_without_initialization(request):
    case = request.getfixturevalue("native")
    stage(case)
    recover(case)
    with case[3]().ownership() as engine:
        pid = engine.submit(
            Plan.model_validate({"benchmarks": [{"name": "suite"}]}), "test", rerun=True
        )
        engine.control("cancel", pid)
        folder = engine.archive.folder(pid)
        assert not list((folder / "native").iterdir())
        rows = table(folder / "results.csv")
        assert len(rows) == 4 and all(v["outcome"] == "cancelled" for v in rows)
        assert len(table(engine.archive.catalog)) == 8
        assert report(Reader(), folder).benchmarks["suite"].totals.cancelled == 4


@pytest.mark.parametrize("score", [None, 0, 1])
def test_measurement_remains_one_record_with_attempt_metrics(engine, score):
    plan = load_config(EXAMPLES / "measurements.yaml", Plan)
    plan.measurements = plan.measurements[:1]
    result = (
        Result(grade_validity="not_applicable", measurements={"b": 4.5})
        if score is None
        else Result(grade_validity="valid", score=score)
    )
    with engine.ownership():
        pid = engine.submit(plan, EP, rerun=True)
        engine.finish(engine.issue().active, Outcome(result))
        folder = engine.archive.folder(pid)
        [row] = table(folder / "results.csv")
        assert row["record_kind"] == "measurement" and row["selected"] == "True"
        if score is None:
            assert row["score"] == "" and row["grade_validity"] == "not_applicable"
            assert table(folder / "attempts.csv")[0]["measurements"] == '{"b":4.5}'
        else:
            assert float(row["score"]) == score


def test_ungraded_after_worker_failure_includes_native_path_and_timing(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.finish(
            engine.issue().active,
            Outcome(Result(grade_validity="under_review", category="unknown", reason="disputed")),
        )
        folder = engine.archive.folder(pid)
        [row] = table(folder / "results.csv")
        assert (folder / row["attempt_evidence"]).is_dir() and (folder / row["evidence"]).is_file()
        assert (
            row["score"] == "" and row["reason"] == "disputed" and row["outcome"] == "under_review"
        )
        assert not engine.archive.reuse_index()


@pytest.mark.parametrize("cancel_active", [False, True])
def test_cancel_of_retry_does_not_change_earlier_outage(engine, single, cancel_active):
    from conftest import STOPPED

    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.finish(engine.issue().active, OUTAGE)
        if cancel_active:
            second = engine.issue()
        engine.control("cancel", pid, immediate=True)
        if cancel_active:
            engine.finish(second.active, STOPPED)
        folder = engine.archive.folder(pid)
        first, *tail = table(folder / "results.csv")
        assert first["outcome"] == "excluded_error" and first["retry"] == "True"
        assert first["category"] == first["reason"] == "endpoint_unavailable"
        assert first["selection_outcome"] == "cancelled" and first["selection"] == "missing"
        if cancel_active:
            assert len(tail) == 1 and tail[0]["outcome"] == "cancelled"
            assert tail[0]["category"] == "operator_interruption"
        else:
            assert not tail
        assert report(Reader(), folder).benchmarks["example-text"].totals.cancelled == 1


@pytest.mark.parametrize("harness", ["evalscope", "harbor", "another-scorer"])
def test_harness_name_alone_does_not_impose_native_layout(engine, single, harness):
    suite = engine.workspace.suites["example-text"]
    suite.harness = harness
    suite.scorer = "external"
    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        write_json(work.native / "requests" / "control.json", {"external": "own metadata"})
        engine.finish(work.active, ZERO)
        folder = engine.archive.folder(pid)
        [row] = table(folder / "results.csv")
        assert row["score"] == "0.0" and row["selected"] == "True"
        assert row["outcome"] == row["selection_outcome"] == "native_grade"
        section = report(Reader(), folder).benchmarks["example-text"]
        assert section.totals.native_grade == 1 and section.totals.score is None
        assert section.jobs[0].items[0].score == 0
        assert engine.prepare(single, EP).reuse


@pytest.mark.parametrize("finish", ["complete", "cancel", "same", "only_number", "missing"])
def test_secondary_scores_do_not_silently_choose_a_disputed_grade(finish):
    from llm_analysis.analysis.aggregate import secondary
    from llm_analysis.item_evidence import Grade, select_grade
    from llm_analysis.roster import Roster

    inventory = Roster(
        provider="evalscope",
        dataset="measure_bench",
        scale="binary",
        primary="accuracy",
        tasks={"task": "e" * 64},
        aggregation="mean",
        units={"task": {"1": "e" * 64}},
    )
    a = Grade(
        attempt_id="frame1",
        id="1",
        fingerprint="e" * 64,
        conditions={},
        status="incorrect",
        score=0.0,
        metric="accuracy",
        evidence="first",
        native={"metrics": {"acc": 0, "number_acc": 1, "unit_acc": 0}},
    )
    values = {"acc": 0, "number_acc": 0, "unit_acc": 1}
    if finish == "only_number":
        values["unit_acc"] = 0
    if finish == "same":
        values = a.native["metrics"]
    if finish == "missing":
        values = {"acc": 0}
    b = a.model_copy(
        update={"attempt_id": "frame2", "evidence": "second", "native": {"metrics": values}}
    )
    chosen = select_grade(
        [a, b], finish == "complete", "completed" if finish == "complete" else "cancelled"
    )
    assert chosen.score == 0 and chosen.disagreement == (finish != "same")
    assert chosen.attempt_id == ("frame2" if finish == "complete" else "frame1")
    assert len(chosen.other_grades) == 1
    data = secondary(inventory, [], [chosen])
    if finish in ("complete", "same"):
        assert data["number_acc"] == {"mean": values["number_acc"], "denominator": 1}
        assert data["unit_acc"] == {"mean": values["unit_acc"], "denominator": 1}
        assert "disputed_metrics" not in data
    elif finish == "only_number":
        assert chosen.metric_disagreements == ["number_acc"]
        assert data["disputed_metrics"] == {"number_acc": 1} and "number_acc" not in data
        assert data["unit_acc"] == {"mean": 0, "denominator": 1}
    else:
        assert data["disputed_metrics"] == {"number_acc": 1, "unit_acc": 1}
        assert "number_acc" not in data and "unit_acc" not in data
