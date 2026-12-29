"""Broad selections preserve source identities, unknowns, exclusions and exact grades."""

import json
import shutil
import sys
from pathlib import Path

import pytest
from base_helpers import run_base
from conftest import EP, EXAMPLES, PASS, ZERO
from test_benchmark_report import ERROR, REVIEW, TIMEOUT, run
from test_benchmark_review import recover
from test_initialization import prepared  # noqa:F401
from test_legacy import sample
from test_native_execution import emit_evalscope, native, stage  # noqa:F401

from llm_analysis.analysis.legacy import read_legacy
from llm_analysis.analysis.query import query
from llm_analysis.analysis.records import Reader
from llm_analysis.analysis.report import report
from llm_analysis.analysis.selection import QueryReport
from llm_analysis.cli import main
from llm_analysis.config import Plan
from llm_analysis.files import CoreError, Invalid, load_config, read_config, write_json


def versions(engine):
    doc = read_config(EXAMPLES / "identity.yaml")
    config = engine.workspace.endpoints[EP]
    first = doc["baseline"]
    config.endpoint.model = first["model"]
    config.endpoint.base_url = first["location"]
    deployment = config.deployment
    deployment.hardware = first["hardware"]
    deployment.engine = first["engine"]
    deployment.engine_version = first["engine_version"]
    deployment.serving_settings = {"gpu_count": 2, "vision": True}
    one = run(engine, [[PASS, ZERO]], retry=True)
    config.endpoint.base_url = doc["cases"][0]["changes"]["location"]
    copy = run(engine, [[ZERO, PASS]], reusing=True)
    deployment.engine_version = doc["cases"][1]["changes"]["engine_version"]
    two = run(engine, [[PASS, PASS]], reusing=True)
    return [one, copy, two]


def test_group_versions_without_changing_reuse_or_totals(engine, tmp_path):
    one, copy, two = versions(engine)
    doc = read_config(EXAMPLES / "identity.yaml")
    conditions = [f"{k}={v}" for k, v in doc["analysis"]["filter"].items()]
    q = query(tmp_path, [], where=conditions, group_by=["model", "engine"])
    (group,) = q.groups
    assert group.rows == 6 and group.runs == 3 and group.reuse_rows == 2
    assert group.distinct_observations == 4 and group.duplicate_observations == 2
    assert group.distinct_by_status == {"correct": 3, "incorrect": 1}
    assert group.by_status == {"correct": 4, "incorrect": 2}
    assert group.mixed["engine_version"].examples == doc["analysis"]["expected_versions"]
    assert "hardware" not in group.mixed
    assert {s.run_id: s.totals.score for s in q.complete_sections} == {
        one.name: 0.5,
        copy.name: 0.5,
        two.name: 1,
    }
    assert {r.source_id for r in q.rows} == {one.name, two.name}
    for r in q.rows:
        assert r.dimensions["engine_version"] == ("1.4" if r.source_id == two.name else "1.3")
        assert r.dimensions["system.deployment.serving_settings.gpu_count"] == 2
        assert r.dimensions["hardware"] == "arm64"
        assert r.observed_at and r.source_id in r.evidence
        assert r.reused == (r.run_id == copy.name)
    assert all(
        v not in q.model_dump_json()
        for v in ("alpha.example", "beta.example", "credential_env", str(tmp_path))
    )
    assert QueryReport.model_validate_json(q.model_dump_json()) == q
    assert q == query(
        tmp_path, [two, one, one, copy], where=conditions[::-1], group_by=["model", "engine"]
    )
    several = query(tmp_path, [Path(one.name), Path(copy.name), two], group_by=["engine_version"])
    assert [g.by for g in several.groups] == [{"engine_version": "1.3"}, {"engine_version": "1.4"}]
    assert [g.distinct_observations for g in several.groups] == [2, 2]
    single = query(tmp_path, [copy], where=["score=0.0"])
    assert not single.complete_sections and single.rows[0].measurements["score"] == 0
    assert single.rows[0].reused and single.inputs[copy.name].dependencies.keys() == {one.name}
    assert query(tmp_path, [copy], where=["score=0"]).rows == single.rows
    assert not query(tmp_path, [copy], where=["engine_version=1.30"]).rows
    assert not query(tmp_path, [copy], where=["reused=1"]).rows


def test_predicate_union_intersection_and_no_matches(engine, tmp_path):
    one, _, two = versions(engine)
    q = query(
        tmp_path,
        [],
        where=[
            "engine_version=1.3",
            "engine_version=1.4",
            "status=correct",
            "system.deployment.serving_settings.vision=true",
            "reused=false",
            "generation.reasoning_effort=medium",
        ],
    )
    assert len(q.rows) == 3 and q.overall.distinct_observations == 3 and len(q.inputs) == 3
    assert [s.run_id for s in q.complete_sections] == [two.name]
    assert q.inputs[one.name].matched == 1
    assert "seed" in q.overall.unavailable
    zero = query(tmp_path, [], where=["engine=nonexistent"])
    assert zero.rows == [] and not zero.overall and not zero.groups and not zero.complete_sections
    assert sum(v.matched for v in zero.inputs.values()) == 0
    assert all(v.rows == 2 for v in zero.inputs.values())
    assert len(query(tmp_path, [], missing=["seed"]).rows) == 6


@pytest.mark.parametrize(
    "opts",
    [
        {"where": ["x"]},
        {"where": ["engine="]},
        {"where": ["=v"]},
        {"where": ["engin_version=1.3"]},
        {"where": ["status=correct"], "missing": ["status"]},
        {"group_by": ["task", "task"]},
        {"group_by": ["typo"]},
        {"missing": ["absent_field"]},
        {"missing": ["context", "context"]},
    ],
)
def test_bad_predicates(tmp_path, opts):
    (tmp_path / "archive").mkdir()
    with pytest.raises(Invalid):
        query(tmp_path, [], **opts)


def test_partial_results_keep_failure_classes_and_skip_full_score(engine, tmp_path):
    first = run(engine, [[TIMEOUT, PASS], [ERROR, REVIEW]])
    result = query(tmp_path, [first])
    assert result.overall.by_status == {
        "counted_failure": 1,
        "correct": 1,
        "excluded_error": 1,
        "under_review": 1,
    }
    assert result.overall.distinct_observations == 2
    assert not result.complete_sections
    assert len(query(tmp_path, [first], where=["repetition=2"], missing=["score"]).rows) == 2
    expired = query(tmp_path, [first], where=["category=published_limit"])
    assert expired.rows[0].measurements["score"] == 0


def test_missing_reuse_parent_is_explicit_and_sources_dont_add_observations(engine, tmp_path):
    one, copy, _ = versions(engine)
    parent = tmp_path / "separate"
    missing = shutil.copytree(copy, parent / copy.name)
    empty = tmp_path / "other"
    unresolved = query(empty, [missing])
    assert len(unresolved.rows) == 2 and not unresolved.complete_sections
    for r in unresolved.rows:
        assert r.reason == "missing_reuse_source" and r.source_id == one.name
        assert not r.observation_id and r.dimensions["attempt_count"] is None
    joined = query(empty, [missing], sources=[one.parent])
    assert joined.overall.runs == 1 and joined.overall.distinct_observations == 2
    assert len(joined.complete_sections) == 1
    assert joined == query(empty, [], stores=[parent], sources=[one.parent])
    assert query(empty, [missing, one]).overall.duplicate_observations == 2


def test_duplicates_conflicting_copies_and_corruption_are_reported(engine, tmp_path):
    src = run(engine, [[PASS, ZERO]])
    other = shutil.copytree(src, tmp_path / "copy" / src.name)
    assert len(query(tmp_path, [], stores=[src.parent, other.parent]).rows) == 2
    (other / "results.csv").write_bytes(b"bad")
    with pytest.raises(CoreError):
        query(tmp_path, [], stores=[src.parent, other.parent], where=["engine=nonexistent"])
    with pytest.raises(CoreError):
        query(tmp_path, [other])


def test_read_only_offline_and_no_catalog_dependency(engine, tmp_path):
    src = run(engine, [[PASS, ZERO]])
    result = query(tmp_path, [src])
    engine.archive.catalog.write_bytes(b"unexpected")
    assert result == query(tmp_path, [])
    assert engine.archive.catalog.read_bytes() == b"unexpected"
    copied = shutil.copytree(src, tmp_path / "copy")
    assert query(tmp_path, [copied]) == result
    ref = report(Reader(), src)
    assert result.complete_sections[0].report_id == ref.report_id
    assert result.complete_sections[0].totals == ref.benchmarks["example-text"].totals


def test_invalid_store_or_selection(tmp_path):
    for missing in ([tmp_path], [tmp_path / "gone"]):
        with pytest.raises((CoreError, OSError)):
            query(tmp_path, missing)
    with pytest.raises(CoreError):
        query(tmp_path, [])
    (tmp_path / "plan-corrupt").touch()
    with pytest.raises(CoreError):
        query(tmp_path, [], stores=[tmp_path])
    (tmp_path / "plan-corrupt").unlink()
    sub = tmp_path / "empty"
    sub.mkdir()
    assert query(tmp_path, [], stores=[sub]).rows == []
    (tmp_path / "plan-alias").symlink_to(sub)
    with pytest.raises(CoreError):
        query(tmp_path, [], stores=[tmp_path])


def test_legacy_versions_are_unknown_and_never_graded(tmp_path, engine):
    first = run(engine, [[ZERO, PASS]])
    old = read_legacy(
        sample(
            tmp_path / "items.csv",
            updates={
                "model": "example-text",
                "engine": "example-engine",
                "benchmark": "example-text",
                "score": 1,
                "correct": 1,
            },
        ),
        "benchy-tasks",
    )
    imported = tmp_path / "historical.json"
    write_json(imported, old.model_dump())
    q = query(tmp_path, [first, imported], where=["engine=example-engine"], group_by=["model"])
    (group,) = q.groups
    assert (
        group.mixed["engine_version"].distinct == 1
        and group.mixed["engine_version"].unavailable == 1
    )
    assert group.historical_rows == 1 and group.distinct_observations == 2
    assert len(q.complete_sections) == 1 and q.complete_sections[0].totals.score == 0.5
    filt = query(tmp_path, [first, imported], missing=["engine_version"])
    (row,) = filt.rows
    assert (
        row.run_id == old.legacy_id and row.status == "historical_only" and row.observed_at is None
    )
    assert not filt.complete_sections and row.measurements["legacy_score"] == 1.0
    assert row.dimensions["sampling.extra_body.min_p"] == 0.001
    assert len(query(tmp_path, []).rows) == 2
    with pytest.raises(CoreError):
        report(Reader(), imported)


def test_native_items_have_independent_units_and_selected_attempts(request, tmp_path):
    case = request.getfixturevalue("native")
    emit_evalscope(stage(case), 1)
    path = recover(case)
    q = query(tmp_path, [path])
    assert q.overall.distinct_observations == 4 and len(q.complete_sections) == 1
    assert len({r.dimensions["item"] for r in q.rows}) == 4
    assert len({r.dimensions["attempt_id"] for r in q.rows}) == 1
    assert all(
        r.dimensions["harness"] == "evalscope" and r.measurements["score"] == 1 for r in q.rows
    )
    part = query(tmp_path, [path], where=["item=" + q.rows[0].dimensions["item"]])
    assert len(part.rows) == 1 and not part.complete_sections


def test_base_characteristics_and_case_times(tmp_path):
    p, _, evidence, _ = run_base(
        tmp_path / "fixtures",
        categories=["load", "capacity", "retrieval", "functional", "numerical", "performance"],
    )
    r = query(tmp_path, [p], group_by=["family"])
    assert len(evidence) == len(r.rows)
    group = {g.by["family"]: g for g in r.groups}
    assert {"functional", "retrieval", "numerical", "performance"} <= group.keys()
    assert group["functional"].distinct_observations >= 1
    assert {row.observed_at for row in r.rows} == {raw["finished_at"] for raw in evidence}
    assert all(row.unit == "base_case" for row in r.rows)
    assert "temporary-secret-value" not in r.model_dump_json()
    assert not r.complete_sections
    q = query(tmp_path, [p], where=["family=retrieval", "profile.numerical.top_k=5"])
    for row in q.rows:
        assert row.measurements["retrieval_accuracy"] == 1.0
        assert row.dimensions["capacity_verified"] is True
        assert row.dimensions["context"] > row.dimensions["input_tokens"]
    assert q.rows
    speeds = query(tmp_path, [p], where=["family=performance", "warmup=false", "cache=cold"])
    assert speeds.rows
    row = speeds.rows[0]
    assert row.dimensions["scope.cache"] == "cold"
    assert row.measurements["wall_seconds"] > 0
    assert row.measurements["aggregate_tokens_per_second"] > 0
    assert row.measurements["decode_tokens_per_second"] > 0
    assert row.dimensions["input_sha256"] and row.dimensions["system_sha256"]


def test_base_and_benchmark_together_are_descriptive(engine, tmp_path):
    first = run(engine, [[PASS, ZERO]])
    other = run_base(tmp_path / "simple", categories=["load", "functional"])[0]
    result = query(tmp_path, [first, other])
    assert len(result.complete_sections) == 1 and result.complete_sections[0].run_id == first.name
    assert result.overall.mixed["level"].examples == ["A", "B"]
    assert result.overall.mixed["unit"].examples == ["base_case", "benchmark_item"]
    assert len(query(tmp_path, [first, other], where=["level=B"]).rows) == 2


def test_ordered_simulation_does_not_invent_cases_or_grades(engine, tmp_path):
    with engine.ownership():
        pid = engine.submit(load_config(EXAMPLES / "measurements.yaml", Plan), EP, rerun=True)
        while pid in engine.plans:
            work = engine.issue()
            engine.finish(work.active, PASS)
    result = query(tmp_path, [])
    assert result.overall.distinct_observations == 0
    assert all(
        r.reason == "no_base_case_journal" and r.unit == "unresolved_job" for r in result.rows
    )


def test_query_json_immutable_and_self_contained(tmp_path, engine, monkeypatch, capsys):
    path = run(engine, [[PASS, ZERO]])
    target = tmp_path / "view.json"

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["llm-analysis", "--root", str(tmp_path), *map(str, args)])
        code = main()
        captured = capsys.readouterr()
        return code, captured.out

    args = "query", path, "--group-by", "engine", "--where", "model=example-text"
    code, out = cli(*args, "--output", target)
    assert code == 0 and json.loads(out)["distinct_observations"] == 2
    assert "Valid" in cli("validate", "query", target)[1]
    full = json.loads(cli(*args, "--json")[1])
    assert full == json.loads(target.read_text())
    assert cli(*args, "--output", target)[0] != 0
    full["rows"][0]["status"] = "cancelled"
    write_json(target, full)
    assert cli("validate", "query", target)[0] != 0
    assert cli(*args, "--output", path / "break-archive.json")[0] != 0
    assert cli("query", "--json")[0] == 0
    assert cli("query", "--store", path.parent, "--missing", "seed")[0] == 0


def test_renamed_verified_archives_in_any_order_resolve_reuse(engine, tmp_path):
    one, copy, _ = versions(engine)
    original = shutil.copytree(one, tmp_path / "portable" / "evidence")
    reused = shutil.copytree(copy, tmp_path / "portable" / "use")
    root = tmp_path / "empty"
    normal = query(tmp_path, [one, copy])
    assert query(root, [original, reused]) == query(root, [reused, original]) == normal
    assert normal.overall.duplicate_observations == 2 and len(normal.complete_sections) == 2
    misleading = shutil.copytree(copy, original.parent / one.name)
    with pytest.raises(CoreError):
        query(root, [original, reused])
    assert misleading.exists()


@pytest.mark.parametrize(
    ("kind", "text", "changed"),
    [
        (
            "benchy-tasks",
            "benchmark,repeat,item,score,trial,explicit_controls,overlap,limit_source\nb,1,i,1,yes,2,1,ref\nb,1,i,1,no,,2,other\n",
            {"trial", "explicit_controls", "overlap", "limit_source_sha256"},
        ),
        (
            "benchy-steps",
            "run_id,stage,step,status,prompt_tokens,gen_tokens\nr,quick,f,ok,1024,128\nr,speed,g,ok,2048,512\n",
            {"stage", "step", "input_tokens", "legacy_gen_tokens"},
        ),
        (
            "benchy-requests",
            "run_id,stage,step,request,seed,target_tokens\nr,quick,f,0,123,128\nr,quick,f,1,154,512\n",
            {"request", "prompt_seed", "target_tokens"},
        ),
    ],
)
def test_mixed_legacy_protocol_and_workload_are_disclosed(kind, text, changed, tmp_path):
    path = tmp_path / "legacy.csv"
    path.write_text(text)
    old = read_legacy(path, kind)
    imported = tmp_path / "old.json"
    write_json(imported, old.model_dump())
    q = query(tmp_path, [imported])
    assert changed <= q.overall.mixed.keys()
    if kind == "benchy-tasks":
        assert q.overall.mixed["explicit_controls"].unavailable == 1


def test_probe_budgets_are_distinct_from_scored_request_policy(tmp_path, engine):
    first = run(engine, [[PASS, ZERO]])
    other = run_base(tmp_path / "basic", categories=["load", "capacity", "numerical"])[0]
    q = query(tmp_path, [first, other], group_by=["output_budget"])
    assert {group.by["output_budget"] for group in q.groups} == {
        "fixed_probe",
        "forced_continuation",
        "remaining_context_with_endpoint_ceiling",
    }
    assert "reserved_output" in q.overall.mixed and "effective_output_limit" in q.overall.mixed
    decode = [r for r in q.rows if r.dimensions.get("scenario") == "decode"]
    assert decode
    for row in decode:
        d = row.dimensions
        assert d["output_budget"] == "forced_continuation"
        assert d["seed"] is None and d["temperature"] is None
        assert d["generation.temperature"] == 0 and d["generation.seed"] == 1907
        assert d["wire.0.continuation_lengths.0"] > 0
        assert d["effective_effort"] == "medium" and d["effective_output_limit"] is None
    d = next(r.dimensions for r in q.rows if r.dimensions.get("family") == "load")
    assert d["seed"] == 1907 and d["temperature"] == 0
    assert d["effective_effort"] == "medium"
    assert d["effective_output_limit"] == d["reserved_output"] == 16


def test_observed_fingerprint_changes_visible_without_raw_identifier(tmp_path):
    from synthetic_endpoint import SyntheticEndpoint

    class Changed(SyntheticEndpoint):
        def respond(self, body, headers):
            status, result = super().respond(body, headers)
            result["system_fingerprint"] = "other-fixture"
            return status, result

    one = run_base(tmp_path / "first", categories=["load"])[0]
    two = run_base(tmp_path / "second", Changed(), categories=["load"])[0]
    q = query(tmp_path, [one, two])
    assert q.overall.mixed["fingerprints_sha256"].distinct == 2
    assert "other-fixture" not in q.model_dump_json()
    assert all(r.dimensions["decode_source"] == "server" for r in q.rows)


@pytest.mark.parametrize("seeds", [(27, 27), (27, 28)])
def test_missing_samples_do_not_inherit_peer_sampling(seeds, request, tmp_path):
    from llm_analysis.files import read_json

    case = request.getfixturevalue("native")
    stage_dir = stage(case)
    shutil.rmtree(stage_dir / "results/reports")
    for f in (stage_dir / "results").rglob("*blue.jsonl"):
        f.unlink()
    files = sorted((case[1].native / "requests").glob("*.json"))
    for f in files[2:]:
        f.unlink()
    for f, seed in zip(files[:2], seeds, strict=True):
        body = read_json(f)
        body["parameters"]["seed"] = seed
        write_json(f, body)
    path = recover(case)
    q = query(tmp_path, [path])
    assert len(q.rows) == 4
    for row in q.rows:
        d = row.dimensions
        assert d["effort"] == "medium"
        if d["item"].startswith("blue/"):
            assert row.status == "under_review" and row.observed_at is None
            assert d["effective_effort"] is None and d["sampling_sha256"] is None
            assert d["conditions_sha256"] is None and d["effective_context"] is None
            assert not any(key.startswith(("effective.", "wire.")) for key in d)
        else:
            assert d["effective_effort"] == "medium" and d["seed"] == seeds[int(d["item"][-1])]
            assert d["effective_output_limit"] == 32757 and d["wire.0.formatted_tokens"] == 11


def test_timing_and_llm_classification_use_frozen_job_sources(tmp_path, engine):
    name = "example-text"
    engine.workspace.suites[name].tasks[0].timed = True
    first = run(engine, [[PASS, ZERO]])
    engine.workspace.suites[name].tasks[0].timed = False
    q = query(tmp_path, [first], group_by=["timed"])
    assert len(q.groups) == 2
    assert {g.by["timed"] for g in q.groups} == {False, True}
    timed = next(r for r in q.rows if r.dimensions["task_timed"])
    assert timed.dimensions["task"] == "short-answer"
    assert timed.dimensions["suite_timed"] is False
    assert timed.dimensions["llm_activity"] == "unknown"
    assert timed.dimensions["exclusive"]
    assert timed.dimensions["isolation_reason"] == "timed_unknown_activity"
    engine.workspace.definitions[name].request_timeout_seconds = 45
    second = run(engine, [[PASS, ZERO]])
    assert len(query(tmp_path, [second], where=["timed=true"]).rows) == 2
