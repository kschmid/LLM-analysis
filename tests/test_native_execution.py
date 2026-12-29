"""Harness-independent controls for native execution, evidence and recovery."""

import asyncio
import fcntl
import json
from pathlib import Path

import pytest
from conftest import EXAMPLES
from test_initialization import packages, prepared, recipe_data  # noqa: F401

from llm_analysis.bench import collect, host, verdict
from llm_analysis.bench.models import Image, Manifest, Recipe, Unit
from llm_analysis.bench.runner import NativeRunner
from llm_analysis.config import Component, Limits, Plan, Requirements
from llm_analysis.files import IntegrityError, digest, now, read_json, write_json
from llm_analysis.installation import load_workspace
from llm_analysis.protocols import DatasetRef, Task
from llm_analysis.scheduler import Scheduler


@pytest.fixture
def native(tmp_path, request, monkeypatch):
    initialize, output, root = request.getfixturevalue("prepared")
    initialize()
    endpoint = tmp_path / "ep.json"
    write_json(
        endpoint,
        {
            "id": "test",
            "endpoint": {"base_url": "https://example.invalid/v1", "model": "test"},
            "operating_points": [{"parallelism": 1, "context": 32768}],
            "interface": {"count_route": "analysis/count", "input_mode": "chat"},
            "reasoning_effort": "medium",
        },
    )
    config = tmp_path / "config.json"
    write_json(
        config,
        {
            "inventory": str(EXAMPLES / "workers.yaml"),
            "endpoints": [endpoint.name],
            "prepared": [{"lock": output.name, "venv": "venv"}],
        },
    )
    ws = load_workspace(config)
    monkeypatch.setattr(host, "packages", packages)
    monkeypatch.setattr(host, "python", lambda venv: ["python", "-I", "-B"])
    monkeypatch.setattr(host, "probe", lambda *a: {"proofs": proofs()})
    runner = NativeRunner(ws, root)
    runner.runtime.verify()
    locked = ws.prepared["suite"][0]
    assert locked.sha256 in runner.runtime.ready

    def make():
        return Scheduler(
            ws,
            root,
            lambda w: runner.runtime.sample(w, preview=True),
            confirmed_stopped=runner.stopped,
            recover=runner.recover,
            executor="application-v1",
        )

    plan = Plan.model_validate({"benchmarks": [{"name": "suite"}]})
    with make().ownership() as engine:
        pid = engine.submit(plan, "test")
        item = engine.issue()
        assert item is not None
    return runner, item, locked, make, pid


def example(subset, i):
    return [{"role": "user", "content": f"{subset} question {i}"}]


ANSWER = {"role": "assistant", "content": "A"}


def proofs():
    return {
        subset: [
            {
                "identity": ("a" if i == 0 else "b") * 64,
                "id": str(i),
                "review": digest([example(subset, i), ["D"]]),
                "request": digest(example(subset, i)),
            }
            for i in [0, 1]
        ]
        for subset in ["red", "blue"]
    }


def emit_evalscope(folder: Path, score=0.0):
    root = folder / "results"
    identity = {"name": "accuracy", "aggregation": "mean", "dimensions": {}}
    report = {
        "dataset_name": "gpqa_diamond",
        "model_name": "llm-analysis",
        "primary_metric_identity": identity,
        "num": 4,
        "execution_summary": {"requested": 4, "succeeded": 4, "errored": 0, "incomplete": False},
        "metrics": [{"identity": identity, "num": 4, "score": score}],
    }
    write_json(root / "reports/llm-analysis/gpqa_diamond.json", report)
    for subset in ["red", "blue"]:
        for key in ["reviews", "predictions"]:
            file = root / key / "llm-analysis" / f"gpqa_diamond_{subset}.jsonl"
            file.parent.mkdir(parents=True, exist_ok=True)
            data = []
            for i in [0, 1]:
                item = {
                    "index": i,
                    "messages": [*example(subset, i), ANSWER],
                    "target": ["D"],
                }
                if key == "predictions":
                    item.update(
                        model="llm-analysis", model_output={"choices": [{"message": ANSWER}]}
                    )
                else:
                    item["sample_score"] = {
                        "sample_id": i,
                        "score": {
                            "status": "success",
                            "value": {"accuracy": score},
                            "extracted_prediction": "A",
                        },
                    }
                data.append(json.dumps(item))
            file.write_text("\n".join(data) + "\n")
    return root


def journal_requests(path, work=None):
    from llm_analysis.generation import Consumption

    for i in range(1, 5):
        write_json(
            path / "requests" / f"{i:06}.json",
            {
                "call": i,
                "input_tokens": 11,
                "output_tokens": 5,
                "termination": "stop",
                "window": work.request_window(11, Consumption().add(5 * (i - 1))).model_dump()
                if work
                else {"allowance": 32757, "formatted_tokens": 11},
                "status": 200,
                "count_source": "analysis/count",
                "reasoning_effort": "medium",
                "effective_effort": "medium",
                "response": [
                    {
                        "choices": [{"message": ANSWER, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 11, "completion_tokens": 5},
                    }
                ],
                "parameters": {
                    "messages": example("red" if i <= 2 else "blue", (i - 1) % 2),
                    "model": "test",
                    "reasoning_effort": "medium",
                    "max_tokens": 32757,
                },
                "faults": [],
            },
        )


def stage(native):
    runner, work, locked, *_ = native
    scratch = runner.scratch(work.active)
    scratch.mkdir(parents=True)
    write_json(work.native / "initialization.json", locked.model_dump())
    write_json(
        work.native / "launch.json",
        {
            "identity": work.job.identity,
            "task": work.job.task,
            "attempt": work.active.id,
            "lock": locked.sha256,
            "system": work.profile.identity(),
            "claim": work.active.claim.model_dump(),
            "binding": {"samples": proofs()},
        },
    )
    journal_requests(work.native, work)
    emit_evalscope(scratch)
    return scratch


def test_recover_complete_grade_before_end_and_reconcile_once(native):
    _runner, work, _, make, pid = native
    scratch = stage(native)
    with make().ownership() as recovered:
        assert not scratch.exists() and not recovered.running
        root = recovered.archive.folder(pid)
        recovered.archive.verify(pid)
        loc = root / "native" / work.job.id / work.active.id
        assert read_json(loc / "outcome.json")["result"]["score"] == 0
        assert read_json(loc / "index.json")["recovered_before_exit_record"]
        assert (loc / "results/reviews/llm-analysis/gpqa_diamond_red.jsonl").exists()
    with make().ownership() as recovered:
        assert not recovered.running and recovered.issue() is None
        recovered.archive.verify(pid)


def test_locked_survivor_blocks_duplicates(native):
    runner, work, _, make, pid = native
    scratch = stage(native)
    with (scratch / "lease").open("xb") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        assert not runner.stopped(work.active)
        with make().ownership() as recovered:
            assert recovered.plans[pid].blocked == "uncertain_ownership"
            assert recovered.issue() is None and scratch.exists()
    with make().ownership() as recovered:
        recovered.archive.verify(pid)
        assert not scratch.exists()


def test_crash_after_seal_before_cleanup_preserves_zero(native, monkeypatch):
    runner, work, _, make, pid = native
    scratch = stage(native)

    def busy(*a):
        raise OSError("temporarily busy")

    with monkeypatch.context() as patch:
        patch.setattr(collect.shutil, "rmtree", busy)
        with pytest.raises(IntegrityError):
            runner.recover(work.active, work.job, work.native)
    assert scratch.exists() and read_json(work.native / "outcome.json")["result"]["score"] == 0
    with make().ownership() as recovered:
        recovered.archive.verify(pid)
        assert not scratch.exists()


def test_unsafe_output_blocks_cleanup(native, tmp_path):
    runner, work, *_ = native
    scratch = stage(native)
    (scratch / "results" / "linked").symlink_to(tmp_path)
    with pytest.raises(IntegrityError):
        runner.recover(work.active, work.job, work.native)
    assert scratch.exists()


def test_cancel_before_native_exit_and_no_partial_grade(native, monkeypatch):
    runner, work, *_ = native

    async def cancel(work, m, venv, scratch, args, end):
        (scratch / "results").mkdir()
        (scratch / "results" / "partial").write_text("started")
        raise asyncio.CancelledError

    monkeypatch.setattr(runner, "execute", cancel)
    result = asyncio.run(runner(work))
    assert result.result.category == "operator_interruption" and result.result.score is None
    assert (work.native / "results" / "partial").is_file() and not runner.scratch(
        work.active
    ).exists()


def test_incompatible_installation_blocks_before_native_call(native, monkeypatch):
    runner, work, locked, *_ = native
    changed = packages()
    changed.files = "c" * 64
    monkeypatch.setattr(host, "packages", lambda *a: changed)
    report = asyncio.run(runner(work))
    assert report.result.category == "configuration_error"
    assert locked.sha256 not in runner.runtime.ready
    assert not (work.native / "launch.json").exists()


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "missing",
        "different",
        "mismatch",
        "grade_error",
        "incomplete",
        "secret",
        "missing_status",
    ],
)
def test_evalscope_rejects_mismatched_selection_and_disputed_grade(native, tmp_path, change):
    m = native[2].manifest
    journal_requests(tmp_path)
    write_json(tmp_path / "launch.json", {"binding": {"samples": proofs()}})
    folder = emit_evalscope(tmp_path)
    rev = folder / "reviews/llm-analysis/gpqa_diamond_red.jsonl"
    pred = folder / "predictions/llm-analysis/gpqa_diamond_red.jsonl"
    report = folder / "reports/llm-analysis/gpqa_diamond.json"
    if change == "duplicate":
        rev.write_text(rev.read_text() * 2)
    if change == "missing":
        pred.unlink()
    if change == "different":
        pred.write_text(pred.read_text().replace("question 0", "different"))
    if change == "mismatch":
        pred.write_text(pred.read_text().replace("llm-analysis", "other"))
    if change == "grade_error":
        rev.write_text(rev.read_text().replace('"success"', '"error"'))
    if change == "incomplete":
        d = read_json(report)
        d["execution_summary"]["incomplete"] = True
        write_json(report, d)
    if change == "secret":
        write_json(report.with_name("another.json"), read_json(report))
    if change == "missing_status":
        d = read_json(report)
        d.pop("execution_summary")
        write_json(report, d)
    actual = verdict.grade(tmp_path, m, m.units["all"])
    assert actual.result.score is None and not actual.result.complete


def harbor_case():
    spec = recipe_data(True)
    spec["venv"] = "external"
    spec["source"] = {"directory": "local"}
    spec["harbor"]["agent"] = "oracle"
    task = Task(
        id="hello",
        checksum="a" * 64,
        requirements=Requirements(
            phases={
                "agent": [
                    Component(
                        id="agent", kind="sandbox", maximum=Limits(memory_mib=128, cpu_vcpu=1)
                    )
                ]
            }
        ),
    )
    unit = Unit(
        task=task,
        path="hello",
        native={},
        network={"agent": {"mode": "public", "setup": {"network_mode": "public"}}},
        images={"agent/main": "base"},
    )
    m = Manifest(
        recipe=Recipe.model_validate(spec),
        dataset=DatasetRef(id="test", revision="r1", sha256="b" * 64),
        bytes=10240,
        packages=packages(),
        applications={},
        configuration={"resolved": {"metrics": []}},
        images={
            "base": Image(
                id="sha256:" + "c" * 64, alias="verified:hello", platform="linux/amd64", size=10
            )
        },
        units={"hello": unit},
    )
    return m, unit


def emit_harbor(tmp_path, score=0):
    jobs = tmp_path / "jobs/run"
    folder = jobs / "hello__1"
    trial = {
        "task_name": "hello",
        "trial_name": folder.name,
        "config": {"task": {"path": "data/hello"}, "agent": {"name": "oracle"}},
        "task_checksum": "t",
        "finished_at": now(),
        "reward_valid": True,
        "verifier_result": {"rewards": {"reward": score}},
    }
    write_json(folder / "result.json", trial)
    write_json(jobs / "result.json", {"finished_at": now(), "n_total_trials": 1})
    return folder / "result.json"


@pytest.mark.parametrize("value", [1, 0, 0.25])
def test_native_verdict_preserves_zero_and_partial_credit(tmp_path, value):
    m, u = harbor_case()
    emit_harbor(tmp_path, value)
    record = verdict.grade(tmp_path, m, u, "t")
    assert record.result.score == value and record.items[0]["id"] == "hello"


@pytest.mark.parametrize(
    "key,other",
    [
        ("reward_valid", False),
        ("task_checksum", "wrong"),
        ("trial_name", "other"),
        ("task_name", "other"),
        ("verifier_result", None),
        ("finished_at", None),
        ("verifier_result", {"rewards": {"reward": False}}),
        ("exception_info", {"exception_type": "VerifierTimeoutError"}),
    ],
)
def test_harbor_conflicts_are_unscored(tmp_path, key, other):
    m, u = harbor_case()
    result = emit_harbor(tmp_path)
    write_json(result, {**read_json(result), key: other})
    assert verdict.grade(tmp_path, m, u, "t").result.score is None


def test_harbor_retains_published_failure_and_rejects_conflicting_files(tmp_path):
    m, u = harbor_case()
    file = emit_harbor(tmp_path)
    write_json(file, {**read_json(file), "exception_info": {"exception_type": "AgentTimeoutError"}})
    record = verdict.grade(tmp_path, m, u, "t")
    assert record.result.score == 0 and record.result.category == "published_limit"
    write_json(file.parent / "verifier/reward.json", {"reward": 1})
    assert not verdict.grade(tmp_path, m, u, "t").result.complete


@pytest.mark.parametrize(
    "phase,expected",
    [
        ("AgentTimeoutError", False),
        ("EnvironmentStartTimeoutError", True),
        ("VerifierTimeoutError", False),
        ("SomeError", False),
    ],
)
def test_only_documented_pre_agent_timeouts_retry_once_eligible(tmp_path, phase, expected):
    m, u = harbor_case()
    file = emit_harbor(tmp_path)
    write_json(
        file,
        {
            **read_json(file),
            "exception_info": {"exception_type": phase},
            "reward_valid": False,
            "verifier_result": None,
        },
    )
    assert verdict.grade(tmp_path, m, u, "t").result.retryable == expected
    write_json(file, {**read_json(file), "agent_execution": {"started_at": now()}})
    assert not verdict.grade(tmp_path, m, u, "t").result.retryable


def test_public_limit_verdict_survives_without_job_summary(tmp_path):
    m, u = harbor_case()
    f = emit_harbor(tmp_path)
    write_json(f, {**read_json(f), "exception_info": {"exception_type": "AgentTimeoutError"}})
    (f.parent.parent / "result.json").unlink()
    result = verdict.grade(tmp_path, m, u, "t")
    assert (
        result.result.complete
        and result.result.score == 0
        and result.aggregation["summary"] is None
    )
    outcome = collect.classify(
        None, None, result.result, m, {"limits": ["published_limit"], "faults": []}, {}, []
    )
    assert outcome.score == 0 and outcome.category == "published_limit"


@pytest.mark.parametrize(
    "reason", ["prompt", "answer", "target", "unrelated", "missing", "invalid", "duplicate"]
)
def test_evalscope_matches_effective_request_and_frozen_item(native, reason):
    runner, work, *_ = native
    scratch = stage(native)
    write_json(work.native / "end.json", {"exit_code": 0})
    file = work.native / "requests" / "000001.json"
    if reason in {"prompt", "answer", "target"}:
        for folder in ["reviews", "predictions"]:
            path = next((scratch / "results" / folder).rglob("*red.jsonl"))
            a, b = {
                "prompt": ("red question 0", "different question"),
                "answer": ('"content": "A"', '"content": "F"'),
                "target": ('["D"]', '["A"]'),
            }[reason]
            path.write_text(path.read_text().replace(a, b))
    elif reason == "missing":
        (work.native / "requests" / "000004.json").unlink()
    elif reason == "duplicate":
        write_json(file, {**read_json(file.with_name("000002.json")), "call": 1})
    elif reason == "unrelated":
        write_json(
            file,
            {
                **read_json(file),
                "parameters": {"messages": [{"role": "user", "content": "elsewhere"}]},
            },
        )
    else:
        write_json(file, {**read_json(file), "status": 401})
    value = runner.recover(work.active, work.job, work.native)
    assert value.result.score is None and not value.result.complete


def test_cancellation_inside_finalizer_keeps_sealed_grade(native, monkeypatch):
    from threading import Event

    runner, work, *_ = native
    entered = Event()
    release = Event()
    original = runner.recover

    def finalizer(*args):
        outcome = original(*args)
        entered.set()
        assert release.wait(5)
        return outcome

    async def execute(work, m, venv, scratch, args, end):
        journal_requests(work.native, work)
        emit_evalscope(scratch)
        end["exit_code"] = 0

    monkeypatch.setattr(runner, "recover", finalizer)
    monkeypatch.setattr(runner, "execute", execute)

    async def run():
        task = asyncio.create_task(runner(work))
        assert await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        release.set()
        return await task

    report = asyncio.run(run())
    assert report.result.score == 0 and report.result.complete


def test_deferred_reconciliation_checks_lease_and_releases_once(native):
    _runner, _work, _, make, pid = native
    scratch = stage(native)
    with (scratch / "lease").open("xb") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        with make().ownership() as engine:
            engine.reconcile()
            assert engine.plans[pid].blocked == "uncertain_ownership"
            fcntl.flock(file, fcntl.LOCK_UN)
            engine.reconcile()
            engine.reconcile()
            assert not engine.running and engine.issue() is None
            engine.archive.verify(pid)
            archive = engine.archive.folder(pid)
            assert len((archive / "results.csv").read_text().splitlines()) == 5
            assert len((archive / "attempts.csv").read_text().splitlines()) == 2


def test_dedicated_runner_cost_is_per_process(native):
    from llm_analysis.resources import reserved, total

    work = native[1]
    claim = work.active.claim
    assert claim.fixed.memory_mib == 0
    assert claim.incremental.memory_mib == 512 + 128
    assert claim.incremental.disk_mib == 256 + 16 + 1
    assert reserved([claim, claim.model_copy(update={"job": "second"})]) == total(
        [claim.incremental] * 2
    )


def test_late_oom_no_swap_and_cpu_reset_even_when_ungraded(native):
    from llm_analysis.bench import telemetry
    from llm_analysis.resources import learn

    job = native[1].job
    job.requirements = harbor_case()[1].task.requirements
    oom = telemetry.impairments(job, [{"role": "agent/main", "oom": True}], [])
    assert oom[0].oom_events == 1 and oom[0].affected() == {"memory_mib"}
    unverified = telemetry.impairments(job, [], [{"affected": "agent/main"}])
    assert unverified[0].affected() == {"cpu_vcpu", "memory_mib"}
    history = {}
    for _ in range(3):
        learn(
            history,
            job,
            [
                telemetry.Observation(
                    phase="agent",
                    component="agent",
                    reliable=True,
                    eligible=["cpu_vcpu", "memory_mib"],
                    sample_count=10,
                    peak=Limits(cpu_vcpu=0.1, memory_mib=2),
                )
            ],
            valid=True,
        )
    assert len(history) == 2
    learn(history, job, unverified, valid=False)
    assert not history


@pytest.mark.parametrize(
    "key,value",
    [("score", 1), ("num_correct", 4), ("name", "unknown_metric"), ("aggregation", "custom")],
)
def test_official_conflict_never_enters_retries_or_reuse(native, key, value):
    runner, work, *_ = native
    scratch = stage(native)
    path = next((scratch / "results/reports").rglob("*.json"))
    report = read_json(path)
    if key in ("score", "num_correct"):
        report["metrics"][0][key] = value
    else:
        report["metrics"][0]["identity"][key] = value
        report["primary_metric_identity"][key] = value
    write_json(path, report)
    grade = runner.recover(work.active, work.job, work.native).result
    assert grade.grade_validity == "under_review" and not grade.retryable


@pytest.mark.parametrize(
    "key,value",
    [
        ("model", "wrong"),
        ("reasoning_effort", "high"),
        ("max_tokens", 1),
        ("max_response_tokens", 21),
    ],
)
def test_wrong_endpoint_effort_or_output_field_cannot_be_recovered(native, key, value):
    runner, work, *_ = native
    stage(native)
    file = work.native / "requests/000001.json"
    data = read_json(file)
    data["parameters"][key] = value
    write_json(file, data)
    result = runner.recover(work.active, work.job, work.native)
    assert not result.result.complete and not result.result.retryable


def test_valid_samples_without_report_are_preserved_individually(native):
    import csv

    _, _, _, make, pid = native
    scratch = stage(native)
    next((scratch / "results/reports").rglob("*.json")).unlink()
    with make().ownership() as engine:
        archive = engine.archive.folder(pid)
        engine.archive.verify(pid)
        with (archive / "results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 4 and all(
            float(row["score"]) == 0 and row["grade_validity"] == "valid" for row in rows
        )
        with (archive / "attempts.csv").open() as stream:
            row = next(csv.DictReader(stream))
        assert not row["score"] and row["grade_validity"] == "under_review"
        assert not engine.running and engine.issue() is None


def test_pre_agent_timeout_after_model_call_cannot_retry(tmp_path):
    m, u = harbor_case()
    f = emit_harbor(tmp_path)
    write_json(
        f,
        {
            **read_json(f),
            "exception_info": {"exception_type": "EnvironmentStartTimeoutError"},
            "reward_valid": False,
            "verifier_result": None,
        },
    )
    verdict_result = verdict.grade(tmp_path, m, u, "t").result
    result = collect.classify(
        None, None, verdict_result, m, {"calls": 5, "faults": [], "limits": []}, {}, []
    )
    assert result.grade_validity == "under_review" and not result.retryable


@pytest.mark.parametrize("failure", ["client_disconnected", "cancelled_request"])
def test_harbor_native_timeout_grade_when_pending_call_ends(tmp_path, failure):
    m, u = harbor_case()
    f = emit_harbor(tmp_path)
    write_json(f, {**read_json(f), "exception_info": {"exception_type": "AgentTimeoutError"}})
    result = verdict.grade(tmp_path, m, u, "t").result
    grade = collect.classify(None, None, result, m, {"faults": [failure], "limits": []}, {}, [])
    assert grade.complete and grade.score == 0 and grade.category == "published_limit"


def test_reject_conflicting_lower_maximum():
    from llm_analysis.bench.models import Locked
    from llm_analysis.bench.qualification import native_limits
    from llm_analysis.files import Invalid

    m, u = harbor_case()
    modified = u.task.requirements.model_copy(deep=True)
    modified.phases["agent"][0].maximum = Limits(memory_mib=64, cpu_vcpu=0.5)
    with pytest.raises(Invalid):
        native_limits(Locked.seal(m), u.task.id, modified)


def test_missing_alias_only_blocks_its_own_selection(native, monkeypatch):
    from llm_analysis.bench import images, prepare, qualification
    from llm_analysis.bench.models import Locked

    runner, _, original, make, _ = native
    m = original.manifest.model_copy(deep=True)
    unit = m.units.pop("all")
    for name in ("restored", "absent"):
        # Aliases may legitimately resolve to the same immutable image ID.
        m.images[name] = Image(
            id="sha256:" + "f" * 64, alias=name, platform=m.recipe.platform, size=1
        )
        u = unit.model_copy(deep=True)
        u.task.id = name
        u.images = {"agent/main": name}
        m.units[name] = u
    locked = Locked.seal(m)
    runtime = runner.runtime
    ws = runtime.workspace
    ws.prepared["suite"] = (locked, ws.prepared["suite"][1])
    ws.suites["suite"] = prepare.suite(locked)
    monkeypatch.setattr(qualification, "check_software", lambda *a: None)

    def recheck(*a, selection_only):
        assert selection_only

    monkeypatch.setattr(prepare, "check_native", recheck)
    monkeypatch.setattr(images, "verify_image", lambda i: i.alias != "absent")
    runtime.verify()
    plan = Plan.model_validate({"benchmarks": [{"name": "suite"}]})
    available, missing = make().prepare(plan, "test").jobs
    assert available["eligible_workers"] == ["worker-b"]
    assert missing["eligible_workers"] == [] and "missing_image/absent" in missing["reason"]

    def broken(*a):
        raise IntegrityError("changed installation")

    monkeypatch.setattr(qualification, "check_software", broken)
    runtime.verify()
    for entry in make().prepare(plan, "test").jobs:
        assert "unverified_installation/suite/changed installation" in entry["reason"]
        assert "missing_image/" not in entry["reason"]


@pytest.mark.parametrize("event", ["torn", "incomplete", "transient", "fractional", "cancelled"])
def test_failed_episode_keeps_only_verified_rows(native, event):
    import csv

    _, work, _, make, pid = native
    scratch = stage(native)
    report = next((scratch / "results/reports").rglob("*.json"))
    if event not in ("incomplete", "fractional"):
        report.unlink()
    path = next((scratch / "results/reviews").rglob("*blue.jsonl"))
    first, last = path.read_text().splitlines()
    if event in ("transient", "cancelled"):
        file = work.native / "requests/000004.json"
        write_json(
            file,
            {
                "call": 4,
                "status": 503,
                "faults": ["transient" if event == "transient" else "cancelled_request"],
            },
        )
        if event == "cancelled":
            write_json(work.native / "end.json", {"interrupted": True})
    elif event == "torn":
        path.write_text(first + "\n" + last[:13])
    else:
        row = json.loads(last)
        score = row["sample_score"]["score"]
        if event == "incomplete":
            score["metadata"] = {"execution_incomplete": True}
        else:
            score["value"]["accuracy"] = 0.5
        path.write_text(first + "\n" + json.dumps(row) + "\n")
    with make().ownership() as engine:
        if event == "transient":
            # The retry is still queued. Archive the interrupted run by cancelling it.
            assert pid in engine.plans
            engine.control("cancel", pid)
        archive = engine.archive.folder(pid)
        engine.archive.verify(pid)
        with (archive / "results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 4
        assert {r["item_id"] for r in rows if r["grade_validity"] == "valid"} == {
            "red/0",
            "red/1",
            "blue/0",
        }
        for row in rows:
            if row["item_id"] == "blue/1":
                assert row["score"] == ""
            else:
                assert float(row["score"]) == 0.0
        with (archive / "attempts.csv").open() as stream:
            result = next(csv.DictReader(stream))
        assert result["score"] == "" and result["grade_validity"] != "valid"


@pytest.mark.parametrize("bad", ["missing", "extra", "count"])
def test_native_subset_accounting_is_checked(native, bad):
    runner, work, *_ = native
    scratch = stage(native)
    report = next((scratch / "results/reports").rglob("*.json"))
    data = read_json(report)
    subsets = {k: {"requested": 2, "succeeded": 2, "errored": 0} for k in ("red", "blue")}
    if bad == "extra":
        subsets["yellow"] = dict(subsets["red"])
    if bad == "missing":
        del subsets["blue"]
    if bad == "count":
        subsets["blue"]["errored"] = 1
    data["execution_summary"]["subsets"] = subsets
    write_json(report, data)
    result = runner.recover(work.active, work.job, work.native).result
    assert not result.complete and result.reason == "incomplete_official_coverage"


@pytest.mark.parametrize(
    "event",
    [
        "broken_report",
        "torn_report",
        "unavailable_metric",
        "no_primary",
        "missing_value",
        "truncated_review",
        "transient",
        "wrong_report",
        "two_reports",
        "duplicate",
    ],
)
def test_disputed_report_preserves_only_attributable_items(native, event):
    _, work, lock, *_ = native
    scratch = stage(native)
    root = scratch / "results"
    report = next((root / "reports").rglob("*.json"))
    path = next((root / "reviews").rglob("*blue.jsonl"))
    first, last = path.read_text().splitlines()
    data = read_json(report)
    count = 4
    if event == "broken_report":
        report.write_bytes(b"")
    elif event == "torn_report":
        report.write_bytes(report.read_bytes()[:98])
    elif event == "wrong_report":
        write_json(report, {**data, "dataset_name": "elsewhere"})
        count = 0
    elif event == "two_reports":
        write_json(report.with_name("another.json"), data)
        count = 0
    elif event == "duplicate":
        path.write_text(first + "\n" + first + "\n")
        count = 0
    elif event == "unavailable_metric":
        write_json(report, {**data, "primary_metric_unavailable_reason": "incomplete"})
    elif event == "no_primary":
        data.pop("primary_metric_identity")
        data["execution_summary"]["incomplete"] = True
        write_json(report, data)
    elif event == "missing_value":
        count = 3
        row = json.loads(last)
        row["sample_score"]["score"].pop("value")
        path.write_text(first + "\n" + json.dumps(row) + "\n")
    elif event == "truncated_review":
        count = 3
        path.write_text(first + "\n" + last[:20])
    elif event == "transient":
        count = 3
        write_json(
            work.native / "requests/000004.json",
            {"call": 4, "status": 503, "faults": ["transient"]},
        )
    root.rename(work.native / "results")
    record = verdict.grade(work.native, lock.manifest, lock.manifest.units["all"])
    assert record.result.score is None and not record.result.complete
    assert len(record.items) == count
    assert all(
        item.get("grade_validity") == "valid" and item["score"] == 0 for item in record.items
    )


@pytest.mark.parametrize("cut", ["empty", "short", "failed", "normal"])
def test_verify_rebuilds_csv_and_preserves_partial_metrics_beside_zero(native, cut):
    import csv

    from llm_analysis import resource_log
    from llm_analysis.bench import sampling
    from llm_analysis.files import file_digest
    from llm_analysis.storage import verify

    _runner, work, _, make, pid = native
    stage(native)
    app = work.native / "application-resources.jsonl"
    if cut != "empty":
        sampling.record(
            work.native,
            "application-resources",
            {
                "timestamp": "2026-01-01T10:10:00+00:00",
                "host_pressure": {},
                "processes": 3,
                "worker_jobs": 4,
                "worker_endpoint_jobs": 1,
                "resident_bytes": 140 << 20,
                "unique_bytes": 80 << 20,
                "cpu_usec": 220000,
            },
        )
    if cut in ("empty", "short"):
        with app.open("ab") as stream:
            stream.write(b'{"cpu_')
    if cut == "failed":
        write_json(work.native / "end.json", {"monitor_failures": ["process_tree"], "exit_code": 0})
    with make().ownership() as engine:
        folder = engine.archive.folder(pid)
        assert verify(folder).status == "completed"
        leaf = folder / "native" / work.job.id / work.active.id
        assert read_json(leaf / "index.json")["result"]["score"] == 0
        data = list(resource_log.records(leaf))
        assert read_json(leaf / "index.json")["resource_samples"]["rows"] == len(data)
        with (folder / "resources.csv").open(newline="") as s:
            rows = list(csv.DictReader(s))
        assert len(rows) == len(data) + 1
        assert all(r["job_id"] == work.job.id and r["attempt_id"] == work.active.id for r in rows)
        gaps = {
            r["coverage"]
            for r in rows
            if r["source"] == "process_tree" and r["record_kind"] == "gap"
        }
        assert ("interrupted_journal" in gaps) == (cut in ("empty", "short"))
        assert ("monitor_failed" in gaps) == (cut == "failed")
        if cut != "empty":
            (r,) = [
                r for r in rows if r["source"] == "process_tree" and r["record_kind"] == "sample"
            ]
            assert r["resident_mib"] == "140" and r["unique_mib"] == "80" and r["memory_mib"] == ""
            assert r["worker_jobs"] == "4" and r["worker_endpoint_jobs"] == "1"
            assert not r["cpu_vcpu"]
    manifest = read_json(folder / "manifest.json")
    csv_path = folder / "resources.csv"
    csv_path.write_text(csv_path.read_text().splitlines()[0] + "\n")
    manifest["files"]["resources.csv"] = file_digest(csv_path)
    write_json(folder / "manifest.json", manifest)
    with pytest.raises(IntegrityError, match="Resource CSV"):
        verify(folder)


def test_second_cancel_waits_for_monitor_and_records_failed_reading(native, monkeypatch):
    from llm_analysis.bench import sampling

    runner, work, *_ = native
    started = asyncio.Event()
    entered = asyncio.Event()
    release = asyncio.Event()
    done = []

    class Process:
        returncode = None

        def kill(self):
            self.returncode = -9

        async def wait(self):
            if self.returncode is None:
                await asyncio.Future()
            return self.returncode

    async def create(*a, **kw):
        return Process()

    async def monitor(*a):
        started.set()
        try:
            await asyncio.Future()
        finally:
            entered.set()
            await release.wait()
            assert runner.scratch(work.active).is_dir()
            done.append("joined")

    async def sensor(*a):
        raise OSError("private-worker-path")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(sampling, "track", monitor)
    monkeypatch.setattr(sampling, "disk", sensor)

    async def run():
        task = asyncio.create_task(runner(work))
        async with asyncio.timeout(10):
            await started.wait()
            task.cancel()
            await entered.wait()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            return await task

    outcome = asyncio.run(run())
    assert done == ["joined"] and outcome.result.category == "operator_interruption"
    end = read_json(work.native / "end.json")
    assert end["monitor_failures"] == ["trial_files"] and "private-worker-path" not in str(end)
    assert not runner.scratch(work.active).exists()


@pytest.mark.parametrize(
    "stage_to_cancel", ["exit_relay", "close_client", "exit_guard", "verify_network"]
)
def test_cancelling_again_during_teardown_preserves_application_and_guard_errors(
    native, monkeypatch, stage_to_cancel
):
    from types import SimpleNamespace

    from llm_analysis.bench import runner as adapter
    from llm_analysis.bench import sampling

    runner, work, *_ = native
    running = asyncio.Event()
    entered = asyncio.Event()
    release = asyncio.Event()
    final = []

    async def close(stage):
        if stage == stage_to_cancel:
            entered.set()
            await release.wait()
        final.append(stage)

    class Socket:
        def __init__(self, name):
            self.name = name
            self.failures = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            await close(self.name)

    class Process:
        returncode = None

        def kill(self):
            self.returncode = -9

        async def wait(self):
            if self.returncode is None:
                running.set()
                await asyncio.Future()
            return self.returncode

    async def create(*a, **kw):
        journal_requests(work.native, work)
        emit_evalscope(kw["cwd"])
        return Process()

    async def monitor(*a):
        await asyncio.Future()

    async def observe(**kw):
        return None

    relay = SimpleNamespace(
        client=SimpleNamespace(close=lambda: close("close_client")),
        socket=Socket("exit_relay"),
        faults=["unsupported_route"],
    )
    guard = SimpleNamespace(
        socket=Socket("exit_guard"),
        denied=["unverified_cgroup"],
        verify_network=lambda: close("verify_network"),
        monitor=monitor,
        observe=observe,
    )
    execute = runner.execute

    async def sandboxed(work, manifest, *args):
        return await execute(work, manifest.model_copy(update={"images": {"stub": True}}), *args)

    monkeypatch.setattr(runner, "execute", sandboxed)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(adapter, "Relay", lambda *a, **kw: relay)
    monkeypatch.setattr(adapter, "Guard", lambda *a, **kw: guard)
    monkeypatch.setattr(sampling, "track", monitor)
    monkeypatch.setattr(sampling, "disk", monitor)

    async def run():
        task = asyncio.create_task(runner(work))
        async with asyncio.timeout(10):
            await running.wait()
            task.cancel()
            await entered.wait()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            return await task

    outcome = asyncio.run(run())
    assert final == ["exit_guard", "exit_relay", "close_client", "verify_network"]
    record = read_json(work.native / "end.json")
    assert record["model_failures"] == ["unsupported_route"] and record["docker_failures"] == [
        "unverified_cgroup"
    ]
    assert (
        outcome.result.grade_validity == "ungraded"
        and outcome.result.category == "operator_interruption"
    )
    assert outcome.result.score is None
