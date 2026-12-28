"""An idle worker must never override a benchmark's endpoint sharing restriction."""

import json

import pytest
from conftest import EP, EXAMPLES, OUTAGE, PASS, ZERO

from llm_analysis.config import Plan, Selection
from llm_analysis.files import load_config
from llm_analysis.planning import isolation, resolve
from llm_analysis.status import status


@pytest.mark.parametrize(
    "name",
    [
        "loca",
        "LOCA-bench",
        "loca_bench_256k",
        "SWE-bench",
        "SWEBench",
        "SWE-bench-verified",
        "SWE-rebench",
        "swer",
        "Terminal-Bench",
        "terminal-bench-2-1",
        "terminal-bench-cpu-only",
        "tb21",
        "tb41",
    ],
)
def test_named_defaults(name, workspace):
    definition = workspace.definitions["example-text"].model_copy(update={"benchmark": name})
    task = workspace.suites["example-text"].tasks[0]
    assert isolation(definition, task) == ("high", "high_llm_activity")
    assert isolation(definition.model_copy(update={"benchmark": f"unrelated-{name}"}), task) == (
        "unknown",
        None,
    )


@pytest.mark.parametrize(
    "options,reason",
    [
        ({}, None),
        ({"llm_activity": "high"}, "high_llm_activity"),
        ({"timed": True}, "timed_unknown_activity"),
        ({"request_timeout_seconds": 60}, "timed_unknown_activity"),
        ({"task_timeout_seconds": 3600}, "timed_unknown_activity"),
        ({"task_timeout_seconds": 3600, "llm_activity": "low"}, None),
        ({"timed": True, "llm_activity": "low"}, None),
        ({"tool_budget": 500}, None),
    ],
)
def test_effective_limit_independent_of_resources(workspace, single, options, reason):
    workspace.definitions["example-text"] = workspace.definitions["example-text"].model_copy(
        update=options
    )
    single.entries[0].parallelism = 6
    job = resolve(workspace, single, EP).jobs[0]
    assert job.parallelism == (1 if reason else 6)
    assert job.isolation_reason == reason
    assert job.requirements.exclusive == bool(reason)


def test_native_task_deadline_and_activity(workspace, single):
    task = workspace.suites["example-text"].tasks[0]
    task.timed = True
    assert resolve(workspace, single, EP).jobs[0].isolation_reason == "timed_unknown_activity"
    task.llm_activity = "low"
    assert resolve(workspace, single, EP).jobs[0].isolation_reason is None
    workspace.definitions["example-text"].llm_activity = "high"
    assert resolve(workspace, single, EP).jobs[0].isolation_reason == "high_llm_activity"


def test_repetitions_retries_and_other_benchmarks_never_overlap(engine):
    plan = load_config(EXAMPLES / "timed-plan.yaml", Plan)
    with engine.ownership():
        preview = engine.prepare(plan, EP)
        assert preview.jobs[0]["requested_parallelism"] == 6
        assert preview.jobs[0]["parallelism"] == 1
        assert preview.jobs[0]["isolation_reason"] == "high_llm_activity"
        pid = engine.submit(plan, EP)
        first = engine.issue()
        assert not engine.issue()
        assert status(engine, pid)["active_jobs"][0]["endpoint_exclusive"]
        engine.finish(first.active, OUTAGE)
        for i in range(4):
            w = engine.issue()
            assert w.job.benchmark == "example-timed-agent"
            assert w.active.claim.endpoint_streams_at_start == 1
            assert not engine.issue()
            if i == 0:
                assert w.job.id == first.job.id and w.attempt_number == 2
            assert w.protocol.definition.task_timeout_seconds == 3600
            assert w.protocol.definition.request_timeout_seconds == 60
            assert w.protocol.definition.tool_budget == 500
            engine.finish(w.active, ZERO)
        a, b = engine.issue(), engine.issue()
        assert a.job.benchmark == b.job.benchmark == "example-text"
        assert not engine.issue()
        engine.finish(a.active, PASS)
        engine.finish(b.active, PASS)
        archive = engine.archive.folder(pid)
        saved = json.loads((archive / "plan.yaml").read_text())
        assert saved["plan"]["benchmarks"][0]["parallelism"] == 6
        assert saved["jobs"][0]["parallelism"] == 1
        assert saved["jobs"][0]["sources"]["endpoint_isolation"] == "high_llm_activity"
        assert status(engine, pid)["jobs"]["completed"] == 6


def test_drain_before_sensitive_work_and_keep_independent_endpoints_busy(engine, single):
    plan = Plan(
        benchmarks=[
            Selection(name="example-text", tasks=["extract-date"]),
            Selection(name="example-timed-agent", tasks=["search-records"]),
            Selection(name="example-text", tasks=["short-answer"]),
        ]
    )
    with engine.ownership():
        pid = engine.submit(plan, EP)
        first = engine.issue()
        assert first.job.task == "extract-date"
        assert not engine.issue()  # No backfilling while draining for the agent.
        engine.finish(first.active, PASS)
        agent = engine.issue()
        assert agent.job.task == "search-records" and not engine.issue()
        engine.submit(plan, "demo-basic")
        other = engine.issue()
        assert other.profile.id == "demo-basic" and other.job.task == "extract-date"
        engine.finish(other.active, PASS)
        second_agent = engine.issue()
        assert second_agent.job.task == "search-records"
        assert len(engine.running) == 2 and not engine.issue()
        engine.finish(agent.active, PASS)
        assert engine.issue().active.claim.plan == pid


def test_no_reuse_across_change_to_isolation(engine, single):
    with engine.ownership():
        engine.submit(single, EP)
        engine.finish(engine.issue().active, ZERO)
        assert len(engine.prepare(single, EP).reuse) == 1
        engine.workspace.definitions["example-text"].llm_activity = "high"
        assert not engine.prepare(single, EP).reuse


def test_unknown_request_deadline_survives_pause_and_restart(engine, single):
    engine.workspace.definitions["example-text"].request_timeout_seconds = 60
    single.entries[0].repetitions = 3
    with engine.ownership():
        pid = engine.submit(single, EP)
        w = engine.issue()
        assert not engine.issue()
        engine.control("pause", pid)
        engine.finish(w.active, PASS)
    with engine.ownership():
        assert not engine.issue()
        engine.control("resume", pid)
        w = engine.issue()
        assert w.job.repetition == 2 and w.active.claim.exclusive
        assert not engine.issue()


def test_protocol_internal_concurrency_and_base_probes_unchanged(workspace, single):
    bm = workspace.definitions["example-text"]
    bm.llm_activity = "high"
    bm.requirements.streams = 3
    job = resolve(workspace, single, EP).jobs[0]
    assert job.parallelism == 1 and job.requirements.streams == 3
    probes = load_config(EXAMPLES / "measurements.yaml", Plan)
    probe = resolve(workspace, probes, EP).jobs[0]
    assert not probe.requirements.exclusive and probe.requirements.streams == 3
