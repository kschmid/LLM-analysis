"""Failure boundaries shared by the process scheduler and embedded executors."""

import asyncio
import json
from dataclasses import replace

import pytest
from conftest import EP, EXAMPLES, PASS, ZERO

from llm_analysis.config import Plan
from llm_analysis.execution import Outcome, simulated_usage
from llm_analysis.files import Conflict, IntegrityError, Invalid, load_config
from llm_analysis.protocols import Result
from llm_analysis.resources import Observation
from llm_analysis.scheduler import Scheduler
from llm_analysis.service import LocalService, SchedulerService
from llm_analysis.status import status


def test_recover_native_before_receipt(workspace, single, tmp_path):
    service = LocalService(workspace, tmp_path)
    with service.engine.ownership() as engine:
        pid = engine.submit(single, EP)
        work = engine.issue()
        asyncio.run(service.runner(work))
        # The runner has persisted its outcome. No report reached the scheduler.
    with LocalService(workspace, tmp_path).engine.ownership() as engine:
        assert status(engine, pid)["incidents"][0]["status"] == "open"
        work = engine.issue()
        assert work.attempt_number == 2
        asyncio.run(service.runner(work))
    with LocalService(workspace, tmp_path).engine.ownership() as engine:
        assert not engine.issue()
        assert status(engine, pid)["state"] == "completed"
        assert [x["score"] for x in engine.archive.rows()] == ["", "1.0"]
        assert [x["category"] for x in engine.archive.rows()] == ["endpoint_unavailable", ""]


def test_reject_mismatched_native_before_dispatch(workspace, single, tmp_path):
    service = LocalService(workspace, tmp_path)
    with service.engine.ownership() as engine:
        engine.submit(single, EP)
        work = engine.issue()
        asyncio.run(service.runner(work))
        (work.native / "result.json").write_text("{}")
    with pytest.raises(IntegrityError), service.engine.ownership():
        pass
    assert (work.native / "result.json").exists()


def test_executor_bound_and_storage_layout_guard(engine, single, tmp_path):
    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        changed = replace(
            engine.workspace,
            storage=engine.workspace.storage.model_copy(
                update={"scheduler_state": "another-directory"}
            ),
        )
        other = Scheduler(changed, tmp_path, simulated_usage)
        with pytest.raises(Conflict), other.ownership():
            pass
        assert not other.store.current.exists()
    before = engine.store.current.read_bytes()
    with pytest.raises(Conflict), LocalService(engine.workspace, tmp_path).engine.ownership():
        pass
    assert engine.store.current.read_bytes() == before
    engine.confirmed_stopped = lambda _: False
    with engine.ownership():
        assert engine.running[0].id == work.active.id
        assert engine.finish(work.active, ZERO)
        assert status(engine, pid)["state"] == "completed"


def test_recovered_stop_without_evidence_directory(engine, single):
    with engine.ownership():
        engine.submit(single, EP)
        work = engine.issue()
    work.native.rmdir()
    with pytest.raises(IntegrityError), engine.ownership():
        pass


def test_unscored_measurement_reusable_without_fake_grade(engine):
    plan = load_config(EXAMPLES / "measurements.yaml", Plan)
    with engine.ownership():
        pid = engine.submit(plan, EP)
        while w := engine.issue():
            engine.finish(
                w.active,
                Outcome(
                    Result(
                        grade_validity="not_applicable",
                        measurements={"latency_ms": 3.2, "top_token_id": 0},
                    )
                ),
            )
        assert status(engine, pid)["jobs"]["completed"] == 2
        rows = list(engine.archive.rows())
        assert len(rows) == 2
        for row in rows:
            assert row["score"] == "" and row["status"] == "measured"
            assert json.loads(row["measurements"])["top_token_id"] == 0
        second = engine.submit(plan, EP)
        assert status(engine, second)["reused"] == 2
        assert len(list(engine.archive.rows())) == 2


def test_invalid_report_can_be_corrected(engine, single):
    with engine.ownership():
        engine.submit(single, EP)
        w = engine.issue()
        with pytest.raises(Invalid):
            engine.finish(
                w.active,
                Outcome(Result(grade_validity="not_applicable", measurements={"latency_ms": 5})),
            )
        with pytest.raises(Invalid):
            engine.finish(
                w.active, Outcome(ZERO.result, [Observation(phase="bogus", component="bogus")])
            )
        assert not engine.poisoned
        assert engine.finish(w.active, ZERO)


def test_runner_cannot_edit_the_plan(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        w = engine.issue()
        single.benchmarks[0].tasks = []
        w.job.generation.reasoning_effort = "incorrect"
        w.profile.endpoint.model = "different"
        w.worker.capacity.cpu_vcpu = 100
        w.protocol.definition.revision = "changed"
        assert engine.specs[pid].plan.entries[0].tasks
        assert engine.specs[pid].jobs[0].generation.reasoning_effort == "medium"
        assert engine.workspace.profile(EP).endpoint.model == "example-text"
        assert engine.workspace.workers[w.worker.id].capacity.cpu_vcpu != 100
        assert engine.specs[pid].protocols["example-text"].definition.revision == "demo-1"
        assert engine.finish(w.active, PASS)


def test_pause_race_cannot_retry_published_timeout(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        w = engine.issue()
        engine.control("pause", pid, immediate=True)
        engine.finish(
            w.active,
            Outcome(
                Result(grade_validity="ungraded", category="published_limit", reason="task_timeout")
            ),
        )
        assert status(engine, pid)["state"] == "incomplete"
        assert not engine.issue()


def test_runner_and_published_timeouts_are_distinct(engine, single):
    async def timeout(_):
        raise TimeoutError

    async def slow(_):
        await asyncio.sleep(10)

    with engine.ownership():
        engine.submit(single, EP)
        w = engine.issue()
        result = asyncio.run(SchedulerService(engine, timeout)._execute(w))
        assert result.result.category == "unknown"
        w.job.timeout_seconds = 0
        result = asyncio.run(SchedulerService(engine, slow)._execute(w))
        assert result.result.category == "published_limit"
        assert result.result.score is None and not result.result.retryable
