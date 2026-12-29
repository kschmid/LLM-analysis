import pytest
from conftest import EP, EXAMPLES, OUTAGE, PASS, STOPPED, ZERO

from llm_analysis.config import Plan
from llm_analysis.execution import simulated_usage
from llm_analysis.files import Conflict, Invalid, load_config
from llm_analysis.resources import Sample, zero
from llm_analysis.status import status


def test_preview_is_read_only(engine, mixed, tmp_path):
    plan = engine.prepare(mixed, EP)
    assert plan.summary()["total"] == 12
    assert not plan.problems
    assert plan.jobs[0]["eligible_workers"] == ["local"]
    assert plan.jobs[-1]["eligible_workers"] == ["local"]
    assert not list(tmp_path.iterdir())
    with pytest.raises(Conflict):
        engine.submit(mixed, EP)


def test_one_plan_per_endpoint(engine, mixed, single):
    with engine.ownership():
        pid = engine.submit(mixed, EP)
        assert engine.prepare(single, EP).active_plan == pid
        with pytest.raises(Conflict, match=pid):
            engine.submit(single, EP)
        assert engine.submit(single, "demo-basic") != pid
        a, b = engine.issue(), engine.issue()
        assert a.profile.id == EP and b.profile.id == "demo-basic"
        assert a.worker.id == "local" and b.worker.id == "local"
        assert len(status(engine)["plans"]) == 2


def test_concurrent_repetitions_and_limit(engine, mixed):
    with engine.ownership():
        pid = engine.submit(mixed, EP)
        issued = []
        while work := engine.issue():
            issued.append(work)
        assert len(issued) == 5
        assert [w.job.entry for w in issued] == [0, 0, 0, 1, 1]
        assert [w.job.repetition for w in issued[:3]] == [1, 1, 2]
        assert status(engine, pid)["jobs"]["running"] == 5
        assert status(engine, issued[0].job.id)["worker"] == "local"
        engine.finish(issued[0].active, PASS)
        assert engine.issue().job.entry == 0


def test_ordered_measurements(engine):
    plan = load_config(EXAMPLES / "measurements.yaml", Plan)
    with engine.ownership():
        pid = engine.submit(plan, EP)
        current = engine.issue()
        assert current.job.task == "short-answer"
        assert not engine.issue()
        engine.finish(current.active, PASS)
        last = engine.issue()
        assert last.job.task == "extract-date"
        engine.finish(last.active, ZERO)
        assert status(engine, pid)["state"] == "completed"


def test_reorder_blocked_but_reconsider_first(engine, mixed):
    mixed.entries[0].tasks = ["example-isolated-grading"]
    mixed.entries[0].repetitions = 4
    used = zero()
    used.cpu_vcpu = 9.7
    engine.usage = lambda w: Sample(used=used)
    with engine.ownership():
        pid = engine.submit(mixed, EP)
        work = engine.issue()
        assert work.job.entry == 1
        assert status(engine, pid)["jobs"]["blocked"] == 4
        used.cpu_vcpu = 0
        assert engine.issue().job.entry == 0


def test_endpoint_context_and_resource_lock(engine, mixed):
    # A long request only fits the endpoint's single-stream point.
    req = engine.workspace.definitions["example-native-verifier"].requirements
    req.context = 32000
    with engine.ownership():
        engine.submit(mixed, EP)
        work = engine.issue()
        assert work and not engine.issue()
        assert work.job.requirements.context == 32000


def test_exclusive_and_shared_locks(engine, mixed, single):
    engine.workspace.definitions["example-native-verifier"].requirements.exclusive = True
    for bm in engine.workspace.definitions.values():
        bm.requirements.locks = ["fixture.dataset"]
    with engine.ownership():
        engine.submit(mixed, EP)
        engine.submit(single, "demo-basic")
        work = engine.issue()
        assert not engine.issue()
        engine.finish(work.active, PASS)
        assert engine.issue().profile.id == "demo-basic"


def test_static_and_dynamic_resource_limits(engine, mixed):
    engine.workspace.worker.capacity.cpu_vcpu = 5
    with engine.ownership():
        p = engine.prepare(mixed, EP)
        assert any("cpu_vcpu" in r for r in p.unsupported.values())
        assert not p.problems
        mixed.entries[0].tasks = ["example-isolated-grading"]
        mixed.benchmarks = mixed.entries[:1]
        with pytest.raises(Invalid):
            engine.submit(mixed, EP)
        assert not engine.plans


def test_missing_telemetry(engine, single):
    def unavailable(_):
        raise OSError("no sample")

    engine.usage = unavailable
    with engine.ownership():
        pid = engine.submit(single, EP)
        assert not engine.issue()
        report = status(engine, pid)
        assert report["workers"][0]["memory_mib"]["available"] is None
        assert report["jobs"]["blocked"] == 1
        engine.usage = simulated_usage
        assert engine.issue()


def test_retry_budget_and_duplicate_finish(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        for i in [1, 2, 3]:
            work = engine.issue()
            assert work.attempt_number == i
            assert engine.finish(work.active, OUTAGE)
            assert not engine.finish(work.active, PASS)
        assert not engine.issue()
        assert status(engine, pid)["state"] == "incomplete"
        rows = list(engine.archive.rows())
        assert len(rows) == 3
        assert all(r["score"] == "" and r["repetition"] == "1" for r in rows)
        assert not engine.prepare(single, EP).reuse


def test_forbid_retry_by_protocol(engine, single):
    engine.workspace.definitions["example-text"].retries_allowed = False
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.finish(engine.issue().active, OUTAGE)
        assert not engine.issue()
        assert status(engine, pid)["state"] == "incomplete"


def test_valid_zero_after_technical_incident(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.finish(engine.issue().active, OUTAGE)
        assert status(engine, pid)["incidents"][0]["status"] == "open"
        engine.finish(engine.issue().active, ZERO)
        assert status(engine, pid)["incidents"][0]["status"] == "resolved"
        assert status(engine, pid)["jobs"]["completed"] == 1
        assert not engine.issue()
        assert [r["score"] for r in engine.archive.rows()] == ["", "0.0"]
        engine.workspace.profile(EP).endpoint.base_url = "https://moved.example.invalid:9999"
        reused = engine.submit(single, EP)
        assert status(engine, reused)["reused"] == 1
        assert len(list(engine.archive.rows())) == 2
        rerun = engine.submit(single, EP, rerun=True)
        assert engine.issue().active.claim.plan == rerun


def test_missing_identity_never_hits_other_unknown_profiles(engine, single):
    engine.workspace.profile(EP).deployment = None
    with engine.ownership():
        engine.submit(single, EP)
        engine.finish(engine.issue().active, PASS)
        assert not engine.prepare(single, EP).reuse


def test_partial_reuse_by_item_and_repetition(engine, single, mixed):
    with engine.ownership():
        engine.submit(single, EP)
        engine.finish(engine.issue().active, PASS)
        preview = engine.prepare(mixed, EP)
        assert len(preview.reuse) == 1
        assert preview.jobs[4]["action"] == "reuse"
        assert not engine.prepare(mixed, EP, effort="low").reuse
        assert not engine.prepare(mixed, EP, rerun=True).reuse
        assert not engine.prepare(mixed, "demo-basic").reuse


@pytest.mark.parametrize("immediate", [False, True])
def test_pause_and_resume_after_restart(engine, mixed, immediate):
    with engine.ownership():
        pid = engine.submit(mixed, EP)
        work = engine.issue()
        engine.control("pause", pid, immediate=immediate)
        assert status(engine, pid)["state"] == "pausing"
        assert not engine.issue()
        with pytest.raises(Conflict):
            engine.control("resume", pid)
        assert engine.running[0].stop == ("pause" if immediate else None)
        engine.finish(work.active, STOPPED if immediate else PASS)
        with pytest.raises(Conflict):
            engine.submit(mixed, EP)
        assert status(engine, pid)["state"] == "paused"
    with engine.ownership():
        assert not engine.issue()
        engine.control("resume", pid)
        engine.control("resume", pid)
        item = engine.issue()
        assert (item.job.id == work.job.id) == immediate
        assert item.attempt_number == (2 if immediate else 1)


def test_resume_identity_mismatch(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.control("pause", "all")
    ep = engine.workspace.profile(EP)
    old = ep.deployment.engine_version
    ep.deployment.engine_version = "new"
    with engine.ownership():
        assert status(engine, pid)["blocker"] == "configuration_changed"
        with pytest.raises(Conflict):
            engine.control("resume", pid)
        assert not engine.issue()
        ep.deployment.engine_version = old
        ep.endpoint.base_url = "https://another.invalid"
        engine.control("resume", pid)
        assert engine.issue()


def test_cancel_whole_plan(engine, mixed):
    with engine.ownership():
        pid = engine.submit(mixed, EP)
        first = engine.issue()
        engine.control("cancel", pid)
        assert engine.running[0].stop is None and not engine.issue()
        engine.finish(first.active, ZERO)
        report = status(engine, pid)
        assert report["state"] == "cancelled"
        assert report["jobs"]["completed"] == 1
        assert report["jobs"]["cancelled"] == 11
        with pytest.raises(Conflict):
            engine.control("resume", pid)


def test_cancel_individual_job_and_immediate_plan(engine, mixed):
    with engine.ownership():
        pid = engine.submit(mixed, EP)
        a, b = engine.issue(), engine.issue()
        engine.control("cancel", a.job.id, immediate=True)
        assert [t.stop for t in engine.running] == ["cancel", None]
        engine.finish(a.active, STOPPED)
        assert status(engine, a.job.id)["state"] == "cancelled"
        engine.control("cancel", pid, immediate=True)
        engine.finish(b.active, STOPPED)
        assert status(engine, pid)["jobs"]["cancelled"] == 12
        assert all(not r["score"] for r in engine.archive.rows())


def test_crash_replay_consumes_budget(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        first = engine.issue()
    with engine.ownership():
        second = engine.issue()
        assert second.attempt_number == 2 and second.active.id != first.active.id
        assert not engine.finish(first.active, PASS)
    with engine.ownership():
        assert engine.issue().attempt_number == 3
    with engine.ownership():
        assert not engine.issue()
        assert status(engine, pid)["state"] == "incomplete"


def test_unconfirmed_worker_is_held(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        first = engine.issue()
    engine.confirmed_stopped = lambda _: False
    with engine.ownership():
        assert engine.running[0].id == first.active.id
        assert not engine.issue()
        assert status(engine, pid)["blocker"] == "uncertain_ownership"
        engine.finish(first.active, PASS)
        assert status(engine, pid)["state"] == "completed"


def test_crash_after_written_grade(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        w = engine.issue()
        engine.store.record(w.active, ZERO.result, [])
    with engine.ownership():
        assert not engine.issue()
        assert status(engine, pid)["state"] == "completed"
        assert [r["score"] for r in engine.archive.rows()] == ["0.0"]


def test_crash_while_pausing(engine, mixed):
    with engine.ownership():
        pid = engine.submit(mixed, EP)
        engine.issue()
        engine.control("pause", "all")
    with engine.ownership():
        assert not engine.issue()
        assert status(engine, pid)["state"] == "paused"
        engine.control("resume", pid)
        assert engine.issue().attempt_number == 2


def test_crash_while_cancelling(engine, mixed):
    with engine.ownership():
        pid = engine.submit(mixed, EP)
        engine.issue()
        engine.control("cancel", pid)
    with engine.ownership():
        assert not engine.issue()
        assert status(engine, pid)["state"] == "cancelled"


def test_pausing_discards_transient_placement_reason(engine, single):
    single.entries[0].parallelism = 1
    single.entries[0].repetitions = 2
    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        assert not engine.issue()
        assert status(engine, pid)["jobs"]["blocked"] == 1
        engine.control("pause", pid)
        engine.finish(work.active, ZERO)
        report = status(engine, pid)
        assert report["state"] == "paused"
        assert report["jobs"]["pending"] == 1 and report["jobs"]["blocked"] == 0
    with engine.ownership():
        assert not engine.issue()
        engine.control("resume", pid)
        assert engine.issue().job.repetition == 2


def test_mixed_plan_preserves_incompatible_coverage(engine, mixed):
    engine.workspace.worker.arch = "arm64"
    with engine.ownership():
        preview = engine.prepare(mixed, EP)
        assert len(preview.unsupported) == 4 and not preview.problems
        assert all(reason == "local/arch" for reason in preview.unsupported.values())
        pid = engine.submit(mixed, EP)
        first = engine.issue()
        assert first.job.benchmark == "example-text"
        engine.finish(first.active, PASS)
    with engine.ownership():
        while work := engine.issue():
            assert work.job.benchmark == "example-text"
            engine.finish(work.active, ZERO)
        end = status(engine, pid)
        assert end["state"] == "incomplete"
        assert end["jobs"]["completed"] == 8 and end["jobs"]["incomplete"] == 4
        rows = list(engine.archive.rows())
        assert len(rows) == 12
        skipped = [r for r in rows if r["grade_validity"] == "ungraded"]
        assert len(skipped) == 4
        assert all(
            not row["attempt_id"] and not row["score"] and row["reason"] == "local/arch"
            for row in skipped
        )
