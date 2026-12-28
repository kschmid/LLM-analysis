import pytest
from conftest import EP, PASS
from pydantic import ValidationError

from llm_analysis.config import Amount, Component, Limits
from llm_analysis.execution import Outcome
from llm_analysis.files import Invalid
from llm_analysis.planning import resolve
from llm_analysis.resources import (
    History,
    Observation,
    Sample,
    demand,
    headroom,
    learn,
    remaining,
    reserved,
    size,
    zero,
)


@pytest.mark.parametrize(
    "count,peak,cap,expected",
    [
        (0, 0, 4, 4),
        (2, 1, 4, 4),
        (3, 2, 4, 2.6),
        (4, 3.5, 4, 4),
        (2, 1, None, 3),
        (3, 2, None, 2.6),
    ],
)
def test_sizing(workspace, count, peak, cap, expected):
    c = Component(id="task", kind="sandbox", maximum=Limits(cpu_vcpu=cap))
    assert size(workspace.resources, c, "cpu_vcpu", History(count=count, peak=peak)) == expected


def test_minima_and_guaranteed_capacity(workspace):
    policy = workspace.resources
    c = Component(
        id="app", kind="sandbox", minimum=Limits(memory_mib=1024), maximum=Limits(memory_mib=4096)
    )
    h = History(count=4, peak=400)
    assert size(policy, c, "memory_mib", h) == 1024
    c.dedicated = True
    assert size(policy, c, "memory_mib", h) == 4096
    with pytest.raises(ValidationError):
        Component(
            id="app",
            kind="sandbox",
            minimum=Limits(memory_mib=8192),
            maximum=Limits(memory_mib=4096),
        )
    del policy.fallbacks["sandbox"]
    with pytest.raises(Invalid):
        size(policy, c, "cpu_vcpu", h)


def test_demand_overlap_and_phase_maximum(workspace, mixed):
    job = resolve(workspace, mixed, EP).jobs[0]
    assert demand(job, workspace.resources, {}) == Amount(
        cpu_vcpu=4, memory_mib=4096, disk_mib=8704
    )


def test_sample_accounting(workspace):
    w = workspace.workers["worker-a"]
    assert headroom(workspace.resources, w) == Amount(cpu_vcpu=1.5, memory_mib=3072, disk_mib=12288)
    held = Amount(cpu_vcpu=2, memory_mib=2000, disk_mib=512)
    observed = Amount(cpu_vcpu=3, memory_mib=1500, disk_mib=1024)
    accounted = Amount(cpu_vcpu=1, memory_mib=500, disk_mib=512)
    free = remaining(w, workspace.resources, held, Sample(used=observed, managed=accounted))
    assert free == Amount(cpu_vcpu=2.5, memory_mib=18504, disk_mib=89088)


def test_calibration_same_task_different_endpoint_only(workspace, single, mixed):
    a = resolve(workspace, single, EP).jobs[0]
    b = resolve(workspace, single, "demo-basic").jobs[0]
    other = resolve(workspace, mixed, EP).jobs[-1]
    obs = Observation(
        phase="execution", component="request", peak=Limits(memory_mib=60), reliable=True
    )
    history = {}
    for job in [a, b]:
        learn(history, job, [obs, obs], valid=True)
    learn(history, a, [obs], valid=False)
    assert demand(b, workspace.resources, history).memory_mib == 128
    learn(history, b, [obs], valid=True)
    assert demand(a, workspace.resources, history).memory_mib == 78
    assert demand(other, workspace.resources, history).memory_mib == 128
    obs.impaired = ["memory_mib"]
    learn(history, a, [obs], valid=False)
    with pytest.raises(Invalid, match="review_required"):
        demand(b, workspace.resources, history)
    approval = next(sample.review_id for sample in history.values() if sample.review_id)
    workspace.resources.reviewed_estimates[approval] = Limits(memory_mib=512)
    assert demand(b, workspace.resources, history).memory_mib == 512


def test_calibration_survives_restart(engine, single):
    obs = Observation(
        phase="execution", component="request", peak=Limits(cpu_vcpu=0.1), reliable=True
    )
    outcome = Outcome(PASS.result, [obs])
    with engine.ownership():
        for _ in range(3):
            engine.submit(single, EP, rerun=True)
            active = engine.issue().active
            assert active.claim.incremental.cpu_vcpu == 0.15
            engine.finish(active, outcome)
    with engine.ownership():
        engine.submit(single, "demo-basic")
        assert engine.issue().active.claim.incremental.cpu_vcpu == 0.13


def test_headroom_shared_between_endpoints(engine, single):
    # 1.5 headroom + 0.5 fixed + 0.15 per request. Two plans need two runners.
    for w in engine.workspace.workers.values():
        w.capacity.cpu_vcpu = 2.25
    engine.workspace.workers.pop("worker-b")
    with engine.ownership():
        engine.submit(single, EP)
        engine.submit(single, "demo-basic")
        a = engine.issue()
        assert a and not engine.issue()
        engine.finish(a.active, PASS)
        assert engine.issue()


def test_fixed_cost_charged_once_and_released_last(engine, single):
    engine.workspace.workers.pop("worker-b")
    single.benchmarks[0].repetitions = 2
    with engine.ownership():
        engine.submit(single, EP)
        a, b = engine.issue(), engine.issue()
        assert reserved([a.active.claim, b.active.claim]).cpu_vcpu == 0.8
        engine.finish(a.active, PASS)
        assert reserved([t.claim for t in engine.running]).cpu_vcpu == 0.65
        engine.finish(b.active, PASS)
        assert reserved([]) == zero()


def test_headroom_postpones_until_available(engine, single):
    used = Amount(cpu_vcpu=0, memory_mib=0, disk_mib=90000)
    engine.workspace.workers.pop("worker-b")
    engine.usage = lambda _: Sample(used=used)
    with engine.ownership():
        pid = engine.submit(single, EP)
        assert not engine.issue()
        assert "disk_mib" in next(iter(engine.plans[pid].jobs.values())).blocked
        used.disk_mib = 100
        assert engine.issue()


@pytest.mark.parametrize(
    "indicator,metric",
    [
        ("swap_mib", "memory_mib"),
        ("oom_events", "memory_mib"),
        ("cpu_throttled_seconds", "cpu_vcpu"),
        ("io_pressure", "disk_mib"),
    ],
)
def test_observed_pressure_discards_only_affected_calibration(workspace, single, indicator, metric):
    job = resolve(workspace, single, EP).jobs[0]
    h = {}
    obs = Observation(
        phase="execution",
        component="request",
        peak=Limits(cpu_vcpu=0.1, memory_mib=40, disk_mib=5),
        reliable=True,
    )
    for _ in range(3):
        learn(h, job, [obs], valid=True)
    assert len(h) == 3
    before = demand(job, workspace.resources, h)
    setattr(obs, indicator, True if indicator == "io_pressure" else 1)
    learn(h, job, [obs], valid=False)
    assert len(h) == 3
    with pytest.raises(Invalid, match="review_required"):
        demand(job, workspace.resources, h)
    (review,) = [sample.review_id for sample in h.values() if sample.review_id]
    workspace.resources.reviewed_estimates[review] = Limits(
        cpu_vcpu=0.4, memory_mib=512, disk_mib=25
    )
    after = demand(job, workspace.resources, h)
    assert getattr(after, metric) > getattr(before, metric)
    assert getattr(after, metric) == getattr(workspace.resources.reviewed_estimates[review], metric)
