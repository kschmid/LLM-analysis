"""Independent Linux sensor, calibration and archive contracts with synthetic readings."""

import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import psutil
import pytest
from conftest import EP
from test_container_guard import make_group

from llm_analysis.bench import accounting, counters, sampling
from llm_analysis.config import Amount, Component, Limits, PressurePolicy, Requirements
from llm_analysis.files import digest, write_json
from llm_analysis.planning import resolve
from llm_analysis.resources import History, Sample, demand, learn, remaining, reservation, reserved

MIB = 1 << 20
EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
C = "a" * 64


def at(seconds):
    return (EPOCH + timedelta(seconds=seconds)).isoformat()


def row(step, role="agent/main", ident=C):
    return {
        "timestamp": at(step * 0.25),
        "started_at": at(0),
        "monotonic_ns": step * 250000000,
        "role": role,
        "container": ident,
        "events": {"oom": 0, "oom_kill": 0},
        "memory_bytes": 110 * MIB,
        "memory_peak_bytes": 120 * MIB + 5,
        "memory_max": 2048 * MIB,
        "resident_bytes": (60 + step) * MIB,
        "anon_bytes": 50 * MIB,
        "cpu_usec": step * 250000 + (250000 if step >= 4 else 0),
        "cpu_vcpu": 4.0,
        "throttled_usec": 0,
        "nr_throttled": 0,
        "swap_bytes": 0,
        "io_read_bytes": step * 100000,
        "io_write_bytes": step * 8000000,
        "io_full_percent": 0.0,
        "worker_jobs": 2,
        "worker_endpoint_jobs": 1,
        "processes": 3,
        "closing": step == 9,
    }


@pytest.fixture
def series():
    return {C: [row(i) for i in range(1, 11)]}


def terminal(series):
    return {
        k: dict(
            id=k, role=v[-1]["role"], started_at=at(0), finished_at=at(2.6), oom=False, restarts=0
        )
        for k, v in series.items()
    }


def summaries(job, series, **kw):
    return accounting.summaries(job, series, stopped=terminal(series), **kw)


@pytest.fixture
def native_job(workspace, single):
    job = resolve(workspace, single, EP).jobs[0]
    part = Component(
        id="agent", kind="sandbox", maximum=Limits(memory_mib=2048, cpu_vcpu=4, disk_mib=10000)
    )
    return job.model_copy(
        update={"staging_mib": 7, "requirements": Requirements(phases={"agent": [part]})}
    )


def test_resident_includes_nested_services_and_is_never_charge(tmp_path, monkeypatch):
    item, group = make_group(tmp_path)
    (group / "cgroup.procs").write_text("121\n")
    child = group / "sub"
    child.mkdir()
    (child / "cgroup.procs").write_text("122\n123\n")
    proc = tmp_path / "proc"
    for pid in ("121", "122", "123"):
        data = proc / pid
        data.mkdir(parents=True)
        (data / "statm").write_text("12 5 2")
    read = counters.resident
    monkeypatch.setattr(counters, "resident", lambda directory: read(directory, proc))
    (group / "io.pressure").write_text("some avg10=99 total=501\nfull avg10=5.1 total=387\n")
    (group / "io.stat").write_text("8:1 rbytes=101 wbytes=200\n8:2 wbytes=70 rbytes=20\n")
    sample = item.sample()
    assert sample["resident_bytes"] == 15 * os.sysconf("SC_PAGE_SIZE")
    assert sample["processes"] == 3 and sample["memory_peak_bytes"] == 200
    assert (sample["io_read_bytes"], sample["io_write_bytes"]) == (121, 270)
    assert (sample["io_full_percent"], sample["io_full_usec"]) == (5.1, 387)
    (proc / "123" / "statm").unlink()
    assert item.sample()["resident_bytes"] is None
    (group / "io.stat").write_text("8:1 broken\n")
    assert item.sample()["io_write_bytes"] is None


def test_vanishing_process_cannot_leave_partial_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(counters, "processes", lambda _: next(calls))
    calls = iter([{12}, {13}])
    (tmp_path / "12").mkdir()
    (tmp_path / "12" / "statm").write_text("44 3 2")
    assert counters.resident(tmp_path, tmp_path) == (None, None)


def test_real_process_sample_distinguishes_disappeared_children():
    handle = psutil.Process()
    row = sampling.processes(handle)
    assert row["resident_bytes"] > 0 and row["processes"] >= 1 and row["cpu_usec"] >= 0

    def gone(recursive):
        raise psutil.NoSuchProcess(1)

    assert (
        sampling.processes(SimpleNamespace(children=gone))["unavailable"] == "process_unavailable"
    )


def test_file_measurement_deduplicates_hardlinks_and_ignores_symlinks(tmp_path):
    native = tmp_path / "native"
    native.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    file = native / "new"
    file.write_bytes(os.urandom(17000))
    os.link(file, scratch / "duplicate")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "foreign").write_bytes(os.urandom(10000))
    (scratch / "linked").symlink_to(elsewhere)
    (scratch / "file").symlink_to(elsewhere / "foreign")
    assert sampling.allocated(native, scratch) == (file.stat().st_blocks * 512, True)
    assert sampling.allocated(native, budget=0) == (0, False)
    assert sampling.allocated(native, maximum=0) == (0, False)
    assert sampling.allocated(scratch / "linked") == (0, False)


def test_docker_query_is_scoped_and_never_uses_image_totals(monkeypatch):
    calls = []

    def inspect(args, *, timeout):
        calls.append(args)
        return f"{C} 9123\n{'b' * 64} 50501"

    monkeypatch.setattr(sampling, "docker", inspect)
    assert sampling.layers([]) == {} and sampling.layers(["one"]) == {} and not calls
    assert sampling.layers([C]) == {C: 9123}
    assert calls[0][-1] == C and "--size" in calls[0] and "SizeRw" in calls[0][-2]
    monkeypatch.setattr(sampling, "docker", lambda *a, **kw: "unavailable")
    assert sampling.layers([C]) == {C: None}


def test_correct_calibration_is_maximum_burst_with_upper_bound_memory(
    native_job, series, workspace
):
    data = summaries(native_job, series, complete=True, disk={C: 3 * MIB})
    (obs,) = data
    assert (obs.peak.memory_mib, obs.resident_mib, obs.peak.disk_mib) == (121, 70, 3)
    assert obs.peak.cpu_vcpu == 2 and obs.interval_seconds == 0.25
    assert obs.sample_count == 10 and obs.swap_mib == 0 and obs.oom_events == 0
    assert set(obs.eligible) == {"memory_mib", "cpu_vcpu"}
    history = {}
    for _ in range(3):
        learn(history, native_job, data, valid=True)
    req = demand(native_job, workspace.resources, history)
    # A sampled layer size is a lower bound. It cannot replace a binding maximum.
    assert req == Amount(memory_mib=158, cpu_vcpu=2.6, disk_mib=10000)
    assert all(v.count == 3 for v in history.values())


@pytest.mark.parametrize(
    "damage",
    [
        "short",
        "late",
        "missing_end",
        "interrupted",
        "clock",
        "duplicate",
        "truncated",
        "start_missing",
    ],
)
def test_sparse_or_partial_readings_cannot_justify_overcommit(native_job, series, damage):
    if damage == "short":
        series[C] = series[C][:2]
    elif damage == "late":
        del series[C][1:8]
    elif damage == "missing_end":
        # The stop was requested early but proof of final coverage is absent.
        series[C] = series[C][:6]
        series[C][0]["closing"] = True
    elif damage == "truncated":
        series[C][-1]["truncated"] = True
    elif damage == "clock":
        series[C][-1]["monotonic_ns"] = 0
    elif damage == "duplicate":
        series["b" * 64] = series[C]
    elif damage == "start_missing":
        series[C][0].pop("started_at")
    obs = summaries(native_job, series, complete=damage != "interrupted")
    assert obs and all(not o.reliable and not o.eligible for o in obs)
    history = {}
    learn(history, native_job, obs, valid=True)
    assert not history


def test_old_native_history_is_not_used_for_new_admission(native_job, workspace, series):
    key = digest([native_job.calibration_key, "agent", "agent", "cpu_vcpu"])
    previous = {key: History(peak=0.1, count=50)}
    assert demand(native_job, workspace.resources, previous).cpu_vcpu == 4
    obs = summaries(native_job, series, complete=True)
    learn(previous, native_job, obs, valid=True)
    assert previous[key].count == 1 and previous[key].peak == 2
    previous[key].count = 3
    assert demand(native_job, workspace.resources, previous).cpu_vcpu == 2.6
    series[C][0].pop("started_at")
    learn(previous, native_job, summaries(native_job, series, complete=True), valid=True)
    assert demand(native_job, workspace.resources, previous).cpu_vcpu == 4


def test_no_cpu_credit_for_one_burst_or_unobserved_throttle(native_job, series):
    for reading in series[C]:
        reading["cpu_usec"] = int(reading["monotonic_ns"] > 1e9) * 7000
    (obs,) = summaries(native_job, series, complete=True)
    assert obs.peak.cpu_vcpu is not None and obs.eligible == ["memory_mib"]
    for reading in series[C]:
        reading["cpu_usec"] = reading["monotonic_ns"] // 1000
        reading["throttled_usec"] = None
    assert summaries(native_job, series, complete=True)[0].eligible == ["memory_mib"]


@pytest.mark.parametrize(
    "field,value,metric",
    [
        ("throttled_usec", 17, "cpu_vcpu"),
        ("nr_throttled", 1, "cpu_vcpu"),
        ("events", {"oom": 2, "oom_kill": 1}, "memory_mib"),
        ("swap_bytes", 10, "memory_mib"),
        ("io_full_percent", 23.5, "disk_mib"),
    ],
)
def test_pressure_resets_only_the_affected_dimension(native_job, series, field, value, metric):
    history = {}
    for kind in ("memory_mib", "cpu_vcpu", "disk_mib"):
        history[digest([native_job.calibration_key, "agent", "agent", kind])] = History(
            interval_basis=True, count=9, peak=0.1
        )
    series[C][-1][field] = value
    (obs,) = summaries(native_job, series, complete=False)
    assert obs.affected() == {metric}
    learn(history, native_job, [obs], valid=False)
    assert digest([native_job.calibration_key, "agent", "agent", metric]) not in history
    assert len(history) == 2
    if metric == "disk_mib":
        policy = PressurePolicy(io_full_percent=None)
        assert not summaries(native_job, series, complete=False, pressure=policy)[0].affected()


def test_shared_agent_and_verifier_are_split_by_native_clock(native_job, series, tmp_path):
    phases = native_job.requirements.phases
    phases["verifier"] = phases["agent"].copy()
    phases["agent"].append(Component(id="agent-network", kind="sidecar"))
    phases["verifier"].append(Component(id="agent-network", kind="sidecar"))
    series["b" * 64] = [
        dict(row(i, "infrastructure/egress", "b" * 64), domain="agent") for i in range(1, 11)
    ]
    assert all(not o.reliable for o in summaries(native_job, series, complete=True))
    write_json(
        tmp_path / "jobs/run/task/result.json",
        {"started_at": at(-1), "finished_at": at(3), "verifier": {"started_at": at(1.5)}},
    )
    split = accounting.Phases.resolve(native_job, tmp_path)
    observed = summaries(native_job, series, phases=split, complete=True)
    assert {(o.phase, o.component) for o in observed} == {
        (phase, component)
        for phase in ("agent", "verifier")
        for component in ("agent", "agent-network")
    }
    for o in observed:
        assert o.peak.cpu_vcpu == (2 if o.phase == "agent" else 1)
        assert o.sample_count == 5 and o.peak.memory_mib == 121
        assert o.resident_mib == (65 if o.phase == "agent" else 70)


def test_worker_credit_cannot_survive_release_or_offset_retry(native_job, workspace):
    worker = workspace.workers["worker-a"]
    first = reservation(worker, "plan", native_job, workspace.resources, {})
    first.assigned_attempt = "attempt-1"
    held = reserved([first])
    measured = Amount(memory_mib=500, cpu_vcpu=0, disk_mib=0)
    live = Sample(used=measured, managed=measured, managed_attempts={"attempt-1": measured})
    before = remaining(worker, workspace.resources, held, live, [first])
    first.assigned_attempt = "attempt-2"
    assert (
        remaining(worker, workspace.resources, held, live, [first]).memory_mib
        == before.memory_mib - 500
    )


@pytest.mark.parametrize(
    "bad",
    ["no_proof", "restarted", "other", "wrong_role", "start", "delay", "early", "invalid_date"],
)
def test_failed_stop_or_early_request_never_proves_end(native_job, series, bad):
    states = terminal(series)
    item = states[C]
    for reading in series[C]:
        reading["closing"] = True
    if bad == "no_proof":
        states = {}
    elif bad == "restarted":
        item["restarts"] = 1
    elif bad == "other":
        item["id"] = "c" * 64
    elif bad == "wrong_role":
        item["role"] = "infrastructure/egress"
    elif bad == "start":
        item["started_at"] = at(-1)
    elif bad == "delay":
        item["finished_at"] = at(4)
    elif bad == "early":
        item["finished_at"] = at(2.3)
    elif bad == "invalid_date":
        item["finished_at"] = "unknown"
    (o,) = accounting.summaries(native_job, series, complete=True, stopped=states)
    assert not o.reliable and o.coverage == "unconfirmed_end"


@pytest.mark.parametrize("edge", [1.5, 1.49])
def test_overlap_at_verification_never_loses_cpu_peak(
    native_job, workspace, series, tmp_path, edge
):
    parts = native_job.requirements.phases["agent"]
    parts.append(
        Component(
            id="agent-helper",
            kind="sidecar",
            maximum=Limits(cpu_vcpu=4, memory_mib=512, disk_mib=500),
        )
    )
    native_job.requirements.phases["verifier"] = parts.copy()
    series["b" * 64] = [row(i, "agent/helper", "b" * 64) for i in range(1, 11)]
    for cid, readings in series.items():
        advance = 0.005 if cid == C else 0
        for num, r in enumerate(readings, 1):
            t = num * 0.25 - advance
            r["timestamp"] = at(t)
            r["monotonic_ns"] = int(t * 1e9)
            r["cpu_usec"] = round(t * 10000) + (497500 if num >= 6 else 0)
    where = accounting.Phases("agent", accounting.stamp(at(edge)))
    data = summaries(native_job, series, complete=True, phases=where)
    assert len(data) == 4
    expected = [2, 2] if edge < 1.5 else [2, 0.01]
    for obs in data:
        assert obs.peak.cpu_vcpu == pytest.approx(expected[int(obs.phase == "verifier")])
        assert "cpu_vcpu" in obs.eligible
    history = {}
    for _ in range(3):
        learn(history, native_job, data, valid=True)
    assert demand(native_job, workspace.resources, history).cpu_vcpu >= 5.2
    stored = list(accounting.report(tmp_path, series, where))
    peaks = [r for r in stored if r.phase == "agent" and r.record_kind == "phase_peak"]
    assert len(peaks) == 2 and all(r.cpu_vcpu == pytest.approx(2) for r in peaks)
    end = next(r for r in stored if r.sampled_at == at(1.5))
    assert end.phase == "verifier" and end.cpu_phase == "agent"
    assert end.cpu_also_in == ("verifier" if edge < 1.5 else None)


def test_missing_entire_component_invalidates_earlier_reductions(native_job, workspace, series):
    history = {}
    for _ in range(3):
        learn(history, native_job, summaries(native_job, series, complete=True), valid=True)
    assert demand(native_job, workspace.resources, history).memory_mib == 158
    learn(history, native_job, [], valid=True)
    assert not history and demand(native_job, workspace.resources, history).memory_mib == 2048
    key = digest([native_job.calibration_key, "agent", "agent", "memory_mib"])
    history[key] = History(review_id="still-needs-review")
    learn(history, native_job, [], valid=True)
    assert history[key].review_id == "still-needs-review"


def test_cpu_credit_uses_inside_interval_and_matching_live_process_only(monkeypatch):
    readings = iter(
        [
            {"pid:A": 10000, "pid:B": 100000, "group:C": 100000},
            {"pid:A": 50000, "pid:D": 5000000, "group:C": 150000},
        ]
    )
    meter = SimpleNamespace(counters=lambda: next(readings))
    calls = []

    def host(*, interval):
        calls.append(interval)
        return 50 if len(calls) == 2 else 0

    monkeypatch.setattr(sampling.psutil, "cpu_percent", host)
    monkeypatch.setattr(sampling.os, "sysconf", lambda name: 100)
    time = iter([0, 100000000])
    monkeypatch.setattr(sampling.time, "monotonic_ns", lambda: next(time))
    monkeypatch.setattr(sampling.time, "sleep", lambda _: None)
    load, credits = sampling.attributed_cpu({"a": meter})
    assert calls == [None, None] and load == 0.5
    assert credits == {"a": 0.7}


def test_cpu_credit_vanishes_on_completion_or_counter_reset(monkeypatch):
    live = SimpleNamespace(counters=lambda: next(readings))
    readings = iter([{"group:busy": 500000}, {"group:busy": 10}])
    meters = {"unchanged": live, "replaced": SimpleNamespace(counters=lambda: {"group:x": 0})}

    def finish(_):
        meters["replaced"] = SimpleNamespace(counters=lambda: {"group:x": 1e9})

    clock = iter([0, 100000000])
    monkeypatch.setattr(sampling.time, "monotonic_ns", lambda: next(clock))
    monkeypatch.setattr(sampling.time, "sleep", finish)
    _, record = sampling.attributed_cpu(meters)
    assert record == {"unchanged": 0}


@pytest.mark.parametrize("damage", ["impossible", "reset", "missing_event", "missing_throttle"])
def test_missing_or_incoherent_counters_only_erase_affected_evidence(native_job, series, damage):
    if damage == "impossible":
        series[C][2]["memory_bytes"] = 900 * MIB
    elif damage == "reset":
        series[C][2]["memory_peak_bytes"] = 600 * MIB
    elif damage == "missing_event":
        series[C][2]["events"] = {}
        assert accounting.oom(series[C][2]) is None
    else:
        series[C][2]["nr_throttled"] = None
    (sample,) = summaries(native_job, series, complete=True)
    if damage == "missing_throttle":
        assert sample.eligible == ["memory_mib"]
    else:
        assert sample.eligible == ["cpu_vcpu"] and sample.coverage == "inconsistent_memory_counter"
    if damage == "impossible":
        assert sample.peak.memory_mib == 900


def test_separate_verifier_starts_before_logical_transition(
    native_job, workspace, series, tmp_path
):
    agent = native_job.requirements.phases["agent"][0]
    native_job.requirements.phases["verifier"] = [
        agent,
        agent.model_copy(update={"id": "verifier"}),
    ]
    series["b" * 64] = [row(i, "verifier/main", "b" * 64) for i in range(1, 11)]
    phases = accounting.Phases("agent", accounting.stamp(at(1.25)))
    data = summaries(native_job, series, complete=True, phases=phases)
    assert len(data) == 3 and all(sample.peak.cpu_vcpu == 2 for sample in data)
    evidence = [
        r
        for r in accounting.report(tmp_path, series, phases)
        if r.record_kind == "phase_peak" and r.phase == "verifier"
    ]
    assert len(evidence) == 2 and all(r.cpu_vcpu == 2 for r in evidence)
    history = {}
    for _ in range(3):
        learn(history, native_job, data, valid=True)
    assert demand(native_job, workspace.resources, history).cpu_vcpu == 5.2


def test_late_oom_identifies_only_verifier_helper(native_job):
    from llm_analysis.bench import telemetry

    parts = native_job.requirements.phases["agent"]
    parts.append(Component(id="agent-network", kind="sidecar"))
    native_job.requirements.phases["verifier"] = [
        *parts,
        Component(id="verifier-network", kind="sidecar"),
    ]
    role = "infrastructure/egress"
    logs = {domain: [dict(row(1, role, domain), domain=domain)] for domain in ("agent", "verifier")}
    state = [{"id": "verifier", "role": role, "oom": True}]
    (affected,) = telemetry.impairments(native_job, state, [], logs)
    assert (
        affected.component == "verifier-network"
        and affected.phase == "verifier"
        and affected.oom_events == 1
    )
    blocked = [{"affected": role, "container": "verifier", "domain": "verifier"}]
    (affected,) = telemetry.impairments(native_job, [], blocked)
    assert affected.component == "verifier-network" and affected.affected() == {
        "memory_mib",
        "cpu_vcpu",
    }
    # A legacy, unattributed event must fall back conservatively.
    assert len(telemetry.impairments(native_job, state, [])) == 3


def test_partial_disk_and_missing_counter_are_never_complete_peaks(tmp_path):
    for i in range(2):
        sampling.record(
            tmp_path,
            "occupancy",
            dict(timestamp=at(i), scan_complete=i == 0, allocated_bytes=0, layers={C: None}),
        )
    peaks = list(accounting.report(tmp_path, {}, accounting.Phases("execution")))
    assert len(peaks) == 6
    assert {p.source: p.disk_mib for p in peaks if p.record_kind == "phase_peak"} == {
        "trial_files": 0,
        "writable_layer": None,
    }
    assert all(p.coverage == "partial" for p in peaks if p.record_kind == "phase_peak")


def test_torn_first_reading_has_no_claim_of_enforcement(tmp_path):
    from llm_analysis.bench import telemetry

    folder = tmp_path / "containers"
    folder.mkdir()
    path = folder / (C + ".jsonl")
    path.write_bytes(b'{"io_f')
    assert not telemetry.containers(tmp_path)
    (gap,) = accounting.report(tmp_path, {}, accounting.Phases("agent"))
    assert gap.record_kind == "gap" and gap.instance == C and gap.coverage == "interrupted_journal"
    path.write_bytes(b"")
    sampling.record(folder, C, row(1))
    with path.open("ab") as stream:
        stream.write(b'{"ioc')
    series = telemetry.containers(tmp_path)
    assert next(iter(series[C]))["truncated"]
    assert next(iter(series[C]))["truncated"]
    with path.open("wb") as stream:
        stream.write(b'{"role":"agent/main","container":"wrong"}\n')
    from llm_analysis.files import IntegrityError

    with pytest.raises(IntegrityError, match="identity"):
        telemetry.containers(tmp_path)


def test_current_file_overlap_requires_private_allocations_on_worker_filesystem(tmp_path):
    from pathlib import Path
    from unittest.mock import patch

    scope = tmp_path / "private"
    scope.mkdir()
    file = scope / "trial"
    file.write_bytes(os.urandom(2 * MIB))
    shared = tmp_path / "dataset"
    shared.write_bytes(os.urandom(3 * MIB))
    os.link(shared, scope / "hardlink")
    (scope / "softlink").symlink_to(shared)
    meter = sampling.Meter(42, 1, None, (scope,))
    expected = file.stat().st_blocks * 512 // MIB
    assert sampling.live_disk(tmp_path, {"id": meter}) == {"id": expected}
    assert sampling.allocated(scope, private_device=scope.stat().st_dev + 1) == (0, True)
    with patch.object(sampling, "allocated", return_value=(5 * MIB, False)):
        assert sampling.live_disk(tmp_path, {"id": meter}) == {}

    def released(*paths: Path, **kwargs):
        meters.clear()
        return 5 * MIB, True

    meters = {"id": meter}
    with patch.object(sampling, "allocated", side_effect=released):
        assert sampling.live_disk(tmp_path, meters) == {}


@pytest.mark.parametrize(
    "corrupt", [b"garbage", b"\x1f\x8b", b"\x1f\x8b\x08\x00" + bytes(6) + b"\xff" * 12]
)
def test_corrupt_sample_log_is_an_integrity_error(tmp_path, corrupt):
    from llm_analysis import resource_log
    from llm_analysis.files import IntegrityError

    (tmp_path / resource_log.FILE).write_bytes(corrupt)
    with pytest.raises(IntegrityError):
        list(resource_log.records(tmp_path))


@pytest.mark.parametrize("kind", ["disk_mib", "memory_mib"])
@pytest.mark.parametrize("order", ["growing", "releasing"])
def test_writes_during_trial_scan_cannot_borrow_host_headroom(
    native_job, workspace, tmp_path, monkeypatch, kind, order
):
    import time

    from llm_analysis.bench import qualification
    from llm_analysis.resources import headroom, worker_blocker, zero

    worker = workspace.workers["worker-a"].model_copy(deep=True)
    worker.capacity.cpu_vcpu = 20
    worker.capacity.memory_mib = 65536
    worker.capacity.disk_mib = 32768
    one = reservation(worker, "p1", native_job, workspace.resources, {})
    one.assigned_attempt = "a"
    two = reservation(worker, "p2", native_job, workspace.resources, {})
    host = (
        getattr(worker.capacity, kind)
        - getattr(headroom(workspace.resources, worker), kind)
        - 2 * getattr(one.incremental, kind)
        + 4
    )
    runtime = qualification.Qualification(workspace, tmp_path)
    runtime.meters = {"a": sampling.Meter(42, 1, None, (tmp_path,))}
    runtime.measured = {"a": (time.monotonic(), zero().model_copy(update={kind: 8}))}
    readings = iter([host, host + 8] if order == "growing" else [host + 8, host])

    def sample(w):
        return Sample(used=zero().model_copy(update={kind: next(readings)}))

    runtime.local = sample
    monkeypatch.setattr(sampling, "live_disk", lambda *a: {"a": 8 if kind == "disk_mib" else 0})
    monkeypatch.setattr(
        sampling.Meter, "private_memory", lambda _: 8 if kind == "memory_mib" else 0
    )
    observation = runtime.sample(worker)
    assert getattr(observation.used, kind) == host + 8
    assert getattr(observation.managed, kind) == 8
    assert worker_blocker(worker, workspace.resources, [one], two, observation) == kind
    # Four fewer MiB of external demand exactly meet the safety margin.
    budget = getattr(one.incremental, kind)
    sample = observation.model_copy(deep=True)
    setattr(sample.used, kind, host + 4)
    assert (
        getattr(remaining(worker, workspace.resources, reserved([one]), sample, [one]), kind)
        == budget
    )
    assert worker_blocker(worker, workspace.resources, [one], two, sample) is None


def test_delay_in_host_cpu_call_cannot_overcredit_managed_job(monkeypatch):
    stamp = [0]
    ticks = iter([{"group:busy": 0}, {"group:busy": 100000}])

    def host(*, interval):
        if stamp[0]:
            stamp[0] += 200000000
        return 200 / 3

    monkeypatch.setattr(sampling.time, "monotonic_ns", lambda: stamp[0])
    monkeypatch.setattr(
        sampling.time, "sleep", lambda s: stamp.__setitem__(0, stamp[0] + round(s * 1e9))
    )
    monkeypatch.setattr(sampling.psutil, "cpu_percent", host)
    busy, applied = sampling.attributed_cpu({"a": SimpleNamespace(counters=lambda: next(ticks))})
    assert busy == pytest.approx(2 / 3) and applied["a"] == pytest.approx(1 / 3)


def test_torn_long_sample_is_bounded_and_distinct_from_invalid_line(tmp_path):
    from llm_analysis.bench import telemetry
    from llm_analysis.files import IntegrityError

    folder = tmp_path / "containers"
    folder.mkdir()
    sampling.record(folder, C, row(1))
    path = folder / (C + ".jsonl")
    with path.open("ab") as stream:
        stream.write(b"A" * (1 << 20))
    assert next(iter(telemetry.containers(tmp_path)[C]))["truncated"]
    with path.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(IntegrityError, match="Oversized"):
        telemetry.containers(tmp_path)


@pytest.mark.parametrize("event", ["removed", "replaced", "modified", "stable"])
def test_track_the_same_private_files_across_a_host_read(tmp_path, event):
    contents = os.urandom(2 * MIB)
    path = tmp_path / "temporary"
    path.write_bytes(contents)
    meter = sampling.Meter(42, 1, None, (tmp_path,))
    meters = {"id": meter}
    before = sampling.private_files(tmp_path, meters)
    if event == "removed":
        path.unlink()
    elif event == "replaced":
        other = tmp_path / "other"
        other.write_bytes(contents)
        other.replace(path)
    elif event == "modified":
        path.write_bytes(contents + b"more")
    assert sampling.live_disk(tmp_path, meters, before) == {
        "id": path.stat().st_blocks * 512 // MIB if event == "stable" else 0
    }


def test_transient_private_write_invisible_to_host_cannot_credit_other_users(
    tmp_path, workspace, monkeypatch
):
    import time

    from llm_analysis.bench import qualification
    from llm_analysis.resources import zero

    worker = workspace.workers["worker-a"]
    runtime = qualification.Qualification(workspace, tmp_path)
    runtime.meters = {"id": sampling.Meter(42, 1, None, (tmp_path,))}
    runtime.measured = {"id": (time.monotonic(), zero())}
    path = tmp_path / "short-lived"

    def free(_):
        assert not path.exists()
        if not created:
            path.write_bytes(os.urandom(MIB))
            created.append(True)
        return Sample(used=zero().model_copy(update={"disk_mib": 2048}))

    def short_lived(_):
        path.unlink(missing_ok=True)
        return 0

    created = []
    runtime.local = free
    monkeypatch.setattr(sampling.Meter, "private_memory", short_lived)
    sample = runtime.sample(worker)
    assert sample.managed.disk_mib == 0 and sample.used.disk_mib == 2048
