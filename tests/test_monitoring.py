"""Monitoring tests use only in-process and loopback transports."""

import asyncio
import json
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from conftest import EP, OUTAGE, ZERO

from llm_analysis.cli import _show_status
from llm_analysis.config import Monitoring
from llm_analysis.estimates import Timing, throughput
from llm_analysis.files import now
from llm_analysis.monitoring import Activity, Monitors, Poller, Reading, instant, project
from llm_analysis.resources import Sample, zero
from llm_analysis.status import status
from llm_analysis.transport import Connection

DATE = datetime(2026, 1, 1, tzinfo=UTC)


def stamp(add=0):
    return (DATE + timedelta(seconds=add)).isoformat(timespec="microseconds").replace("+00:00", "Z")


def poller(**kwargs):
    return Poller(
        Monitoring(adapter="json-v1", url="https://monitor.example.invalid/current", **kwargs)
    )


async def once(p, handler):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await p.once(client)


def test_authenticated_readonly_metrics_and_freshness(monkeypatch):
    monkeypatch.setattr("llm_analysis.monitoring.now", lambda: stamp(8))
    p = poller(api_key="private-value", poll_seconds=2, stale_after_seconds=10)
    calls = []

    def read(request):
        calls.append((request.method, request.url.path, request.headers["Authorization"]))
        return httpx.Response(
            200,
            json={
                "schema_version": 1,
                "sampled_at": stamp(3),
                "active_requests": 0,
                "output_tokens_per_second": 0,
                "window_seconds": 1.5,
                "context_tokens": 0,
                "context_capacity_tokens": 4096,
            },
        )

    asyncio.run(once(p, read))
    assert calls == [("GET", "/current", "Bearer private-value")]
    fresh = p.report(stamp(12))
    assert fresh["scope"] == "endpoint" and not fresh["unavailable"]
    assert fresh["sampled_at"] == stamp(3) and fresh["window_seconds"] == 1.5
    assert {fresh[k] for k in fresh["units"]} == {0}
    assert "private-value" not in repr(p) + json.dumps(fresh)
    assert "monitor.example.invalid" not in json.dumps(fresh)
    stale = p.report(stamp(13))
    assert stale["sampled_at"] == stamp(3)
    assert all(stale[k] is None and stale["unavailable"][k] == "stale" for k in stale["units"])


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        ({"context_tokens": 4}, "unknown_capacity"),
        ({"context_tokens": 5, "context_capacity_tokens": 4}, "inconsistent_capacity"),
        ({}, "unsupported"),
    ],
)
def test_no_speculative_capacity(data, reason):
    report = project(Reading(sampled_at=stamp(), output_tokens_per_second=0, **data), "json-v1")
    assert report["output_tokens_per_second"] is None
    assert report["context_utilization_fraction"] is None
    assert report["unavailable"]["context_utilization_fraction"] == reason
    assert report["unavailable"]["output_tokens_per_second"] == "missing_window"


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ({"sampled_at": stamp()}, "invalid_response"),
        ({"schema_version": 1, "sampled_at": "today"}, "invalid_response"),
        ({"schema_version": 1, "sampled_at": "2020-01-01T04:05:06"}, "invalid_response"),
        ({"schema_version": 1, "sampled_at": stamp(11)}, "future_sample"),
        ({"schema_version": 1, "sampled_at": stamp(), "active_requests": True}, "invalid_response"),
        ({"schema_version": 1, "sampled_at": stamp(), "context_tokens": -1}, "invalid_response"),
        ({"schema_version": 1, "sampled_at": stamp(), "url": "private-value"}, "invalid_response"),
        (
            {"schema_version": 1, "sampled_at": stamp(), "output_tokens_per_second": -1},
            "invalid_response",
        ),
        ({"schema_version": 1, "sampled_at": stamp(), "window_seconds": 0}, "invalid_response"),
        ("x" * 65540, "response_too_large"),
        (None, "invalid_response"),
    ],
)
def test_unsupported_reading_returns_reasons(body, error, monkeypatch):
    monkeypatch.setattr("llm_analysis.monitoring.now", lambda: stamp(10))
    p = poller()
    asyncio.run(once(p, lambda _: httpx.Response(200, content=json.dumps(body).encode())))
    report = p.report(stamp(12))
    assert report["active_requests"] is None and report["unavailable"]["active_requests"] == error
    assert "private-value" not in str(report)


def test_failed_poll_preserves_fresh_sample_only(monkeypatch):
    monkeypatch.setattr("llm_analysis.monitoring.now", lambda: stamp(10))
    p = poller()
    calls = []

    def read(r):
        calls.append(r)
        if len(calls) == 1:
            return httpx.Response(
                200, json={"schema_version": 1, "sampled_at": stamp(3), "active_requests": 1}
            )
        if len(calls) == 2:
            return httpx.Response(
                200, json={"schema_version": 1, "sampled_at": stamp(1), "active_requests": 99}
            )
        if len(calls) == 3:
            return httpx.Response(307, headers={"Location": "https://another.invalid"})
        raise RuntimeError("private-value")

    for reason in (None, "out_of_order", "http_error", "unavailable"):
        asyncio.run(once(p, read))
        report = p.report(stamp(10))
        assert report["last_poll_error"] == reason and report["active_requests"] == 1
    assert len(calls) == 4
    assert p.report(stamp(45))["active_requests"] is None
    assert "private-value" not in str(report)


def test_unsupported_or_missing_credentials_never_issue_network_calls(monkeypatch):
    monkeypatch.delenv("MISSING_KEY", raising=False)
    p = poller(credential_env="MISSING_KEY")
    calls = []
    asyncio.run(once(p, calls.append))
    assert p.error == "missing_credential"
    p.config.adapter = "private"
    asyncio.run(once(p, calls.append))
    assert p.error == "unsupported_adapter" and not calls


def test_sampling_cancels_pending_read_and_stays_off_in_fixture(workspace, monkeypatch):
    monkeypatch.setenv("EXAMPLE_METRICS_KEY", "demo")

    async def run(offline):
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def sample(r):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        monitors = Monitors(workspace.endpoints, offline)
        async with monitors.sampling(httpx.MockTransport(sample)):
            if offline:
                await asyncio.sleep(0)
                assert not started.is_set()
                assert (
                    monitors.report(EP, now())["unavailable"]["active_requests"]
                    == "offline_fixture"
                )
            else:
                await asyncio.wait_for(started.wait(), timeout=2)
        assert stopped.is_set() != offline
        assert (
            monitors.report("demo-basic", now())["unavailable"]["active_requests"]
            == "not_configured"
        )

    for flag in (True, False):
        asyncio.run(run(flag))


def test_client_tracks_observed_streams(engine, single, monkeypatch):
    monkeypatch.setenv("EXAMPLE_API_KEY", "test-key")
    with engine.ownership():
        pid = engine.submit(single, EP)
        w = engine.issue()

        async def run():
            ready = asyncio.Event()
            finish = asyncio.Event()

            async def handle(req):
                if w.activity.pending == 2:
                    ready.set()
                await finish.wait()
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"text": "", "finish_reason": "stop"}],
                        "usage": {"completion_tokens": 0},
                    },
                )

            client = Connection(
                w.profile, 60, transport=httpx.MockTransport(handle), activity=w.activity
            )
            try:
                task = asyncio.create_task(
                    client.batch([b"{}"] * 2, ["completions"] * 2, trace=False)
                )
                await asyncio.wait_for(ready.wait(), timeout=2)
                info = status(engine, pid)
                assert info["jobs"]["running"] == 1 and info["telemetry"]["active_requests"] is None
                job = info["active_jobs"][0]
                assert job["client"]["scope"] == "attempt" and job["client"]["active_requests"] == 2
                assert job["phase"] == "inference" and job["request_timeout_seconds"] == 60
                assert job["stall_confirmed"] is None
                finish.set()
                await task
                client_status = status(engine, w.job.id)["client"]
                assert (
                    client_status["active_requests"] == 0
                    and client_status["completed_requests"] == 2
                )
                assert client_status["output_tokens_per_second"] == 0
            finally:
                await client.close()

        asyncio.run(run())


def test_no_rate_for_incomplete_calls():
    activity = Activity()
    for tokens in [None, 6]:
        activity.start(None)
        activity.end(tokens)
    assert (
        activity.report()["client"]["unavailable"]["output_tokens_per_second"] == "incomplete_usage"
    )


def test_resources_do_not_resample_or_invent_zeros(engine, single):
    calls = []

    def sample(worker):
        calls.append(worker.id)
        return Sample(used=zero(), measured=zero().model_copy(update={"memory_mib": 1024}))

    engine.usage = sample
    with engine.ownership():
        assert status(engine)["workers"][0]["memory_mib"]["used"] is None
        pid = engine.submit(single, EP)
        work = engine.issue()
        before = len(calls)
        for key in (None, pid, work.job.id):
            info = status(engine, key)["workers"][0]["memory_mib"]
            assert info["used"] == 1024 and info["charged"] == 0
            assert info["available"] == info["capacity"] - info["reserved"] - info["headroom"]
        assert len(calls) == before


def test_evidence_phase_retries_and_history(engine, single, capsys):
    with engine.ownership():
        pid = engine.submit(single, EP)
        first = engine.issue()
        engine.finish(first.active, OUTAGE)
        second = engine.issue()
        second.activity.mark("verifier", "container")
        log = second.native / "application.log"
        log.write_text("output not for status")
        info = status(engine, pid)
        active = info["active_jobs"][0]
        assert info["remaining"] == 1 and info["retries"] == 1
        assert active["attempt"] == 2 and active["phase"] == "verifier"
        assert active["history"][0]["id"] == first.active.id and active["log"] == str(log)
        assert "output not for status" not in str(info)
        assert info["incidents"][0]["status"] == "open"
        _show_status(info)
        output = capsys.readouterr().out
        assert "verifier" in output and "1 retries" in output and str(log) in output
        engine.finish(second.active, ZERO)
        archived = status(engine, pid)
        assert archived["jobs"]["completed"] == 1 and archived["remaining"] == 0
        assert archived["incidents"][0]["status"] == "resolved"
        item = status(engine, second.job.id)
        assert item["worker"] == second.worker.id and item["elapsed_seconds"] >= 0
        assert Path(item["log"]).is_file() and Path(item["evidence"]).is_dir()
        reused = engine.submit(single, EP)
        ref = status(engine, reused)["items"][0]
        assert ref["phase"] == "reused" and ref["evidence"] == item["evidence"]


def test_insufficient_paused_and_blocked_eta(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.usage = lambda _: Sample(used=zero(), stale=True)
        assert not engine.issue()
        assert status(engine, pid)["eta"]["reason"] == "blocked"
        overview = status(engine)["plans"][0]
        assert "telemetry_stale" in overview["blockers"][0]["reason"]
        engine.control("pause", pid)
        assert status(engine, pid)["eta"]["reason"] == "paused"
        engine.control("resume", pid)
        engine.usage = lambda _: Sample(used=zero())
        engine.issue()
        assert status(engine, pid)["eta"]["reason"] == "insufficient_history"


def test_actual_durations_after_restart_same_identity(engine, single, monkeypatch):
    clock = [0]
    for module in ("state", "status", "scheduler"):
        monkeypatch.setattr("llm_analysis." + module + ".now", lambda: stamp(clock[0]))
    with engine.ownership():
        for seconds in (11, 16):
            engine.submit(single, EP, rerun=True)
            work = engine.issue()
            clock[0] += seconds
            engine.finish(work.active, ZERO)
        engine.submit(single, EP)  # reuse creates no new observation
    with engine.ownership():
        engine.workspace.profile(EP).endpoint.base_url = "https://other.invalid"
        pid = engine.submit(single, EP, rerun=True)
        engine.issue()
        clock[0] += 4
        eta = status(engine, pid)["eta"]
        assert eta["samples"] == 2 and eta["remaining_seconds_range"] == [7, 12]
        clock[0] += 13
        assert status(engine, pid)["eta"]["reason"] == "past_observed_range"
        engine.control("cancel", pid, immediate=True)
        engine.finish(engine.running[0], ZERO)
        engine.workspace.profile(EP).deployment.engine_version = "changed"
        pid = engine.submit(single, EP, rerun=True)
        engine.issue()
        assert status(engine, pid)["eta"]["reason"] == "insufficient_history"


def test_live_throughput_and_observed_concurrency(engine, single, monkeypatch):
    clock = [0]
    for module in ("state", "status", "scheduler"):
        monkeypatch.setattr("llm_analysis." + module + ".now", lambda: stamp(clock[0]))
    single.entries[0].repetitions = 4
    single.entries[0].parallelism = 1
    with engine.ownership():
        pid = engine.submit(single, EP, rerun=True)
        for seconds in (10, 12):
            work = engine.issue()
            clock[0] += seconds
            engine.finish(work.active, ZERO)
        engine.issue()
        assert not engine.issue()
        info = status(engine, pid)
        assert info["jobs"]["blocked"] == 1 and info["remaining"] == 2
        eta = info["eta"]
        assert eta["observed_concurrent_jobs"] == 1 and eta[
            "jobs_per_busy_second"
        ] == pytest.approx(2 / 22)
        assert eta["remaining_seconds_range"][1] >= 24 and eta["current_plan_samples"] == 2


def test_union_of_busy_intervals():
    assert throughput([]) is None
    assert throughput(
        [Timing("p", 0, 10), Timing("p", 1, 2), Timing("p", 8, 15), Timing("p", 20, 25)]
    ) == pytest.approx(4 / 20)
    assert instant(stamp(60)) == DATE + timedelta(minutes=1)


def test_loopback_service_fresh_then_bad_telemetry(workspace, tmp_path, single):
    from dataclasses import replace

    from llm_analysis.execution import simulated_usage
    from llm_analysis.scheduler import Scheduler
    from llm_analysis.service import Request, SchedulerService, request

    async def run():
        observed = []
        waiting = asyncio.Event()

        async def provider(reader, writer):
            observed.append(await reader.readuntil(b"\r\n\r\n"))
            payload = {
                "schema_version": 1,
                "sampled_at": now(),
                "active_requests": 1,
                "output_tokens_per_second": 0,
                "window_seconds": 3.0,
            }
            data = json.dumps(payload).encode() if len(observed) == 1 else b"key-value-withheld"
            writer.write(
                b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: "
                + str(len(data)).encode()
                + b"\r\n\r\n"
                + data
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async def execute(work):
            await waiting.wait()
            return ZERO

        async def until(predicate):
            async with asyncio.timeout(9):
                while True:
                    data = await request(tmp_path, Request(action="status", target=pid))
                    if predicate(data):
                        return data
                    await asyncio.sleep(0.02)

        async with await asyncio.start_server(provider, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            profile = workspace.profile(EP)
            profile.monitoring = Monitoring(
                adapter="json-v1",
                url=f"http://127.0.0.1:{port}/read",
                api_key="key-value-withheld",
                poll_seconds=1,
                stale_after_seconds=2,
            )
            sched = Scheduler(
                replace(workspace, fixtures=None),
                tmp_path,
                simulated_usage,
                executor="test-loopback",
            )
            service = SchedulerService(sched, execute)
            ready = asyncio.Event()
            pending = asyncio.create_task(service.serve(ready=ready))
            try:
                await asyncio.wait_for(ready.wait(), timeout=3)
                pid = (await request(tmp_path, Request(action="submit", plan=single, endpoint=EP)))[
                    "plan_id"
                ]
                info = await until(lambda d: d["telemetry"]["active_requests"] == 1)
                assert (
                    info["jobs"]["running"] == 1
                    and info["telemetry"]["output_tokens_per_second"] == 0
                )
                info = await until(
                    lambda d: d["telemetry"]["unavailable"].get("active_requests") == "stale"
                )
                assert info["jobs"]["running"] == 1 and not info["incidents"]
                assert all(
                    req.startswith(b"GET /read ") and b"Bearer key-value-withheld" in req
                    for req in observed
                )
                assert "key-value-withheld" not in repr(info)
                waiting.set()
                done = await until(lambda d: d["state"] == "completed")
                assert not done["incidents"] and not done["retries"]
                assert all(
                    b"key-value-withheld" not in p.read_bytes()
                    for p in (tmp_path / "archive").rglob("*")
                    if p.is_file()
                )
            finally:
                waiting.set()
                service.stop()
                await pending

    asyncio.run(run())


def test_parallel_eta_uses_actual_overlap_across_restart(engine, single, monkeypatch):
    from llm_analysis.config import Point

    engine.workspace.profile(EP).operating_points = [Point(parallelism=2, context=16384)]
    clock = [0]
    for module in ("state", "status", "scheduler"):
        monkeypatch.setattr("llm_analysis." + module + ".now", lambda: stamp(clock[0]))
    single.entries[0].repetitions = 6
    single.entries[0].parallelism = 2
    with engine.ownership():
        pid = engine.submit(single, EP, rerun=True)
        for seconds in (10, 12):
            pair = [engine.issue(), engine.issue()]
            clock[0] += seconds
            for w in pair:
                engine.finish(w.active, ZERO)
    with engine.ownership():
        first = engine.issue()
        assert status(engine, pid)["eta"]["reason"] == "insufficient_history"
        second = engine.issue()
        info = status(engine, pid)["eta"]
        assert info["jobs_per_busy_second"] == pytest.approx(4 / 22)
        assert info["remaining_seconds_range"] == [10, 12] and info["samples"] == 4
        clock[0] += 11
        for work in (first, second):
            engine.finish(work.active, ZERO)
        single.entries[0].parallelism = 1
        alone = engine.submit(single, EP, rerun=True)
        engine.issue()
        assert status(engine, alone)["eta"]["reason"] == "insufficient_history"


def test_failed_attempt_affects_overlap_but_never_adds_timing_sample():
    from llm_analysis.estimates import Durations

    durations = Durations()
    durations.live["p"] = {
        "a": Timing("p", 0, 10, 1, "a"),
        "b": Timing("p", 6, 10, 1, None),
        "c": Timing("p", 11, 20, 1, "c"),
        "d": Timing("p", 12, 20, 1, None),
    }
    durations.close("p")
    assert set(durations.samples) == {("c", 2)}


def test_permanent_blocker_and_transient_wait(engine, single):
    from llm_analysis.execution import Outcome
    from llm_analysis.resources import Observation

    single.entries[0].repetitions = 2
    single.entries[0].parallelism = 1
    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        assert not engine.issue()
        plan = status(engine, pid)
        assert not plan["action_required"] and plan["items"][-1]["state"] == "blocked"
        engine.finish(
            work.active,
            Outcome(
                ZERO.result, [Observation(phase="execution", component="request", oom_events=1)]
            ),
        )
        assert not engine.issue()
        plan = status(engine, pid)
        job = status(engine, plan["items"][-1]["job_id"])
        assert "review_required" in job["blocker"]
        assert job["state"] == "blocked" and job["scheduler_state"] == "pending"
        assert (
            job["action_required"]
            and plan["action_required"]
            and plan["blockers"][0]["action_required"]
        )


def test_job_incident_progress_and_archived_zero(engine, single, capsys):
    from llm_analysis.execution import Outcome

    with engine.ownership():
        engine.submit(single, EP)
        work = engine.issue()
        engine.finish(
            work.active, Outcome(OUTAGE.result.model_copy(update={"reason": "connection_lost"}))
        )
        corrected = engine.issue()
        detail = status(engine, work.job.id)
        assert detail["history"][0]["grade_validity"] == "ungraded"
        assert detail["history"][0]["action"] == "retry"
        assert detail["incidents"][0]["status"] == "open"
        engine.finish(corrected.active, ZERO)
        archived = status(engine, work.job.id)
        assert archived["history"][1]["grade_validity"] == "valid"
        assert archived["incidents"][0]["resolution_attempt_id"] == corrected.active.id
        _show_status(archived)
        output = capsys.readouterr().out
        assert all(
            w in output
            for w in ["connection_lost", "ungraded", "retry", "resolved", "successful_run"]
        )


def test_native_clock_projection(workspace):
    from types import SimpleNamespace

    from llm_analysis.planning import observed_timeouts

    name = "example-text"
    key = "short-answer"
    unit = SimpleNamespace(native={"protocol": {"episode_seconds": 3600, "request_seconds": 60}})
    manifest = SimpleNamespace(recipe=SimpleNamespace(harbor=None), units={key: unit})
    workspace.prepared[name] = (SimpleNamespace(manifest=manifest), Path("."))
    assert observed_timeouts(workspace, name, key) == {"episode": 3600, "request": 60}
    unit.native = {
        "settings": {"timeout": 63},
        "sandbox": {"per_environment_seconds": 1800},
        "definition": {"review_timeout": 3660},
    }
    assert observed_timeouts(workspace, name, key) == {
        "request": 63,
        "review": 3660,
        "per_environment": 1800,
    }
    manifest.recipe.harbor = True
    manifest.configuration = {
        "resolved": {
            "agents": [{"max_timeout_sec": 90}],
            "verifier": {"override_timeout_sec": 40},
            "timeout_multiplier": 2,
            "verifier_timeout_multiplier": 0.5,
        }
    }
    unit.native = {
        "agent": {"timeout_sec": 100},
        "verifier": {"timeout_sec": 5},
        "environment": {"build_timeout_sec": 120},
    }
    assert observed_timeouts(workspace, name, key) == {
        "agent": 180,
        "verifier": 20,
        "environment_build": 240,
    }


def test_zero_transport_timings_are_real_values():
    from llm_analysis.transport import Reply

    reply = Reply()
    for v in (33, 0):
        reply.add(
            {"timings": {"predicted_per_second": v, "prompt_per_second": v}}, 0.1, streaming=True
        )
        reply.finish_timing(0.2)
        assert reply.prefill_tokens_per_second == reply.decode_tokens_per_second == v


def test_status_read_failures_are_isolated_and_drain_still_samples(engine, single, monkeypatch):
    import threading

    from llm_analysis.files import Invalid
    from llm_analysis.service import Request, SchedulerService, request

    async def run():
        waiting = asyncio.Event()

        async def execute(work):
            await waiting.wait()
            return ZERO

        samples = []

        def sample(worker):
            samples.append(worker.id)
            return Sample(used=zero())

        engine.usage = sample
        ready = asyncio.Event()
        service = SchedulerService(engine, execute)
        t = asyncio.create_task(service.serve(ready=ready))
        await asyncio.wait_for(ready.wait(), timeout=3)

        async def rpc(action, **kwargs):
            return await request(engine.root, Request(action=action, **kwargs))

        release = threading.Event()
        try:
            pid = (await rpc("submit", endpoint=EP, plan=single))["plan_id"]
            async with asyncio.timeout(5):
                while not (await rpc("status", target=pid))["jobs"]["running"]:
                    await asyncio.sleep(0.01)
            await rpc("pause", target="all")
            engine.archive.root.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=engine.archive.root, prefix="plan-") as damaged:
                (Path(damaged) / "status.json").write_text('{"jobs":null}')
                with pytest.raises(Invalid):
                    await rpc("status", target="job-missing")
            started = threading.Event()

            def slow_lookup(*_):
                started.set()
                release.wait(5)
                raise TypeError("private-error")

            monkeypatch.setattr("llm_analysis.service.archived_status", slow_lookup)
            lookup = asyncio.create_task(rpc("status", target="job-slow"))
            assert await asyncio.to_thread(started.wait, 3)
            before = len(samples)
            service.wake.set()
            assert (await asyncio.wait_for(rpc("status", target=pid), timeout=2))[
                "state"
            ] == "pausing"
            assert len(samples) > before
            release.set()
            with pytest.raises(Invalid, match="Could not read the status snapshot"):
                await lookup
            assert not engine.poisoned
            assert (await rpc("status", target=pid))["jobs"]["running"] == 1
        finally:
            release.set()
            waiting.set()
            service.stop()
            await t

    asyncio.run(run())


def test_recovery_after_receipt_classifies_each_interval_once(engine, single, monkeypatch):
    from llm_analysis.config import Point

    engine.workspace.profile(EP).operating_points = [Point(parallelism=2, context=16384)]
    clock = [0]
    for module in ("state", "status", "scheduler"):
        monkeypatch.setattr("llm_analysis." + module + ".now", lambda: stamp(clock[0]))
    with engine.ownership():
        engine.submit(single, EP, rerun=True)
        old = engine.issue()
        clock[0] += 5
        engine.finish(old.active, ZERO)
        single.entries[0].repetitions = 2
        single.entries[0].parallelism = 2
        engine.submit(single, EP, rerun=True)
        first, second = engine.issue(), engine.issue()
        clock[0] += 20
        engine.finish(first.active, ZERO)
        engine._record(second.active, ZERO)
    with engine.ownership():
        single.entries[0].parallelism = 1
        pid = engine.submit(single, EP, rerun=True)
        engine.issue()
        assert status(engine, pid)["eta"]["reason"] == "insufficient_history"
        history = engine.durations.samples
        assert set(history[first.job.identity, 1]) == {old.active.id}
        assert set(history[first.job.identity, 2]) == {first.active.id, second.active.id}


def test_bad_unrelated_index_does_not_hide_a_verified_job(engine, single):
    from llm_analysis.files import IntegrityError

    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        engine.finish(work.active, ZERO)
    damaged = engine.archive.root / "plan-000-older"
    damaged.mkdir()
    (damaged / "status.json").write_text('{"jobs":null}')
    assert status(engine, work.job.id)["state"] == "completed"
    with pytest.raises(IntegrityError):
        status(engine, "job-unknown")
    (engine.archive.folder(pid) / "results.csv").write_text("wrong")
    with pytest.raises(IntegrityError):
        status(engine, work.job.id)


def test_changed_job_index_cannot_produce_a_negative_lookup(engine, single):
    from llm_analysis.files import IntegrityError

    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        engine.finish(work.active, ZERO)
    index = engine.archive.folder(pid) / "status.json"
    changed = json.loads(index.read_text())
    changed["jobs"] = {}
    index.write_text(json.dumps(changed))
    with pytest.raises(IntegrityError):
        status(engine, work.job.id)
