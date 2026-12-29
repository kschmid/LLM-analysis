"""A stopped application is distinct from a durable operator instruction."""

import asyncio
import errno
import fcntl
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import EP
from test_initialization import prepared  # noqa:F401
from test_native_execution import emit_evalscope, harbor_case, journal_requests, native  # noqa:F401

from llm_analysis.application import Execution
from llm_analysis.bench import collect, launch, verdict
from llm_analysis.bench import runner as runner_module
from llm_analysis.execution import interrupted
from llm_analysis.files import IntegrityError, Invalid, now, read_json
from llm_analysis.service import SchedulerService
from llm_analysis.status import status


@pytest.mark.parametrize(
    ("action", "immediate"),
    [(None, False), ("pause", False), ("pause", True), ("cancel", False), ("cancel", True)],
)
def test_shutdown_while_control_is_draining(request, monkeypatch, action, immediate):
    runner, work, _, make, pid = request.getfixturevalue("native")

    async def close_service():
        entered = asyncio.Event()

        async def hold(work, m, venv, scratch, args, end):
            end["started_at"] = now()
            (scratch / "results").mkdir()
            (scratch / "results" / "history").write_text("unfinished")
            entered.set()
            await asyncio.Future()

        monkeypatch.setattr(runner, "execute", hold)
        service = SchedulerService(make(), runner)
        service.engine.confirmed_stopped = lambda _: False
        with service.engine.ownership() as engine:
            task = asyncio.create_task(service._execute(work))
            service.pending[work.active.id] = (work.active, task)
            await asyncio.wait_for(entered.wait(), 12)
            if action:
                engine.control(action, pid, immediate=immediate)
                service._interrupt()
            await service._finalize()
            return task.result().result

    result = asyncio.run(close_service())
    end = read_json(work.native / "end.json")
    assert (
        result.score is None and (work.native / "results" / "history").read_text() == "unfinished"
    )
    if immediate:
        assert end["interruption_source"] == "operator"
        assert result.category == "operator_interruption" and not result.retryable
    else:
        assert end["interruption_source"] == "service"
        assert result.reason == "scheduler_interrupted" and result.retryable
    assert not runner.scratch(work.active).exists()
    with make().ownership() as engine:
        if action == "cancel":
            assert engine.issue() is None and status(engine, pid)["state"] == "cancelled"
            engine.archive.verify(pid)
            return
        state = engine.plans[pid]
        progress = state.jobs[work.job.id]
        assert progress.attempts[0].retry == (not immediate)
        if action == "pause":
            assert state.state == "paused" and engine.issue() is None
            engine.control("resume", pid)
        retry = engine.issue()
        assert retry and retry.active.id != work.active.id
        assert retry.job.id == work.job.id and retry.attempt_number == 2
        assert retry.job.repetition == work.job.repetition and engine.issue() is None


@pytest.mark.parametrize("operand", ["service", "operator", "caller"])
def test_grade_committed_before_shutdown_is_authoritative(request, monkeypatch, operand):
    runner, work, _, make, pid = request.getfixturevalue("native")

    async def cancel(work, m, venv, scratch, args, end):
        journal_requests(work.native, work)
        emit_evalscope(scratch)
        raise asyncio.CancelledError

    monkeypatch.setattr(runner, "execute", cancel)
    if operand == "service":
        result = asyncio.run(SchedulerService(make(), runner)._execute(work))
    elif operand == "operator":
        from dataclasses import replace

        result = asyncio.run(runner(replace(work, operator_stop=lambda: True)))
    else:
        result = asyncio.run(runner(work))
    assert result.result.complete and result.result.score == 0
    assert read_json(work.native / "end.json")["interruption_source"] == operand
    with make().ownership() as engine:
        assert not engine.issue() and status(engine, pid)["state"] == "completed"
        engine.archive.verify(pid)


@pytest.mark.parametrize("code", sorted(collect.RESOURCE_ERRORS))
def test_temporary_prestart_limits_survive_two_retries_then_stop(request, monkeypatch, code):
    runner, work, locked, make, pid = request.getfixturevalue("native")

    async def unavailable(*args):
        raise OSError(getattr(errno, code), "temporary resource error")

    monkeypatch.setattr(runner, "execute", unavailable)
    for count in range(3):
        outcome = asyncio.run(runner(work))
        assert not outcome.result.complete and outcome.result.retryable
        assert outcome.result.reason == "prestart_resource_failure"
        assert outcome.result.category == "infrastructure_failure"
        record = read_json(work.native / "end.json")
        assert record["host_error"] == code and record["host_error_phase"] == "launch"
        assert "started_at" not in record and "setup_error" not in record
        assert locked.sha256 in runner.runtime.ready and not runner.runtime.problems
        with make().ownership() as engine:
            retry = engine.issue()
            if count == 2:
                assert not retry and status(engine, pid)["state"] == "incomplete"
                engine.archive.verify(pid)
                attempts = list(engine.archive.rows())
                assert len(attempts) == 3 and {r["job_id"] for r in attempts} == {work.job.id}
            else:
                assert retry and retry.active.id != work.active.id and retry.job.id == work.job.id
                assert retry.attempt_number == count + 2
                work = retry


@pytest.mark.parametrize(
    "phase",
    ["initialization", "mkdir", "preparation", "spawn", "running", "permission", "configuration"],
)
def test_error_evidence_distinguishes_resource_phase_and_changed_installation(
    request, monkeypatch, phase
):
    runner, work, locked, _, _ = request.getfixturevalue("native")
    original = runner_module.write_json
    attempts = 0

    def transient(*args, **kwargs):
        raise OSError(errno.ENOSPC, "no space")

    def write(path, *args, **kwargs):
        nonlocal attempts
        if path.name == "initialization.json":
            attempts += 1
            if attempts == 1:
                transient()
        original(path, *args, **kwargs)

    async def running(work, m, venv, scratch, args, end):
        end["started_at"] = now()
        transient()

    async def refused(*args, **kwargs):
        raise OSError(errno.EAGAIN, "host limits")

    def bad(*args):
        if phase == "permission":
            raise PermissionError(errno.EACCES, "unreadable environment")
        raise Invalid("application changed")

    if phase == "initialization":
        monkeypatch.setattr(runner_module, "write_json", write)
    elif phase == "mkdir":
        monkeypatch.setattr(runner_module, "mkdir", transient)
    elif phase == "spawn":
        monkeypatch.setattr(asyncio, "create_subprocess_exec", refused)
    elif phase == "running":
        monkeypatch.setattr(runner, "execute", running)
    else:
        monkeypatch.setattr(launch, "prepare", transient if phase == "preparation" else bad)
    outcome = asyncio.run(runner(work))
    result = outcome.result
    end = read_json(work.native / "end.json")
    assert not result.complete and result.score is None
    if phase in ("configuration", "permission"):
        assert not result.retryable and result.category == "configuration_error"
        assert "host_error" not in end and locked.sha256 not in runner.runtime.ready
        return
    assert end["host_error"] == ("EAGAIN" if phase == "spawn" else "ENOSPC")
    assert end["host_error_phase"] == {"mkdir": "initialization", "spawn": "launch"}.get(
        phase, phase
    )
    assert locked.sha256 in runner.runtime.ready
    if phase == "initialization":
        assert attempts == 2
    assert result.retryable == (phase != "running")
    assert result.reason == (
        "host_resource_failure" if phase == "running" else "prestart_resource_failure"
    )
    assert read_json(work.native / "initialization.json")["sha256"] == locked.sha256
    assert runner.stopped(work.active)


@pytest.mark.parametrize("phase", ["harbor", "unknown", "disabled", "enabled"])
def test_restart_without_a_verdict_obeys_original_protocol(request, phase):
    _, work, _, _, _ = request.getfixturevalue("native")
    protocol = work.protocol
    if phase == "harbor":
        protocol.definition.provider = "harbor"
    if phase == "disabled":
        work.job.retry_allowed = False
    if phase == "unknown":
        protocol = None
    verdict = interrupted(work.job, protocol, operator=False).result
    assert verdict.reason == "scheduler_interrupted" and verdict.retryable == (phase == "enabled")
    assert interrupted(work.job, protocol, operator=True).result.category == "operator_interruption"


@pytest.mark.parametrize("cause", ["host", "shutdown", "abrupt"])
@pytest.mark.parametrize("provider", ["harbor", "evalscope"])
def test_only_eligible_interruption_with_no_foreign_fault_can_retry(request, cause, provider):
    _, work, locked, _, _ = request.getfixturevalue("native")
    m = harbor_case()[0] if provider == "harbor" else locked.manifest
    grade = verdict.unknown(
        "missing_trial" if m.recipe.harbor else "missing_official_report"
    ).result
    end = {
        "shutdown": {"interruption_source": "service", "interrupted": True},
        "host": {"host_error": "EMFILE", "host_error_phase": "preparation"},
        "abrupt": {},
    }[cause]
    for issues, faults in [
        ([], []),
        (["missing_launch", "missing_inference"], []),
        (["swap_policy"], []),
        ([], ["cancelled_request"]),
        ([], ["response_incomplete"]),
    ]:
        summary = {"limits": [], "faults": faults, "calls": len(faults)}
        result = collect.classify(work.active, work.job, grade, m, summary, end, issues)
        eligible = (
            provider == "evalscope"
            and "swap_policy" not in issues
            and (not faults or (cause != "host" and faults == ["cancelled_request"]))
        )
        assert not result.complete and result.retryable == eligible
    work.job.retry_allowed = False
    assert not collect.classify(
        work.active, work.job, grade, m, {"limits": [], "faults": [], "calls": 0}, end, []
    ).retryable


@pytest.mark.parametrize("stop", [None, "pause", "cancel"])
@pytest.mark.parametrize(
    "limit",
    [
        "published_limit",
        "published_request_deadline",
        "tool_budget_exhausted",
        "framework_request_deadline",
        "local_request_deadline",
    ],
)
def test_no_fresh_clock_after_failure_even_during_operator_pause(request, stop, limit):
    _, work, locked, _, _ = request.getfixturevalue("native")
    work.active.stop = stop
    faults = ["transient"]
    if limit != "published_limit":
        faults.append(limit)
    summary = {
        "limits": [limit] if limit == "published_limit" else [],
        "faults": faults,
        "calls": 1,
    }
    grade = verdict.unknown("missing_official_report").result
    end = {"interrupted": True, "interruption_source": "operator" if stop else "service"}
    result = collect.classify(work.active, work.job, grade, locked.manifest, summary, end, [])
    assert not result.retryable and not result.complete
    assert result.category == (
        "infrastructure_failure"
        if limit.startswith(("framework_", "local_"))
        else "published_limit"
    )


@pytest.mark.parametrize("requested_stop", [None, "pause", "cancel"])
def test_lost_runner_holds_capacity_until_stopped_and_uses_actual_receipt(
    engine, single, requested_stop
):
    from conftest import ZERO

    async def once():
        async def exits(item):
            item.activity.mark("execution")
            raise asyncio.CancelledError

        with engine.ownership(), ThreadPoolExecutor(max_workers=1) as writer:
            service = SchedulerService(engine, exits)
            service.writer = writer
            pid = engine.submit(single, EP)
            work = engine.issue()
            task = asyncio.create_task(service._execute(work))
            service.pending[work.active.id] = work.active, task
            await asyncio.gather(task, return_exceptions=True)
            engine.confirmed_stopped = lambda _: False
            if requested_stop:
                engine.control(requested_stop, pid, immediate=True)
            async with service.serial:
                await service._harvest()
            assert not service.pending
            assert status(engine, work.job.id)["phase"] == "reconciling"
            assert engine.plans[pid].blocked == "uncertain_ownership"
            assert engine.issue() is None and engine.running[0].id == work.active.id
            engine.reconcile()
            assert engine.plans[pid].jobs[work.job.id].attempts == []
            engine.confirmed_stopped = lambda _: True
            engine.recover = lambda *args: ZERO
            engine.reconcile()
            assert not engine.running and not engine.issue()
            engine.archive.verify(pid)
            rows = list(engine.archive.rows())
            assert len(rows) == 1 and rows[0]["score"] == "0.0"

    asyncio.run(once())


def test_unreadable_or_locked_lease_and_failed_seal_hold_the_attempt(request):
    runner, work, _, make, pid = request.getfixturevalue("native")
    local = Execution(runner.runtime.workspace, runner.root)
    scratch = runner.scratch(work.active)
    scratch.mkdir(parents=True)
    lease = scratch / "lease"
    with lease.open("xb") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        assert not local.stopped(work.active)
        with make().ownership() as engine:
            assert engine.plans[pid].blocked == "uncertain_ownership"
            assert engine.issue() is None
    assert local.stopped(work.active)
    with pytest.raises(IntegrityError):
        local.recover(work.active, work.job, work.native)
    assert scratch.exists()
    lease.unlink()
    lease.symlink_to(work.native)
    assert not local.stopped(work.active)
    scratch.rename(scratch.with_suffix(".held"))
    scratch.symlink_to(work.native, target_is_directory=True)
    assert not local.stopped(work.active)


@pytest.mark.parametrize("mode", ["runner", "worker", "operator"])
def test_remote_runner_reads_only_committed_worker_stop(
    workspace, single, tmp_path, monkeypatch, mode
):
    from test_remote import pair, reserve, running, wait_for

    from llm_analysis.remote.protocol import Request

    single.benchmarks[0].tasks = ["extract-date"]
    agent, cluster, link = pair(workspace, tmp_path)
    seen = []

    async def invoke(self, work):
        assert work.operator_stop is not None
        seen.append(work.operator_stop())
        try:
            if mode == "runner":
                raise asyncio.CancelledError
            await asyncio.Future()
        except asyncio.CancelledError:
            seen.append(work.operator_stop())
            raise

    monkeypatch.setattr(Execution, "__call__", invoke)

    async def run():
        async with running(agent):
            with cluster.engine.ownership():
                dispatch = await reserve(agent, cluster, single)
                await link(dispatch)
                entry = agent.entries[dispatch.ticket.attempt]
                await wait_for(lambda: seen)
                if mode == "operator":
                    await link(Request(action="interrupt", ticket=dispatch.ticket, stop="pause"))
                elif mode == "worker":
                    entry.process.cancel()
                await asyncio.wait_for(entry.task, 10)
                assert seen == [False, mode == "operator"]
                assert entry.bundle and not entry.problem
                receipt = read_json(entry.folder / "report.json")
                result = receipt["result"]
                assert result["category"] == (
                    "operator_interruption" if mode == "operator" else "infrastructure_failure"
                )
                assert result["retryable"] == (mode != "operator")

    asyncio.run(run())


@pytest.mark.parametrize("finished", [1, 4])
def test_service_interruption_with_verified_siblings_does_not_repeat_them(
    request, monkeypatch, finished
):
    runner, work, _, make, pid = request.getfixturevalue("native")

    async def hold(work, m, venv, scratch, args, end):
        journal_requests(work.native, work)
        root = emit_evalscope(scratch)
        next((root / "reports").rglob("*.json")).unlink()
        if finished == 1:
            for file in (root / "reviews").rglob("*.jsonl"):
                line = file.read_text().splitlines()[0]
                file.write_text(line + "\n" if "red" in file.stem else "")
        raise asyncio.CancelledError

    monkeypatch.setattr(runner, "execute", hold)
    result = asyncio.run(SchedulerService(make(), runner)._execute(work)).result
    assert result.grade_validity == "under_review" and not result.retryable
    assert len(read_json(work.native / "index.json")["items"]) == finished
    with make().ownership() as engine:
        assert not engine.issue()
        engine.archive.verify(pid)


@pytest.mark.parametrize("stop", ["pause", "cancel"])
@pytest.mark.parametrize("published", [True, False])
def test_stop_committed_after_all_reviews_never_grants_new_attempt(request, stop, published):
    from test_native_execution import stage

    from llm_analysis.analysis.records import Reader
    from llm_analysis.analysis.report import report
    from llm_analysis.files import write_json

    case = request.getfixturevalue("native")
    _, work, _, make, pid = case
    scratch = stage(case)
    next((scratch / "results/reports").rglob("*.json")).unlink()
    if published:
        write_json(
            work.native / "end.json", {"interrupted": True, "interruption_source": "operator"}
        )
    control = make()
    control.confirmed_stopped = lambda _: False
    with control.ownership():
        control.control(stop, pid, immediate=True)
    with make().ownership() as engine:
        assert not engine.issue() and not engine.running and pid not in engine.plans
        engine.archive.verify(pid)
        result = report(Reader(), engine.archive.folder(pid)).benchmarks["suite"]
        assert result.totals.incorrect == 4 and result.totals.score is None
        attempts = list(engine.archive.rows())
        assert len(attempts) == 1 and attempts[0]["retry"] == "False"
        assert attempts[0]["grade_validity"] == "under_review"


@pytest.mark.parametrize("reason", ["episode_timeout", "container_oom"])
@pytest.mark.parametrize("stop", ["pause", "cancel", None])
def test_interruption_after_confirmed_episode_exit_cannot_change_its_reason(request, reason, stop):
    _, work, locked, _, _ = request.getfixturevalue("native")
    work.active.stop = stop
    result = collect.classify(
        work.active,
        work.job,
        verdict.unknown("missing_official_report").result,
        locked.manifest,
        {"faults": ["client_disconnected"]},
        {"interrupted": True, "interruption_source": "operator" if stop else "service"},
        [reason],
    )
    assert result.reason == reason and not result.retryable and not result.complete


@pytest.mark.parametrize(
    "scope,stop,blocked",
    [
        ("task", "length", True),
        ("episode", "length", True),
        ("episode", "stop", True),
        ("per_response", "stop", False),
        ("per_response", "length", True),
        ("context", "length", False),
        ("endpoint_ceiling", "length", False),
    ],
)
def test_interruption_after_final_token_before_next_request(request, scope, stop, blocked):
    from llm_analysis.bench import telemetry
    from llm_analysis.config import PublishedLimit
    from llm_analysis.files import write_json
    from llm_analysis.generation import Consumption
    from llm_analysis.protocols import Result

    _, work, locked, _, _ = request.getfixturevalue("native")
    count = 20
    if scope in ("task", "episode", "per_response"):
        work.job.generation.published_token_limits = [
            PublishedLimit(
                tokens=20 if scope == "per_response" else 23,
                scope=scope,
                source="https://protocol.example.invalid/budget",
                revision="r1",
            )
        ]
    if scope == "endpoint_ceiling":
        work.profile.output_ceiling = 20
    prompt = work.active.claim.context - count if scope == "context" else 18
    window = work.request_window(prompt, Consumption().add(3))
    assert window.binding == [scope] and window.allowance == count
    write_json(
        work.native / "requests/000001.json",
        {
            "call": 1,
            "status": 200,
            "termination": stop,
            "output_tokens": count,
            "window": window.model_dump(),
        },
    )
    info = telemetry.usage(work.native)
    end = {"interrupted": True, "interruption_source": "service"}
    missing = verdict.unknown("missing_official_report").result
    result = collect.classify(work.active, work.job, missing, locked.manifest, info, end, [])
    assert result.retryable != blocked
    assert (result.category == "published_limit") == blocked
    assert info["spent_scopes"] == ([scope] if blocked else [])
    for score in (0, 1):
        good = Result(grade_validity="valid", score=score)
        assert collect.classify(work.active, work.job, good, locked.manifest, info, end, []) == good


@pytest.mark.parametrize("count", [499, 500, 501])
def test_tool_budget_at_exit_cannot_restart_a_spent_attempt(request, count):
    from test_loca import CONF, batch, incoming

    from llm_analysis.bench import loca, telemetry
    from llm_analysis.files import write_json
    from llm_analysis.protocols import Result

    _, work, locked, _, _ = request.getfixturevalue("native")
    tools = loca.ToolBudget(CONF)
    tools.request(incoming())
    record = {"call": 1, "status": 200, "termination": "tool_calls"}
    tools.deliver(batch(count), record)
    write_json(work.native / "requests/000001.json", record)
    info = telemetry.usage(work.native)
    assert record["loca"]["blocked"] == int(count > 500)
    end = {"interrupted": True, "interruption_source": "service"}
    missing = verdict.unknown("missing_official_report").result
    result = collect.classify(work.active, work.job, missing, locked.manifest, info, end, [])
    assert result.retryable == (count < 500)
    assert result.reason == ("scheduler_interrupted" if count < 500 else "tool_budget_exhausted")
    complete = Result(grade_validity="valid", score=1)
    assert (
        collect.classify(work.active, work.job, complete, locked.manifest, info, end, [])
        == complete
    )


@pytest.mark.parametrize(
    ("exception", "reason"),
    [("AgentTimeoutError", "agent_timeout"), ("AgentMaxTurnsExceededError", "agent_turn_limit")],
)
@pytest.mark.parametrize("reward", [True, False])
def test_pause_after_a_native_harbor_agent_limit(tmp_path, exception, reason, reward):
    from types import SimpleNamespace

    from test_native_execution import emit_harbor

    from llm_analysis.files import write_json

    manifest, unit = harbor_case()
    file = emit_harbor(tmp_path)
    trial = read_json(file)
    trial.update(
        exception_info={"exception_type": exception},
        agent_execution={"started_at": now()},
        reward_valid=reward,
    )
    if not reward:
        trial["verifier_result"] = None
    write_json(file, trial)
    imported = verdict.grade(tmp_path, manifest, unit, "t").result
    decision = collect.classify(
        SimpleNamespace(stop="pause"),
        None,
        imported,
        manifest,
        {"calls": 1, "limits": [], "faults": ["cancelled_request"]},
        {"interrupted": True},
        [],
    )
    assert decision.category == "published_limit" and not decision.retryable
    assert decision.complete == reward and decision.score == (0 if reward else None)
    if not reward:
        assert decision.reason == reason


@pytest.mark.parametrize("event", ["no_space", "emfile", "altered", "digest_mismatch", "missing"])
def test_real_preparation_distinguishes_capacity_and_provenance(request, monkeypatch, event):
    from llm_analysis import artifacts
    from llm_analysis.bench import snapshots

    runner, work, locked, make, _ = request.getfixturevalue("native")
    cache = runner.runtime.datasets
    file = cache.location(locked.manifest.dataset)
    cache._verified.clear()
    disk = snapshots.shutil.disk_usage

    def available(path):
        actual = disk(path)
        return actual._replace(free=0) if str(path).endswith("/data") else actual

    def failed(*args):
        raise OSError(errno.EMFILE, "file table full")

    with monkeypatch.context() as patch:
        if event == "no_space":
            patch.setattr(snapshots.shutil, "disk_usage", available)
        elif event == "emfile":
            patch.setattr(artifacts, "file_digest", failed)
        elif event == "altered":
            file.write_bytes(b"altered")
        elif event == "missing":
            file.unlink()
        else:
            patch.setattr(artifacts, "file_digest", lambda _: "a" * 64)
        decision = asyncio.run(runner(work)).result
    evidence = read_json(work.native / "end.json")
    if event in ("no_space", "emfile"):
        assert decision.retryable and decision.reason == "prestart_resource_failure"
        assert evidence["host_error"] == ("ENOSPC" if event == "no_space" else "EMFILE")
        assert evidence["host_error_phase"] == "preparation"
        assert locked.sha256 in runner.runtime.ready
        with make().ownership() as engine:
            assert engine.issue().attempt_number == 2
    else:
        assert not decision.retryable and decision.category == "configuration_error"
        assert locked.sha256 not in runner.runtime.ready


def test_declared_dataset_size_is_an_integrity_boundary(request, tmp_path):
    from llm_analysis.bench import snapshots

    runner, _, locked, _, _ = request.getfixturevalue("native")
    with pytest.raises(IntegrityError, match="declared size"):
        snapshots.unpack(
            runner.runtime.datasets.location(locked.manifest.dataset),
            tmp_path / "unpack",
            max_bytes=0,
        )


@pytest.mark.parametrize(
    "event", ["normal", "other_report", "bad_effort", "extra_fault", "damaged_report"]
)
def test_transport_does_not_override_an_independent_dispute(request, event):
    from test_native_execution import stage

    from llm_analysis.files import write_json

    case = request.getfixturevalue("native")
    runner, work, _, make, pid = case
    scratch = stage(case)
    report = next((scratch / "results/reports").rglob("*.json"))
    if event == "other_report":
        write_json(report, {**read_json(report), "dataset_name": "wrong"})
    elif event == "damaged_report":
        report.write_bytes(b"{")
    else:
        report.unlink()
    if event == "bad_effort":
        file = work.native / "requests/000001.json"
        row = read_json(file)
        row["parameters"]["reasoning_effort"] = "different"
        write_json(file, row)
    faults = ["transient"]
    if event == "extra_fault":
        faults.append("protocol_error")
    write_json(work.native / "requests/000004.json", {"call": 4, "status": 503, "faults": faults})
    result = runner.recover(work.active, work.job, work.native).result
    assert (event == "normal") == result.retryable
    assert not result.complete
    if event != "normal":
        assert result.grade_validity == "under_review"
    with make().ownership() as engine:
        if event == "normal":
            assert engine.issue().attempt_number == 2
        else:
            engine.archive.verify(pid)
            assert not engine.issue()


@pytest.mark.parametrize(
    "event", ["missing", "replacement", "copied", "different", "damaged", "tree", "legacy"]
)
def test_recovery_requires_original_lease_while_process_can_still_write(request, event):
    from test_native_execution import stage

    from llm_analysis import leases

    case = request.getfixturevalue("native")
    runner, work, _, make, pid = case
    scratch = stage(case)
    path = scratch / "lease"
    saved = scratch.parent / "saved"
    local = Execution(runner.runtime.workspace, runner.root)
    (work.native / "application.log").write_bytes(b"started")
    with path.open("xb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if event != "legacy":
            leases.register(handle, scratch, work.native)
        token = path.read_bytes()
        if event == "tree":
            scratch.rename(saved)
        elif event == "damaged":
            path.write_bytes(b"0" * 32)
        else:
            path.rename(saved)
            if event in {"replacement", "different", "copied"}:
                path.write_bytes(
                    {"replacement": b"", "different": b"0" * 32, "copied": token}[event]
                )
        assert not runner.stopped(work.active) and not local.stopped(work.active)
        with pytest.raises(IntegrityError):
            runner.recover(work.active, work.job, work.native)
        with make().ownership() as engine:
            assert engine.plans[pid].blocked == "uncertain_ownership"
            assert not engine.issue()
            engine.reconcile()
            assert engine.running[0].id == work.active.id
            assert not (work.native / "outcome.json").exists()
        if event == "tree":
            saved.rename(scratch)
        elif event != "damaged":
            saved.replace(path)
        assert not runner.stopped(work.active)
    if event == "damaged":
        assert not runner.stopped(work.active)
        path.write_bytes(token)
    assert runner.stopped(work.active) and local.stopped(work.active)
    with make().ownership() as engine:
        assert not engine.running and not engine.issue() and not scratch.exists()
        engine.archive.verify(pid)
        assert len(list(engine.archive.rows())) == 1


@pytest.mark.parametrize("remote", [False, True])
def test_sealed_result_does_not_require_disposed_scratch(request, remote):
    from test_native_execution import stage

    from llm_analysis import leases

    case = request.getfixturevalue("native")
    runner, work, _, _, _ = case
    scratch = stage(case)
    if remote:
        from dataclasses import replace

        from llm_analysis.resources import Binding

        work.active.claim.remote = Binding(
            instance="worker", owner="scheduler", resource_policy="0" * 64
        )
        work = replace(work, native=leases.location(runner.root, "state", work.active))
        work.native.mkdir(parents=True)
        assert work.native == runner.root / ".llm-worker" / "attempts" / work.active.id / "native"
    with (scratch / "lease").open("xb") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        leases.register(file, scratch, work.native)
        assert not runner.stopped(work.active)
    assert runner.stopped(work.active)
    if remote:
        (scratch / "lease").unlink()
        assert not runner.stopped(work.active)
        return
    first = runner.recover(work.active, work.job, work.native)
    assert first.result.score == 0 and not scratch.exists()
    assert runner.stopped(work.active)
    second = runner.recover(work.active, work.job, work.native)
    assert first.files == second.files
    (work.native / "index.json").write_text("{}")
    with pytest.raises(IntegrityError):
        runner.recover(work.active, work.job, work.native)


@pytest.mark.parametrize(
    "event",
    [
        "wrong_effort",
        "foreign_tools",
        "task_binding",
        "failed_binding",
        "failed_tools",
        "different_budget",
    ],
)
@pytest.mark.parametrize("pause", [True, False])
def test_disputed_budget_never_becomes_a_limit_or_new_attempt(request, event, pause):
    from test_native_execution import stage

    from llm_analysis.files import write_json

    case = request.getfixturevalue("native")
    _, work, _, make, pid = case
    scratch = stage(case)
    if event.startswith("failed"):
        next((scratch / "results/reports").rglob("*.json")).unlink()
    file = work.native / "requests/000004.json"
    row = read_json(file)
    if event == "wrong_effort":
        row["parameters"]["reasoning_effort"] = "different"
    elif event.endswith("tools"):
        row["loca"] = {"after": 1, "budget": 1}
    else:
        row["window"].update(binding=["task"], allowance=5)
        if event == "different_budget":
            row["window"]["published_limits"] = [
                {
                    "tokens": 20,
                    "scope": "task",
                    "source": "https://example.invalid/r",
                    "revision": "r1",
                }
            ]
    if event.startswith("failed"):
        row["faults"] = ["transient"]
    write_json(file, row)
    if pause:
        control = make()
        control.confirmed_stopped = lambda _: False
        with control.ownership():
            control.control("pause", pid, immediate=True)
    with make().ownership() as engine:
        assert not engine.running and not engine.issue()
        engine.archive.verify(pid)
        root = engine.archive.folder(pid) / "native" / work.job.id / work.active.id
        index = read_json(root / "index.json")
        assert "request_policy_mismatch" in index["validation"]
        assert index["result"]["grade_validity"] == "under_review"
        assert index["result"]["category"] != "published_limit"
        assert index["result"]["reason"] == "request_policy_mismatch"
        assert not index["result"]["retryable"]


@pytest.mark.parametrize("kind", ["protocol_error", "blocked_docker_operation", "local_shutdown"])
def test_worker_cancel_reads_operator_intent_without_mutating_owner_assignment(
    request, monkeypatch, kind
):
    from dataclasses import replace

    from llm_analysis.files import write_json

    runner, work, _, _, _ = request.getfixturevalue("native")
    stop = False

    async def cancel(work, m, venv, scratch, args, end):
        nonlocal stop
        if kind == "blocked_docker_operation":
            end["docker_failures"] = ["unverified_cgroup"]
        else:
            failure = "cancelled_request" if kind == "local_shutdown" else kind
            write_json(work.native / "requests/000001.json", {"call": 1, "faults": [failure]})
        stop = True
        raise asyncio.CancelledError

    monkeypatch.setattr(runner, "execute", cancel)
    result = asyncio.run(runner(replace(work, operator_stop=lambda: stop))).result
    assert work.active.stop is None
    assert read_json(work.native / "end.json")["interruption_source"] == "operator"
    if kind == "local_shutdown":
        assert result.category == "operator_interruption"
    else:
        assert result.grade_validity == "under_review" and result.category == "unknown"
    assert not result.retryable and not result.complete


def test_remote_reconciliation_still_shows_why_a_transfer_stalled(engine, single):
    from llm_analysis.resources import Binding

    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        active = engine.running[0]
        active.claim.remote = Binding(
            instance="worker", owner="scheduler", resource_policy="0" * 64
        )
        engine.plans[pid].jobs[work.job.id].blocked = "uncertain_ownership"
        engine.plans[pid].blocked = "uncertain_ownership"
        work.activity.phase = "insufficient_evidence_space"
        assert status(engine, work.job.id)["phase"] == "insufficient_evidence_space"


@pytest.mark.parametrize(
    "event",
    [
        "honest",
        "short",
        "count",
        "effort",
        "model",
        "allowance",
        "published_limit",
        "context",
        "published_request_deadline",
        "clock",
        "late_deadline",
        "over",
        "over_counted",
        "over_sparse",
        "prompt_mismatch",
        "count_source",
        "no_parameters",
        "wrong_source",
        "partial_usage",
    ],
)
def test_failed_calls_can_lack_evidence_but_cannot_contradict_it(request, event):
    from test_native_execution import stage

    from llm_analysis.files import write_json

    case = request.getfixturevalue("native")
    runner, work, _, _, _ = case
    scratch = stage(case)
    next((scratch / "results/reports").rglob("*.json")).unlink()
    f = work.native / "requests/000004.json"
    original = read_json(f)
    row = {"call": 4, "faults": ["transient"], "status": 503}
    if event != "short":
        row["parameters"] = original["parameters"]
        if event == "count":
            row["faults"] = ["count_transport"]
            row["parameters"].pop("max_tokens")
        else:
            row["window"] = original["window"]
    if event in {"effort", "model", "allowance"}:
        key = {"effort": "reasoning_effort", "model": "model", "allowance": "max_tokens"}[event]
        row["parameters"][key] = 1 if event == "allowance" else "wrong"
    elif event in {"published_limit", "context", "published_request_deadline"}:
        row["termination"] = event
        if event.endswith("deadline"):
            row["faults"] = [event]
    elif event == "clock":
        row["timeout_seconds"] = 30
    elif event in ("over", "over_counted", "over_sparse"):
        row["output_tokens"] = row["window"]["allowance"] + 1
        if event == "over_counted":
            row["count_source"] = original["count_source"]
        if event == "over_sparse":
            del row["parameters"]
    elif event == "partial_usage":
        row["output_tokens"] = 1
    elif event == "prompt_mismatch":
        row["input_tokens"] = 900
    elif event in ("count_source", "wrong_source"):
        row["count_source"] = "unapproved"
        if event == "wrong_source":
            del row["parameters"]
    elif event in ("late_deadline", "no_parameters"):
        del row["parameters"]
        if event == "late_deadline":
            row["termination"] = "published_request_deadline"
    write_json(f, row)
    result = runner.recover(work.active, work.job, work.native).result
    if event in {"honest", "short", "count", "partial_usage", "no_parameters"}:
        assert result.retryable and result.category == "endpoint_unavailable"
    else:
        assert result.grade_validity == "under_review"
        assert not result.retryable and result.reason == "request_policy_mismatch"
