"""Faults at the boundary between native verdicts, reuse and offline scoring."""

import errno
from pathlib import Path

import pytest
from conftest import EP, EXAMPLES
from test_benchmark_comparison import join, metric, policy
from test_benchmark_report import PRICES
from test_initialization import prepared, recipe_data  # noqa: F401
from test_native_execution import emit_harbor, harbor_case, native, stage  # noqa: F401

from llm_analysis.analysis.evaluate import evaluate
from llm_analysis.analysis.records import Reader
from llm_analysis.analysis.report import report, settings
from llm_analysis.bench import verdict
from llm_analysis.bench.attribution import verify_requests
from llm_analysis.bench.models import Locked
from llm_analysis.bench.relay import Relay
from llm_analysis.bench.termination import completion_fault
from llm_analysis.config import Plan
from llm_analysis.files import IntegrityError, read_json, write_json
from llm_analysis.installation import load_workspace
from llm_analysis.outcomes import seal
from llm_analysis.resources import Sample, zero
from llm_analysis.scheduler import Scheduler
from llm_analysis.state import Incident
from llm_analysis.transport import Reply


@pytest.mark.parametrize("operation", ["open", "lstat", "iterdir"])
@pytest.mark.parametrize("kind", ["reviews", "reports", "predictions"])
def test_io_error_cannot_publish_or_delete_a_grade(request, monkeypatch, operation, kind):
    bundle = request.getfixturevalue("native")
    runner, work, _, make, pid = bundle
    scratch = stage(bundle)
    original = getattr(Path, operation)
    caught = []

    def fail_once(path, *args, **kwargs):
        if (
            not caught
            and path.is_relative_to(work.native / "results" / kind)
            and (operation == "iterdir" or "gpqa_diamond" in path.name)
        ):
            caught.append(path)
            raise OSError(errno.EIO, "I/O error")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, operation, fail_once)
        with pytest.raises(IntegrityError):
            runner.recover(work.active, work.job, work.native)
    assert caught and scratch.is_dir()
    assert not (work.native / "outcome.json").exists()
    with make().ownership() as engine:
        engine.archive.verify(pid)
        folder = engine.archive.folder(pid)
    assert not scratch.exists()
    section = report(Reader(), folder).benchmarks["suite"]
    assert section.totals.score == 0 and section.totals.incorrect == 4


@pytest.mark.parametrize("failed", ["reward.txt", "result.json"])
def test_harbor_read_error_is_distinct_from_malformed_bytes(tmp_path, monkeypatch, failed):
    manifest, unit = harbor_case()
    trial = emit_harbor(tmp_path)
    reward = trial.parent / "verifier" / "reward.txt"
    reward.parent.mkdir()
    reward.write_text("0")
    original = Path.open

    def broken(path, *args, **kwargs):
        if path.name == failed:
            raise OSError(errno.EIO, "I/O error")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", broken)
        with pytest.raises(OSError):
            verdict.grade(tmp_path, manifest, unit, "t")
    assert verdict.grade(tmp_path, manifest, unit, "t").result.score == 0
    reward.write_text("bad")
    assert verdict.grade(tmp_path, manifest, unit, "t").result.grade_validity == "under_review"


@pytest.mark.parametrize(
    "reason",
    [
        "cancelled",
        "abort",
        "failed",
        "timeout",
        "max_tokens",
        "other",
        "length",
        "error",
        "content_filter",
    ],
)
@pytest.mark.parametrize("captured", [True, False])
def test_bad_ending_excludes_exactly_the_affected_sample(request, tmp_path, reason, captured):
    bundle = request.getfixturevalue("native")
    runner, work, _, make, pid = bundle
    stage(bundle)
    journal = work.native / "requests" / "000001.json"
    call = read_json(journal)
    call["response"][0]["choices"][0]["finish_reason"] = reason
    reply = Reply(status=200)
    reply.add(call["response"][0], 0.1, streaming=False)
    relay = Relay(work, tmp_path)
    relay.account(reply, work.request_window(11), call)
    assert relay.faults
    call.update(termination=reason, faults=relay.faults if captured else [])
    write_json(journal, call)
    if not captured:
        assert not verify_requests(
            work.native, work.active, work.job, read_json(work.native / "launch.json")
        )
    outcome = runner.recover(work.active, work.job, work.native)
    assert not outcome.result.complete and outcome.result.score is None
    assert len(read_json(work.native / "index.json")["items"]) == 3
    with make().ownership() as engine:
        engine.archive.verify(pid)
        section = report(Reader(), engine.archive.folder(pid)).benchmarks["suite"]
    assert section.totals.score is None and section.totals.incorrect == 3
    assert {item.request for item in section.jobs[0].items if item.score is not None} == {2, 3, 4}


def test_only_confirmed_limits_and_discarded_retries():
    for finish in ("stop", "length", "tool_calls", "function_call"):
        assert not completion_fault(finish, 5, 5)
    assert completion_fault("length", 5, 15) == "unexplained_output_limit"
    assert not completion_fault("error", 4, 15, episode=True)
    assert completion_fault("error", 4, 15) == "response_incomplete"
    assert completion_fault("stopped_manually", 4, 15, episode=True) == "response_incomplete"
    start = {"choices": [{"finish_reason": None}]}
    end = {"choices": [{"finish_reason": "stop"}]}
    assert not completion_fault("stop", 5, 15, packets=[start, end, {"choices": []}])
    for conflict in ("length", "abort", "cancelled", "tool_calls"):
        packets = [start, {"choices": [{"finish_reason": conflict}]}, end, {"choices": []}]
        assert completion_fault("stop", 5, 15, packets=packets) == "response_incomplete"


def oracle(root, scale):
    manifest, unit = harbor_case()
    manifest.recipe.harbor.reward_scale = scale
    locked = Locked.seal(manifest)
    write_json(root / "release.json", locked.model_dump())
    config = root / "config.json"
    write_json(
        config,
        {
            "inventory": str(EXAMPLES / "workers.yaml"),
            "endpoints": [str(EXAMPLES / "hosted.yaml")],
            "prepared": [{"lock": "release.json", "venv": "venv"}],
            "reasoning_effort": "medium",
        },
    )
    plan = Plan.model_validate({"benchmarks": [{"name": "suite"}]})

    def usage(_):
        return Sample(
            used=zero(),
            qualified=[locked.sha256],
            images={manifest.recipe.platform: [manifest.images["base"].id]},
        )

    scheduler = Scheduler(load_workspace(config), root / "state", usage, executor="application-v1")
    scheduler.datasets.available = lambda _: True

    def run(engine, score):
        pid = engine.submit(plan, EP, rerun=True)
        work = engine.issue()
        emit_harbor(work.native, score)
        grade = verdict.grade(work.native, manifest, unit, "t")
        result = grade.result.model_copy(update={"input_tokens": 10, "output_tokens": 5})
        write_json(work.native / "initialization.json", locked.model_dump())
        write_json(
            work.native / "index.json",
            {
                "schema_version": 1,
                "manifest_sha256": locked.sha256,
                "unit": unit.task.id,
                "framework": "harbor",
                "items": grade.items,
                "aggregation": grade.aggregation,
                "result": result.model_dump(),
            },
        )
        engine.finish(work.active, seal(work.active, work.job, work.native, result, []))
        engine.archive.verify(pid)
        return engine.archive.folder(pid), result

    return scheduler, run, plan


@pytest.mark.parametrize(
    ("scale", "score"), [("binary", 0.75), ("fraction", 3), ("fraction", -0.1)]
)
@pytest.mark.parametrize("legacy", [True, False])
def test_invalid_rewards_cannot_be_reused(tmp_path, scale, score, legacy, monkeypatch):
    scheduler, run, plan = oracle(tmp_path, scale)
    with scheduler.ownership() as engine:
        with monkeypatch.context() as patch:
            if legacy:
                patch.setattr(verdict, "in_scale", lambda *_: True)
            path, result = run(engine, score)
        assert not engine.prepare(plan, EP).reuse
        assert result.complete == legacy
        section = report(Reader(), path).benchmarks["suite"]
        assert section.totals.score is None and section.totals.under_review == 1
        assert section.jobs[0].items[0].reason == "reward_scale_mismatch"
        assert next(path.rglob("hello__1/result.json")).is_file()
    with scheduler.ownership() as restarted:
        assert not restarted.prepare(plan, EP).reuse


@pytest.mark.parametrize("scale", ["fraction", "binary"])
def test_reward_extremes_cannot_infer_a_binary_scale_or_repair_an_outage(tmp_path, scale):
    scheduler, run, plan = oracle(tmp_path, scale)
    with scheduler.ownership() as engine:
        engine.snapshot.incidents["incident-test"] = Incident(
            endpoint=EP, at="2025-01-01T00:00:00.000000Z", resolve_on=["successful_run"]
        )
        old, _ = run(engine, 0)
        new, _ = run(engine, 1)
        assert engine.prepare(plan, EP).reuse
        assert EP not in engine.snapshot.latest_success
        assert engine.snapshot.incidents["incident-test"].resolution is None
    pair = join(old, new)
    cfg = settings()
    cfg.prices[new.name] = PRICES
    ops = report(Reader(), new, cfg).benchmarks["suite"].totals.operations
    assert ops["estimated_cost"] > 0
    assert metric(pair, "benchmark_score").matched == 1
    if scale == "binary":
        assert metric(pair).matched == 1 and evaluate(pair, policy()).status == "pass"
        assert ops["cost_per_solved"] == ops["estimated_cost"]
    else:
        assert metric(pair).matched == 0 and evaluate(pair, policy()).status == "inconclusive"
        assert ops["cost_per_solved"] is None
        assert ops["cost_unavailable"] == "requires_complete_binary_outcomes"


@pytest.mark.parametrize("partial", [False, True, "retry"])
def test_recheck_legacy_termination_keeps_siblings_and_original_evidence(
    request, monkeypatch, partial
):
    from llm_analysis.bench import attribution, collect

    bundle = request.getfixturevalue("native")
    runner, work, _, make, pid = bundle
    if partial == "retry":
        from test_benchmark_review import fail_from

        fail_from(bundle, 4)
        with make().ownership() as engine:
            work = engine.issue()
        bundle = runner, work, bundle[2], make, pid
    scratch = stage(bundle)
    if partial == "retry":
        import json

        review = next((scratch / "results/reviews").rglob("*blue.jsonl"))
        first, second = map(json.loads, review.read_text().splitlines())
        first["sample_score"]["score"]["value"]["accuracy"] = 1
        review.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
        summary = next((scratch / "results/reports").rglob("*.json"))
        data = read_json(summary)
        data["metrics"][0]["score"] = 0.25
        write_json(summary, data)
    elif partial:
        (scratch / "results/reports").rename(scratch / "unpublished")
    journal = work.native / "requests" / "000003.json"
    call = read_json(journal)
    call["response"][0]["choices"][0]["finish_reason"] = "abort"
    call["termination"] = "abort"
    write_json(journal, call)

    def old_index(path, data, **kwargs):
        if path.name == "index.json":
            data.pop("completion_policy_checked", None)
        write_json(path, data, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(attribution, "record_fault", lambda *_a, **_k: None)
        patch.setattr(collect, "write_json", old_index)
        assert runner.recover(work.active, work.job, work.native).result.complete == (
            partial is not True
        )
    with make().ownership() as engine:
        engine.archive.verify(pid)
        folder = engine.archive.folder(pid)
        assert not engine.archive.reuse_index("application-v1")
        from llm_analysis.status import archived_status

        stored = archived_status(engine.archive, pid)
        assert not engine.snapshot.latest_success.get("test")
        assert stored["state"] != "completed"
        summary = stored["items"][0]["history"][-1]
        assert summary["grade_validity"] != "valid" and summary["reassessment"] == {
            "3": "response_incomplete"
        }
    section = report(Reader(), folder).benchmarks["suite"]
    assert section.totals.score is None and section.repetition_statistics.n == 0
    if partial == "retry":
        assert section.totals.incorrect == 4 and section.jobs[0].native_score == 0.25
        assert section.totals.reason == "unverified_native_aggregate"
        assert all(r.selection == "first_verified" for r in section.jobs[0].items)
    else:
        assert section.totals.under_review == 1 and section.totals.incorrect == 3
        assert section.jobs[0].native_score == (None if partial else 0)
        assert [r.request for r in section.jobs[0].items if r.score is None] == [3]
    assert all(r.selection == "first_verified" for r in section.jobs[0].items if r.score == 0)


@pytest.mark.parametrize(
    "event", ["missing_finish", "incomplete", "json_error", "unavailable", "abort"]
)
def test_failed_transport_never_erases_other_native_rows(tmp_path, request, event):
    import asyncio
    import csv

    import h11
    import httpx

    from llm_analysis.files import canonical

    bundle = request.getfixturevalue("native")
    runner, work, _, make, pid = bundle
    scratch = stage(bundle)
    requests = work.native / "requests"
    control = read_json(requests / "000004.json")
    (requests / "000004.json").rename(tmp_path / "unused")
    (scratch / "results/reports").rename(scratch / "unpublished")
    for rows in (scratch / "results").rglob("*blue.jsonl"):
        rows.write_text(rows.read_text().splitlines()[0] + "\n")

    class Client:
        sent = False

        async def json(self, status, reply):
            self.sent = True

    async def transport(req):
        if req.url.path.endswith("analysis/count"):
            return httpx.Response(200, json={"prompt_tokens": 11})
        if event in {"json_error", "unavailable"}:
            return httpx.Response(
                503 if event == "unavailable" else 200, json={"error": {"message": "unavailable"}}
            )
        packet = control["response"][0]
        if event == "incomplete":
            packet.pop("usage")
        packet["choices"][0]["finish_reason"] = "abort" if event == "abort" else None
        return httpx.Response(200, json=packet)

    async def transmit():
        from llm_analysis.generation import Consumption

        relay = Relay(work, tmp_path, transport=httpx.MockTransport(transport))
        relay.records.extend([{}] * 3)
        relay.consumed = Consumption().add(15)
        request = h11.Request(
            method="POST", target="/v1/chat/completions", headers=[("Host", "localhost")]
        )
        try:
            await relay.handle(
                Client(),
                request,
                canonical({"model": "llm-analysis", "messages": control["parameters"]["messages"]}),
            )
        finally:
            await relay.client.close()

    asyncio.run(transmit())
    assert read_json(requests / "000004.json")["faults"]
    assert not runner.recover(work.active, work.job, work.native).result.complete
    assert not read_json(work.native / "index.json")["validation"]
    with make().ownership() as engine:
        if pid in engine.plans:
            engine.control("cancel", pid)
        engine.archive.verify(pid)
        folder = engine.archive.folder(pid)
    section = report(Reader(), folder).benchmarks["suite"]
    assert section.totals.incorrect == 3 and section.totals.score is None
    with (folder / "results.csv").open() as stream:
        assert sum(row["grade_validity"] == "valid" for row in csv.DictReader(stream)) == 3


@pytest.mark.parametrize(
    "kind", ["results", "launch.json", "end.json", "outcome.json", "initialization.json", "lease"]
)
@pytest.mark.parametrize("code", [errno.EBADF, errno.EIO])
def test_unreadable_metadata_never_frees_a_live_reservation(request, monkeypatch, kind, code):
    bundle = request.getfixturevalue("native")
    runner, work, _, make, pid = bundle
    scratch = stage(bundle)
    target = (scratch if kind in {"results", "lease"} else work.native) / kind
    called = []
    previous = Path.lstat

    def glitch(path):
        if path == target and not called:
            called.append(path)
            raise OSError(code, "metadata temporarily unavailable")
        return previous(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", glitch)
        if kind == "lease":
            assert not runner.stopped(work.active)
        else:
            with pytest.raises(IntegrityError):
                runner.recover(work.active, work.job, work.native)
    assert called and scratch.exists() and not (work.native / "outcome.json").exists()
    assert (scratch / "results").is_dir() or (work.native / "results").is_dir()
    with make().ownership() as engine:
        engine.archive.verify(pid)
        result = report(Reader(), engine.archive.folder(pid)).benchmarks["suite"]
    assert result.totals.incorrect == 4 and result.totals.score == 0
    assert not scratch.exists()


@pytest.mark.parametrize("choices", [[None], {"message": "answer"}, "opaque", None, 1])
def test_malformed_choices_in_a_partial_journal(tmp_path, choices):
    from llm_analysis.bench.termination import legacy_faults

    packets = [{"choices": choices}]
    assert completion_fault("stop", 1, 5, packets=packets) == "response_incomplete"
    write_json(
        tmp_path / "initialization.json",
        {"manifest": {"recipe": {"evalscope": {"dataset": "gpqa"}}}},
    )
    write_json(tmp_path / "index.json", {"items": [{"request": 1}]})
    row = {
        "call": 2,
        "response": packets,
        "window": {"allowance": 5},
        "status": 200,
        "faults": ["malformed_response"],
    }
    path = tmp_path / "requests/000002.json"
    write_json(path, row)
    assert legacy_faults(tmp_path, None) == {}
    write_json(path, {**row, "faults": []})
    assert legacy_faults(tmp_path, 0) == {2: "response_incomplete"}


@pytest.mark.parametrize("point", ["settled", "published", "mixed", "reuse", "paused", "cancelled"])
def test_restart_reassesses_earlier_decisions_only_before_publication(request, monkeypatch, point):
    import csv

    from llm_analysis.bench import termination
    from llm_analysis.status import archived_status, status
    from llm_analysis.storage import Archive

    runner, first, locked, make, original = bundle = request.getfixturevalue("native")
    stage(bundle)
    runner.recover(first.active, first.job, first.native)
    pid = original
    published = None
    target = first.active.id
    if point in ("settled", "published"):
        publish = Archive.publish

        def crash(archive, *args):
            nonlocal published
            if point == "published":
                published = (publish(archive, *args) / "manifest.json").read_bytes()
            raise OSError("interrupted publication")

        with monkeypatch.context() as patch:
            patch.setattr(Archive, "publish", crash)
            with pytest.raises(OSError, match="interrupted publication"), make().ownership():
                pytest.fail("the scheduler must publish before accepting work")
    else:
        with make().ownership() as engine:
            plan = Plan.model_validate({"benchmarks": [{"name": "suite", "repetitions": 2}]})
            if point != "mixed":
                from llm_analysis.config import Deployment

                engine.workspace.profile("test").deployment = Deployment(
                    engine="sample", engine_version="1", model_revision="1", quantization="fp16"
                )
                single = Plan.model_validate({"benchmarks": [{"name": "suite"}]})
                original = engine.submit(single, "test")
                old = engine.issue()
                target = old.active.id
                stage((runner, old, locked, make, original))
                engine.finish(old.active, runner.recover(old.active, old.job, old.native))
            pid = engine.submit(plan, "test", rerun=point == "mixed")
            if point == "mixed":
                work = engine.issue()
                assert work.job.repetition == 1
                target = work.active.id
                stage((runner, work, locked, make, pid))
                outcome = runner.recover(work.active, work.job, work.native)
                engine.finish(work.active, outcome)
            else:
                published = (engine.archive.folder(original) / "manifest.json").read_bytes()
                assert any(j.reused for j in engine.plans[pid].jobs.values())
            if point == "paused":
                engine.control("pause", pid)

    # Simulate the stronger journal validation of the new release. Preserve
    # every byte of the old source and use the real persistence boundaries.
    monkeypatch.setattr(
        termination,
        "legacy_faults",
        lambda folder, _score: {3: "response_incomplete"} if folder.name == target else {},
    )
    with make().ownership() as engine:
        if pid in engine.plans:
            summary = status(engine, pid)
            assert summary["items"][0]["state"] == "incomplete"
            if point == "paused":
                assert summary["state"] == "paused" and engine.issue() is None
                engine.control("resume", pid)
            if point == "cancelled":
                engine.control("cancel", pid)
            else:
                work = engine.issue()
                assert work.job.repetition == 2
                stage((runner, work, locked, make, pid))
                engine.finish(work.active, runner.recover(work.active, work.job, work.native))
        assert not engine.plans
        info = archived_status(engine.archive, pid)
        assert info["state"] == {"published": "completed", "cancelled": "cancelled"}.get(
            point, "incomplete"
        )
        engine.archive.verify(pid)
        if published:
            assert (engine.archive.folder(original) / "manifest.json").read_bytes() == published
        if point == "settled":
            assert not engine.snapshot.latest_success
        folder = engine.archive.folder(pid)
        with (folder / "attempts.csv").open() as stream:
            row = next(csv.DictReader(stream))
        if point != "published":
            assert row["grade_validity"] == "under_review" and not row["score"]
        first_rep = report(Reader(), folder).benchmarks["suite"].repetitions["1"]
        assert first_rep.incorrect == 3 and first_rep.under_review == 1
    with make().ownership() as engine:
        engine.archive.verify(pid)
        assert not engine.plans and engine.issue() is None


@pytest.mark.parametrize("valid", [(), (2,), (1, 2, 3), (0, 1, 3)])
def test_prior_calibration_incidents_and_estimates_follow_original_evidence(
    request, monkeypatch, valid
):
    from llm_analysis.bench import accounting, termination
    from llm_analysis.config import Limits
    from llm_analysis.resources import Observation

    runner, first, locked, make, original = request.getfixturevalue("native")
    plans = []
    attempts = []
    stable = {}
    plan = Plan.model_validate({"benchmarks": [{"name": "suite"}]})
    for i in range(4):
        peak = 512 if i in valid else 32
        measurement = Observation(
            phase="execution",
            component="request",
            peak=Limits(memory_mib=peak),
            reliable=True,
            eligible=["memory_mib"],
            sample_count=10,
        )
        monkeypatch.setattr(accounting, "summaries", lambda *_a, value=measurement, **_kw: [value])
        if i == 0:
            stage((runner, first, locked, make, original))
        with make().ownership() as engine:
            if i == 0:
                pid = original
                attempts.append(first.active.id)
                # The older scheduler recorded this prior outage as resolved by the first receipt.
                engine.snapshot.incidents["prior"] = Incident(
                    endpoint="test",
                    at="2025-01-01T00:00:00Z",
                    resolve_on=["successful_run"],
                    resolution=engine.snapshot.latest_success["test"],
                )
            else:
                pid = engine.submit(plan, "test", rerun=True)
                work = engine.issue()
                attempts.append(work.active.id)
                stage((runner, work, locked, make, pid))
                engine.finish(work.active, runner.recover(work.active, work.job, work.native))
            plans.append(pid)
            stable[pid] = (engine.archive.folder(pid) / "manifest.json").read_bytes()
            # Simulate the prior version's snapshot at the upgrade boundary.
            engine.snapshot.grade_policy_checked = i != 3
            engine._save()
    rejected = {key for i, key in enumerate(attempts) if i not in valid}
    monkeypatch.setattr(
        termination,
        "legacy_faults",
        lambda folder, _score: {3: "response_incomplete"} if folder.name in rejected else {},
    )
    untouched = make().store.current.read_bytes()
    offline = make().prepare(plan, "test", rerun=True)
    assert make().store.current.read_bytes() == untouched
    for _ in range(2):
        with make().ownership() as engine:
            assert engine.snapshot.grade_policy_checked
            fresh = engine.prepare(plan, "test", rerun=True)
            assert offline.jobs[0]["incremental"] == fresh.jobs[0]["incremental"]
            for pid in plans:
                assert stable[pid] == (engine.archive.folder(pid) / "manifest.json").read_bytes()
            incident = engine.archive.incidents()["prior"]
            if valid:
                assert incident.resolution.evidence == attempts[valid[0]]
                assert engine.snapshot.latest_success["test"].evidence == attempts[valid[-1]]
            else:
                assert not incident.resolution and "test" not in engine.snapshot.latest_success
            assert sum(map(len, engine.durations.samples.values())) == len(valid)
            assert all(sample.count == len(valid) for sample in engine.snapshot.history.values())
    with make().ownership() as engine:
        engine.submit(plan, "test", rerun=True)
        work = engine.issue()
        size = next(row for row in work.active.claim.sizing if row.metric == "memory_mib")
        assert size.count == len(valid)
        assert size.reserved == (666 if len(valid) >= 3 else 128)


@pytest.mark.parametrize("restored", [False, True])
def test_rebuild_keeps_pressure_identity_without_counting_prior_peaks(engine, single, restored):
    from llm_analysis.config import Limits
    from llm_analysis.resources import Observation, learn, rebuild_sizing

    job = engine.prepare(single, EP).spec.jobs[0]
    part = next(iter(job.requirements.phases.values()))[0]
    part.maximum.memory_mib = None
    observed = Observation(
        phase=next(iter(job.requirements.phases)),
        component=part.id,
        peak=Limits(memory_mib=512),
        reliable=True,
    )
    impaired = observed.model_copy(update={"oom_events": 1})
    readings = {}
    learn(readings, job, [impaired], valid=False)
    before = next(v.review_id for v in readings.values() if v.review_id)
    events = [(job, [], [observed], True)] * 3
    if restored:
        events.append((job, [], [impaired], False))
    rebuild_sizing(readings, events)
    assert [(v.review_id, v.count) for v in readings.values() if v.review_id] == [(before, 0)]


@pytest.mark.parametrize("old_hold", [True, False])
@pytest.mark.parametrize("source", ["reviewed", "calibrated", "minimum"])
def test_claim_decisions_control_learning_across_a_pause(engine, single, old_hold, source):
    from llm_analysis.config import Limits
    from llm_analysis.resources import Observation, Sizing, learn, rebuild_sizing

    job = engine.prepare(single, EP).spec.jobs[0]
    phase, parts = next(iter(job.requirements.phases.items()))
    parts[0].maximum.memory_mib = None
    component = parts[0].id
    observed = Observation(
        phase=phase, component=component, peak=Limits(memory_mib=512), reliable=True
    )
    impaired = observed.model_copy(update={"oom_events": 1})
    readings = {}
    learn(readings, job, [impaired], valid=False)
    initial = next(v.review_id for v in readings.values() if v.review_id)
    row = Sizing(
        phase=phase,
        component=component,
        metric="memory_mib",
        source=source,
        review_id=initial,
        reserved=256,
        count=0,
        peak=None,
    )
    if old_hold:
        learn(readings, job, [impaired], valid=False)
    current = next(v.review_id for v in readings.values() if v.review_id)
    # Stamps for an unrelated component or metric cannot clear this restriction.
    for changes in ({"component": "other"}, {"metric": "disk_mib"}, {"phase": "other"}):
        learn(readings, job, [observed], valid=True, decisions=[row.model_copy(update=changes)])
        assert next(v.count for v in readings.values() if v.review_id) == 0
    events = [(job, [], [impaired], False)] + [(job, [row], [observed], True)] * 3
    for _ in range(2):
        rebuild_sizing(readings, events)
        peak = next(v for v in readings.values() if v.review_id)
        assert peak.review_id == current and peak.count == (0 if old_hold else 3)
        assert peak.peak == (0 if old_hold else 512)
    # An additional valid peak must still increase the reservation even if the
    # current settings no longer need to carry the old operator approval.
    learn(
        readings,
        job,
        [observed.model_copy(update={"peak": Limits(memory_mib=768)})],
        valid=True,
        decisions=[row],
    )
    latest = next(v for v in readings.values() if v.review_id)
    assert latest.peak == (0 if old_hold else 768)
