"""Reviewed capacity reuse never grants an observation or an engine promotion."""

import asyncio

import httpx
import pytest
from base_helpers import configuration, run_base
from conftest import EXAMPLES
from synthetic_endpoint import SyntheticEndpoint
from test_comparison import Overlap

from llm_analysis.application import application
from llm_analysis.base.evidence import observations
from llm_analysis.base.replay import update_profile
from llm_analysis.base.runner import BaseRunner
from llm_analysis.config import Plan
from llm_analysis.execution import simulated_usage
from llm_analysis.files import Invalid, load_config, now, read_config, read_json, write_json
from llm_analysis.installation import load_workspace
from llm_analysis.planning import resolve, validate_resume

ALL = ["load", "capacity", "retrieval", "functional", "numerical", "performance"]
SAMPLE = "sample"


def deployment(version="1.0", build=1):
    return {
        "engine": "example",
        "model_revision": "r1",
        "engine_version": version,
        "quantization": "fp16",
        "hardware": "4 x test gpu",
        "serving_settings": {
            "kernel_revision": f"kernel-{build}",
            "build": f"build-{build}",
            "gpu_count": 4,
            "device_layout": "replicated",
            "kv_cache": "fp16",
            "runtime": "test-v1",
            "vision": True,
        },
    }


def plan():
    return load_config(EXAMPLES / "base-plan.yaml", Plan)


@pytest.fixture
def original(tmp_path):
    root, path, _, result = run_base(
        tmp_path / "original",
        categories=["capacity", "retrieval"],
        endpoint={"deployment": deployment()},
    )
    assert result.complete
    return root, path


def bind(directory, original, *, categories=ALL, endpoint=None, settings=None, review=None):
    root, path = original
    candidate = configuration(
        directory,
        categories=categories,
        settings=settings,
        endpoint={"deployment": deployment("1.1", 2), **(endpoint or {})},
    )
    statement = read_config(EXAMPLES / "capacity-review.yaml")
    statement.update(
        run_id=read_json(root / "manifest.json")["run_id"], attempt_id=path.name, reviewed_at=now()
    )
    statement.update(review or {})
    write_json(directory / "review.json", statement)
    write_json(
        candidate,
        {
            **read_json(candidate),
            "capacity_reviews": {SAMPLE: {"archive": str(root), "review": "review.json"}},
        },
    )
    return candidate


@pytest.fixture
def setup(original, tmp_path):
    return bind(tmp_path / "new", original)


def decision(path):
    return resolve(load_workspace(path), plan(), SAMPLE).jobs[0].capacity_review


def execute(config, server=None):
    ws = load_workspace(config)
    root = config.parent
    service = application(ws, root)
    runner = BaseRunner(ws, root, transport=httpx.MockTransport(server or Overlap()))
    service.engine.usage = simulated_usage
    with service.engine.ownership() as engine:
        preview = engine.prepare(plan(), SAMPLE).summary()
        pid = engine.submit(plan(), SAMPLE, rerun=True)
        work = engine.issue()
        assert preview["jobs"][0]["capacity_review"] == work.job.capacity_review.summary()
        out = asyncio.run(runner(work))
        engine.finish(work.active, out)
        engine.archive.verify(pid)
        folder = engine.archive.folder(pid)
        native = folder / "native" / work.job.id / work.active.id
        index = read_json(native / "index.json")
        return folder, native, index, observations(native), out.result


def test_compute_only_is_reviewed_and_all_repeats_are_real(setup, original):
    received = decision(setup)
    assert received.mode == "conditional", received.reason
    proof = received.proof
    assert proof.review.attempt_id == original[1].name
    assert proof.review.run_id == original[0].name
    assert [(p.parallelism, p.context) for p in proof.observations] == [(1, 3072), (4, 2048)]
    folder, path, index, cases, result = execute(setup)
    assert result.complete
    assert result.measurements["capacity_source"] == "inherited"
    assert index["capacity_review"]["outcome"] == "inherited", index["capacity_review"]
    assert not index["verified_points"] and len(index["inherited_points"]) == 2
    assert all(c["case"]["family"] != "capacity" for c in cases)
    assert any(c["case"]["scenario"] == "decode" and c["case"]["parallelism"] == 4 for c in cases)
    assert any(
        c["case"]["family"] == "performance" and c["case"]["parallelism"] == 4 for c in cases
    )
    assert any(c["case"]["family"] == "retrieval" and c["case"]["context"] == 3072 for c in cases)
    assert not (path / "discovery.json").exists()
    with pytest.raises(Invalid, match="No consistent"):
        update_profile(folder, path.name, setup.parent / "endpoint.json", setup.parent / "out.json")
    assert not (setup.parent / "out.json").exists()
    raw = (folder / "plan.yaml").read_text()
    assert "complete_diff_sha256" in raw and str(setup.parent) not in raw
    assert "temporary-secret" not in raw and str(original[0]) not in raw


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("wrong_run", "different_or_unfinished_source"),
        ("wrong_attempt", "missing_original_attempt"),
        ("lost_review", "review_unavailable"),
        ("bad_review", "review_unavailable"),
        ("unreviewed", "unconfirmed_change_scope"),
        ("memory", "insufficient_headroom"),
        ("too_early", "review_predates_measurement"),
        ("startup", "unconfirmed_startup_limits"),
        ("local", "resource_requirements_changed"),
        ("workspace", "resource_requirements_changed"),
        ("spill_read", "compiler_spills"),
        ("spill_write", "compiler_spills"),
        ("missing_vision", "unconfirmed_change_scope"),
        ("missing_identity", "incomplete_target_identity"),
        ("missing_diff", "review_unavailable"),
        ("incorrect_hash", "review_unavailable"),
        ("wrong_candidate", "different_configuration"),
        ("unknown_check", "review_unavailable"),
        ("missing_check", "unconfirmed_change_scope"),
    ],
)
def test_unusable_engineering_evidence_runs_with_discovery(setup, kind, reason):
    path = setup.parent / "review.json"
    d = read_json(path)
    if kind == "wrong_run":
        d["run_id"] = "new"
    elif kind == "wrong_attempt":
        d["attempt_id"] = "no-attempt"
    elif kind == "unreviewed":
        d["compute_only"] = False
    elif kind == "memory":
        d["candidate"]["minimum_free_mib"] = 1023
    elif kind == "too_early":
        d["reviewed_at"] = "2000-01-01T00:00:00+00:00"
    elif kind == "startup":
        d["startup_verified"] = False
    elif kind in ("local", "workspace"):
        d["candidate"][kind + "_bytes"] += 1
    elif kind == "spill_read":
        d["reference"]["spill_load_bytes"] = 8
    elif kind == "spill_write":
        d["candidate"]["spill_store_bytes"] = 8
    elif kind == "missing_vision":
        d["unchanged"].remove("vision_residency")
    elif kind == "missing_identity":
        d["target"].pop("build")
    elif kind == "missing_diff":
        d.pop("complete_diff_sha256")
    elif kind == "incorrect_hash":
        d["correctness_sha256"] = "."
    elif kind == "wrong_candidate":
        d["target"]["engine_version"] = "x"
    elif kind == "unknown_check":
        d["unchanged"].append("something")
    elif kind == "missing_check":
        d["unchanged"].remove("scheduling")
    if kind == "lost_review":
        path.unlink()
    elif kind == "bad_review":
        path.write_text("invalid")
    else:
        write_json(path, d)
    checked = decision(setup)
    assert checked.mode == "recheck" and not checked.proof
    assert checked.reason == reason


@pytest.mark.parametrize(
    "field,value",
    [
        ("device_layout", "new"),
        ("gpu_count", 3),
        ("gpu_count", 4.0),
        ("vision", False),
        ("kv_cache", "int8"),
        ("attention", "flash"),
        ("compiler", "new"),
        ("runtime", "test-v2"),
        ("parallelism", 4),
        ("kernel_revision", "x"),
        ("build", "v3"),
        ("hardware", "other"),
        ("model_revision", "r2"),
        ("quantization", "int8"),
    ],
)
def test_changed_configuration_cannot_inherit(setup, field, value):
    path = setup.parent / "endpoint.json"
    profile = read_json(path)
    deployment = profile["deployment"]
    target = deployment if field in deployment else deployment["serving_settings"]
    target[field] = value
    write_json(path, profile)
    assert decision(setup).reason == "different_configuration"


@pytest.mark.parametrize(
    "kind",
    [
        "address",
        "key",
        "same",
        "settings",
        "review",
        "missing",
        "deleted",
        "tamper",
        "caps",
        "effort",
    ],
)
def test_restart_identity_and_evidence(original, setup, kind):
    ws = load_workspace(setup)
    spec = resolve(ws, plan(), SAMPLE)
    saved = spec.jobs[0]
    assert saved.capacity_review.proof
    ep = setup.parent / "endpoint.json"
    path = setup.parent / "review.json"
    if kind in ("key", "address", "caps", "effort", "settings"):
        config = read_json(ep)
        if kind == "key":
            config["endpoint"]["api_key"] = "new-secret"
        elif kind == "address":
            config["endpoint"]["base_url"] = "https://example.invalid:1212/v1"
        elif kind == "settings":
            config["interface"]["framing_tokens"] = 3
        elif kind == "effort":
            config["reasoning_effort"] = "high"
        else:
            config["operator_limits"][0]["context"] = 2048
        write_json(ep, config)
    if kind == "review":
        write_json(path, {**read_json(path), "reviewer": "other"})
    if kind == "missing":
        path.unlink()
    if kind in ("tamper", "deleted"):
        entry = original[1] / "case-000000" / "response-0.json"
        if kind == "tamper":
            entry.write_text("{}")
        else:
            entry.unlink()
    if kind in ("missing", "review", "tamper", "deleted"):
        assert not resolve(ws, plan(), SAMPLE).jobs[0].capacity_review.proof
    fresh = load_workspace(setup)
    job = resolve(fresh, plan(), SAMPLE).jobs[0]
    if kind in ("address", "key", "same"):
        assert job.identity == saved.identity
        validate_resume(fresh, spec)
    else:
        assert job.identity != saved.identity
        if kind != "review":
            assert not job.capacity_review.proof
        with pytest.raises(Invalid):
            validate_resume(fresh, spec)


@pytest.mark.parametrize(
    "kind",
    [
        "no_perf",
        "no_numerical",
        "no_retrieval",
        "no_trace",
        "no_hardware",
        "no_batch",
        "single",
        "inactive",
    ],
)
def test_incomplete_measurement_plan(setup, kind):
    path = setup.parent / "profile.json"
    ep = setup.parent / "endpoint.json"
    cfg = read_json(path)
    profile = read_json(ep)
    if kind == "no_trace":
        profile["interface"]["decode_trace"] = False
    elif kind == "no_hardware":
        profile["deployment"].pop("hardware")
    elif kind == "no_batch":
        cfg["numerical"]["concurrent"] = False
    elif kind == "single":
        cfg["numerical"]["layouts"] = [[0]]
    else:
        cfg["categories"].remove(
            {
                "no_perf": "performance",
                "no_retrieval": "retrieval",
                "no_numerical": "numerical",
                "inactive": "capacity",
            }[kind]
        )
    write_json(ep, profile)
    write_json(path, cfg)
    if kind == "inactive":
        with pytest.raises(Invalid, match="capacity checks"):
            load_workspace(setup)
    else:
        assert decision(setup).mode == "recheck"


@pytest.mark.parametrize(
    "kind",
    [
        "bad_review",
        "serialized",
        "wrong_answer",
        "cutoff",
        "weaker_trace",
        "other_machine",
        "missing_rate",
    ],
)
def test_failed_checks_trigger_real_discovery(setup, kind):
    class Mixed(Overlap):
        def respond(self, body, headers):
            code, data = super().respond(body, headers)
            if kind == "weaker_trace" and len(body.get("streams", [])) > 1:
                data["steps"][0]["members"].pop()
            if kind == "other_machine" and body.get("tools"):
                data["system_fingerprint"] = "other"
            if (
                kind == "missing_rate"
                and body.get("stream")
                and len(body.get("prompt", [])) == 1500
            ):
                data["usage"]["completion_tokens"] = 0
            return code, data

    if kind == "bad_review":
        (setup.parent / "review.json").unlink()
    server = Mixed(serialized=kind == "serialized", wrong_answers=kind == "wrong_answer")
    if kind == "cutoff":
        server.cutoff = 2450
    _, native, index, rows, result = execute(setup, server)
    assert (native / "discovery.json").exists()
    assert any(r["case"]["family"] == "capacity" for r in rows)
    assert not index["inherited_points"]
    receipt = index["capacity_review"]
    assert receipt["outcome"] == "direct_check"
    if kind == "bad_review":
        assert receipt["mode"] == "recheck" and not receipt["recheck_reason"] and result.complete
    else:
        assert receipt["mode"] == "conditional" and receipt["recheck_reason"]
    if kind == "wrong_answer":
        assert not any(r["finding"]["verdict"] == "capacity_failure" for r in rows)
        assert any(r["details"].get("retrieval_accuracy") == 0.8 for r in rows)
        assert len(index["verified_points"]) == 2 and result.complete
    if kind == "cutoff":
        assert any(r["finding"]["verdict"] == "capacity_failure" for r in rows)
        assert all(p["context"] <= 2450 for p in index["verified_points"])
        assert any(
            c["case"]["context"] == 2304
            and c["case"]["records"]
            and c["finding"]["verdict"] == "confirmed"
            for c in rows
        )
        assert not result.complete
    if kind == "other_machine":
        assert not result.complete and not index["verified_points"]
        assert "server_fingerprint_changed" in index["uncertainties"]
    if kind in ("weaker_trace", "serialized", "missing_rate"):
        assert not result.complete


def test_reuse_identity_includes_review_and_cannot_chain(setup, original):
    ws = load_workspace(setup)
    latest, path, _, _, _ = execute(setup)
    service = application(ws, setup.parent)
    service.engine.usage = simulated_usage
    scheduled = service.engine.prepare(plan(), SAMPLE)
    assert len(scheduled.reuse) == 1 and scheduled.jobs[0]["source_run_id"] == latest.name
    assert not service.engine.prepare(plan(), SAMPLE, rerun=True).reuse
    assert not service.engine.prepare(plan(), SAMPLE, effort="low").reuse
    new = setup.parent / "v3"
    third = bind(
        new,
        (latest, path),
        endpoint={"deployment": deployment("1.2", 3)},
        review={
            "target": {"engine_version": "1.2", "build": "build-3", "kernel_revision": "kernel-3"}
        },
    )
    assert decision(third).reason == "inconclusive_or_inherited_source"
    raw = read_json(setup)
    raw.pop("capacity_reviews")
    write_json(setup, raw)
    engine = application(load_workspace(setup), setup.parent).engine
    engine.usage = simulated_usage
    assert not engine.prepare(plan(), SAMPLE).reuse


def test_offline_provenance_matches_only_fresh_observations(original, setup):
    from llm_analysis.analysis.compare import compare
    from llm_analysis.analysis.probes import Series
    from llm_analysis.analysis.query import query
    from llm_analysis.analysis.records import Reader
    from llm_analysis.render import page

    candidate, _, _, cases, _ = execute(setup)
    comparison = compare(Reader(), original[0], candidate)
    record = comparison.records[candidate.name]
    data = record.definitions["capacity_reviews"][0]
    assert data["source"] == original[0].name and data["outcome"] == "inherited"
    assert any(d.field.startswith("definitions.capacity_reviews") for d in comparison.differences)
    assert {"inherited_points", "source_manifest_sha256"} <= next(
        iter(record.capabilities.values())
    ).keys()
    pair = setup.parent / "comparison.json"
    write_json(pair, comparison.model_dump())
    assert "Capacity inherited" in page(pair).html()
    result = query(setup.parent, [candidate], where=["capacity_review.outcome=inherited"])
    assert len(result.rows) == len(cases)
    assert all(r.dimensions["original_family"] != "capacity" for r in result.rows)
    readings = Series.load(Reader().measurement(candidate))
    assert len(readings.probes) + len(readings.skipped) == len(cases)
    assert all(p.evidence.startswith(candidate.name + "/") for p in readings.probes)


def test_review_source_remains_pinned_during_pause_and_after_publication(tmp_path, original):
    from test_retention import remove

    from llm_analysis.retention.manage import manage

    config = bind(tmp_path / "original", original)
    service = application(load_workspace(config), config.parent)
    service.engine.usage = simulated_usage
    with service.engine.ownership() as engine:
        pid = engine.submit(plan(), SAMPLE)
        engine.control("pause", pid)
    assert manage(config.parent, remove("run", original[0].name, False))["blockers"] == [
        "active_or_paused_plan"
    ]
    with service.engine.ownership() as engine:
        engine.control("resume", pid)
        work = engine.issue()
        runner = BaseRunner(
            service.engine.workspace,
            config.parent,
            transport=httpx.MockTransport(Overlap()),
        )
        engine.finish(work.active, asyncio.run(runner(work)))
        engine.archive.verify(pid)
    preview = manage(config.parent, remove("run", original[0].name, False))
    assert preview["blockers"] and not preview["applied"]


@pytest.mark.parametrize("conditional", [False, True])
def test_worker_uses_the_verified_decision_without_coordinator_paths(setup, tmp_path, conditional):
    from dataclasses import replace

    from test_remote import pair, remote_submit, running, wait_for

    from llm_analysis.files import canonical

    ws = load_workspace(setup)
    agent, cluster, link = pair(replace(ws, capacity_reviews={}) if conditional else ws, tmp_path)
    cluster.engine.workspace = replace(
        cluster.engine.workspace, capacity_reviews=ws.capacity_reviews if conditional else {}
    )
    agent.executor.base.transport = httpx.MockTransport(Overlap())
    agent.executor.usage = simulated_usage

    async def perform():
        async with running(agent, cluster):
            pid = await remote_submit(cluster, plan(), SAMPLE)
            await wait_for(lambda: pid not in cluster.engine.plans, seconds=75)
            engine = cluster.engine
            assert engine.archive.verify(pid).status == "completed"
            index = read_json(next(engine.archive.folder(pid).rglob("index.json")))
            if conditional:
                assert index["capacity_review"]["outcome"] == "inherited"
            else:
                assert "capacity_review" not in index and len(index["verified_points"]) == 2
            called = next(cmd for cmd in link.calls if cmd.action == "dispatch")
            serialized = canonical(called.model_dump())
            assert (b"complete_diff_sha256" in serialized) == conditional
            assert b"temporary-secret" not in serialized
            assert str(tmp_path).encode() not in serialized
            await wait_for(lambda: not agent.entries)

    asyncio.run(perform())


@pytest.mark.parametrize(
    "when,reason",
    [
        ("2999-01-01T00:00:00Z", "review_in_future"),
        ("0001-01-01T00:00:00+01:00", "review_unavailable"),
    ],
)
def test_unusable_date_means_direct_measurement(setup, when, reason):
    path = setup.parent / "review.json"
    write_json(path, {**read_json(path), "reviewed_at": when})
    assert decision(setup).reason == reason


def test_output_split_must_match_source(original, tmp_path):
    setup = bind(tmp_path / "split", original, settings={"reserved_output": 256})
    assert decision(setup).reason == "boundary_reservation_changed"
    review = decision(bind(tmp_path / "same", original))
    from llm_analysis.base.review import validate_decision

    ws = load_workspace(tmp_path / "same" / "installation.json")
    checks = resolve(ws, plan(), SAMPLE)
    p = review.proof.observations[0]
    p.input_tokens -= 1
    p.reserved_output += 1
    with pytest.raises(Invalid):
        validate_decision(review, ws.profile(SAMPLE), ws.measurements, checks.jobs[0].generation)


def test_partial_attachment_is_a_direct_recheck(setup):
    class Missing(Overlap):
        def respond(self, body, headers):
            status, data = super().respond(body, headers)
            if len(body.get("prompt", [])) == 3072 - 128:
                data["llm_analysis"].pop("reserved_output", None)
                data["llm_analysis"].get("residency", {}).pop("reserved_output", None)
            return status, data

    _, _, index, _, out = execute(setup, Missing())
    assert index["capacity_review"]["outcome"] == "direct_check"
    assert index["capacity_review"]["recheck_reason"] == "output_reservation_unverified"
    assert not out.complete


def test_reject_serial_performance_even_if_numerical_batches_are_valid(setup):
    _, _, index, _, _ = execute(setup, SyntheticEndpoint())
    assert index["capacity_review"]["outcome"] == "direct_check"
    assert index["capacity_review"]["recheck_reason"] == "unverified_performance_overlap"


@pytest.mark.parametrize("first_repeat", [False, True])
def test_review_source_lost_before_dispatch_blocks_one_plan(setup, original, first_repeat):
    ws = load_workspace(setup)
    service = application(ws, setup.parent)
    service.engine.usage = simulated_usage
    job = plan()
    job.measurements[0].repetitions = 2
    with service.engine.ownership() as engine:
        pid = engine.submit(job, SAMPLE)
        if first_repeat:
            work = engine.issue()
            runner = BaseRunner(ws, setup.parent, transport=httpx.MockTransport(Overlap()))
            engine.finish(work.active, asyncio.run(runner(work)))
        (original[1] / "case-000000" / "response-0.json").unlink()
        assert engine.issue() is None
        assert engine.plans[pid].blocked == "configuration_changed"
        assert not engine.running
        engine.control("cancel", pid)


def test_reader_discloses_missing_checked_and_corrupt_evidence(original, setup, tmp_path):
    import shutil

    from llm_analysis.analysis.probes import Series
    from llm_analysis.analysis.query import query
    from llm_analysis.analysis.records import Reader
    from llm_analysis.files import IntegrityError

    candidate, *_ = execute(setup)
    received = Series.load(Reader().measurement(candidate))
    assert (
        received.probes
        and received.record.definitions["capacity_reviews"][0]["source_status"] == "unavailable"
    )
    items = query(tmp_path, [candidate], where=["capacity_review.source_status=unavailable"])
    assert items.rows
    dest = tmp_path / "received" / original[0].name
    shutil.copytree(original[0], dest)
    s = Series.load(Reader(sources=[dest.parent]).measurement(candidate))
    assert s.record.definitions["capacity_reviews"][0]["source_status"] == "verified"
    assert (
        s.record.dependencies[dest.name]
        == next(iter(s.record.capabilities.values()))["source_manifest_sha256"]
    )
    assert s.probes == received.probes
    next(dest.rglob("response-0.json")).write_text("{}")
    with pytest.raises(IntegrityError):
        Reader(sources=[dest.parent]).measurement(candidate)


@pytest.mark.parametrize("bad", ["malformed", "change", "warmup"])
def test_mixed_server_cannot_seed_capacity_reuse_or_export(tmp_path, bad):
    from llm_analysis.analysis.probes import Series
    from llm_analysis.analysis.records import Reader

    class Changed(Overlap):
        def respond(self, body, headers):
            status, data = super().respond(body, headers)
            if bad == "malformed" and body.get("tools"):
                data["system_fingerprint"] = 123
            if bad == "change" and headers.get("x-llm-analysis-size") == "4":
                data["system_fingerprint"] = "other"
            if (
                bad == "warmup"
                and body.get("stream")
                and len(body.get("prompt", [])) == 1500
                and not data["usage"]["prompt_tokens_details"]["cached_tokens"]
            ):
                data["system_fingerprint"] = "other"
            return status, data

    source, path, _, result = run_base(
        tmp_path / "first",
        Changed(),
        categories=ALL,
        endpoint={"deployment": deployment()},
        settings={"performance": {"lengths": [1500], "outputs": 40, "cache": ["warm"]}},
    )
    index = read_json(path / "index.json")
    assert result.grade_validity == "under_review" and not index["verified_points"]
    assert set(index["uncertainties"]) & {
        "server_fingerprint_changed",
        "unverified_server_fingerprint",
    }
    with pytest.raises(Invalid):
        update_profile(
            source, path.name, tmp_path / "first" / "endpoint.json", tmp_path / "never.json"
        )
    check = decision(bind(tmp_path / "second", (source, path)))
    assert check.mode == "recheck"
    ws = load_workspace(tmp_path / "first" / "installation.json")
    service = application(ws, tmp_path / "first")
    service.engine.usage = simulated_usage
    assert not service.engine.prepare(plan(), SAMPLE).reuse
    series = Series.load(Reader().measurement(source))
    assert series.probes and not any(p.verified for p in series.probes)


@pytest.mark.parametrize("route", ["retrieval", "prefill", "decode", "speed", "unknown", "mixed"])
def test_conflicting_capacity_verdict_cannot_pass_even_against_fill_only(setup, tmp_path, route):
    from llm_analysis.analysis.compare import compare
    from llm_analysis.analysis.evaluate import evaluate
    from llm_analysis.analysis.records import Reader
    from llm_analysis.protocols import Policy

    class RejectedOnce(Overlap):
        def respond(self, body, headers):
            prompt = body.get("prompt", [])
            if (
                (route == "retrieval" and len(prompt) == 3072 - 128 and b"code =" in bytes(prompt))
                or (route == "prefill" and body.get("logprobs") and len(prompt) == 3072 - 128)
                or (route == "decode" and len(body.get("streams", [])) == 4)
                or (route == "speed" and body.get("stream") and len(prompt) == 1500)
                or (route == "unknown" and body.get("tools"))
            ):
                return 400, {"error": {"code": "context_length_exceeded"}}
            if (
                route == "mixed"
                and body.get("stream")
                and len(prompt) == 1500
                and len(self.seen) > 0
                and body.get("slot_id") in (2, 3)
            ):
                if body["slot_id"] == 2:
                    return 429, {"error": {"code": "overload"}}
                return 400, {"error": {"code": "insufficient_kv_capacity"}}
            return super().respond(body, headers)

    candidate, path, index, _, out = execute(setup, RejectedOnce())
    assert (
        ("unknown_length_capacity_rejection" if route == "unknown" else "non_monotonic")
        in index["uncertainties"]
        and not index["verified_points"]
        and not out.complete
    )
    with pytest.raises(Invalid):
        update_profile(
            candidate, path.name, setup.parent / "endpoint.json", tmp_path / "not-written.json"
        )
    first = run_base(
        tmp_path / "baseline", categories=["capacity"], endpoint={"deployment": deployment()}
    )[0]
    pair = compare(Reader(), first, candidate)
    rule = Policy(
        id="capacity",
        version=1,
        mode="evaluate",
        rules={"verified_capacity": {"direction": "higher", "max_loss": 0, "unit": "absolute"}},
    )
    outcome = evaluate(pair, rule)
    assert outcome.status == "inconclusive" and outcome.exit_code == 3


def test_late_capacity_rechecks_are_scheduled_before_exact_replay(setup, tmp_path):
    source, path, index, rows, _ = execute(setup, Overlap(wrong_answers=True))
    assert index["capacity_review"]["outcome"] == "direct_check"
    _, _, replayed, out = run_base(
        tmp_path / "replay",
        Overlap(),
        categories=ALL,
        endpoint={"deployment": deployment()},
        replay=(source, path.name),
    )
    expected = [r["input_sha256"] for r in rows if r["case"]["family"] == "retrieval"]
    got = [r["input_sha256"] for r in replayed if r["case"]["family"] == "retrieval"]
    assert expected == got and got
    assert out.complete


@pytest.mark.parametrize("conditional", [False, True])
def test_archived_status_carries_the_effective_decision(setup, conditional):
    from llm_analysis.status import archived_status

    origin, *_ = execute(setup, Overlap(wrong_answers=not conditional))
    svc = application(load_workspace(setup), setup.parent)
    svc.engine.usage = simulated_usage
    with svc.engine.ownership() as engine:
        copy = engine.submit(plan(), SAMPLE)
        for pid in (origin.name, copy):
            status = archived_status(engine.archive, pid)
            entry = status["items"][0]
            assert bool(entry["reused_from"]) == (pid == copy)
            decision = entry["capacity_review"]
            assert decision["outcome"] == ("inherited" if conditional else "direct_check")
            assert decision["recheck_reason"] == (
                None if conditional else "incorrect_retrieval_answer"
            )


def test_reviewed_restricted_sweep_saves_requests_and_never_credits_an_omission(original, tmp_path):
    from llm_analysis.analysis.compare import compare
    from llm_analysis.analysis.evaluate import evaluate
    from llm_analysis.analysis.probes import Series
    from llm_analysis.analysis.records import Reader
    from llm_analysis.protocols import Policy

    full = Overlap()
    _, _, _, _, full_result = execute(bind(tmp_path / "full", original), full)
    short = Overlap()
    selected = bind(
        tmp_path / "short", original, settings={"retrieval": {"sweep_parallelism": [1]}}
    )
    folder, _, index, rows, result = execute(selected, short)
    assert full_result.complete and result.complete and len(short.seen) == len(full.seen) - 4
    assert index["capacity_review"]["outcome"] == "inherited"
    assert not index["verified_points"] and len(index["inherited_points"]) == 2
    assert {r["case"]["parallelism"] for r in rows if r["case"]["family"] == "retrieval"} == {1}
    assert {"decode", "prose", "code"}.issubset(
        {r["case"]["scenario"] for r in rows if r["case"]["parallelism"] == 4}
    )
    series = Series.load(Reader().measurement(folder))
    assert {p.case.parallelism for p in series.probes if p.verified} == {1}
    pair = compare(Reader(), original[0], folder)
    assert pair.summary["coverage"]["verified_capacity"] == {"matched": 2, "required": 3}
    outcome = evaluate(
        pair,
        Policy(
            id="capacity",
            version=1,
            mode="evaluate",
            rules={"verified_capacity": {"direction": "higher", "max_loss": 0, "unit": "absolute"}},
        ),
    )
    assert outcome.status == "inconclusive" and outcome.exit_code == 3


def test_restricted_sweep_requires_longest_boundary_or_rechecks(original, tmp_path):
    selected = bind(
        tmp_path / "short", original, settings={"retrieval": {"sweep_parallelism": [4]}}
    )
    assert decision(selected).reason == "missing_long_retrieval"
    _, _, index, rows, result = execute(selected)
    assert result.complete and index["capacity_review"]["outcome"] == "direct_check"
    assert {r["case"]["parallelism"] for r in rows if r["case"]["family"] == "capacity"} == {1, 4}


@pytest.mark.parametrize("counts", [[], [0], [1, 1], [4, 1], [2], [1, 4, 8]])
def test_invalid_restricted_sweep_fails_during_resolution(tmp_path, original, counts):
    path = bind(tmp_path / "new", original, settings={"retrieval": {"sweep_parallelism": counts}})
    with pytest.raises(Invalid):
        decision(path)


def test_historical_conflicting_evidence_does_not_qualify(tmp_path, monkeypatch):
    from llm_analysis.analysis.compare import compare
    from llm_analysis.analysis.evaluate import evaluate
    from llm_analysis.analysis.probes import Series
    from llm_analysis.analysis.records import Reader
    from llm_analysis.base.consistency import CapacityChecks
    from llm_analysis.protocols import Policy

    class Historical(Overlap):
        def respond(self, body, headers):
            if len(body.get("prompt", [])) == 2048:
                return 400, {"error": {"code": "context_length_exceeded"}}
            return super().respond(body, headers)

    with monkeypatch.context() as old:
        # Simulate the older writer. Its unmodified, sealed files lack the uncertainty.
        old.setattr(CapacityChecks, "problem", property(lambda self: None))
        candidate, path, _, _ = run_base(
            tmp_path / "older", Historical(), categories=["capacity", "retrieval"]
        )
    archived = read_json(path / "index.json")
    assert len(archived["verified_points"]) == 2 and not archived["uncertainties"]
    with pytest.raises(Invalid, match="No consistent"):
        update_profile(
            candidate, path.name, tmp_path / "older" / "endpoint.json", tmp_path / "refused.json"
        )
    series = Series.load(Reader().measurement(candidate))
    assert not any(p.verified for p in series.probes)
    capability = next(iter(series.record.capabilities.values()))
    assert not capability["verified_points"] and "non_monotonic" in capability["uncertainties"]
    source = run_base(
        tmp_path / "prior", categories=["capacity", "retrieval"], settings={"minimum_length": 4096}
    )[0]
    pair = compare(Reader(), source, candidate)
    rule = Policy(
        id="capacity",
        version=1,
        mode="evaluate",
        rules={"verified_capacity": {"direction": "higher", "max_loss": 0, "unit": "absolute"}},
    )
    assert evaluate(pair, rule).status == "inconclusive"


def test_mixed_server_across_tool_and_decode_cannot_pass_policy(tmp_path):
    from llm_analysis.analysis.compare import compare
    from llm_analysis.analysis.evaluate import evaluate
    from llm_analysis.analysis.probes import Series
    from llm_analysis.analysis.records import Reader
    from llm_analysis.analysis.rows import base_rows
    from llm_analysis.protocols import Policy

    class Drift(Overlap):
        def respond(self, body, headers):
            code, data = super().respond(body, headers)
            if body.get("tools") or len(body.get("streams", [])) == 4:
                data["system_fingerprint"] = "other-machine"
            return code, data

    left = run_base(tmp_path / "left", Overlap(), categories=ALL)[0]
    right = run_base(tmp_path / "right", Drift(), categories=ALL)[0]
    data = Reader().measurement(right)
    series = Series.load(data)
    assert series.probes and all(p.unstable and not p.ok for p in series.probes)
    assert all(
        r.status in ("skipped", "inconclusive") and r.observation_id is None
        for r in base_rows(data)
    )
    pair = compare(Reader(), left, right)
    for name in (
        "deterministic_mismatch_rate",
        "first_choice_mismatch_rate",
        "aggregate_tokens_per_second",
    ):
        rule = (
            {"max_value": 0}
            if "mismatch" in name
            else {"direction": "higher", "max_loss": 0, "unit": "absolute"}
        )
        policy = Policy(id="mixed", version=1, mode="evaluate", rules={name: rule})
        assert pair.summary["coverage"][name]["matched"] == 0
        assert evaluate(pair, policy).status == "inconclusive"
