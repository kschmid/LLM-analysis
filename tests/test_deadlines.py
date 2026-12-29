"""Cross-check the clocks a harness exposes, the relay enforces, and a report attributes."""

import asyncio

import h11
import httpx
import pytest
from conftest import EP, EXAMPLES, ZERO
from pydantic import ValidationError
from test_initialization import fake_probe, packages, prepared, recipe_data  # noqa:F401
from test_loca import recipe
from test_native_relay import answer, question, work  # noqa:F401

from llm_analysis.artifacts import DatasetCache
from llm_analysis.bench import evalscope, host, loca, prepare, relay, telemetry
from llm_analysis.bench.models import Locked, Recipe
from llm_analysis.bench.runner import NativeRunner
from llm_analysis.cli import _show_status
from llm_analysis.config import Definition, Plan, RequestDeadline
from llm_analysis.deadlines import evalscope_clocks
from llm_analysis.files import (
    IntegrityError,
    Invalid,
    canonical,
    load_config,
    read_json,
    write_json,
)
from llm_analysis.installation import load_workspace
from llm_analysis.planning import resolve
from llm_analysis.request_parameters import sampling
from llm_analysis.scheduler import Scheduler
from llm_analysis.status import archived_status, status

RULE = {"kind": "published", "source": "https://protocol.example.invalid/budget", "revision": "r2"}


def prepared_workspace(tmp_path, output):
    endpoint = tmp_path / "endpoint.json"
    write_json(
        endpoint,
        {
            "id": EP,
            "endpoint": {"base_url": "https://api.example.invalid/v1", "model": "sample"},
            "interface": {"input_mode": "chat", "count_route": "analysis/count"},
            "operating_points": [
                {"parallelism": 1, "context": 32768},
                {"parallelism": 4, "context": 8192},
            ],
        },
    )
    config = tmp_path / "site.json"
    write_json(
        config,
        {
            "inventory": str(EXAMPLES / "workers.yaml"),
            "endpoints": [endpoint.name],
            "prepared": [{"lock": output.name, "venv": "venv"}],
            "reasoning_effort": "medium",
        },
    )
    return load_workspace(config)


@pytest.mark.parametrize("clock", ["legacy", "request", "review"])
@pytest.mark.parametrize("low", [False, True])
def test_native_clock_reaches_admission_on_current_and_older_locks(
    request, tmp_path, monkeypatch, clock, low
):
    initialize, output, root = request.getfixturevalue("prepared")
    if low:
        data = recipe_data()
        data["definition"]["llm_activity"] = "low"
        write_json(tmp_path / "spec.json", data)

    def native(*args):
        reply = fake_probe(*args)
        if clock == "review":
            reply["definition"]["review_timeout"] = seconds
        elif clock == "request":
            reply["settings"]["generation_config"] = {"timeout": seconds}
        else:
            reply["settings"]["timeout"] = seconds
        return reply

    monkeypatch.setattr(evalscope, "probe", native)
    seconds = 73
    initialize()
    task = load_config(output, Locked).manifest.units["all"].task
    assert task.timed
    plan = Plan.model_validate(
        {"benchmarks": [{"name": "suite", "parallelism": 2, "repetitions": 2}]}
    )
    for previous in [False, True] if clock != "legacy" else [False]:
        if previous:
            manifest = load_config(output, Locked).manifest
            manifest.units["all"].task.timed = False
            write_json(output, Locked.seal(manifest).model_dump())
        ws = prepared_workspace(tmp_path, output)
        job = resolve(ws, plan, EP).jobs[0]
        assert job.timeouts == {"review" if clock == "review" else "request": seconds}
        assert job.requirements.exclusive == (not low)
        assert job.parallelism == (2 if low else 1)
        if clock != "review":
            assert job.sources["request_timeout"] == "framework"
        cache = DatasetCache(root / ws.storage.datasets.store)
        locked, venv = ws.prepared["suite"]
        prepare.check_native(locked, cache, venv, tmp_path)
    seconds = 74
    with pytest.raises(IntegrityError):
        prepare.check_native(locked, cache, venv, tmp_path)


@pytest.mark.parametrize("seconds", [True, "60", -1, float("nan"), float("inf"), []])
def test_non_numeric_or_negative_clock_is_not_a_usable_deadline(seconds):
    with pytest.raises(Invalid):
        evalscope_clocks({"settings": {"generation_config": {"timeout": seconds}}})


def test_each_clock_keeps_its_own_scope():
    data = {
        "settings": {"generation_config": {"timeout": 61}, "timeout": 61},
        "definition": {"review_timeout": 3600},
        "protocol": {"episode_seconds": 3800},
    }
    assert evalscope_clocks(data) == {"request": 61, "review": 3600, "episode": 3800}
    data["settings"]["timeout"] = 63
    with pytest.raises(Invalid):
        evalscope_clocks(data)
    data["settings"]["timeout"] = 61
    data["protocol"]["request_seconds"] = 60
    with pytest.raises(Invalid):
        evalscope_clocks(data)


@pytest.mark.parametrize("arch", ["arm64", "amd64"])
@pytest.mark.parametrize("revision", [None, "external-1"])
def test_resolve_only_selected_native_budget_and_hardware(
    tmp_path, request, monkeypatch, arch, revision
):
    initialize, output, root = request.getfixturevalue("prepared")

    def uneven(*args):
        reply = fake_probe(*args)
        for key in ["samples", "identities"]:
            if "blue" in reply[key]:
                reply[key]["blue"] = reply[key]["blue"][:1]
        return reply

    monkeypatch.setattr(evalscope, "probe", uneven)
    monkeypatch.setattr(host, "packages", packages)
    data = recipe_data()
    data["platform"] = "linux/" + arch
    data["definition"]["requirements"] = {"worker": {"arch": arch}}
    data["evalscope"]["split_subsets"] = True
    limit = {"source": RULE["source"], "scope": "task", "tokens": 55, "revision": revision}
    data["definition"]["generation"] = {"published_token_limits": [limit]}
    write_json(tmp_path / "spec.json", data)
    initialize()
    original = output.read_bytes()
    ws = prepared_workspace(tmp_path, output)
    runner = NativeRunner(ws, root)
    runner.runtime.verify()
    plan = Plan.model_validate({"benchmarks": [{"name": "suite", "tasks": ["blue"]}]})
    with Scheduler(
        ws, root, lambda w: runner.runtime.sample(w, preview=True), executor="application-v1"
    ).ownership() as engine:
        engine.submit(plan, EP)
        item = engine.issue()
        assert item.job.generation.published_token_limits[0].revision == (revision or "r1")
        assert item.protocol.definition.generation.published_token_limits[0].revision == revision
        assert item.active.claim.worker == ("worker-a" if arch == "arm64" else "worker-b")
        manifest = ws.prepared["suite"][0].manifest
        relay.compatible(item.profile, item.job.generation, manifest, task="blue")
        for task in ("red", "absent", None):
            with pytest.raises(Invalid):
                relay.compatible(item.profile, item.job.generation, manifest, task=task)
    assert output.read_bytes() == original


@pytest.mark.parametrize(
    "policy",
    [
        {"kind": "published"},
        {**RULE, "source": None},
        {**RULE, "revision": None},
        {**RULE, "source": "https://me:password@example.invalid/source"},
        {"kind": "guess"},
    ],
)
def test_reject_undocumented_published_deadline(policy):
    with pytest.raises(ValidationError):
        RequestDeadline.model_validate(policy)


def test_loca_uses_the_client_deadline_only():
    data = recipe_data()["definition"]
    with pytest.raises(ValidationError):
        Definition.model_validate({**data, "request_timeout_policy": RULE})
    explicit = Recipe.model_validate(
        recipe(request_timeout_seconds=60, request_timeout_policy=RULE)
    )
    with pytest.raises(Invalid, match="original client"):
        loca.protocol(explicit)
    explicit.definition.request_timeout_policy = RequestDeadline(kind="framework")
    assert loca.protocol(explicit)["request_seconds"] == 60


@pytest.mark.parametrize(
    "kind", ["default", "published", "framework", "local", "connection", "http", "count"]
)
def test_real_elapsed_deadline_is_never_an_outage_or_a_retry(tmp_path, request, kind):
    item = request.getfixturevalue("work")
    definition = item.protocol.definition
    definition.request_timeout_seconds = 1
    if kind == "published":
        definition.request_timeout_policy = RequestDeadline.model_validate(RULE)
    elif kind in ("local", "framework"):
        definition.request_timeout_policy = RequestDeadline(kind=kind)

    class Client:
        sent = False

        async def json(self, status, reply):
            self.status = status
            self.sent = True

    async def transport(req):
        if req.url.path.endswith("analysis/count"):
            if kind == "count":
                await asyncio.sleep(5)
            return httpx.Response(200, json={"prompt_tokens": 100})
        if kind == "connection":
            raise httpx.ConnectError("closed")
        if kind == "http":
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        await asyncio.sleep(5)
        return httpx.Response(200, json=answer())

    peer = Client()

    async def send():
        instance = relay.Relay(item, tmp_path, transport=httpx.MockTransport(transport))
        packet = h11.Request(
            method="POST", target="/v1/chat/completions", headers=[("Host", "localhost")]
        )
        try:
            await instance.handle(peer, packet, canonical(question()))
        finally:
            await instance.client.close()

    asyncio.run(send())
    row = read_json(item.native / "requests/000001.json")
    assert row["timeout_seconds"] == 1 and row["timeout_policy"] == sampling(row)["timeout_policy"]
    summary = telemetry.usage(item.native)
    issue = telemetry.issue(item.job, summary, harbor=False)
    if kind in ("connection", "http"):
        assert issue.category == "endpoint_unavailable" and issue.retryable
        return
    assert peer.status == 504
    assert not issue.retryable and issue.grade_validity == "ungraded"
    if kind == "published":
        assert issue.category == "published_limit" and row["timeout_policy"] == RULE
    else:
        assert issue.category == "infrastructure_failure"
    label = "local" if kind in {"default", "count"} else kind
    assert issue.reason == row["termination"] == label + "_request_deadline"


def test_concurrency_and_origin_in_live_and_archived_detail(engine, capsys):
    plan = load_config(EXAMPLES / "timed-plan.yaml", Plan)
    with engine.ownership():
        preview = engine.prepare(plan, EP).summary()["jobs"][0]
        pid = engine.submit(plan, EP)
        running = engine.issue()
        jid = running.job.id
        live = [status(engine, pid)["active_jobs"][0], status(engine, jid)]
        engine.finish(running.active, ZERO)
        while next_job := engine.issue():
            engine.finish(next_job.active, ZERO)
        archived = [
            archived_status(engine.archive, pid)["items"][0],
            archived_status(engine.archive, jid),
        ]
    for row in [preview, *live, *archived]:
        assert row["requested_parallelism"] == 6 and row["parallelism"] == 1
        assert row["isolation_reason"] == "high_llm_activity"
        assert row["request_timeout_kind"] == "local" and row["timeouts"]["request"] == 60
    _show_status(archived[1])
    output = capsys.readouterr().out
    assert "requested 6" in output and "request 60 (local)" in output


def test_equal_seconds_from_distinct_sources_do_not_compare(engine, tmp_path):
    from test_benchmark_comparison import join, metric
    from test_benchmark_report import NAME, obtain, run

    from llm_analysis.analysis.query import query

    bm = engine.workspace.definitions[NAME]
    bm.request_timeout_seconds = 45
    a = run(engine, [[ZERO, ZERO]])
    bm.request_timeout_policy = RequestDeadline.model_validate(RULE)
    b = run(engine, [[ZERO, ZERO]], reusing=True)
    jobs = obtain(b).jobs
    assert all(not job.reused and job.conditions["request_timeout_policy"] == RULE for job in jobs)
    assert metric(join(a, b)).missing == "not_comparable"
    result = query(tmp_path, [a, b], group_by=["timeouts.request_policy.kind"])
    assert {g.by["timeouts.request_policy.kind"] for g in result.groups} == {"published", "local"}


@pytest.mark.parametrize("activity", ["low", "high", "unknown"])
@pytest.mark.parametrize("source", ["legacy", "current", "explicit"])
def test_client_only_measurements_cannot_satisfy_relay_deadlines(
    request, tmp_path, monkeypatch, activity, source
):
    from llm_analysis import planning
    from llm_analysis.files import digest

    initialize, output, _ = request.getfixturevalue("prepared")
    data = recipe_data()
    data["definition"]["llm_activity"] = activity
    if source == "explicit":
        data["definition"]["request_timeout_seconds"] = 73
    write_json(tmp_path / "spec.json", data)

    def native(*args):
        reply = fake_probe(*args)
        if source == "legacy":
            reply["settings"]["timeout"] = 73
        else:
            reply["settings"]["generation_config"] = {"timeout": 73}
        return reply

    monkeypatch.setattr(evalscope, "probe", native)
    initialize()
    ws = prepared_workspace(tmp_path, output)
    plan = Plan.model_validate({"benchmarks": [{"name": "suite", "parallelism": 2}]})

    def client_only(record):
        if isinstance(record, dict) and "relay_deadline" in record:
            record = {k: v for k, v in record.items() if k != "relay_deadline"}
        return digest(record)

    with monkeypatch.context() as legacy:
        legacy.setattr(planning, "digest", client_only)
        saved = resolve(ws, plan, EP)
    current = resolve(ws, plan, EP)
    assert current.jobs[0].identity != saved.jobs[0].identity
    assert current.jobs[0].sources["request_timeout_scope"] == "relay_request"
    with pytest.raises(Invalid, match="identity changed"):
        planning.validate_resume(ws, saved)
    planning.validate_resume(ws, current)


@pytest.mark.parametrize("stop", ["before", "after_token", "after_usage", "complete", "disconnect"])
def test_stream_deadlines_retain_observed_data_but_never_certify_the_response(
    request, tmp_path, stop
):
    item = request.getfixturevalue("work")
    item.job.timeouts["request"] = 0.15
    packet = {"choices": [{"index": 0, "delta": {"content": "first"}, "finish_reason": None}]}
    usage = answer()
    choice = usage["choices"][0]
    choice["delta"] = choice.pop("message")

    class Events(httpx.AsyncByteStream):
        async def __aiter__(self):
            if stop == "before":
                await asyncio.sleep(10)
            yield b"data: " + canonical(packet) + b"\n\n"
            if stop == "after_token":
                await asyncio.sleep(10)
            yield b"data: " + canonical(usage) + b"\n\n"
            if stop == "after_usage":
                await asyncio.sleep(10)
            yield b"data: [DONE]\n\n"

    def handler(req):
        if req.url.path.endswith("analysis/count"):
            return httpx.Response(200, json={"prompt_tokens": 100})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Events())

    class Peer:
        sent = False

        def __init__(self):
            self.received = []

        async def begin(self, status, content):
            self.sent = True

        async def json(self, status, body):
            assert stop == "before" and status == 504

        async def data(self, body):
            self.received.append(body)
            if stop == "disconnect":
                raise BrokenPipeError

        async def finish(self):
            assert stop == "complete"

    peer = Peer()

    async def perform():
        instance = relay.Relay(item, tmp_path, transport=httpx.MockTransport(handler))
        incoming = h11.Request(
            method="POST", target="/v1/chat/completions", headers=[("Host", "localhost")]
        )
        try:
            await instance.handle(peer, incoming, canonical(question(stream=True)))
        finally:
            await instance.client.close()

    asyncio.run(perform())
    row = read_json(item.native / "requests/000001.json")
    summary = telemetry.usage(item.native)
    issue = telemetry.issue(item.job, summary, harbor=False)
    assert row["status"] == 200 and row["latency_seconds"] == summary["llm_seconds"] > 0
    assert row["timeout_seconds"] == 0.15 and row["timeout_scope"] == "relay_request"
    if stop == "complete":
        assert issue is None and peer.received[-1] == b"data: [DONE]\n\n"
    else:
        assert issue and not issue.retryable and not issue.complete
        assert issue.reason == (
            "application_disconnected" if stop == "disconnect" else "framework_request_deadline"
        )
    if stop == "before":
        assert row["response"] == [] and row["ttft_seconds"] is None and not peer.received
    else:
        assert (
            row["response"][0] == packet
            and peer.received[0] == b"data: " + canonical(packet) + b"\n\n"
        )
        assert 0 < row["ttft_seconds"] <= row["latency_seconds"]
    if stop in ("after_usage", "complete"):
        assert row["response"] == [packet, usage]
        assert summary["input_tokens"] == 100 and summary["output_tokens"] == 10
    else:
        assert summary["input_tokens"] is summary["output_tokens"] is None


@pytest.mark.parametrize(
    "corrupted",
    [
        "seconds",
        "kind",
        "revision",
        "source",
        "scope",
        "missing",
        "launch",
        "both",
        "aborted_sibling",
        "expired_sibling",
        None,
    ],
)
def test_only_items_with_verified_deadlines_survive_collection(
    request, tmp_path, monkeypatch, corrupted
):
    from test_native_execution import stage

    from llm_analysis.analysis.records import Reader
    from llm_analysis.analysis.report import report

    initialize, output, root = request.getfixturevalue("prepared")
    data = recipe_data()
    data["definition"].update(request_timeout_seconds=90, request_timeout_policy=RULE)
    write_json(tmp_path / "spec.json", data)

    def native(*args):
        reply = fake_probe(*args)
        reply["settings"]["generation_config"] = {"timeout": 90}
        return reply

    monkeypatch.setattr(evalscope, "probe", native)
    monkeypatch.setattr(host, "packages", packages)
    initialize()
    prepared_workspace(tmp_path, output)
    profile = tmp_path / "endpoint.json"
    write_json(
        profile,
        {
            **read_json(profile),
            "endpoint": {"base_url": "https://endpoint.example.invalid/v1", "model": "test"},
            "deployment": {
                "model_revision": "fixture",
                "engine": "example-engine",
                "engine_version": "1.0",
                "quantization": "fp16",
            },
        },
    )
    ws = load_workspace(tmp_path / "site.json")
    runner = NativeRunner(ws, root)
    runner.runtime.verify()
    plan = Plan.model_validate({"benchmarks": [{"name": "suite"}]})
    with Scheduler(
        ws, root, lambda w: runner.runtime.sample(w, preview=True), executor="application-v1"
    ).ownership() as engine:
        pid = engine.submit(plan, EP)
        item = engine.issue()
        stage((runner, item, ws.prepared["suite"][0]))
        launch = item.native / "launch.json"
        missing_launch = corrupted in ("launch", "both")
        mixed = corrupted in ("aborted_sibling", "expired_sibling")
        if not missing_launch:
            write_json(launch, {**read_json(launch), "request_timeout_scope": "relay_request"})
        for file in (item.native / "requests").glob("*.json"):
            row = {
                **read_json(file),
                "timeout_seconds": 90,
                "timeout_policy": RULE.copy(),
                "timeout_scope": "relay_request",
            }
            if row["call"] == 1 and mixed:
                if corrupted == "aborted_sibling":
                    row["termination"] = row["response"][0]["choices"][0]["finish_reason"] = "abort"
                else:
                    row["termination"] = "published_request_deadline"
                    row["faults"] = [row["termination"]]
            if row["call"] == 3 and corrupted:
                if corrupted == "seconds" or mixed:
                    row["timeout_seconds"] = 91
                elif corrupted == "scope":
                    row["timeout_scope"] = "client"
                elif corrupted in ("missing", "both"):
                    del row["timeout_scope"]
                elif not missing_launch:
                    row["timeout_policy"][corrupted] = "different"
            write_json(file, row)
        out = runner.recover(item.active, item.job, item.native)
        assert out.result.complete == (not corrupted)
        if corrupted:
            if not mixed:
                assert out.result.reason == "request_deadline_mismatch"
            index = read_json(item.native / "index.json")
            if not mixed:
                assert index["native_result"]["score"] == 0
            errors = index["request_deadline_mismatches"]
            assert errors == ([1, 2, 3, 4] if missing_launch else [3])
        engine.finish(item.active, out)
        engine.archive.verify(pid)
        result = report(Reader(), engine.archive.folder(pid)).benchmarks["suite"]
        assert result.totals.incorrect == (
            0 if missing_launch else 2 if mixed else 3 if corrupted else 4
        )
        if corrupted:
            affected = [v for v in result.jobs[0].items if v.reason == "request_deadline_mismatch"]
            assert sorted(v.request for v in affected) == errors
            assert all(
                v.status == "under_review" and v.score is None and not v.native for v in affected
            )
            import csv

            with (engine.archive.folder(pid) / "results.csv").open() as handle:
                rows = [
                    r for r in csv.DictReader(handle) if r["reason"] == "request_deadline_mismatch"
                ]
            assert sorted(int(r["request"]) for r in rows) == errors
            assert all(r["grade_validity"] == "under_review" and not r["score"] for r in rows)
        assert len(engine.prepare(plan, EP).reuse) == (0 if corrupted else 1)


def test_rejected_client_retries_do_not_replace_first_timeout_or_model_time(request):
    from test_native_relay import run

    item = request.getfixturevalue("work")
    item.job.timeouts["request"] = 0.15

    class Delayed(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(10)
            yield canonical(answer())

    responses, traffic, summary = run(
        item, [question()] * 3, reply=lambda: httpx.Response(200, stream=Delayed())
    )
    assert [r.status_code for r in responses] == [504, 422, 422]
    assert len(traffic) == 2  # one formatted count, one generation attempt
    assert summary["calls"] == 3 and summary["relay_rejections"] == 2
    assert summary["stop_reason"] == "framework_request_deadline"
    assert summary["output_tokens"] is None
    issue = telemetry.issue(item.job, summary, harbor=False)
    assert issue.reason == "framework_request_deadline" and not issue.retryable
    original = read_json(item.native / "requests/000001.json")
    assert summary["llm_seconds"] == original["latency_seconds"] > 0
    for i in [2, 3]:
        row = read_json(item.native / f"requests/{i:06}.json")
        assert row["relay_rejection"] == "prior_request_failed"
        assert row["latency_seconds"] == 0 and row["output_tokens"] == 0
        assert "response" not in row and "status" not in row


@pytest.mark.parametrize(
    "bad_retry",
    [b'{"unfinished":', canonical(question(model="changed")), canonical(question(tools=[]))],
)
@pytest.mark.parametrize("episode", [False, True])
def test_terminal_fault_takes_precedence_over_a_changed_or_malformed_retry(
    request, tmp_path, bad_retry, episode
):
    from test_loca import CONF, incoming

    item = request.getfixturevalue("work")
    packets = [canonical(incoming() if episode else question()), bad_retry]
    traffic = []
    statuses = []

    class Peer:
        sent = False

        async def json(self, status, reply):
            self.sent = True
            statuses.append(status)

    def serve(req):
        traffic.append(req.url.path)
        if req.url.path.endswith("analysis/count"):
            return httpx.Response(200, json={"prompt_tokens": 12})
        return httpx.Response(503, json={"error": {"code": "unavailable"}})

    async def perform():
        proxy = relay.Relay(
            item, tmp_path, transport=httpx.MockTransport(serve), episode=CONF if episode else None
        )
        req = h11.Request(
            method="POST", target="/v1/chat/completions", headers=[("Host", "localhost")]
        )
        try:
            for body in packets:
                await proxy.handle(Peer(), req, body)
        finally:
            await proxy.client.close()

    asyncio.run(perform())
    assert len(traffic) == 2 and statuses == [503, 422]
    summary = telemetry.usage(item.native)
    assert summary["faults"] == ["transient"] and summary["relay_rejections"] == 1
    assert (
        summary["llm_seconds"]
        == read_json(item.native / "requests/000001.json")["latency_seconds"]
        > 0
    )
    assert "parameters" not in read_json(item.native / "requests/000002.json")
