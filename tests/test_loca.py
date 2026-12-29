"""The declared episode budget and attribution apply through the ordinary relay."""

import asyncio
import copy
import io
import json
import shlex
import socket
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx
import pytest
import test_native_relay
from test_enclave import IMAGE, LIMIT
from test_initialization import recipe_data

from llm_analysis.bench import enclave, episodes, evalscope, loca, relay, telemetry, verdict
from llm_analysis.bench.guard import Guard
from llm_analysis.bench.models import Recipe, Unit
from llm_analysis.config import Component, Requirements
from llm_analysis.files import Invalid, digest, loads, read_json, write_json
from llm_analysis.protocols import Task

relay_work = test_native_relay.work
NAME = "Example"
CONF = {
    "name": NAME,
    "env_class": "examples.Env",
    "env_params": {"seed": 7},
    "mcp_servers": {"local": {}, "claim_done": {"enabled": True}, "other": {"enabled": False}},
}
CATALOG = [
    {"type": "function", "function": {"name": n}} for n in ("local_read", "claim_done_finish")
]
MODEL = evalscope.MODEL
USER = {"role": "user", "content": "Find the sample."}
TASK = NAME + ".7"


def recipe(**changes):
    data = recipe_data()
    data["definition"].update(tool_budget=500)
    data["definition"].update(changes)
    data["evalscope"] = {"dataset": loca.NAME}
    return data


def incoming(messages=None, **change):
    return {
        "model": MODEL,
        "max_tokens": 0,
        "tools": copy.deepcopy(CATALOG),
        "messages": messages or [USER],
        **change,
    }


def batch(n=1, first="local_read", args="{}"):
    calls = [
        {
            "id": f"i{i}",
            "type": "function",
            "function": {"arguments": args, "name": first if i == 0 else "local_read"},
        }
        for i in range(n)
    ]
    msg = {"role": "assistant", "content": "" if n else "Answer"}
    if n:
        msg["tool_calls"] = calls
    return {
        "choices": [
            {"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else "stop"}
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21},
    }


def test_default_episode_is_separate_from_request():
    spec = Recipe.model_validate(recipe())
    assert spec.uses_docker
    opts = evalscope.options(spec)
    assert opts["timeout"] == 60
    assert opts["dataset_args"][loca.NAME]["extra_params"] == {
        "max_tool_uses": 500,
        "harness_timeout": 3600,
    }
    assert "max_tokens" not in opts.get("generation_config", {})
    historical = recipe(task_timeout_seconds=14400)
    with pytest.raises(Invalid):
        loca.protocol(Recipe.model_validate(historical))
    historical["changes"] = {"local_ram": "independent of timing"}
    with pytest.raises(Invalid):
        loca.protocol(Recipe.model_validate(historical))
    historical["changes"] = {"timing": "extended episode"}
    assert loca.protocol(Recipe.model_validate(historical))["episode_seconds"] == 14400


@pytest.mark.parametrize(
    "change", [{"tool_budget": None}, {"tool_budget": 499}, {"request_timeout_seconds": 3600}]
)
def test_unsupported_protocol(change):
    with pytest.raises(Invalid):
        loca.protocol(Recipe.model_validate(recipe(**change)))


@pytest.mark.parametrize(
    "change", [{"max_tool_uses": 600}, {"max_context_size": 32000}, {"harness_timeout": 100}]
)
def test_cannot_change_published_setting(change):
    data = recipe()
    data["evalscope"]["dataset_args"] = {"extra_params": change}
    data["changes"] = {"try": "unsupported"}
    with pytest.raises(Invalid):
        loca.protocol(Recipe.model_validate(data))


@pytest.mark.parametrize(
    "start,count,accepted",
    [(0, 3, 3), (490, 10, 10), (490, 20, 10), (488, 30, 12), (500, 1, 0), (500, 0, 0), (499, 2, 1)],
)
def test_budget_boundaries_including_completion_claim(start, count, accepted):
    counter = loca.ToolBudget(CONF)
    counter.request(incoming())
    counter.used = start
    record = {}
    original = batch(count, "claim_done_finish" if start == 499 else "local_read")
    sent = counter.deliver(original, record)
    assert record["loca"]["after"] == start + accepted == counter.used
    assert record["loca"]["blocked"] == count - accepted
    assert len(original["choices"][0]["message"].get("tool_calls", [])) == count
    if count == 0:
        assert sent == original
    elif accepted == 0:
        assert sent is None
    else:
        calls = sent["choices"][0]["message"]["tool_calls"]
        assert calls == original["choices"][0]["message"]["tool_calls"][:accepted]
        if start == 499:
            assert calls[0]["function"]["name"] == "claim_done_finish"
    if accepted < count:
        with pytest.raises(Invalid):
            counter.request(incoming())
    else:
        counter.request(incoming())
        assert counter.deliver(batch(0), {}) == batch(0)


@pytest.mark.parametrize(
    "name,args,cost",
    [
        ("local_read", "{", 0),
        ("local_read", "", 1),
        ("unknown", "{}", 0),
        ("local_read", {}, 1),
        ("local_read", "null", 1),
    ],
)
def test_only_executable_calls_consume_budget(name, args, cost):
    b = loca.ToolBudget(CONF)
    b.request(incoming())
    b.deliver(batch(1, name, args), {})
    assert b.used == cost


@pytest.mark.parametrize(
    "body",
    [
        incoming(tools=[]),
        incoming(tools=CATALOG[:1]),
        incoming(tools=CATALOG * 2),
        incoming(max_tokens=12),
        incoming(stream=True),
        incoming(tools=[*CATALOG, {"function": {"name": "extra_foo"}}]),
    ],
)
def test_environment_changes_do_not_become_a_zero_score(body):
    budget = loca.ToolBudget(CONF)
    with pytest.raises(Invalid):
        budget.request(body)


def test_drift_within_one_episode():
    guard = loca.ToolBudget(CONF)
    guard.request(incoming())
    guard.request(incoming(tools=CATALOG[::-1]))
    changed = incoming()
    changed["tools"][1]["function"]["description"] = "changed"
    with pytest.raises(Invalid):
        guard.request(changed)
    bad = batch(2)
    bad["choices"][0]["message"]["tool_calls"][1]["id"] = "i0"
    with pytest.raises(Invalid):
        guard.deliver(bad, {})


@pytest.mark.parametrize("mode", ["normal", "absent", "above", "exact", "after_500"])
def test_real_relay_allows_remaining_space_or_stops(relay_work, mode):
    requests = []

    def handler(req):
        data = loads(req.content)
        if req.url.path.endswith("count"):
            assert "max_tokens" not in data
            return httpx.Response(200, json={"prompt_tokens": 12})
        requests.append(data)
        return httpx.Response(
            200, json=batch(2 if mode == "above" else 0 if len(requests) > 1 else 1)
        )

    async def test(tmp):
        runner = relay.Relay(relay_work, tmp, transport=httpx.MockTransport(handler), episode=CONF)
        runner.episode.used = 500 if mode == "after_500" else 499
        transport = httpx.AsyncHTTPTransport(uds=str(runner.socket.path))
        async with (
            runner.socket,
            httpx.AsyncClient(transport=transport, base_url="http://local/v1/") as c,
        ):
            r = await c.post(
                "chat/completions", json=incoming(tools=[] if mode == "absent" else CATALOG)
            )
            if mode in {"exact", "above"}:
                assert len(r.json()["choices"][0]["message"]["tool_calls"]) == 1
                r = await c.post("chat/completions", json=incoming())
            assert r.status_code == (200 if mode in {"normal", "exact"} else 409)
        await runner.client.close()
        assert runner.abort.is_set() == (mode in {"above", "absent", "after_500"})
        assert runner.episode.used <= 500

    with TemporaryDirectory(dir="/tmp") as tmp:
        asyncio.run(test(Path(tmp)))
    assert len(requests) == {"exact": 2, "absent": 0}.get(mode, 1)
    for m in requests:
        assert (
            m["max_tokens"] == relay_work.active.claim.context - 12
            and m["reasoning_effort"] == "high"
        )
    info = telemetry.usage(relay_work.native)
    if mode in {"after_500", "above", "absent"}:
        verdict_ = telemetry.issue(relay_work.job, info, harbor=False)
        assert not verdict_.complete and verdict_.score is None
        assert verdict_.reason == (
            "incomplete_tool_environment" if mode == "absent" else "tool_budget_exhausted"
        )


@pytest.fixture
def case():
    spec = Recipe.model_validate(recipe())
    identity = {"name": "accuracy", "aggregation": "mean", "dimensions": {}}
    unit = Unit(
        task=Task(
            id=TASK,
            checksum="f" * 64,
            requirements=Requirements(
                phases={
                    "agent": [Component(id="agent", kind="sandbox", maximum=enclave.limits(LIMIT))]
                }
            ),
        ),
        images={"agent/main": "test"},
        network={"agent": {"mode": "offline"}},
        samples={NAME: ["0"]},
        native={
            "protocol": loca.protocol(spec),
            "settings": {"model": MODEL, "generation_config": {"retries": 5}},
            "selection": {"row": {"configuration_json": json.dumps(CONF)}},
            "identities": {NAME: ["b" * 64]},
            "definition": {
                "metric_list": ["accuracy", "steps"],
                "primary_metric": identity,
                "aggregation": "mean",
            },
        },
    )
    m = SimpleNamespace(recipe=spec, images={"test": SimpleNamespace(alias="alias", id=IMAGE)})
    return m, unit


def test_only_the_bridge_is_exposed_and_survives_socket_close(case, tmp_path):
    m, u = case
    scratch = tmp_path / ("a" * 120)
    scratch.mkdir()
    with TemporaryDirectory(dir="/tmp") as d, socket.socket(socket.AF_UNIX) as sock:
        short = loca.bridge(scratch, Path(d))
        sock.bind(str(short / "model.sock"))
        g = Guard("o", scratch, tmp_path, m, u)
        cmd = {
            "Image": "alias",
            "Cmd": loca.COMMAND,
            "WorkingDir": "/workspace",
            "HostConfig": {"Memory": 4096 << 20, "NanoCpus": 2000000000, "NetworkMode": "none"},
        }
        assert g.create(cmd) == "agent/main"
        assert cmd["Image"] == IMAGE
        assert cmd["HostConfig"]["Binds"] == [f"{scratch.resolve()}/relay:{loca.MOUNT}:ro"]
        assert cmd["HostConfig"]["CgroupParent"] == "benchmarks.slice"
        (short / "model.sock").unlink()
    assert (scratch / "relay" / "namespace.py").is_file()
    assert not (scratch / "relay" / "model.sock").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"NetworkMode": "bridge"},
        {"Binds": ["/var/run/docker.sock:/tmp/x"]},
        {"Memory": 8 << 30},
        {"PortBindings": {"80": []}},
        {},
    ],
)
def test_missing_or_unqualified_bridge(case, tmp_path, change):
    m, u = case
    cmd = {
        "Image": "alias",
        "Cmd": loca.COMMAND,
        "WorkingDir": "/workspace",
        "HostConfig": {
            "Memory": 4096 << 20,
            "NanoCpus": 2000000000,
            "NetworkMode": "none",
            **change,
        },
    }
    with pytest.raises(Invalid):
        Guard("o", tmp_path, tmp_path, m, u).create(cmd)


def commands(root):
    base = f"output/tasks/{NAME}/state0/"
    cfg = json.dumps({"configurations": [CONF]})
    lines = [
        f"printf %s {shlex.quote(cfg)} | ( cat > config.json )",
        f"export LOCA_OPENAI_API_KEY=local-only; export LOCA_OPENAI_BASE_URL={evalscope.BASE_URL}; "
        f"loca run --strategy react --config-file config.json --output-dir output --model {MODEL} "
        "--max-workers 1 --max-context-size 262144 --max-tool-uses 500 --max-tokens 0 --timeout 60 --max-retries 5",
        f"cat {base}eval.json",
        f"cat {base}trajectory.json",
    ]
    write_json(
        root / "stopped.json",
        {"owner": "test", "containers": [{"id": "abc", "role": "agent/main", "oom": False}]},
    )
    for i, line in enumerate(lines):
        timeout = "3600.0s" if i == 1 else "60.0s"
        argv = ["timeout", "-s", "TERM", "-k", "5s", timeout, "bash", "-c", line]
        write_json(
            root / "docker" / f"{i * 2}.json",
            {
                "method": "POST",
                "path": "/containers/abc/exec",
                "status": 201,
                "role": "agent/main",
                "command": argv,
                "exec_id": f"id{i}",
            },
        )
        write_json(
            root / "docker" / f"{i * 2 + 1}.json",
            {"method": "POST", "path": f"/exec/id{i}/start", "status": 101},
        )

        write_json(
            root / "docker" / f"{i * 2 + 1}b.json",
            {
                "method": "GET",
                "path": f"/exec/id{i}/json",
                "status": 200,
                "execution": {"id": f"id{i}", "container": "abc", "running": False, "exit": 0},
            },
        )


def turns(root, *, claim, trim, override=None):
    budget = loca.ToolBudget(CONF)
    history = [copy.deepcopy(USER)]
    tracking = []
    events = {"trim": [], "reset": [], "summary": [], "thinking_reset": []}
    current = history[:]
    for i in [1, 2]:
        if i == 2 and trim:
            current = current[:1]
            events["trim"].append(
                {
                    "step": i,
                    "context": "main_api_call",
                    "trim_info": {
                        "max_tokens": 0,
                        "max_context_size": 262144,
                        "available_context": 262144,
                        "original_message_count": 3,
                        "trimmed_message_count": 1,
                        "removed_count": 2,
                        "original_total_tokens": 270000,
                        "trimmed_total_tokens": 200,
                        "messages_after_trim_sample": copy.deepcopy(current),
                    },
                }
            )
        raw = batch() if i == 1 else batch(1, "claim_done_finish") if claim else batch(0)
        if override is not None and i == 2:
            raw = copy.deepcopy(override)
        data = incoming(current)
        wire = {
            "incoming": data,
            "status": 200,
            "termination": raw["choices"][0]["finish_reason"],
            "parameters": {**data, "max_tokens": 262132},
            "window": {"allowance": 262132, "formatted_tokens": 12},
            "input_tokens": 12,
            "output_tokens": 9,
            "path": "/v1/chat/completions",
            "response": [raw],
            "call": i,
            "timeout_seconds": 60,
        }
        budget.request(data)
        reply = budget.deliver(raw, wire)["choices"][0]["message"]
        write_json(root / "requests" / f"{i:06}.json", wire)
        current.append(reply)
        history.append(reply)
        tracking.append({"step": i, **raw["usage"]})
        if i == 1:
            tool = {"role": "tool", "content": "read", "tool_call_id": "i0"}
            current.append(tool)
            history.append(tool)
    traj = {
        "schema_version": "loca_traj_v1",
        "backend": "openai",
        "events": events,
        "messages": current,
        "conversation": {"messages": current, "full_messages_history": history},
        "provider_payload": {"model": MODEL, "usage_tracking": tracking},
        "task": {
            "config_name": NAME,
            "task_id": 0,
            "config_id": 0,
            "run_id": 0,
            "env_class": CONF["env_class"],
            "env_params": CONF["env_params"],
        },
    }
    return traj, budget.used


def native_files(root, *, score=0.0, claim=False, trim=False, override=None):
    commands(root)
    metadata = {"configuration": CONF, "seed": 7}
    proof = {"id": "0", "identity": "b" * 64, "metadata": digest(metadata)}
    write_json(root / "launch.json", {"binding": {"samples": {NAME: [proof]}}})
    d = root / "episode"
    write_json(d / "config.json", {"configurations": [CONF]})
    traj, used = turns(root, claim=claim, trim=trim, override=override)
    traj["metrics"] = {"total_steps": 2, "accuracy": score, "completed": True}
    write_json(d / "trajectory.json", traj)
    write_json(d / "config_react.json", {"configurations": [CONF]})
    write_json(d / "task_mapping.json", {NAME: 0})
    write_json(
        d / "token_stats.json", {"usage_tracking": traj["provider_payload"]["usage_tracking"]}
    )
    write_json(d / "all_trajectories.json", {NAME: {"state0": traj}})
    decision = {"status": "success", "steps": 2, "feedback": "native verdict", "accuracy": score}
    write_json(d / "eval.json", decision)
    avg = {"avg_accuracy": round(score, 4), "avg_steps": 2, "avg_tool_calls": used}
    write_json(
        d / "results.json",
        {
            "summary": {"total_success": 1, "total_error": 0, **avg},
            "per_config": {NAME: {"success": 1, "error": 0, **avg}},
            "metadata": {"model": MODEL, "total_tasks": 1},
        },
    )
    history = traj["conversation"]["full_messages_history"]
    final = history[-1]["content"]
    write_json(
        d / "attribution.json",
        {"trajectory": digest(history), "messages": digest(history), "answer": digest(final)},
    )
    metadata["evaluation"] = decision
    shared = {"index": 0, "messages": history}
    grade = {
        "value": {"steps": 2.0, "accuracy": score},
        "main_score_name": "accuracy",
        "explanation": "native verdict",
        "prediction": final,
        "extracted_prediction": final,
        "status": "success",
    }
    samples = {
        "reviews": {
            **shared,
            "sample_score": {"sample_id": 0, "score": grade, "sample_metadata": metadata},
        },
        "predictions": {
            **shared,
            "model": MODEL,
            "model_output": {
                "model": MODEL,
                "choices": [{"message": {"role": "assistant", "content": final}}],
            },
            "metadata": metadata,
        },
    }
    for k, data in samples.items():
        write_json(root / "results" / k / MODEL / f"{loca.NAME}_{NAME}.jsonl", data)
    identity = {"name": "accuracy", "aggregation": "mean", "dimensions": {}}
    report = {
        "num": 1,
        "dataset_name": loca.NAME,
        "model_name": MODEL,
        "primary_metric_identity": identity,
        "execution_summary": {"requested": 1, "succeeded": 1, "errored": 0, "incomplete": False},
        "metrics": [
            {"identity": identity, "score": round(score, 4), "num": 1},
            {"identity": {**identity, "name": "steps"}, "score": 2.0, "num": 1},
        ],
    }
    write_json(root / "results" / "reports" / MODEL / "report.json", report)


@pytest.mark.parametrize("score", [0.0, 0.456789, 1.0])
@pytest.mark.parametrize("claim", [True, False])
@pytest.mark.parametrize("trim", [True, False])
def test_attributed_native_verdict(case, tmp_path, score, claim, trim):
    native_files(tmp_path, score=score, claim=claim, trim=trim)
    r = verdict.grade(tmp_path, *case)
    assert r.result.complete and r.result.score == round(score, 4)
    assert r.items[0]["request"] == [1, 2] and r.items[0]["score"] == score
    assert r.aggregation["tool_calls"] == 1 + claim and r.aggregation["steps"] == 2


@pytest.mark.parametrize(
    "path,key,bad",
    [
        ("episode/eval", "status", "failed"),
        ("episode/eval", "steps", 7),
        ("episode/eval", "accuracy", 1),
        ("episode/trajectory", "metrics.completed", False),
        ("episode/trajectory", "task.env_params.seed", 1),
        ("episode/trajectory", "conversation.full_messages_history.0.content", "altered"),
        ("episode/trajectory", "conversation.messages.1.content", "altered"),
        ("episode/trajectory", "provider_payload.usage_tracking.0.completion_tokens", 0),
        ("episode/trajectory", "events.trim.0.trim_info.max_tokens", 128),
        ("episode/results", "summary.avg_tool_calls", 2),
        ("episode/results", "summary.total_error", 1),
        ("episode/results", "per_config.Example.avg_accuracy", 0.4),
        ("episode/config", "configurations.0.name", "other"),
        ("episode/attribution", "messages", "unknown"),
        ("episode/attribution", "answer", "uncertain"),
        ("launch", "binding.samples.Example.0.identity", "different"),
        ("launch", "binding.samples.Example.0.metadata", "other"),
        ("requests/000001", "loca.after", 400),
        ("requests/000001", "response.0.choices.0.message.content", "mixed"),
        ("requests/000002", "response.0.choices.0.message.role", "user"),
        ("requests/000002", "loca.catalog", "other"),
        ("requests/000002", "parameters.tools", []),
        ("requests/000002", "timeout_seconds", 3600),
        ("requests/000002", "incoming.messages.0.content", "different"),
        ("requests/000002", "call", 1),
        ("requests/000002", "incoming.max_tokens", 10),
        ("requests/000001", "status", 502),
        ("docker/1", "path", "/exec/other/start"),
        ("docker/2", "command.5", "7200.0s"),
        ("docker/2", "command.8", "loca run"),
        ("docker/4", "path", "/containers/wrong/exec"),
        ("stopped", "containers.0.oom", True),
        ("results/reports/llm-analysis/report", "metrics.1.score", 6),
        ("results/reports/llm-analysis/report", "metrics.0.score", 1),
    ],
)
def test_unattributable_grade_never_reusable(case, tmp_path, path, key, bad):
    native_files(tmp_path, trim=True)
    file = tmp_path / (path + ".json")
    data = read_json(file)
    obj = data
    pieces = key.split(".")
    for name in pieces[:-1]:
        obj = obj[int(name) if isinstance(obj, list) else name]
    obj[int(pieces[-1]) if isinstance(obj, list) else pieces[-1]] = bad
    write_json(file, data)
    result = verdict.grade(tmp_path, *case)
    assert not result.result.complete and result.result.score is None
    if not path.startswith("results/reports"):
        assert not result.items


def test_partial_episode_requires_all_native_evidence(tmp_path, case):
    native_files(tmp_path)
    (tmp_path / "results/reports/llm-analysis/report.json").unlink()
    result = verdict.grade(tmp_path, *case)
    assert not result.result.complete and result.items[0]["grade_validity"] == "valid"
    (tmp_path / "episode/trajectory.json").unlink()
    assert not verdict.grade(tmp_path, *case).items


@pytest.mark.parametrize("mode", ["normal", "missing", "extra", "invalid", "linked", "timeout"])
def test_only_copy_original_regular_files_after_stop(tmp_path, case, monkeypatch, mode):
    commands(tmp_path)
    monkeypatch.setattr(
        loca.ownership, "object_info", lambda *a: {"Id": "abc", "State": {"Running": False}}
    )

    def cp(args, **kw):
        assert args[2].startswith("abc:/workspace/") and args[3] == "-"
        if mode == "timeout":
            raise loca.subprocess.TimeoutExpired(args, 120)
        if mode == "missing":
            return SimpleNamespace(returncode=1, stderr=b"Could not find the file")
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w") as archive:
            for _ in range(2 if mode == "extra" else 1):
                name = Path(args[2]).name if mode != "invalid" else "../bad"
                entry = tarfile.TarInfo(name)
                entry.size = 2
                if mode == "linked":
                    entry.type = tarfile.SYMTYPE
                archive.addfile(entry, io.BytesIO(b"{}"))
        return SimpleNamespace(returncode=0, stdout=data.getvalue())

    monkeypatch.setattr(loca.subprocess, "run", cp)
    if mode not in {"normal", "missing"}:
        with pytest.raises(Invalid):
            loca.collect(tmp_path, case[1], "test")
    else:
        loca.collect(tmp_path, case[1], "test")
        assert len(list((tmp_path / "episode").glob("*"))) == (9 if mode == "normal" else 0)


def test_native_per_seed_reselection(tmp_path, monkeypatch):
    recipe_ = Recipe.model_validate(recipe())
    rows = [
        {
            "name": NAME,
            "env_class": CONF["env_class"],
            "configuration_json": json.dumps({**CONF, "env_params": {"seed": seed}}),
        }
        for seed in [11, 23]
    ]
    settings = {"image": "native"}
    args = evalscope.options(recipe_)
    whole = {
        "samples": {NAME: ["0", "1"]},
        "episodes": {NAME: rows},
        "requested": args,
        "sandbox": {"settings": settings},
        "identities": {NAME: ["a", "b"]},
        "definition": {"extra_params": {"max_tool_uses": 500}},
    }

    def probe(*_):
        units = []
        for i, k in enumerate(["a", "b"]):
            s = read_json(tmp_path / f"trial-{i}.json")
            assert s["generation_config"]["max_tokens"] == 0
            row = read_json(tmp_path / f"episode-{i}" / "default_test.jsonl")
            units.append(
                {
                    **whole,
                    "episodes": {NAME: [row]},
                    "identities": {NAME: [k]},
                    "sandbox": {"settings": {"image": "alias", "command": loca.COMMAND}},
                }
            )
        return {"units": units}

    monkeypatch.setattr(loca.host, "probe", probe)

    def use():
        return loca.selections(whole, recipe_, tmp_path, tmp_path, "alias", lambda a, b: b)

    assert list(use()) == ["Example.11", "Example.23"]
    assert args["dataset_args"][loca.NAME]["local_path"] == "data"
    assert settings == {"image": "native"}


def test_incomplete_trim_log():
    with pytest.raises(Invalid):
        episodes.after_trim(
            [USER], {"context": "other", "trim_info": {"messages_after_trim_sample": []}}
        )


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        [],
        {},
        {"bad": None},
        {"bad": {"enabled": "yes"}},
        {"bad": {"enabled": False}},
        {"": {"enabled": True}},
        {"bad": {"params": "not params"}},
        {"memory": {}, "memory_tool": {}},
    ],
)
def test_bad_tool_setup_fails_during_resolution(invalid):
    with pytest.raises(Invalid):
        loca.ToolBudget({**CONF, "mcp_servers": invalid})


def test_original_client_gets_string_arguments_without_losing_raw_response():
    from llm_analysis.transport import Reply

    guard = loca.ToolBudget(CONF)
    guard.request(incoming())
    raw = batch(args={"path": "file"})
    reply = Reply()
    reply.add(raw, 1, streaming=False)
    assert loads(reply.tool_calls[0]["arguments"]) == {"path": "file"}
    sent = guard.deliver(reply.raw[0], {})
    assert loads(sent["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {
        "path": "file"
    }
    assert reply.raw[0]["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == {
        "path": "file"
    }


@pytest.mark.parametrize(
    "invalid",
    [batch(1, "missing_claim_done"), batch(1, "claim_done_finish", "{"), batch(1, "local_read")],
)
def test_cannot_present_unexecuted_claim_as_success(tmp_path, case, invalid):
    native_files(tmp_path, score=1.0, override=invalid)
    result = verdict.grade(tmp_path, *case)
    assert not result.result.complete and not result.items


@pytest.mark.parametrize(
    "change",
    [
        {"requirements": {"streams": 2}},
        {
            "generation": {
                "published_token_limits": [
                    {
                        "scope": "per_response",
                        "tokens": 256,
                        "source": "https://example.invalid/inapplicable",
                    }
                ]
            }
        },
    ],
)
def test_loca_never_declares_extra_streams_or_fixed_generation(change):
    with pytest.raises(Invalid):
        loca.protocol(Recipe.model_validate(recipe(**change)))


@pytest.mark.parametrize("finish", ["empty", "length", "error"])
@pytest.mark.parametrize("retry_count", [1, 4, 5])
def test_successful_retry_does_not_spend_discarded_calls(tmp_path, case, finish, retry_count):
    native_files(tmp_path, score=1.0)
    root = tmp_path / "requests"
    initial = read_json(root / "000001.json")
    second = read_json(root / "000002.json")
    guard = loca.ToolBudget(CONF)
    discard = copy.deepcopy(initial)
    packet = batch(0 if finish == "empty" else 503)
    if finish == "empty":
        packet["choices"][0]["message"]["content"] = "   "
    else:
        packet["choices"][0]["finish_reason"] = finish
    discard["response"] = [packet]
    discard["termination"] = packet["choices"][0]["finish_reason"]
    if finish == "length":
        discard["window"]["allowance"] = discard["output_tokens"]
    for i in range(retry_count):
        guard.request(discard["incoming"])
        discard["call"] = i + 1
        assert guard.deliver(packet, discard) == packet
        assert discard["loca"]["discarded"] == finish and guard.used == 0
        write_json(root / f"{i + 1:06}.json", discard)
    for i, good in enumerate([initial, second], retry_count + 1):
        good["call"] = i
        write_json(root / f"{i:06}.json", good)
    result = verdict.grade(tmp_path, *case)
    if retry_count == 5:
        assert not result.result.complete
    else:
        assert result.result.complete and result.result.score == 1.0
        assert result.items[0]["request"] == [retry_count + 1, retry_count + 2]
        assert result.aggregation["native_retries"] == retry_count
        assert result.aggregation["tool_calls"] == 1
    assert telemetry.usage(tmp_path)["output_tokens"] == 9 * (retry_count + 2)


def test_native_retry_has_to_repeat_same_prompt():
    guard = loca.ToolBudget(CONF)
    guard.request(incoming())
    packet = batch(5)
    packet["choices"][0]["finish_reason"] = "length"
    guard.deliver(packet, {})
    assert guard.used == 0
    with pytest.raises(Invalid):
        guard.request(incoming(messages=[{**USER, "content": "changed"}]))


@pytest.mark.parametrize(
    "text,blocked",
    [
        (
            "[Tool execution failed (BlockingIOError): [Errno 11] write could not complete without blocking]",
            True,
        ),
        ("[Tool execution error: Failed to connect to server]", True),
        ("[Tool execution failed: [Errno 32] Broken pipe]", True),
        ("[Tool execution failed: [Errno 104] Connection reset by peer]", True),
        ("[Tool execution error: Unknown tool: local_read]", True),
        ("[Tool execution failed after all retry attempts]", True),
        ("[Tool execution failed: Invalid JSON format - data]", False),
        ("[Tool execution error: File does not exist]", False),
        ("Advice about an error with [Tool execution error: Failed to connect]", False),
    ],
)
def test_infrastructure_tool_failures_cannot_be_scored(tmp_path, case, text, blocked):
    native_files(tmp_path)
    root = tmp_path / "requests"
    t = read_json(tmp_path / "episode" / "trajectory.json")
    for messages in [
        t["messages"],
        t["conversation"]["full_messages_history"],
        t["conversation"]["messages"],
    ]:
        messages[2]["content"] = text
    second = read_json(root / "000002.json")
    for key in ["parameters", "incoming"]:
        second[key]["messages"][2]["content"] = text
    write_json(root / "000002.json", second)
    if blocked:
        with pytest.raises(Invalid):
            episodes.replay_turns(tmp_path, CONF, t, 2, 5)
    else:
        assert episodes.replay_turns(tmp_path, CONF, t, 2, 5) == (1, [1, 2])


@pytest.mark.parametrize(
    "path", ["config_react", "task_mapping", "token_stats", "all_trajectories"]
)
def test_verify_auxiliary_files(tmp_path, case, path):
    native_files(tmp_path)
    write_json(tmp_path / "episode" / (path + ".json"), {})
    assert not verdict.grade(tmp_path, *case).result.complete


@pytest.mark.parametrize(
    "line,ok",
    [
        ("ERROR - Preprocessing failed", False),
        ("ERROR - Error running preprocessing: missing module", False),
        ("ERROR - Evaluation error: missing record.csv", True),
    ],
)
def test_bad_input_generation_is_not_a_model_error(tmp_path, case, line, ok):
    native_files(tmp_path)
    (tmp_path / "episode/env.log").write_text("time - " + line + "\n")
    assert verdict.grade(tmp_path, *case).result.complete == ok


@pytest.mark.parametrize(
    "duration,exit_code,timeout",
    [(3600, 124, True), (1, 124, False), (3600, 1, False), (3605, 137, True), (3600, 137, False)],
)
def test_episode_timeout_requires_confirmed_deadline(tmp_path, case, duration, exit_code, timeout):
    from datetime import UTC, datetime, timedelta

    from llm_analysis.bench import collect

    commands(tmp_path)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    for name, val in [("3", start), ("3b", start + timedelta(seconds=duration))]:
        file = tmp_path / "docker" / (name + ".json")
        d = read_json(file)
        d["at"] = val.isoformat()
        if "execution" in d:
            d["execution"]["exit"] = exit_code
        write_json(file, d)
    assert episodes.timed_out(tmp_path, case[1]) == timeout
    if timeout:
        result = collect.classify(
            SimpleNamespace(stop=None),
            None,
            verdict.unknown("missing").result,
            case[0],
            {"faults": ["client_disconnected"]},
            {},
            ["episode_timeout"],
        )
        assert result.reason == "episode_timeout" and not result.complete and result.score is None
        file = tmp_path / "docker" / "2.json"
        row = read_json(file)
        row["command"][-1] = row["command"][-1].replace(
            "--max-tool-uses 500", "--max-tool-uses 1000"
        )
        write_json(file, row)
        assert not episodes.timed_out(tmp_path, case[1])


def test_confirmed_oom_takes_precedence_over_a_missing_tool(tmp_path, case):
    from llm_analysis.bench import collect

    m, u = case
    guard = Guard("o", tmp_path, tmp_path, m, u)
    import asyncio

    asyncio.run(
        guard.sample(
            SimpleNamespace(id="abc", role="agent/main", sample=lambda: {"events": {"oom_kill": 1}})
        )
    )
    assert guard.episode_oom.is_set()
    result = collect.classify(
        SimpleNamespace(stop=None),
        None,
        verdict.unknown("missing").result,
        m,
        {"faults": ["incomplete_tool_environment"]},
        {},
        ["container_oom"],
    )
    assert result.reason == "container_oom" and not result.complete and result.score is None


def test_ram_setting_has_own_identity_and_reservation(case):
    m, u = case
    changed = recipe()
    changed["evalscope"]["episode_memory_mib"] = {NAME: 8192}
    with pytest.raises(ValueError):
        Recipe.model_validate(changed)
    changed["changes"] = {"local_ram": "verified local working set above the library default"}
    spec = Recipe.model_validate(changed)
    assert spec.model_dump() != m.recipe.model_dump()
    settings = {**LIMIT, "command": loca.COMMAND, "memory_limit": "8192m"}
    updated = loca.resources(u.task.requirements, {"sandbox": {"settings": settings}})
    assert updated.phases["agent"][0].maximum.memory_mib == 8192
    assert u.task.requirements.phases["agent"][0].maximum.memory_mib == 4096
    with pytest.raises(Invalid):
        loca.selections({"samples": {}}, spec, None, None, "alias", None)
    with pytest.raises(Invalid):
        loca.selections(
            {"samples": {NAME: ["0"]}, "sandbox": {"benchmark_memory": "4g"}},
            spec,
            None,
            None,
            "alias",
            None,
        )


def test_killed_generator_discards_earlier_reduced_memory(case):
    from llm_analysis.resources import History, learn

    job = SimpleNamespace(requirements=case[1].task.requirements, calibration_key="episode")
    key = digest(["episode", "agent", "agent", "memory_mib"])
    reduced = {key: History(peak=1200, count=5)}
    row = {
        "role": "agent/main",
        "events": {"oom": 0, "oom_kill": 1},
        "timestamp": "2020-01-01T10:00:00Z",
        "memory_peak_bytes": 4 << 30,
        "swap_bytes": 0,
    }
    samples = telemetry.observations(job, {"c": [row]}, complete=False)
    assert samples[0].oom_events == 1
    learn(reduced, job, samples, valid=False)
    assert reduced == {}
