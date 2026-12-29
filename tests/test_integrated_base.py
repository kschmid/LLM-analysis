"""End-to-end integration checks for partial APIs and archived numerical evidence."""

import pytest
from base_helpers import run_base
from conftest import EXAMPLES
from synthetic_endpoint import SyntheticEndpoint
from test_comparison import CONFIG, Overlap, fixed, join, policy

from llm_analysis.analysis.evaluate import evaluate
from llm_analysis.analysis.records import Reader
from llm_analysis.analysis.rows import base_rows
from llm_analysis.application import application
from llm_analysis.base.corpus import Codec, source
from llm_analysis.base.numerical import MissingDistribution, prefill
from llm_analysis.config import Interface, Plan
from llm_analysis.files import file_digest, load_config, read_json
from llm_analysis.installation import load_workspace
from llm_analysis.protocols import Policy
from llm_analysis.transport import Reply

POINTS = [{"parallelism": 1, "context": 3072}]
CHAT = {
    "operating_points": POINTS,
    "operator_limits": [],
    "interface": {"input_mode": "chat", "probabilities": False, "stream": False},
}
SHORT = {"vision": False, "performance": {"lengths": [1500], "outputs": 40, "cache": ["cold"]}}


class Hosted(SyntheticEndpoint):
    def respond(self, body, headers):
        status, data = super().respond(body, headers)
        data.pop("llm_analysis", None)
        data.pop("timings", None)
        return status, data


def test_independent_fixed_cases_remain_available_after_unsupported_capacity(tmp_path):
    api = Hosted()
    archive, path, rows, result = run_base(tmp_path / "original", api, endpoint=CHAT)
    assert not result.complete and not read_json(path / "index.json")["verified_points"]
    cases = [row for row in rows if row["case"]["family"] == "functional"]
    assert len(api.seen) == 5 and len(cases) == 4
    assert all(r["finding"]["verdict"] == "confirmed" for r in cases)
    clone = Hosted()
    after, another, replayed, result = run_base(
        tmp_path / "repeat", clone, endpoint=CHAT, replay=(archive, path.name)
    )
    assert not result.complete and not read_json(another / "index.json")["verified_points"]
    assert clone.seen == api.seen
    assert [r["input_sha256"] for r in replayed if r["case"]["family"] == "functional"] == [
        r["input_sha256"] for r in cases
    ]
    assert evaluate(join(archive, after), fixed()).status == "pass"


@pytest.mark.parametrize("profile", ["operator", "output", "reject"])
def test_fixed_case_fallback_never_relaxes_limits(tmp_path, profile):
    api = Hosted()
    ep = {**CHAT}
    if profile == "operator":
        ep["operator_limits"] = POINTS
    elif profile == "output":
        ep["output_ceiling"] = 32
    else:
        ep["interface"] = {**ep["interface"], "tokenizer": "bytes"}
        api.cutoff = 1
    _, _, rows, result = run_base(tmp_path, api, endpoint=ep, categories=["capacity", "functional"])
    assert not result.complete
    fixed_rows = [r for r in rows if r["case"]["family"] == "functional"]
    assert len(fixed_rows) == 4 and all(r["requests"] == 0 for r in fixed_rows)
    if profile == "operator":
        assert {r["finding"]["reason"] for r in fixed_rows} == {"missing_formatted_input_bound"}
    if profile == "reject":
        assert any(r["finding"]["verdict"] == "capacity_failure" for r in rows)


class Template(SyntheticEndpoint):
    def respond(self, body, headers):
        status, data = super().respond(body, headers)
        if body.get("logprobs") or (
            "messages" in body
            and len(str(body["messages"])) > 1024
            and not isinstance(body["messages"][0]["content"], list)
        ):
            data["usage"]["prompt_tokens"] = len(body["messages"][0]["content"].encode()) + 1
        return status, data


def rendered(folder, settings, server=None):
    endpoint = {
        **CHAT,
        "interface": dict(input_mode="chat", tokenizer="bytes", framing_tokens=1, stream=False),
        "deployment": dict(CONFIG["deployment"], serving_settings=settings),
    }
    return run_base(
        folder,
        server or Template(),
        endpoint=endpoint,
        categories=["capacity", "numerical", "functional"],
        settings={"numerical": {"top_k": 5, "offsets": [0], "concurrent": False}},
    )[0]


@pytest.mark.parametrize(
    "key", ["template", "template_revision", "relay_revision", "tokenizer_revision"]
)
@pytest.mark.parametrize("one_sided", [False, True])
def test_preformatted_messages_do_not_prove_identical_prefixes(tmp_path, key, one_sided):
    old = rendered(tmp_path / "old", {key: "A"})
    new = rendered(tmp_path / "new", {} if one_sided else {key: "B"})
    pair = join(old, new)
    numeric = Policy(
        id="test",
        version=1,
        mode="evaluate",
        rules={"first_choice_mismatch_rate": {"max_value": 0}},
    )
    assert any(e.reason == "rendered_prefix_mismatch" for e in pair.exclusions)
    assert pair.summary["coverage"]["first_choice_mismatch_rate"]["matched"] == 0
    assert evaluate(pair, numeric).status == "inconclusive"
    assert evaluate(pair, fixed()).status == "pass"


def test_identical_renderer_keeps_measurements(tmp_path):
    old, new = [rendered(tmp_path / k, {"template": "A"}) for k in ("old", "new")]
    assert join(old, new).summary["coverage"]["first_choice_mismatch_rate"]["matched"] == 4


def test_different_servers_cannot_relax_trace_thresholds(tmp_path):
    class Foreign(SyntheticEndpoint):
        def respond(self, body, headers):
            status, data = super().respond(body, headers)
            if data.get("system_fingerprint"):
                data["system_fingerprint"] = "other"
            return status, data

    archives = [
        run_base(tmp_path / str(i), api, categories=["capacity", "numerical"])[0]
        for i, api in enumerate(
            [
                SyntheticEndpoint(),
                SyntheticEndpoint(corrupt_after_exit=True),
                SyntheticEndpoint(),
                Foreign(corrupt_after_exit=True),
            ]
        )
    ]
    pair = join(*archives)
    decision = evaluate(pair, policy())
    wrong = [
        d
        for d in decision.results
        if d.status == "failure" and d.metric == "max_abs_logprob_change"
    ]
    assert decision.status == "failure" and wrong
    assert {
        p.conditions["scenario"] for p in pair.points if p.point in {r.point for r in wrong}
    } == {"decode", "layout_sensitivity"}
    assert all(d.calibration_ids == [archives[2].name] and d.limit == 0 for d in wrong)
    assert any(x.reason == "calibration_fingerprint_changed" for x in pair.exclusions)


def reusable(root):
    ws = load_workspace(root / "installation.json")
    plan = load_config(EXAMPLES / "base-plan.yaml", Plan)
    with application(ws, root).engine.ownership() as engine:
        return bool(engine.prepare(plan, "sample").reuse)


@pytest.mark.parametrize("legacy", [False, True])
def test_serial_clients_are_not_parallel_measurements(tmp_path, monkeypatch, legacy):
    from llm_analysis.base import checks, evidence

    with monkeypatch.context() as patch:
        if legacy:
            old = evidence.Journal.finish

            def finish(self, points, **kwargs):
                kwargs.pop("request_evidence_checked", None)
                return old(self, points, **kwargs)

            patch.setattr(evidence.Journal, "finish", finish)
            patch.setattr(checks, "client_overlap", lambda *_: "unchecked")
        archive, _, rows, out = run_base(
            tmp_path / "serial", categories=["capacity", "performance"], settings=SHORT
        )
    assert out.complete == legacy
    multi = [
        r for r in rows if r["case"]["family"] == "performance" and r["case"]["parallelism"] > 1
    ]
    assert multi and all(r["details"]["client_overlap_seconds"] == 0 for r in multi)
    selected = [
        r
        for r in base_rows(Reader().measurement(archive))
        if r.dimensions["family"] == "performance" and r.dimensions["parallelism"] > 1
    ]
    assert len(selected) == len(multi)
    assert all(
        r.status == "inconclusive"
        and r.reason == "concurrent_client_load_unverified"
        and not r.observation_id
        for r in selected
    )
    assert not reusable(tmp_path / "serial")


@pytest.mark.parametrize("slots", [True, False])
def test_timing_grid_only_adds_noncontiguous_slot_controls(tmp_path, slots):
    _, _, rows, _ = run_base(
        tmp_path,
        Overlap(),
        categories=["capacity", "performance"],
        settings=SHORT,
        endpoint={"interface": dict(CONFIG["interface"], slot_control=slots)},
    )
    layouts = {
        tuple(r["case"]["layout"])
        for r in rows
        if r["case"]["family"] == "performance" and r["requests"]
    }
    expected = {(0,), (0, 1), (0, 1, 2, 3)}
    assert layouts == expected | ({(0, 2), (0, 1, 3)} if slots else set())


def response(item):
    return Reply(
        raw=[
            {
                "choices": [
                    {"logprobs": {"content": [{"top_logprobs": [{**item, "logprob": -1.0}]}]}}
                ]
            }
        ]
    )


def test_single_byte_protocol_and_explicit_ids_preserve_raw_bytes():
    codec = Codec(Interface(tokenizer="bytes"))
    for value in (194, 195):
        assert prefill(response({"token": "\ufffd", "bytes": [value]}), codec, 1)["first"] == value
        assert prefill(response({"token": "\ufffd", "token_id": value}), codec, 1)["first"] == value
    for invalid in [[256], [True], [-1], [], [194, 1]]:
        with pytest.raises(MissingDistribution):
            prefill(response({"token": "\ufffd", "bytes": invalid}), codec, 1)


def test_partial_unicode_bytes_are_not_the_replacement_codepoint(tmp_path, monkeypatch):
    tk = pytest.importorskip("tokenizers")
    tokenizer = tk.Tokenizer(tk.models.BPE())
    tokenizer.pre_tokenizer = tk.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = tk.decoders.ByteLevel()
    tokenizer.train_from_iterator(
        [d.text + "\n" + d.continuation for d in source().documents] + ["\ufffd\n"] * 30,
        tk.trainers.BpeTrainer(
            vocab_size=600,
            initial_alphabet=tk.pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    path = tmp_path / "vocab.json"
    tokenizer.save(str(path))
    codec = Codec(
        Interface(
            tokenizer="tokenizers",
            tokenizer_file=str(path),
            tokenizer_sha256=file_digest(path),
            input_mode="chat",
        )
    )
    replacement = codec.encode("\ufffd")
    assert len(replacement) == 1
    for value in (194, 195):
        with pytest.raises(MissingDistribution, match="ambiguous_token_bytes"):
            prefill(response({"token": "\ufffd", "bytes": [value]}), codec, 1)
    assert (
        prefill(response({"token": "\ufffd", "bytes": [239, 191, 189]}), codec, 1)["first"]
        == replacement[0]
    )

    from llm_analysis.base import evidence, numerical

    class Split(Hosted):
        def respond(self, body, headers):
            status, data = SyntheticEndpoint.respond(self, body, headers)
            text = body["messages"][0]["content"]
            data["usage"]["prompt_tokens"] = len(codec.encode(text))
            if body.get("logprobs"):
                data["choices"][0]["logprobs"] = response({"token": "\ufffd", "bytes": [194]}).raw[
                    0
                ]["choices"][0]["logprobs"]
                data["choices"][0]["message"]["content"] = "\ufffd"
            return status, data

    def measure(name):
        return run_base(
            tmp_path / name,
            Split(),
            categories=["capacity", "numerical"],
            endpoint={
                **CHAT,
                "interface": {
                    "input_mode": "chat",
                    "tokenizer": "tokenizers",
                    "tokenizer_file": str(path),
                    "tokenizer_sha256": file_digest(path),
                    "stream": False,
                    "framing_tokens": 0,
                },
            },
            settings={"numerical": {"concurrent": False, "top_k": 1, "offsets": [0]}},
        )

    with monkeypatch.context() as patch:
        old = evidence.Journal.finish

        def finish(self, points, **kwargs):
            kwargs.pop("request_evidence_checked", None)
            return old(self, points, **kwargs)

        def unchecked(raw, kind):
            return raw[0]["choices"][0]["logprobs"]["content"][0]["top_logprobs"]

        patch.setattr(evidence.Journal, "finish", finish)
        patch.setattr(numerical, "alternatives", unchecked)
        previous, _, _, earlier = measure("legacy")
    current, _, _, latest = measure("now")
    assert earlier.complete and not latest.complete
    for name, archive in (("legacy", previous), ("now", current)):
        rows = [
            r
            for r in base_rows(Reader().measurement(archive))
            if r.dimensions["family"] == "numerical"
        ]
        assert rows and all(
            r.reason == "ambiguous_token_bytes" and not r.observation_id for r in rows
        )
        assert not reusable(tmp_path / name)
    assert not join(previous, current).summary["coverage"]["first_choice_mismatch_rate"]["matched"]


def test_recheck_of_an_old_inheritance_preserves_unrelated_cases(tmp_path, monkeypatch):
    from test_capacity_review import bind, deployment, execute

    from llm_analysis.analysis.probes import Series
    from llm_analysis.base import evidence, numerical

    class Broken(Overlap):
        def respond(self, body, headers):
            status, data = super().respond(body, headers)
            if body.get("logprobs"):
                row = data["choices"][0]["logprobs"]
                top = row["top_logprobs"][0]
                row["content"] = [
                    {
                        "top_logprobs": [
                            {"token": t, "bytes": [ord(t), 194], "logprob": v}
                            for t, v in top.items()
                        ]
                    }
                ]
            return status, data

    source, path, _, result = run_base(
        tmp_path / "source",
        categories=["capacity", "retrieval"],
        endpoint={"deployment": deployment()},
    )
    assert result.complete
    config = bind(tmp_path / "legacy", (source, path))
    with monkeypatch.context() as patch:
        old = evidence.Journal.finish

        def finish(self, points, **kwargs):
            kwargs.pop("request_evidence_checked", None)
            return old(self, points, **kwargs)

        patch.setattr(evidence.Journal, "finish", finish)
        patch.setattr(
            numerical,
            "alternatives",
            lambda raw, kind: raw[0]["choices"][0]["logprobs"]["content"][0]["top_logprobs"],
        )
        archive, _, index, stored, outcome = execute(config, Broken())
    assert outcome.complete and index["capacity_review"]["outcome"] == "inherited"
    rec = Reader(sources=[source.parent]).measurement(archive)
    series = Series.load(rec)
    marker = series.record.definitions["capacity_reviews"][0]
    assert marker["outcome"] == "inherited"
    assert marker["reassessment"] == "inconclusive" and marker["reasons"] == [
        "ambiguous_token_bytes"
    ]
    rows = base_rows(rec)
    assert len(rows) == len(stored)
    assert any(r.dimensions["scenario"] == "prefill" and not r.observation_id for r in rows)
    assert any(r.dimensions["family"] == "functional" and r.observation_id for r in rows)
    assert not reusable(config.parent)


@pytest.mark.parametrize("source", ["bound", "renderer", "tiny"])
def test_accounting_errors_block_later_calls_in_fresh_and_replay_runs(tmp_path, source):
    import httpx

    class Miscount(Hosted):
        async def __call__(self, request):
            if request.url.path.endswith("analysis/count"):
                return httpx.Response(200, json={"prompt_tokens": 20})
            return await super().__call__(request)

        def respond(self, body, headers):
            status, data = super().respond(body, headers)
            data["usage"]["prompt_tokens"] = 300
            return status, data

    categories = ["capacity", "functional"]
    archive, attempt, _, _ = run_base(
        tmp_path / "seed", Hosted(), endpoint=CHAT, categories=categories
    )
    interface = dict(CHAT["interface"])
    if source == "bound":
        interface["fixed_input_bounds"] = dict.fromkeys(
            ["text", "tools", "structured", "vision"], 25
        )
    if source == "renderer":
        interface["count_route"] = "analysis/count"
    endpoint = {**CHAT, "interface": interface}
    if source == "tiny":
        endpoint["operating_points"] = [dict(context=129, parallelism=1)]
    else:
        endpoint["operator_limits"] = [dict(context=180, parallelism=1)]
    for name, replay in (("current", None), ("repeated", (archive, attempt.name))):
        api = Miscount()
        _, _, rows, _ = run_base(
            tmp_path / name, api, endpoint=endpoint, categories=categories, replay=replay
        )
        probes = [r for r in rows if r["case"]["family"] == "functional"]
        assert len(probes) == 4
        if source == "tiny":
            assert not api.seen
        else:
            assert (
                len(api.seen) == 1
                and probes[0]["finding"]["reason"] == "actual_formatted_length_conflict"
            )
            assert all(not r["requests"] for r in probes[1:])


@pytest.mark.parametrize(
    "template,left,right,expected",
    [
        ({}, None, None, 0),
        ({}, "a" * 64, "a" * 64, 4),
        ({}, "a" * 64, "b" * 64, 0),
        ({"template": "test"}, "a" * 64, "b" * 64, 0),
        ({"template": "test"}, "bad", "bad", 0),
        ({"template_revision": 2}, None, None, 4),
    ],
)
def test_chat_prefix_requires_positive_matching_evidence(tmp_path, template, left, right, expected):
    class Stamped(Template):
        def respond(self, body, headers):
            status, data = super().respond(body, headers)
            if body.get("logprobs") and self.stamp:
                data["llm_analysis"]["prefix_sha256"] = self.stamp
            return status, data

    archives = []
    for name, stamp in [("before", left), ("after", right)]:
        api = Stamped()
        api.stamp = stamp
        archives.append(rendered(tmp_path / name, template, api))
    pair = join(*archives)
    assert pair.summary["coverage"]["first_choice_mismatch_rate"]["matched"] == expected
    assert evaluate(pair, fixed()).status == "pass"
