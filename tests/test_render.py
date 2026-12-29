"""Reproducible, offline displays of sealed analysis records, including untrusted labels."""

import base64
import hashlib
import json
import sys
from html.parser import HTMLParser

import pytest
from base_helpers import run_base
from conftest import EXAMPLES, PASS, ZERO
from test_benchmark_comparison import join, policy
from test_benchmark_report import ERROR, REVIEW, TIMEOUT, run
from test_legacy import sample

from llm_analysis.analysis.evaluate import evaluate
from llm_analysis.analysis.legacy import read_legacy
from llm_analysis.analysis.model import Body, Comparison
from llm_analysis.analysis.query import query
from llm_analysis.analysis.records import Reader
from llm_analysis.analysis.report import report
from llm_analysis.cli import main
from llm_analysis.files import CoreError, Invalid, load_config, read_json, write_json
from llm_analysis.render import page, publish

DECISION = EXAMPLES / "evaluation.json"
PAIR = EXAMPLES / "comparison.json"


class Content(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.references = set()
        self.tags = []
        self.values = []
        self.policy = None

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        assert tag not in {
            "img",
            "iframe",
            "embed",
            "link",
            "object",
            "form",
            "base",
            "video",
            "audio",
            "source",
            "math",
            "foreignobject",
        }
        a = dict(attrs)
        if "id" in a:
            assert a["id"] not in self.ids
            self.ids.add(a["id"])
        if "href" in a:
            assert tag == "a" and a["href"].startswith("#")
            self.references.add(a["href"][1:])
        if tag == "meta" and "http-equiv" in a:
            assert a["http-equiv"] == "Content-Security-Policy"
            self.policy = a["content"]
        for k in a:
            assert not k.lower().startswith("on") and k not in (
                "src",
                "srcset",
                "style",
                "data",
                "action",
            )

    def handle_data(self, data):
        self.values.append(data)


def checked(rendered):
    doc = Content()
    doc.feed(rendered)
    doc.close()
    assert rendered.startswith("<!doctype html>")
    assert doc.references <= doc.ids and {"top", "results"} <= doc.ids
    assert doc.tags.count("h1") == doc.tags.count("script") == doc.tags.count("style") == 1
    assert "default-src 'none'" in doc.policy and "connect-src 'none'" in doc.policy
    assert "unsafe-inline" not in doc.policy and "unsafe-eval" not in doc.policy
    for name in ("script", "style"):
        text = rendered.split("<" + name + ">")[1].split("</" + name + ">")[0]
        code = base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode()
        assert name + "-src 'sha256-" + code + "'" in doc.policy
    return " ".join(doc.values)


def saved(tmp_path, name, obj):
    file = tmp_path / (name + ".json")
    write_json(file, obj.model_dump())
    return file


@pytest.mark.parametrize(("file", "link"), [(PAIR, None), (DECISION, None), (DECISION, PAIR)])
def test_render_saved_examples_without_workspace(file, link, tmp_path):
    target = tmp_path / "report.html"
    root = tmp_path / "absent"
    result = publish(file, target, root, link)
    doc = target.read_text()
    content = checked(doc)
    assert result["bytes"] == len(doc.encode("utf-8"))
    assert not root.exists() and str(tmp_path) not in doc
    assert doc == page(file, link).html()
    assert "3%" in content and "100 / 100" in content
    if file == DECISION:
        for label in [
            "warning",
            "2%",
            "5%",
            "-1 pp",
            "retrieval accuracy",
            "first choice mismatch rate",
            "Exit code",
            "improved",
        ]:
            assert label in content
        assert "reference value" in content.lower()
    else:
        assert all(
            m in content for m in ["94%", "95%", "Direct metric", "Matched", "Complete".lower()]
        )
        assert 'class="rate reference"' in doc
    assert "synthetic-token-choices" in content and '<a href="#evidence-' in doc
    assert ("Differences" in content) == (file == PAIR or link is not None)
    with pytest.raises((CoreError, FileExistsError)):
        publish(file, target, root, link)
    assert target.read_text() == doc


def test_html_is_text_including_anchors_and_forged_markup(tmp_path):
    injection = '"><script>window.injected=true</script><img src=x onerror=alert()><a href="javascript:very_bad">danger</a>'
    source = read_json(PAIR)
    source.pop("comparison_id")
    source["points"][0]["point"] = injection
    source["points"][0]["evidence"] = [injection]
    source["points"][0]["conditions"]["scenario"] = injection
    source["records"]["demo-original"]["system"]["model"] = injection
    source["differences"][0]["field"] = injection
    source["differences"][0]["candidate"] = {"payload": injection}
    pair = Comparison.seal(Body.model_validate(source))
    doc = page(saved(tmp_path, "evil", pair)).html()
    output = checked(doc)
    assert injection not in doc and injection in output
    assert "&lt;script&gt;" in doc


@pytest.mark.parametrize("file", [PAIR, DECISION])
def test_changed_analysis_file_rejected(tmp_path, file):
    data = read_json(file)
    data["candidate_id"] = "other"
    src = tmp_path / "altered.json"
    target = tmp_path / "report.html"
    write_json(src, data)
    with pytest.raises(Invalid):
        publish(src, target, tmp_path)
    assert not target.exists()


def test_companion_must_be_same_comparison(tmp_path):
    other = read_json(PAIR)
    other.pop("comparison_id")
    other["points"][0]["metrics"]["first_choice_mismatch_rate"]["value"] = 0
    unrelated = saved(tmp_path, "new", Comparison.seal(Body.model_validate(other)))
    with pytest.raises(Invalid, match="different comparison"):
        page(DECISION, unrelated)
    with pytest.raises(Invalid, match="Only an evaluation"):
        page(PAIR, PAIR)


@pytest.mark.parametrize(
    "contents",
    [
        "{}",
        "null",
        '{"foo":3}',
        "[]",
        '{"schema_version":1,"status":"error","exit_code":64}',
        "oops",
    ],
)
def test_malformed_or_unsupported_inputs_fail_closed(tmp_path, contents):
    file = tmp_path / "item.json"
    file.write_text(contents)
    with pytest.raises(Invalid):
        publish(file, tmp_path / "view.html", tmp_path)
    assert not (tmp_path / "view.html").exists()


@pytest.mark.parametrize(
    "name",
    [
        "state/x.html",
        "archive/view.html",
        "artifacts/datasets/chart.html",
        "x.json",
        "x.HTML",
        "x.htm",
        ".llm-worker/plot.html",
        ".trials/view.html",
    ],
)
def test_guard_output_paths(tmp_path, name):
    with pytest.raises(Invalid):
        publish(PAIR, tmp_path / name, tmp_path)
    assert not (tmp_path / name).exists()


def test_archive_and_symlink_outputs(tmp_path, engine):
    first = run(engine, [[PASS, ZERO]])
    other = tmp_path / "separate"
    with pytest.raises(Invalid):
        publish(PAIR, first / "visual.html", other)
    linked = tmp_path / "linked.json"
    linked.symlink_to(DECISION)
    with pytest.raises(Invalid):
        page(linked)
    target = tmp_path / "view.html"
    target.symlink_to(other)
    with pytest.raises(Invalid):
        publish(PAIR, target, tmp_path)
    assert not other.exists()
    assert report(Reader(), first).measurement.id == first.name


def test_benchmark_selection_and_retry_accounting(engine, tmp_path):
    source = run(engine, [[PASS, ZERO], [TIMEOUT, ERROR], [REVIEW, ZERO]], retry=True)
    records = report(Reader(), source)
    doc = page(saved(tmp_path, "scores", records)).html()
    content = checked(doc)
    for label in (
        "25%",
        "1 correct out of 4 counted outcomes",
        "counted failure",
        "excluded error",
        "under review",
        "published timeout",
        "Repeat 3",
        "Earlier attempts",
        "Repetitions",
        "partial",
        "Endpoint",
    ):
        assert label.casefold() in content.casefold()
    assert (
        records.report_id in doc
        and source.name in doc
        and records.measurement.manifest_sha256 in doc
    )
    assert "https://inference.example.invalid" not in doc


def test_official_totals_separate_from_equal_weight_questions(tmp_path, engine):
    a = run(engine, [[PASS, ZERO], [ZERO, PASS], [PASS, TIMEOUT], [ZERO, ZERO]])
    b = run(engine, [[PASS, ZERO]])
    pair = join(a, b)
    result = evaluate(pair, policy())
    first = saved(tmp_path, "pair", pair)
    second = saved(tmp_path, "decision", result)
    for markup in (page(first).html(), page(second, first).html()):
        content = checked(markup)
        assert "7 / 12" in content and "Question pairs" in content
        assert "Gains" in content and "Losses" in content and "Ties" in content
        assert "short-answer" in content and "extract-date" in content
    assert "Matched-question accuracy" in page(first).html()


def test_historical_and_reused_selected_observations(tmp_path, engine):
    first = run(engine, [[PASS, ZERO]])
    again = run(engine, [[ZERO, ZERO]], reusing=True)
    imported = saved(tmp_path, "old", read_legacy(sample(tmp_path / "items.csv"), "benchy-tasks"))
    result = query(tmp_path, [first, again, imported], group_by=["engine_version"])
    source = saved(tmp_path, "selected", result)
    doc = page(source).html()
    content = checked(doc)
    assert "omit_this" not in doc
    assert "Historical metadata is unverified" in content and "historical only" in content
    assert "Historical score" in content and "0.75" in content
    assert (
        "Duplicate observations" in content
        and "Complete sections" in content
        and "reused" in content
    )
    assert result.query_id in content and first.name in content
    assert "Mixed fields" in content


def test_empty_query(tmp_path, engine):
    path = run(engine, [[ZERO, ZERO]])
    data = query(tmp_path, [path], where=["model=absent"])
    markup = page(saved(tmp_path, "empty", data)).html()
    content = checked(markup)
    assert "No rows matched" in content and "model" in content
    assert "0 / 2" in content and path.name in content
    assert "Complete sections" not in content


def test_base_performance_and_new_context(tmp_path):
    path = run_base(tmp_path / "run", categories=["capacity", "performance"])[0]
    data = query(tmp_path, [path])
    html = page(saved(tmp_path, "speed", data)).html()
    content = checked(html)
    assert "Aggregate throughput" in content and "tokens/s" in content and "Streams" in content
    assert "temporary-secret-value" not in html and "historical only" not in content
    assert html.count('class="rate"') == len(
        {
            r.observation_id
            for r in data.rows
            if r.observation_id
            and r.dimensions.get("family") == "performance"
            and r.measurements.get("aggregate_tokens_per_second") is not None
        }
    )


def test_script_interface_has_machine_summary_and_no_replace(tmp_path, capsys, monkeypatch):
    dest = tmp_path / "one.html"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-analysis",
            "--root",
            str(tmp_path),
            "render",
            str(DECISION),
            "--comparison",
            str(PAIR),
            "--json",
            "--output",
            str(dest),
        ],
    )
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["bytes"] == dest.stat().st_size
    assert result["record_id"] == read_json(DECISION)["evaluation_id"]
    assert main() == 2
    assert "error" in json.loads(capsys.readouterr().err)
    assert dest.exists()


def test_descriptive_pairs_show_actual_values_without_loss_or_threshold(tmp_path):
    from llm_analysis.protocols import Policy

    config = load_config(EXAMPLES / "policies" / "alternative.yaml", Policy)
    pair = load_config(PAIR, Comparison)
    decision = evaluate(pair, config)
    html = page(saved(tmp_path, "describe", decision)).html()
    assert "94% → 95%" in html and "Reference → candidate" in html
    assert "No threshold" in html and "<small>Loss</small>" not in html


@pytest.mark.parametrize("reason", ["not_measured", "not_comparable"])
@pytest.mark.parametrize("matched", [0, 80])
def test_partial_coverage_identifies_only_the_unmatched_subset(tmp_path, reason, matched):
    obj = read_json(PAIR)
    obj.pop("comparison_id")
    v = obj["points"][1]["metrics"]["retrieval_accuracy"]
    v.update(matched=matched, missing=reason)
    if not matched:
        v.update(baseline=None, candidate=None)
    pair = Comparison.seal(Body.model_validate(obj))
    doc = page(saved(tmp_path, "partial", pair)).html()
    reason = "unmatched" if reason == "not_comparable" else reason
    if matched:
        assert 'class="pill warn">partial' in doc
        assert "<small>20 " + reason.replace("_", " ") + "</small>" in doc
        assert "94%" in doc and "95%" in doc
    else:
        assert 'class="pill quiet">' + reason.replace("_", " ") in doc
        assert 'class="pill warn">partial' not in doc


@pytest.mark.parametrize("extra", [[], ["--output", "here.html", "--unknown"]])
def test_machine_diagnostics_cover_argument_errors(monkeypatch, capsys, extra):
    monkeypatch.setattr(sys, "argv", ["llm-analysis", "render", str(PAIR), "--json", *extra])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert json.loads(output.err)["kind"] == "InvalidArguments" and not output.out


def test_cancelled_before_dispatch_shows_planned_conditions(engine, mixed, tmp_path):
    from conftest import EP

    with engine.ownership():
        pid = engine.submit(mixed, EP)
        engine.control("cancel", pid)
        data = report(Reader(), engine.archive.folder(pid))
    html = page(saved(tmp_path, "cancelled", data)).html()
    content = checked(html)
    assert "Planned generation and resource conditions" in content
    assert "No recorded attempts" in content and "Jobs without recorded attempts" in content
    for condition in ("output_budget", "reasoning_effort", "time", "tool"):
        assert condition in content


def test_partial_questions_and_estimated_prices_visible(tmp_path, engine):
    from test_benchmark_report import NAME, PRICES

    from llm_analysis.analysis.report import settings
    from llm_analysis.execution import Outcome
    from llm_analysis.protocols import Result

    yes = Outcome(Result(grade_validity="valid", score=1, input_tokens=100, output_tokens=50))
    no = Outcome(Result(grade_validity="valid", score=0, input_tokens=100, output_tokens=50))
    a = run(engine, [[yes, no]])
    b = run(engine, [[yes, yes]])
    incomplete = run(engine, [[PASS, ZERO], [ZERO, ERROR]])
    partial = join(incomplete, b)
    content = checked(page(saved(tmp_path, "some", partial)).html())
    assert "2 items with at least one pair" in content
    assert "1 / 2" in content and "partial" in content and "50%" in content
    cfg = settings()
    cfg.prices[NAME] = PRICES
    pair = join(a, b, benchmark_settings=cfg)
    for record in (pair, report(Reader(), a, cfg)):
        content = checked(page(saved(tmp_path, type(record).__name__, record)).html())
        assert "estimated cost per solved item" in content.lower() and "illustrative" in content
        assert "0.001 EUR" in content
    assert "0.0005 EUR/solution" in page(tmp_path / "Comparison.json").html()
    from llm_analysis.protocols import Policy

    for unit, expected in (
        ("relative", ["-50%", "0.1%", "0.01%"]),
        ("absolute", ["-0.0005 EUR/solution", "0.001 EUR/solution", "0.0001 EUR/solution"]),
    ):
        limits = Policy(
            id="prices",
            version=1,
            mode="evaluate",
            rules={
                "cost_per_solved": {
                    "direction": "lower",
                    "unit": unit,
                    "max_loss": 0.001,
                    "warn_above": 0.0001,
                }
            },
        )
        record = evaluate(pair, limits)
        body = page(saved(tmp_path, unit, record), tmp_path / "Comparison.json").html()
        assert all(x in body for x in expected)


def test_numerical_residuals_and_calibration_sources(tmp_path):
    from llm_analysis.analysis.compare import compare
    from llm_analysis.protocols import Policy

    a, b, c = [
        run_base(
            tmp_path / str(i),
            categories=["capacity", "numerical"],
            settings={
                "numerical": {
                    "top_k": 5,
                    "offsets": [0],
                    "layouts": [[0, 1]],
                    "concurrent_lengths": [1500],
                }
            },
        )[0]
        for i in range(3)
    ]
    pair = compare(Reader(), a, b, calibration=[c])
    original = saved(tmp_path, "numerical", pair)
    decision = evaluate(
        pair,
        Policy(
            id="test",
            version=1,
            mode="evaluate",
            rules={"max_abs_logprob_change": {"max_value": "reference_self_variation"}},
        ),
    )
    links = {
        key: {
            path
            for p in pair.points
            for sample in p.samples
            for path in sample["details"].get(key, {}).values()
        }
        for key in ["calibration", "calibration_controls"]
    }
    assert all(links.values())
    for view in (page(original), page(saved(tmp_path, "with-controls", decision), original)):
        data = checked(view.html())
        for field in (
            "prefix_sha256",
            "baseline_residual",
            "candidate_residual",
            "baseline_only",
            "candidate_only",
        ):
            assert field in data
        assert all(paths.issubset(view.evidence) for paths in links.values())
        assert "temporary-secret-value" not in data


@pytest.mark.parametrize("matched", [0, 1])
def test_mixed_coverage_reasons_use_samples_not_exclusion_counts(engine, tmp_path, matched):
    from test_benchmark_report import make_suite

    from llm_analysis.execution import Outcome
    from llm_analysis.protocols import Result

    make_suite(engine, matched + 2)
    a = run(engine, [[PASS] * (matched + 2)])
    partial = Outcome(Result(grade_validity="valid", score=0.5))
    b = run(engine, [[ERROR, partial] + [ZERO] * matched])
    pair = join(a, b)
    content = checked(page(saved(tmp_path, "mixed", pair)).html())
    assert "1 not comparable · 1 not measured" in content
    assert "2 not comparable" not in content
    assert "partial" in content if matched else "unmatched" in content
