"""Old views are unverified observations. All sample rows are invented."""

import csv
import hashlib
import json
import sys

import pytest

from llm_analysis.analysis.legacy import FIELDS, Legacy, load_legacy, read_legacy, verify_legacy
from llm_analysis.analysis.query import query
from llm_analysis.cli import main
from llm_analysis.files import CoreError, Invalid, digest, write_json


def sample(path, kind="benchy-tasks", updates=None):
    raw = {
        "collected": "2001-02-03T10:00:00+0100",
        "time": "2001-02-03T09:00:00Z",
        "model": "sample",
        "quant": "fp8",
        "engine": "example 1.3",
        "variant": "new",
        "benchmark": "demo",
        "task_version": "revision/1",
        "harness": "fixture 1.2",
        "effort": "high",
        "sampling": json.dumps(
            {"temperature": 0.0, "extra_body": {"min_p": 0.001, "secret": "omit_this"}}
        ),
        "max_tokens": 4096,
        "parallel": 1,
        "overlap": 1,
        "repeat": 1,
        "trial": "no",
        "item": "S/式",
        "item_index": "01",
        "correct": 0,
        "score": 0.75,
        "stop_reason": "end",
        "input_tokens": 19,
        "cached_tokens": 0,
        "output_tokens": 11,
        "latency_s": 1.8,
        "ttft_s": 0.15,
        "problem": "TimeoutError",
        "explicit_controls": 2,
        "output_policy": "remaining_context",
        "context_tokens": 16384,
        "limit_source": "https://example.invalid/omit_this",
        "run_id": "old1",
        "stage": "context",
        "step": "lookups",
        "status": "unclear",
        "prompt_tokens": 3023,
        "active_together": 1,
        "gen_tokens": 11,
        "decode_tps": 2.5,
        "request": 0,
        "asked": 2,
        "seed": 0,
        "target_tokens": 3040,
        "completion_tokens": 11,
        "http_status": 0,
        "correct_at_percent": "10|90",
        "finish_reason": "stop",
    }
    values = {k: raw.get(k, "") for k in FIELDS[kind]}
    values.update(
        machine="omit_this",
        endpoint_id="omit_this",
        server="omit_this",
        answer="omit_this\nline2",
        flags="omit_this",
        unknown_column="omit_this",
        expected="omit_this",
        base_url="omit_this",
    )
    values.update(updates or {})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=values)
        writer.writeheader()
        writer.writerow(values)
    return path


@pytest.mark.parametrize("kind", list(FIELDS))
def test_legacy_sources_and_provenance(tmp_path, kind):
    src = sample(tmp_path / "data.csv", kind)
    before = src.read_bytes()
    obj = read_legacy(src, kind)
    assert src.read_bytes() == before
    assert obj.source_sha256 == hashlib.sha256(before).hexdigest()
    assert obj.source_bytes == len(before)
    assert obj.unrecognized_columns == 1 and {"machine", "answer", "server"} <= set(
        obj.omitted_columns
    )
    assert not any(
        word in obj.model_dump_json()
        for word in ("omit_this", "example.invalid", str(tmp_path), "unknown_column")
    )
    assert obj.eligibility == "historical_only" and obj.format == kind
    (row,) = obj.rows
    assert (
        row.record == 1 and row.values["cached_tokens"] == 0 and row.values["legacy_correct"] == 0
    )
    assert {
        "engine_version",
        "hardware",
        "grade_validity",
        "measurement_identity",
        "generation_enforcement",
    } <= set(row.unavailable)
    if kind == "benchy-tasks":
        assert (
            row.values["sampling.temperature"] == 0.0
            and row.values["sampling.extra_body.min_p"] == 0.001
        )
        assert row.values["legacy_score"] == 0.75 and row.values["item_index"] == "01"
        assert row.values["legacy_max_tokens"] == 4096 and row.values["context"] == 16384
        assert row.values["problem"] == "TimeoutError" and "limit_source_sha256" in row.values
        assert "observed_at" in row.unavailable
    elif kind == "benchy-requests":
        assert {"engine", "quantization", "model", "harness"} <= set(row.unavailable)
        assert row.values["request"] == row.values["prompt_seed"] == row.values["http_status"] == 0
        assert row.values["correct_at_percent"] == "10|90"
        assert row.values["legacy_max_tokens"] == 4096
    else:
        assert row.values["active_together"] == 1 and row.values["decode_tps"] == 2.5
        assert row.values["engine"] == "example 1.3" and row.values["legacy_gen_tokens"] == 11
    saved = tmp_path / "saved.json"
    write_json(saved, obj.model_dump())
    assert verify_legacy(saved, src) == obj
    src.write_bytes(before + b"\n")
    with pytest.raises(CoreError):
        verify_legacy(saved, src)
    src.unlink()
    assert load_legacy(saved) == obj
    data = query(tmp_path, [saved, saved])
    assert len(data.rows) == 1
    assert data.overall.distinct_observations == 0 and not data.complete_sections
    entry = data.rows[0]
    assert entry.source_id == obj.source_sha256 and entry.status == "historical_only"
    assert (
        entry.observation_id is None and entry.reused is None and "score" not in entry.measurements
    )


@pytest.mark.parametrize(
    "value",
    [
        "api-key=omit_this",
        "Bearer omit_this",
        "--password omit_this",
        "Authorization: omit_this",
        "https://omit_this.invalid",
        "10.0.0.1:8080 omit_this",
        "sk-omit_this_more",
        "abc\nomit_this",
        "x" * 1200 + "omit_this",
    ],
)
def test_redacted_historical_labels_and_unsupported_fields(tmp_path, value):
    src = sample(
        tmp_path / "data.csv",
        updates={"variant": value, "problem": "omit_this details", "api_key": "omit_this"},
    )
    obj = read_legacy(src, "benchy-tasks")
    assert set(obj.rows[0].redacted) == {"variant", "problem"}
    assert {"variant", "problem"} <= set(obj.rows[0].unavailable)
    assert "omit_this" not in obj.model_dump_json()


@pytest.mark.parametrize("value", ["nan", "Infinity", "-inf", "1.1.1", "1e9999", "1_000"])
def test_invalid_historical_numbers(tmp_path, value):
    src = sample(tmp_path / "data.csv", updates={"score": value})
    with pytest.raises(Invalid):
        read_legacy(src, "benchy-tasks")


@pytest.mark.parametrize(
    ("k", "v"),
    [
        ("repeat", 0),
        ("parallel", -2),
        ("max_tokens", "5.5"),
        ("input_tokens", "x"),
        ("sampling", '{"seed":null,"seed":3}'),
        ("sampling", "[]"),
        ("sampling", "NaN"),
        ("sampling", '{"n":1e9999}'),
    ],
)
def test_bad_controls(tmp_path, k, v):
    src = sample(tmp_path / "bad.csv", updates={k: v})
    with pytest.raises(Invalid):
        read_legacy(src, "benchy-tasks")


@pytest.mark.parametrize(
    "text",
    [
        b"",
        b"benchmark,repeat,item,score\n",
        b"item,score\na,0\n",
        b"benchmark,repeat,item,score,item\nb,1,i,0,i\n",
        b"benchmark,repeat,item,score\nb,1,i\n",
        b"benchmark,repeat,item,score\nb,1,i,0,x\n",
        b"benchmark,repeat,item,score\n,,,\n",
        b"benchmark,repeat,item,score\nb,1,i,\xff\n",
        b'benchmark,repeat,item,score\nb,1,"bad,0\n',
        b"benchmark,repeat,item,score,run_id,stage,step,request\nb,1,i,0,r,a,b,1\n",
        b"benchmark,repeat,item,score,expected\n,,,,secret\n",
        b"benchmark,repeat,item,score,\nb,1,i,0,x\n",
        b" benchmark,repeat,item,score\nb,1,i,0\n",
    ],
)
def test_empty_malformed_ambiguous(tmp_path, text):
    src = tmp_path / "bad.csv"
    src.write_bytes(text)
    with pytest.raises(Invalid):
        read_legacy(src, "benchy-tasks")


def test_bad_source_and_wrong_kind(tmp_path):
    src = sample(tmp_path / "a.csv")
    symlink = tmp_path / "linked"
    symlink.symlink_to(src)
    for path in (symlink, tmp_path, tmp_path / "absent"):
        with pytest.raises(Invalid):
            read_legacy(path, "benchy-tasks")
    with pytest.raises(Invalid):
        read_legacy(src, "benchy-steps")
    src.write_text("run_id,stage,step,request,correct_at_percent\nx,y,z,1,101\n")
    with pytest.raises(Invalid):
        read_legacy(src, "benchy-requests")


def test_unknown_distinct_from_zero_and_duplicate_rows(tmp_path):
    src = tmp_path / "few.csv"
    src.write_text("benchmark,repeat,item,score\nb,1,i,0\nb,1,i,0\n\nb,1,i,\n")
    old = read_legacy(src, "benchy-tasks")
    rows = old.rows
    assert [r.record for r in rows] == [1, 2, 3]
    assert rows[0].values == rows[1].values and rows[0].values["legacy_score"] == 0
    assert "legacy_score" in rows[2].unavailable and "legacy_max_tokens" in rows[0].unavailable
    assert old.unrecognized_columns == 0
    body = old.model_dump(exclude={"legacy_id"})
    body["rows"][0]["unavailable"] = []
    with pytest.raises(ValueError):
        Legacy(**body, legacy_id=digest(body))


def test_excluded_long_field_and_replaced_source(tmp_path, monkeypatch):
    prior = csv.field_size_limit()
    src = sample(tmp_path / "report.csv", updates={"answer": "a" * 200000})
    assert len(read_legacy(src, "benchy-tasks").rows) == 1
    assert csv.field_size_limit() == prior
    monkeypatch.setattr("llm_analysis.analysis.legacy.file_digest", lambda p: "b" * 64)
    with pytest.raises(CoreError, match="changed"):
        read_legacy(src, "benchy-tasks")


def test_cli_import_verify_and_use_without_a_workspace(tmp_path, monkeypatch, capsys):
    def cli(*args, code=0):
        monkeypatch.setattr(
            sys, "argv", ["llm-analysis", "--root", str(tmp_path / "absent"), *map(str, args)]
        )
        assert main() == code
        got = capsys.readouterr()
        assert "omit_this" not in got.out + got.err
        return got.out

    path = sample(tmp_path / "data.csv")
    output = tmp_path / "issued.json"
    args = "import-legacy", path, "--format", "benchy-tasks"
    obj = json.loads(cli(*args, "--output", output))
    assert obj["rows"] == 1 and obj["eligibility"] == "historical_only"
    assert "Valid" in cli("validate", "legacy", output)
    assert json.loads(cli(*args))["legacy_id"] == obj["legacy_id"]
    assert json.loads(cli("verify-legacy", output, path))["verified"]
    assert len(json.loads(cli("query", output, "--where", "legacy_score=0.75"))["rows"]) == 1
    cli(*args, "--output", output, code=2)
    data = json.loads(output.read_text())
    data["rows"][0]["values"]["legacy_score"] = 1
    output.write_text(json.dumps(data))
    cli("verify-legacy", output, path, code=2)
    cli("query", output, code=2)
    assert not (tmp_path / "absent").exists()


def test_legacy_endpoint_labels_stay_private_across_correlated_exports(tmp_path):
    links = set()
    files = []
    for kind in ("benchy-steps", "benchy-requests"):
        source = sample(
            tmp_path / (kind + ".csv"), kind, {"run_id": "20000101-010203-private-profile-2"}
        )
        old = read_legacy(source, kind)
        assert "private-profile" not in old.model_dump_json()
        links.add(old.rows[0].values["legacy_run_sha256"])
        target = source.with_suffix(".json")
        write_json(target, old.model_dump())
        files.append(target)
    assert len(links) == 1
    q = query(tmp_path, files, group_by=["legacy_run_sha256"])
    assert "private-profile" not in q.model_dump_json()
    assert len(q.groups) == 1
