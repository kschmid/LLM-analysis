import csv
import json
import os
import shutil
import subprocess
import sys

import pytest
from conftest import EP, EXAMPLES, PASS, ZERO

from llm_analysis.files import Conflict, IntegrityError, atomic_bytes
from llm_analysis.state import StateStore
from llm_analysis.storage import verify


def run_one(engine, plan):
    with engine.ownership():
        pid = engine.submit(plan, EP, rerun=True)
        w = engine.issue()
        (w.native / "native.log").write_text("synthetic trace")
        engine.finish(w.active, ZERO)
    return pid


def test_portable_and_rebuildable(engine, single, tmp_path):
    pid = run_one(engine, single)
    d = engine.archive.folder(pid)
    assert not (engine.store.plans / pid).exists()
    assert verify(d).run_id == pid
    new = tmp_path / "copied" / "run"
    shutil.copytree(d, new)
    assert verify(new).run_id == pid
    row = next(engine.archive.rows())
    assert row["score"] == "0.0" and row["grade_validity"] == "valid"
    assert (d / row["evidence"] / "native.log").read_text() == "synthetic trace"
    old = engine.archive.catalog.read_bytes()
    engine.archive.catalog.unlink()
    assert engine.archive.rebuild() == 1
    assert old == engine.archive.catalog.read_bytes()


@pytest.mark.parametrize("damage", ["deleted", "changed", "extra", "symlink", "manifest"])
def test_damage_detected(engine, single, damage, tmp_path):
    pid = run_one(engine, single)
    d = engine.archive.folder(pid)
    original = engine.archive.catalog.read_bytes()
    if damage == "deleted":
        (d / "plan.yaml").unlink()
    if damage == "changed":
        (d / "results.csv").write_text("not intact")
    if damage == "extra":
        (d / "hidden").write_bytes(b"later")
    if damage == "symlink":
        (d / "link").symlink_to(tmp_path)
    if damage == "manifest":
        f = d / "manifest.json"
        m = json.loads(f.read_text())
        m["status"] = "cancelled"
        f.write_text(json.dumps(m))
    with pytest.raises(IntegrityError):
        engine.archive.rebuild()
    assert engine.archive.catalog.read_bytes() == original


@pytest.mark.parametrize("when", ["before", "after"])
def test_archive_recovery_across_rename(engine, single, monkeypatch, when):
    original = engine.archive.publish

    def fail(*args):
        if when == "after":
            original(*args)
        raise OSError("disk full")

    with engine.ownership(), monkeypatch.context() as m:
        pid = engine.submit(single, EP)
        work = engine.issue()
        m.setattr(engine.archive, "publish", fail)
        with pytest.raises(OSError):
            engine.finish(work.active, PASS)
        with pytest.raises(Conflict):
            engine.issue()
    with engine.ownership():
        assert not engine.issue()
        assert engine.archive.verify(pid).status == "completed"
        assert len(list(engine.archive.rows())) == 1


def test_duplicate_ownership_refused_in_another_process(engine, tmp_path):
    with engine.ownership():
        with pytest.raises(Conflict), StateStore(engine.store.path).ownership():
            pass
        code = """
import sys
from pathlib import Path
from llm_analysis.files import Conflict
from llm_analysis.state import StateStore
try:
    with StateStore(Path(sys.argv[1])).ownership():
        raise SystemExit(99)
except Conflict:
    pass
"""
        subprocess.run(
            [sys.executable, "-c", code, str(engine.store.path)],
            check=True,
            env={**os.environ, "PYTHONPATH": str(EXAMPLES.parent / "src")},
        )


def test_corrupt_snapshot_blocks_start(engine, single):
    with engine.ownership():
        engine.submit(single, EP)
    snapshot = engine.store.current
    snap = json.loads(snapshot.read_text())
    snap["snapshot"]["plans"] = {}
    snapshot.write_text(json.dumps(snap))
    with pytest.raises(IntegrityError), engine.ownership():
        pass
    snapshot.unlink()
    with pytest.raises(IntegrityError), engine.ownership():
        pass


def test_changed_job_blocks_dispatch(engine, single):
    with engine.ownership():
        engine.submit(single, EP)
    next(engine.store.plans.rglob("job.json")).write_text("{}")
    with pytest.raises(IntegrityError), engine.ownership():
        pass


def test_changed_receipt_blocks_start(engine, mixed):
    with engine.ownership():
        engine.submit(mixed, EP)
        work = engine.issue()
        engine.finish(work.active, ZERO)
    (work.native / "changed").write_text("late")
    with pytest.raises(IntegrityError), engine.ownership():
        pass


def test_failed_snapshot_replacement_preserves_old_claim(engine, single, monkeypatch):
    with engine.ownership(), monkeypatch.context() as m:
        engine.submit(single, EP)
        work = engine.issue()
        previous = engine.store.current.read_bytes()
        original = os.replace

        def fail(src, dst):
            if dst == engine.store.current:
                raise OSError("disk full")
            return original(src, dst)

        m.setattr(os, "replace", fail)
        with pytest.raises(OSError):
            engine.finish(work.active, ZERO)
        assert engine.store.current.read_bytes() == previous
    with engine.ownership():
        assert not engine.issue()
        assert [r["score"] for r in engine.archive.rows()] == ["0.0"]


def test_inline_credential_absent_from_disk(engine, single, tmp_path):
    from pydantic import SecretStr

    ep = engine.workspace.profile(EP)
    ep.endpoint.api_key = SecretStr("test-never-store-me")
    ep.endpoint.credential_env = None
    run_one(engine, single)
    for f in tmp_path.rglob("*"):
        if f.is_file():
            assert b"test-never-store-me" not in f.read_bytes()


def test_write_once(tmp_path):
    f = tmp_path / "record.json"
    atomic_bytes(f, b"one", replace=False)
    with pytest.raises(FileExistsError):
        atomic_bytes(f, b"two", replace=False)
    assert f.read_bytes() == b"one"


@pytest.mark.parametrize("changed", [False, True])
def test_interrupted_cleanup_keeps_new_evidence(engine, single, monkeypatch, changed):
    def interrupted(*args):
        raise OSError("cleanup interrupted")

    with engine.ownership(), monkeypatch.context() as m:
        pid = engine.submit(single, EP)
        work = engine.issue()
        (work.native / "log").write_text("expected")
        m.setattr(engine.archive, "clear_staging", interrupted)
        with pytest.raises(OSError):
            engine.finish(work.active, ZERO)
        assert not engine.plans and engine.poisoned
    assert engine.archive.verify(pid).status == "completed"
    if changed:
        (work.native / "log").write_text("new evidence")
        with pytest.raises(IntegrityError, match="Unarchived evidence"), engine.ownership():
            pass
        assert (work.native / "log").read_text() == "new evidence"
    else:
        with engine.ownership():
            assert not (engine.store.plans / pid).exists()
            assert not engine.issue()
            assert len(list(engine.archive.rows())) == 1


def test_runtime_and_basis_preserved(engine, single):
    pid = run_one(engine, single)
    folder = engine.archive.folder(pid)
    record = json.loads(next((folder / "attempts").glob("*.json")).read_text())["active"]
    assert record["runtime"]["inventory_sha256"]
    assert record["runtime"]["lock_sha256"]
    assert record["runtime"]["source_sha256"]
    assert "pydantic" in record["runtime"]["dependencies"]
    assert record["claim"]["worker_jobs_at_start"] == 1
    assert record["claim"]["endpoint_streams_at_start"] == 1
    assert {q["source"] for q in record["claim"]["sizing"]} == {"fallback"}
    row = next(csv.DictReader((folder / "resources.csv").read_text().splitlines()))
    assert row["runner_memory_mib"] == "512"
    assert row["reserved_memory_mib"] == "128"


def test_mixed_plan_checks_reused_evidence_on_recovery(engine, single, mixed, tmp_path):
    pid = run_one(engine, single)
    with engine.ownership():
        next_pid = engine.submit(mixed, EP)
        assert any(p.reused for p in engine.plans[next_pid].jobs.values())
    original = engine.archive.folder(pid)
    moved = tmp_path / "removed"
    original.rename(moved)
    with pytest.raises(IntegrityError), engine.ownership():
        pass
    moved.rename(original)
    with engine.ownership():
        assert engine.issue().active.claim.plan == next_pid
