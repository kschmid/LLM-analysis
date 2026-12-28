"""Reproductions from the independent review of the initial scheduler."""

import json
import os

import pytest
from conftest import EP, OUTAGE, PASS, ZERO
from pydantic import ValidationError

from llm_analysis.config import Component, Deployment, Limits, Requirements
from llm_analysis.execution import Outcome
from llm_analysis.files import Conflict, IntegrityError, Invalid
from llm_analysis.planning import _requirements, resolve
from llm_analysis.protocols import Result
from llm_analysis.resources import Observation
from llm_analysis.state import Receipt, checked
from llm_analysis.status import status


def test_grade_corruption_before_commit(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        engine.store.record(work.active, ZERO.result, [])
        path = engine.store.receipt_path(pid, work.job.id, work.active.id)
    data = json.loads(path.read_text())
    data["result"]["score"] = 1.0
    path.write_text(json.dumps(data))
    with pytest.raises(IntegrityError), engine.ownership():
        pass
    assert path.exists() and not engine.archive.folder(pid).exists()


def test_interrupted_receipt_link(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        engine.store.record(work.active, PASS.result, [])
        path = engine.store.receipt_path(pid, work.job.id, work.active.id)
        os.link(path, path.parent / ".tmp-linked")
        (path.parent / ".tmp-interrupted").write_bytes(b"unfinished")
    for _ in range(2):
        with engine.ownership():
            assert status(engine, pid)["state"] == "completed"
            assert len(engine.prepare(single, EP).reuse) == 1
    assert not path.parent.exists()
    held = list((engine.store.path / "quarantine").rglob(".tmp-*"))
    assert [p.read_bytes() for p in held] == [b"unfinished"]


def test_invalid_recovery_can_be_corrected(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
    engine.recover = lambda *_: Outcome(
        PASS.result, [Observation(phase="execution", component="unknown")]
    )
    with pytest.raises(Invalid), engine.ownership():
        pass
    assert not engine.store.receipt_path(pid, work.job.id, work.active.id).exists()
    engine.recover = lambda *_: PASS
    with engine.ownership():
        assert status(engine, pid)["state"] == "completed"


def test_oversize_measurement(engine, single):
    content = "π" * 140_000
    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        engine.finish(
            work.active,
            Outcome(Result(grade_validity="valid", score=1, measurements={"text": content})),
        )
    with engine.ownership():
        (row,) = engine.archive.rows()
        reference = json.loads(row["measurements"])["$ref"].split("#")[0]
        receipt = checked(engine.archive.folder(pid) / reference, Receipt)
        assert receipt.result.measurements["text"] == content
        assert engine.prepare(single, EP).reuse


def test_worker_removed_during_downtime(engine, mixed):
    with engine.ownership():
        pid = engine.submit(mixed, EP)
    del engine.workspace.workers["worker-b"]
    with engine.ownership():
        while work := engine.issue():
            engine.finish(work.active, PASS)
        info = status(engine, pid)
        assert info["jobs"]["completed"] == 8 and info["jobs"]["incomplete"] == 4
        assert info["state"] == "incomplete"


def test_executor_upgrade_invalidates_reuse(engine, single):
    engine.executor = "v1"
    with engine.ownership():
        engine.submit(single, EP)
        engine.finish(engine.issue().active, PASS)
        assert engine.prepare(single, EP).reuse
    engine.executor = "v2"
    with engine.ownership():
        assert not engine.prepare(single, EP).reuse


@pytest.mark.parametrize("category", ["benchmark_defect", "configuration_error", "unknown"])
def test_disputed_result(category):
    with pytest.raises(ValidationError):
        Result(grade_validity="valid", score=0, category=category)


@pytest.mark.parametrize("key", ["auth_token", "port", "host", "api_key", "private_headers"])
def test_nonmeasurement_deployment_fields(workspace, key):
    fields = workspace.profile(EP).deployment.model_dump()
    fields["serving_settings"][key] = "private"
    with pytest.raises(ValidationError):
        Deployment.model_validate(fields)


def test_merge_binding_minima():
    minimum = Component(
        id="request", kind="api_request", minimum=Limits(memory_mib=4096), dedicated=True
    )
    persistent = Component(id="proxy", kind="sidecar")
    task = Component(id="request", kind="api_request", minimum=Limits(memory_mib=128))
    default = Requirements(phases={"execution": [minimum, persistent]})
    extra = Requirements(phases={"execution": [task]})
    merged = _requirements(default, extra)
    parts = merged.phases["execution"]
    assert parts[0].minimum.memory_mib == 4096 and parts[0].dedicated
    assert parts[1] == persistent
    task.maximum.memory_mib = 2048
    with pytest.raises(Invalid):
        _requirements(default, extra)


def test_resource_calibration_accounts_for_protocol(workspace, single):
    definition = workspace.definitions["example-text"]
    definition.request_timeout_seconds = 10
    key = resolve(workspace, single, EP).jobs[0].calibration_key
    definition.request_timeout_seconds = 3600
    assert resolve(workspace, single, EP).jobs[0].calibration_key != key


def test_global_drain_cannot_be_cancelled_by_one_plan(engine, single):
    with engine.ownership():
        first = engine.submit(single, EP)
        active = engine.issue().active
        second = engine.submit(single, "demo-basic")
        engine.control("pause", "all")
        with pytest.raises(Conflict):
            engine.control("resume", second)
        assert engine.draining and not engine.issue()
        engine.finish(active, PASS)
        assert status(engine, first)["state"] == "completed"
        engine.control("resume", second)
        assert engine.issue()


@pytest.mark.parametrize("only_restart", [True, False])
def test_incident_resolution_across_plans(engine, single, only_restart):
    if only_restart:
        engine.workspace.recovery.endpoint_unavailable.resolve_on = ["verified_restart"]
    with engine.ownership():
        first = engine.submit(single, EP)
        engine.finish(engine.issue().active, OUTAGE)
        engine.control("cancel", first)
        engine.submit(single, "demo-basic")
        engine.finish(engine.issue().active, PASS)
        assert status(engine, first)["incidents"][0]["status"] == "open"
    with engine.ownership():
        engine.submit(single, EP)
        engine.finish(engine.issue().active, PASS)
        report = status(engine, first)["incidents"][0]
        if only_restart:
            assert report["status"] == "open"
            engine.verified_restart(EP, "record-1")
        else:
            assert report["resolution"] == "successful_run"
    with engine.ownership():
        incident = status(engine, first)["incidents"][0]
        assert incident["status"] == "resolved" and not incident["include_in_scoring"]
        assert incident["resolution"] == ("verified_restart" if only_restart else "successful_run")


def test_profile_changed_before_dispatch(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.workspace.profile(EP).deployment.engine_version = "2"
        assert not engine.issue()
        assert status(engine, pid)["blocker"] == "configuration_changed"


def test_no_fallback_is_actionable_on_resume(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.control("pause", pid)
        del engine.workspace.resources.fallbacks["api_request"]
        engine.control("resume", pid)
        assert not engine.issue()
        assert "No fallback" in status(engine, pid)["items"][0]["blocker"]


def test_shared_context_is_safe_until_completion(engine, single):
    single.entries[0].repetitions = 2
    single.entries[0].parallelism = 2
    with engine.ownership():
        engine.submit(single, EP)
        first = engine.issue()
        second = engine.issue()
        assert first.request_window(100).allowance == second.request_window(100).allowance == 16284
        engine.finish(second.active, PASS)
        assert first.request_window(100).context == 16384
        engine.finish(first.active, PASS)
        single.entries[0].parallelism = 1
        engine.submit(single, EP, rerun=True)
        assert engine.issue().request_window(100).allowance == 65436


def test_only_one_item_uses_full_declared_window(engine, single):
    with engine.ownership():
        engine.submit(single, EP)
        assert engine.issue().request_window(100).allowance == 65436


def test_transferred_incident_honors_recorded_policy(engine, single, tmp_path):
    import shutil

    from llm_analysis.status import archived_status
    from llm_analysis.storage import Archive

    engine.workspace.recovery.endpoint_unavailable.resolve_on = ["verified_restart"]
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.finish(engine.issue().active, OUTAGE)
        engine.finish(engine.issue().active, PASS)
        target = Archive(tmp_path / "transfer", engine.workspace.storage)
        shutil.copytree(engine.archive.folder(pid), target.folder(pid))
        assert archived_status(target, pid)["incidents"][0]["status"] == "open"


@pytest.mark.parametrize("reason", ["reuse", "unsupported", "lock", "cpu"])
def test_only_overlapping_work_can_shrink_context(engine, single, mixed, reason):
    single.entries[0].parallelism = 2
    with engine.ownership():
        if reason == "unsupported":
            del engine.workspace.workers["worker-b"]
            mixed.entries[1].repetitions = 1
            mixed.entries[1].tasks = single.entries[0].tasks
            plan = mixed
        else:
            if reason == "reuse":
                engine.submit(single, EP)
                engine.finish(engine.issue().active, PASS)
            if reason == "lock":
                engine.workspace.definitions["example-text"].requirements.locks = ["one"]
            if reason == "cpu":
                del engine.workspace.workers["worker-b"]
                engine.workspace.workers["worker-a"].capacity.cpu_vcpu = 2.2
            single.entries[0].repetitions = 2
            plan = single
        pid = engine.submit(plan, EP)
        count = 0
        while work := engine.issue():
            assert work.request_window(20_000).allowance == 45_536
            engine.finish(work.active, PASS)
            count += 1
        assert count == (2 if reason in ("cpu", "lock") else 1)
        assert not engine.plans and status(engine, pid)["jobs"]["running"] == 0


def test_reduced_window_cannot_replace_full_window(engine, single):
    single.entries[0].repetitions = 2
    single.entries[0].parallelism = 2
    with engine.ownership():
        engine.submit(single, EP)
        first, second = engine.issue(), engine.issue()
        assert first.request_window(100).context == second.request_window(100).context == 16384
        for work in [first, second]:
            engine.finish(work.active, PASS)
        assert len(engine.prepare(single, EP).reuse) == 2
        reused = engine.submit(single, EP)
        assert status(engine, reused)["reused"] == 2
        single.entries[0].parallelism = 1
        assert not engine.prepare(single, EP).reuse
        engine.submit(single, EP)
        assert engine.issue().request_window(100).context == 65536


def test_static_capacity_loss_on_restart(engine, single):
    with engine.ownership():
        pid = engine.submit(single, EP)
    for worker in engine.workspace.workers.values():
        worker.capacity.cpu_vcpu = 2
    with engine.ownership():
        info = status(engine, pid)
        assert info["state"] == "incomplete" and "cpu_vcpu" in info["items"][0]["blocker"]


def test_receipt_schema_on_exported_bytes(engine, single):
    import jsonschema

    from llm_analysis.cli import CONTRACTS

    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        engine.finish(work.active, PASS)
        data = json.loads(
            (engine.archive.folder(pid) / "attempts" / f"{work.active.id}.json").read_text()
        )
        jsonschema.validate(data, CONTRACTS["receipt"].model_json_schema())


def test_double_read_receipt_corruption_never_publishes(engine, single, monkeypatch):
    with engine.ownership():
        pid = engine.submit(single, EP)
        work = engine.issue()
        path = engine.store.receipt_path(pid, work.job.id, work.active.id)
        original = engine.store.load_receipt

        def corrupt(*args):
            receipt = original(*args)
            changed = json.loads(path.read_bytes())
            changed["result"]["score"] = 1
            path.write_text(json.dumps(changed))
            return receipt

        monkeypatch.setattr(engine.store, "load_receipt", corrupt)
        with pytest.raises(IntegrityError):
            engine.finish(work.active, ZERO)
        assert path.exists() and not engine.archive.folder(pid).exists()


def test_resolution_portable_and_independent_of_scheduler(engine, single, tmp_path):
    import shutil

    from llm_analysis.status import archived_status
    from llm_analysis.storage import Archive

    with engine.ownership():
        first = engine.submit(single, EP)
        engine.finish(engine.issue().active, OUTAGE)
        engine.control("cancel", first)
        engine.submit(single, EP)
        engine.finish(engine.issue().active, PASS)
    engine.store.current.write_text("invalid")
    target = Archive(tmp_path / "transfer", engine.workspace.storage)
    shutil.copytree(engine.archive.root, target.root)
    for archive in (engine.archive, target):
        assert archived_status(archive, first)["incidents"][0]["status"] == "resolved"


def test_recovery_of_legacy_status_after_rename(engine, single, monkeypatch):
    from llm_analysis.files import file_digest

    with engine.ownership(), monkeypatch.context() as m:
        original = engine.archive.publish

        def fail(*args):
            archive = original(*args)
            status_file = archive / "status.json"
            record = json.loads(status_file.read_text())
            record.pop("incidents")
            status_file.write_text(json.dumps(record))
            manifest_file = archive / "manifest.json"
            manifest = json.loads(manifest_file.read_text())
            manifest["files"]["status.json"] = file_digest(status_file)
            manifest_file.write_text(json.dumps(manifest))
            raise OSError("interrupted publication")

        pid = engine.submit(single, EP)
        m.setattr(engine.archive, "publish", fail)
        with pytest.raises(OSError):
            engine.finish(engine.issue().active, PASS)
    with engine.ownership():
        assert status(engine, pid)["state"] == "completed"
