"""Storage previews, reachability, hard links and crash-safe retirement."""

import json
import sys
from pathlib import Path

import pytest
from base_helpers import configuration, run_base
from conftest import EP, EXAMPLES, PASS
from pydantic import ValidationError
from test_initialization import prepared, recipe_data  # noqa:F401

from llm_analysis.artifacts import DatasetCache
from llm_analysis.bench.collection import initialize_set
from llm_analysis.cli import main
from llm_analysis.config import Plan, Storage
from llm_analysis.execution import simulated_usage
from llm_analysis.files import (
    Conflict,
    IntegrityError,
    Invalid,
    file_digest,
    load_config,
    lock,
    write_json,
)
from llm_analysis.installation import load_workspace
from llm_analysis.protocols import DatasetRef
from llm_analysis.retention.manage import manage
from llm_analysis.retention.model import Query
from llm_analysis.scheduler import Scheduler
from llm_analysis.state import evidence_files
from llm_analysis.storage import bind_storage


def remove(kind, key, apply=True):
    return Query(operation="remove", kind=kind, key=key, apply=apply)


def cache(root, src, layout=None):
    layout = layout or Storage()
    src.write_bytes(b"synthetic" * 1300)
    ref = DatasetRef(id="test", revision="r1", sha256=file_digest(src))
    entry = DatasetCache(root / layout.datasets.store).put(src, ref)
    return ref, entry


def success(engine, single):
    pid = engine.submit(single, EP)
    active = engine.issue().active
    engine.finish(active, PASS)
    return pid


def test_empty_preview_no_writes_or_unknown_apply(tmp_path):
    root = tmp_path / "empty"
    data = manage(root, Query())
    assert data["runs"] == data["images"] == data["datasets"] == []
    assert not root.exists()
    with pytest.raises(Invalid):
        manage(root, remove("run", "plan-example"))
    root.mkdir()
    with pytest.raises(Conflict):
        manage(root, remove("run", "plan-example"))
    assert not list(root.iterdir())


@pytest.mark.parametrize(
    "data",
    [
        {"apply": True},
        {"operation": "remove", "kind": "run", "key": "plan-../data"},
        {"operation": "remove", "kind": "dataset", "key": "b" * 65},
        {"operation": "remove", "kind": "image", "key": "image:latest"},
        {"operation": "remove", "kind": "export", "key": "sha256:121"},
        {"operation": "preserve", "kind": "run", "key": "plan-1"},
        {"operation": "restore", "kind": "dataset", "key": "a" * 64},
        {"operation": "remove", "kind": "run"},
        {"operation": "inventory", "key": "anything"},
        {"operation": "remove", "kind": "dataset", "key": "a" * 64, "path": "/tmp/something"},
    ],
)
def test_no_arbitrary_paths(data):
    with pytest.raises(ValidationError):
        Query.model_validate(data)


def test_cli_preview_apply_and_exit_codes(tmp_path, monkeypatch, capsys):
    root = tmp_path / "store"
    bind_storage(root, Storage())
    ref, path = cache(root, tmp_path / "file")

    def cli(*args):
        monkeypatch.setattr(
            sys, "argv", ["llm-analysis", "--root", str(root), "storage", "--json", *args]
        )
        code = main()
        data = capsys.readouterr()
        return code, json.loads(data.out or data.err)

    assert cli("--apply")[0] == 2
    assert cli("--remove-dataset", "invalid")[0] == 2
    assert cli()[1]["usage_bytes"]["datasets"] == path.stat().st_size
    opt = ("--remove-dataset", ref.sha256)
    code, data = cli(*opt)
    assert code == 0 and not data["applied"] and path.exists()
    assert cli(*opt, "--apply")[1]["applied"] and not path.exists()
    code, data = cli(*opt, "--apply")
    assert code == 1 and data["blockers"] == ["missing_dataset"]


def test_lock_conflict_and_protected_paused_dataset(engine, single, tmp_path):
    ref, path = cache(engine.root, tmp_path / "source.txt")
    engine.workspace.suites["example-text"].artifacts.datasets.append(ref)
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.control("pause", pid)
        report = manage(engine.root, remove("dataset", ref.sha256, False))
        assert report["references"]["active"] == [pid]
        with pytest.raises(Conflict):
            manage(engine.root, remove("dataset", ref.sha256))
    with lock(engine.root / ".llm-analysis-init.lock"), pytest.raises(Conflict):
        manage(engine.root, remove("dataset", ref.sha256))
    assert manage(engine.root, remove("run", pid))["blockers"] == [
        "active_or_paused_plan",
        "missing_archive",
    ]
    assert manage(engine.root, remove("dataset", ref.sha256))["blockers"] == [
        "active_or_paused_plan"
    ]
    assert path.is_file()
    with engine.ownership():
        engine.control("resume", pid)
        engine.finish(engine.issue().active, PASS)
    report = manage(engine.root, remove("dataset", ref.sha256))
    assert report["references"]["archives"] == [pid] and report["applied"] and not path.exists()
    assert engine.archive.verify(pid).status == "completed"
    assert not manage(engine.root, Query())["datasets"][0]["available"]


def test_reuse_keeps_original_until_dependent_removed(engine, single):
    with engine.ownership():
        pid = success(engine, single)
        after = engine.submit(single, EP)
    before = evidence_files(engine.root)
    inventory = manage(engine.root, Query())
    assert len(inventory["runs"]) == 2 and inventory["usage_bytes"]["runs"] > 0
    preview = manage(engine.root, remove("run", pid, False))
    assert preview["references"]["archives"] == [after]
    assert preview["blockers"] == ["referenced_by_archive"] and preview["bytes"] > 0
    assert not preview["applied"] and evidence_files(engine.root) == before
    assert not manage(engine.root, remove("run", pid))["applied"]
    assert manage(engine.root, remove("run", after))["catalog_rows"] == 1
    assert manage(engine.root, remove("run", pid))["catalog_rows"] == 0
    assert not list(engine.archive.runs())
    assert len(engine.archive.catalog.read_text().splitlines()) == 1


@pytest.mark.parametrize("failure", ["midway", "rebuild", "inject"])
def test_finish_interrupted_removal(engine, single, monkeypatch, failure):
    with engine.ownership():
        pid = success(engine, single)
    staged = engine.archive.root / ".retiring" / pid
    original = Path.unlink
    deleted = []

    def interrupt(self, *args, **kwargs):
        if self.is_relative_to(staged):
            if deleted:
                raise OSError("stop")
            deleted.append(self)
        original(self, *args, **kwargs)

    def full(self):
        raise OSError("stop")

    with monkeypatch.context() as m:
        if failure == "rebuild":
            m.setattr(type(engine.archive), "rebuild", full)
        else:
            m.setattr(Path, "unlink", interrupt)
        with pytest.raises(OSError, match="stop"):
            manage(engine.root, remove("run", pid))
    assert manage(engine.root, Query())["pending_removals"] == [pid]
    if failure == "inject":
        new = staged / "unexpected"
        new.write_text("unowned")
        with pytest.raises(IntegrityError):
            manage(engine.root, remove("run", pid))
        assert new.read_text() == "unowned"
        return
    assert manage(engine.root, remove("run", pid, False))["resuming"]
    report = manage(engine.root, remove("run", pid))
    assert report["applied"] and report["resuming"] and report["catalog_rows"] == 0
    assert not manage(engine.root, Query())["pending_removals"]


def test_any_bad_archive_stops_removal(engine, single, tmp_path):
    with engine.ownership():
        pid = success(engine, single)
    ref, path = cache(engine.root, tmp_path / "data")
    (engine.archive.folder(pid) / "results.csv").write_bytes(b"unexpected")
    with pytest.raises(IntegrityError):
        manage(engine.root, remove("dataset", ref.sha256))
    assert path.is_file()


def test_linked_files_are_not_reclaimable_and_corruption_blocks(tmp_path):
    layout = Storage(datasets={"store": "separate/store"})
    bind_storage(tmp_path, layout)
    ref, path = cache(tmp_path, tmp_path / "file", layout)
    other = tmp_path / "other"
    other.hardlink_to(path)
    info = manage(tmp_path, remove("dataset", ref.sha256, False))
    assert info["bytes"] and not info["recoverable_bytes_upper_bound"]
    assert manage(tmp_path, remove("dataset", ref.sha256))["applied"] and other.exists()
    path.symlink_to(other)
    with pytest.raises(IntegrityError):
        manage(tmp_path, remove("dataset", ref.sha256))
    path.unlink()
    path.write_bytes(b"changed")
    assert manage(tmp_path, remove("dataset", ref.sha256))["blockers"] == ["checksum_mismatch"]
    moved = tmp_path / "moved"
    (tmp_path / "separate").rename(moved)
    (tmp_path / "separate").symlink_to(moved)
    with pytest.raises(IntegrityError):
        manage(tmp_path, remove("dataset", ref.sha256))
    assert path.read_bytes() == b"changed"


def test_replay_preserves_source_archive_and_corpus(tmp_path):
    folder, attempt, _, _ = run_base(tmp_path, categories=["functional"])
    job = load_config(EXAMPLES / "base-plan.yaml", Plan)
    ws = load_workspace(
        configuration(tmp_path, categories=["functional"], replay=(folder, attempt.name))
    )
    engine = Scheduler(ws, tmp_path, simulated_usage, confirmed_stopped=lambda _: True)
    with engine.ownership():
        pid = engine.submit(job, "sample", rerun=True)
        engine.control("pause", pid)
    current = manage(tmp_path, Query())
    corpus = current["datasets"][0]
    assert corpus["type"] == "corpus" and corpus["available"]
    assert corpus["references"]["archives"] == [folder.name]
    assert corpus["references"]["active"] == [pid]
    for kind, key in [("run", folder.name), ("dataset", corpus["id"])]:
        assert manage(tmp_path, remove(kind, key))["blockers"] == ["active_or_paused_plan"]
    with engine.ownership():
        engine.control("cancel", pid)
    assert manage(tmp_path, remove("dataset", corpus["id"]))["applied"]
    assert engine.archive.verify(folder.name)


def test_registry_repair_and_initializer_replay(request):
    fixture_data = request.getfixturevalue("prepared")
    run, output, root = fixture_data
    first = run()
    registry = root / ".llm-analysis-locks" / (first["manifest"] + ".json")
    assert registry.read_bytes() == output.read_bytes()
    registry.unlink()
    run(False)
    assert not registry.exists()
    assert run()["operation"] == "verified" and registry.exists()
    data = manage(root, Query())
    assert data["initializations"] == {first["manifest"]: "suite"}
    report = manage(root, remove("dataset", first["dataset"]))
    assert report["references"]["locks"] == [first["manifest"]] and report["applied"]
    assert run(False)["missing"] == ["dataset"]
    assert run()["ready"] and manage(root, Query())["datasets"][0]["available"]
    registry.write_bytes(b"{}")
    with pytest.raises(IntegrityError):
        manage(root, remove("dataset", first["dataset"]))


def test_init_set_distinct_requests_and_cache_reuse(request, tmp_path):
    fixture_data = request.getfixturevalue("prepared")
    run, output, root = fixture_data
    spec = recipe_data()
    spec["definition"]["benchmark"] = "other"
    write_json(tmp_path / "second.json", spec)
    path = tmp_path / "batch.json"
    a = {"recipe": "spec.json", "output": output.name}
    b = {"recipe": "second.json", "output": "new.json"}
    write_json(path, {"entries": {"one": a, "two": b}})

    def invoke(only=None, apply=True):
        return initialize_set(path, root, Storage(), only=only, apply=apply)

    for only in (["one", "one"], ["missing"]):
        with pytest.raises(Invalid):
            invoke(only)
    assert not invoke(apply=False)["ready"] and not root.exists()
    first = invoke(["one"])
    assert (
        list(first["entries"]) == ["one"]
        and first["ready"]
        and not (tmp_path / "new.json").exists()
    )
    second = invoke()
    assert second["ready"] and second["entries"]["one"]["operation"] == "verified"
    assert len(manage(root, Query())["datasets"]) == 1
    assert len(manage(root, Query())["datasets"][0]["references"]["locks"]) == 2
    assert run()["manifest"] == first["entries"]["one"]["manifest"]


@pytest.mark.parametrize(
    "destination", ["same.json", "sub/../same.json", "source/new.json", "bad.yaml"]
)
def test_bulk_preflight_refuses_collisions_before_mutation(request, tmp_path, destination):
    fixture_data = request.getfixturevalue("prepared")
    _, _, root = fixture_data
    path = tmp_path / "batch.json"
    write_json(
        path,
        {
            "entries": {
                "one": {"recipe": "spec.json", "output": "same.json"},
                "two": {"recipe": "spec.json", "output": destination},
            }
        },
    )
    with pytest.raises(Invalid):
        initialize_set(path, root, Storage(), apply=True)
    assert not root.exists() and not (tmp_path / "same.json").exists()


def test_storage_is_independent_of_replay_and_credentials(tmp_path, monkeypatch, capsys):
    folder, attempt, _, _ = run_base(tmp_path, categories=["functional"])
    config = configuration(tmp_path, categories=["functional"], replay=(folder, attempt.name))
    (tmp_path / "endpoint.json").unlink()
    args = ["llm-analysis", "--root", str(tmp_path), "--config", str(config), "storage"]
    monkeypatch.setattr(sys, "argv", [*args, "--remove-run", folder.name, "--apply"])
    assert main() == 1
    assert json.loads(capsys.readouterr().out)["blockers"] == ["configured_replay_source"]
    assert folder.exists()
    # Removing a source while this profile is inactive must not strand future maintenance.
    assert manage(tmp_path, remove("run", folder.name))["applied"]
    monkeypatch.setattr(sys, "argv", args)
    assert main() == 0 and json.loads(capsys.readouterr().out)["runs"] == []


def test_pre_052_archive_recovers_corpus_and_replay_refs(tmp_path, monkeypatch):
    from llm_analysis import scheduler

    resolve = scheduler.resolve

    def old_format(*args, **kwargs):
        return resolve(*args, **kwargs).model_copy(
            update={"corpus_digest": None, "replay_run": None}
        )

    monkeypatch.setattr(scheduler, "resolve", old_format)
    folder, attempt, _, _ = run_base(tmp_path, categories=["functional"])
    replay, _, _, _ = run_base(tmp_path, categories=["functional"], replay=(folder, attempt.name))
    view = manage(tmp_path, Query())
    (corpus,) = view["datasets"]
    assert corpus["references"]["archives"] == sorted([folder.name, replay.name])
    assert manage(tmp_path, remove("run", folder.name))["blockers"] == ["referenced_by_archive"]
    assert manage(tmp_path, remove("run", replay.name))["applied"]
    assert manage(tmp_path, remove("run", folder.name))["applied"]


def test_separate_dataset_volume_headroom_before_publish_and_repair(request, monkeypatch):
    from llm_analysis.bench import prepare

    run, output, root = request.getfixturevalue("prepared")
    mount = root / "artifacts/datasets"
    mount.mkdir(parents=True)
    original = prepare.available

    def low(path, headroom):
        if path.is_relative_to(mount):
            return 0
        return original(path, headroom)

    with monkeypatch.context() as m:
        m.setattr(prepare, "available", low)
        preview = run(False)
        assert not preview["disk"]["sufficient"] and preview["disk"]["additional_cache_bytes"] > 0
        with pytest.raises(Invalid, match="cache headroom"):
            run()
        assert not output.exists()
    init = run()
    monkeypatch.setattr(prepare, "available", low)
    assert run()["ready"]  # existing content needs no new cache bytes
    assert manage(root, remove("dataset", init["dataset"]))["applied"]
    assert run(False)["missing"] == ["dataset cache headroom"]
    with pytest.raises(Invalid, match="cache headroom"):
        run()


def test_only_cannot_write_into_unselected_input(request, tmp_path):
    _, _, root = request.getfixturevalue("prepared")
    other = tmp_path / "other"
    other.mkdir()
    second = recipe_data()
    second["source"]["directory"] = "other"
    write_json(tmp_path / "second.json", second)
    recipe = tmp_path / "batch.json"
    write_json(
        recipe,
        {
            "entries": {
                "one": {"recipe": "spec.json", "output": "other/stray.json"},
                "two": {"recipe": "second.json", "output": "new.json"},
            }
        },
    )
    with pytest.raises(Invalid, match="outside"):
        initialize_set(recipe, root, Storage(), only=["one"], apply=True)
    assert not list(other.iterdir()) and not root.exists()


@pytest.mark.parametrize(
    "relative",
    ["archive", "state", "artifacts/datasets", ".llm-worker", ".trials", ".llm-analysis-locks"],
)
def test_lock_paths_may_not_write_into_managed_trees(request, tmp_path, relative):
    from llm_analysis.bench.prepare import initialize

    _, _, root = request.getfixturevalue("prepared")
    config = tmp_path / "spec.json"
    out = root / relative / "new.json"
    with pytest.raises(Invalid):
        initialize(config, out, root, Storage(), apply=True)
    assert not out.exists()
    manifest = tmp_path / "set.json"
    write_json(
        manifest,
        {
            "entries": {
                "initial": {"recipe": config.name, "output": "good.json"},
                "other": {"recipe": config.name, "output": str(out)},
            }
        },
    )
    with pytest.raises(Invalid):
        initialize_set(manifest, root, Storage(), apply=True)
    assert not (tmp_path / "good.json").exists()


def test_symlink_to_another_archive_is_not_a_lock_output(request, tmp_path, engine, single):
    from llm_analysis.bench.prepare import initialize

    _, _, root = request.getfixturevalue("prepared")
    with engine.ownership():
        pid = success(engine, single)
    alias = tmp_path / "link"
    alias.symlink_to(engine.archive.folder(pid))
    with pytest.raises(Invalid):
        initialize(tmp_path / "spec.json", alias / "new.json", root, Storage(), apply=True)
    assert engine.archive.verify(pid)


@pytest.mark.parametrize("location", ["root", "cache", "prefix"])
def test_any_initializer_write_cannot_change_an_archive(
    request, engine, single, tmp_path, location
):
    from llm_analysis.bench.prepare import initialize

    run, output, root = request.getfixturevalue("prepared")
    with engine.ownership():
        pid = success(engine, single)
    archive = engine.archive.folder(pid)
    if location == "root":
        root = archive / "new-cache"
    else:
        folder = root / Storage().datasets.store
        if location == "prefix":
            folder /= run(False)["dataset"][:2]
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.symlink_to(archive)
    with pytest.raises((Invalid, IntegrityError)):
        initialize(tmp_path / "spec.json", output, root, Storage(), apply=True)
    assert not output.exists()
    assert engine.archive.verify(pid)


@pytest.mark.parametrize("target", ["state", "archive"])
@pytest.mark.parametrize("other", ["empty", "different"])
def test_missing_or_substituted_volume_cannot_hide_a_paused_plan(
    engine, single, tmp_path, target, other
):
    ref, path = cache(engine.root, tmp_path / "source.txt")
    engine.workspace.suites["example-text"].artifacts.datasets.append(ref)
    with engine.ownership():
        pid = engine.submit(single, EP)
        engine.control("pause", pid)
    location = engine.store.path if target == "state" else engine.archive.root
    hidden = tmp_path / "dismounted"
    location.rename(hidden)
    if other == "empty":
        location.mkdir()
    else:
        replacement = Scheduler(engine.workspace, tmp_path / "second", simulated_usage)
        with replacement.ownership():
            pass
        (replacement.root / target).rename(location)
    with pytest.raises(IntegrityError):
        manage(engine.root, remove("dataset", ref.sha256))
    with pytest.raises(IntegrityError), engine.ownership():
        pass
    assert path.exists()
    location.rename(tmp_path / "parked")
    hidden.rename(location)
    assert manage(engine.root, remove("dataset", ref.sha256))["blockers"] == [
        "active_or_paused_plan"
    ]


def test_volume_binding_interruption_resumes_on_owner_startup(engine, monkeypatch):
    from llm_analysis import storage

    original = storage.write_json

    def fail(path, *args, **kwargs):
        if path == engine.archive.root / ".llm-analysis-volume.json":
            raise OSError("no space")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(storage, "write_json", fail)
        with pytest.raises(OSError), engine.ownership():
            pass
    with pytest.raises(IntegrityError):
        manage(engine.root, Query())
    with engine.ownership():
        pass
    assert not manage(engine.root, Query())["runs"]
