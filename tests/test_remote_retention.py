"""Exercise maintenance on stopped remote workers through the registration boundary."""

import asyncio
import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_remote import pair, remote_submit, running, wait_for
from test_retention import cache, remove

from llm_analysis.cli import main
from llm_analysis.files import Conflict, Invalid, canonical, loads, read_json, write_json
from llm_analysis.provenance import runtime
from llm_analysis.remote.link import command
from llm_analysis.retention import manage as ops
from llm_analysis.retention.model import Dependencies, Query, WorkerRequest
from llm_analysis.storage import bind_storage


def report(agent, cluster, monkeypatch):
    engine = cluster.engine

    def transport(remote, query):
        req = WorkerRequest.model_validate(loads(canonical(query.model_dump())))
        return ops.worker(Path(remote.root), req)

    monkeypatch.setattr(ops, "remote_query", transport)

    def cli(query, remote=True):
        return ops.manage(
            engine.root, query, engine.workspace, worker_id=agent.worker.id if remote else None
        )

    return cli


def test_confirm_worker_retirement_before_deleting_archive(
    workspace, tmp_path, single, monkeypatch
):
    agent, cluster, _ = pair(workspace, tmp_path)
    cli = report(agent, cluster, monkeypatch)
    engine = cluster.engine

    async def finish():
        async with running(agent, cluster):
            pid = await remote_submit(cluster, single)
            await wait_for(lambda: pid not in engine.plans and not agent.entries)
        return pid

    pid = asyncio.run(finish())
    action = remove("run", pid)
    assert ops.manage(engine.root, action)["blockers"] == ["unconfirmed_worker_retirement"]
    assert cli(remove("run", pid, False), False)["blockers"] == []
    marker = next(agent.done.glob("*.json"))
    original = read_json(marker)
    changed = read_json(marker)
    changed["ticket"]["fingerprint"] = "f" * 64
    write_json(marker, changed)
    assert not cli(action, False)["applied"]
    write_json(marker, {**original, "seal": "c" * 64})
    assert not cli(action, False)["applied"]
    write_json(marker, original)
    pending = agent.live / marker.stem
    pending.mkdir()
    assert not cli(action, False)["applied"]
    pending.rmdir()
    identity = engine.store.path / "coordinator.json"
    previous = read_json(identity)
    identity.unlink()
    assert cli(action, False)["blockers"] == ["unconfirmed_worker_retirement"]
    cluster.coordinator(preview=False)
    assert cli(action, False)["blockers"] == ["unconfirmed_worker_retirement"]
    write_json(identity, previous)
    assert cli(action, False)["applied"]
    assert len(list(agent.done.iterdir())) == 2


def test_single_writer_and_protected_datasets_on_worker(workspace, tmp_path, single, monkeypatch):
    agent, cluster, _ = pair(workspace, tmp_path)
    cli = report(agent, cluster, monkeypatch)
    engine = cluster.engine
    ref, path = cache(agent.root, tmp_path / "source.txt")
    engine.workspace.suites["example-text"].artifacts.datasets.append(ref)
    bind_storage(agent.root, workspace.storage)
    agent.restore()
    with engine.ownership():
        cluster.coordinator(preview=False)
        asyncio.run(cluster.refresh(agent.worker.id))
        pid = engine.submit(single, "demo-hosted")
        engine.control("pause", pid)
    active = remove("dataset", ref.sha256)
    with pytest.raises(Conflict, match="coordinator"):
        ops.manage(agent.root, active)
    with pytest.raises(Invalid):
        cli(remove("run", pid))
    assert cli(Query())["datasets"][0]["references"]["active"] == [pid]
    with agent.store.ownership(), pytest.raises(Conflict):
        cli(active)
    assert cli(active)["blockers"] == ["active_or_paused_plan"]
    with engine.ownership():
        engine.control("cancel", pid)
    retained = agent.live / "undecided"
    retained.mkdir()
    with pytest.raises(Conflict, match="Reconcile"):
        cli(active)
    retained.rmdir()
    assert path.is_file() and cli(active)["applied"] and not path.exists()


def test_ssh_maintenance_command_and_schema(workspace, tmp_path, monkeypatch, capsys):
    agent, _, link = pair(workspace, tmp_path)
    bind_storage(agent.root, workspace.storage)
    agent.restore()
    ref, path = cache(agent.root, tmp_path / "data")
    params = dict(
        worker=agent.worker.id,
        owner=None,
        source_sha256=runtime().source_sha256,
        query=Query(),
        dependencies=Dependencies(),
        disk_percent=10,
    )
    payload = WorkerRequest(**params)
    remote = link.remote
    assert command(remote, maintenance=True)[-1].endswith("worker-storage")
    assert command(remote)[-1].endswith("worker-channel")
    for patch in ({"source_sha256": "a" * 64}, {"worker": "other"}):
        with pytest.raises(Conflict):
            ops.worker(agent.root, payload.model_copy(update=patch))

    def via_cli(argv, input, capture_output, timeout):
        assert argv == command(remote, maintenance=True) and capture_output and timeout > 5
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(input)))
        monkeypatch.setattr(
            sys, "argv", ["llm-analysis", "--root", str(agent.root), "worker-storage"]
        )
        rc = main()
        return subprocess.CompletedProcess(argv, rc, stdout=capsys.readouterr().out.encode())

    monkeypatch.setattr(subprocess, "run", via_cli)
    assert ops.remote_query(remote, payload)["datasets"][0]["id"] == ref.sha256 and path.exists()
    monkeypatch.setattr(ops, "MAX_REQUEST", 3)
    with pytest.raises(Invalid):
        ops.remote_query(remote, payload)
    assert via_cli(command(remote, maintenance=True), b"invalid", True, 600).returncode == 2


def test_foreign_root_may_not_delete_before_the_first_job(workspace, tmp_path, single, monkeypatch):
    agent, cluster, _ = pair(workspace, tmp_path)
    cli = report(agent, cluster, monkeypatch)
    engine = cluster.engine
    ref, path = cache(agent.root, tmp_path / "file.txt")
    workspace.suites["example-text"].artifacts.datasets.append(ref)
    bind_storage(agent.root, workspace.storage)
    agent.restore()
    unbound = WorkerRequest(
        worker=agent.worker.id,
        owner="other",
        source_sha256=runtime().source_sha256,
        query=remove("dataset", ref.sha256),
        dependencies=Dependencies(),
        disk_percent=10,
    )
    with pytest.raises(Conflict, match="Bind"):
        ops.worker(agent.root, unbound)
    with engine.ownership():
        cluster.coordinator(preview=False)
        asyncio.run(cluster.refresh(agent.worker.id))
        assert agent.registration.owner == engine.coordinator_id
        pid = engine.submit(single, "demo-hosted")
        engine.control("pause", pid)
    assert not agent.entries
    assert cli(remove("dataset", ref.sha256))["blockers"] == ["active_or_paused_plan"]
    with pytest.raises(Conflict, match="Different"):
        ops.worker(agent.root, unbound)
    assert path.is_file()


@pytest.mark.parametrize("mismatch", ["endpoint", "suite", "partial"])
def test_worker_registration_requires_an_eligible_installation(
    workspace, tmp_path, monkeypatch, mismatch
):
    import copy

    agent, cluster, _ = pair(workspace, tmp_path)
    cli = report(agent, cluster, monkeypatch)
    engine = cluster.engine
    ref, path = cache(agent.root, tmp_path / "file.txt")
    bind_storage(agent.root, workspace.storage)
    agent.workspace = copy.deepcopy(agent.workspace)
    if mismatch == "endpoint":
        for profile in agent.workspace.endpoints.values():
            profile.endpoint.model = "unrelated-service"
    elif mismatch == "suite":
        for suite in agent.workspace.suites.values():
            suite.revision = "other"
    else:
        agent.workspace.endpoints.pop(next(iter(agent.workspace.endpoints)))
        name = next(iter(agent.workspace.suites))
        agent.workspace.suites.pop(name)
        agent.workspace.definitions.pop(name)
    agent.restore()
    with engine.ownership():
        cluster.coordinator(preview=False)
        asyncio.run(cluster.refresh(agent.worker.id))
    if mismatch == "partial":
        assert agent.registration.owner == engine.coordinator_id
    else:
        assert not agent.registration.owner
        with pytest.raises(Conflict):
            cli(remove("dataset", ref.sha256))
        assert path.exists()


def test_missing_worker_volume_cannot_appear_unregistered(workspace, tmp_path):
    from llm_analysis.files import IntegrityError

    agent, _, _ = pair(workspace, tmp_path)
    ref, path = cache(agent.root, tmp_path / "file.txt")
    bind_storage(agent.root, workspace.storage)
    agent.restore()
    offline = agent.root / "dismounted"
    agent.data.rename(offline)
    with pytest.raises(IntegrityError):
        ops.manage(agent.root, remove("dataset", ref.sha256))
    with pytest.raises(IntegrityError):
        agent.restore()
    assert path.exists() and not agent.data.exists()


@pytest.mark.parametrize("old_state", ["initialized", "plans", "coordinator.json", "current.json"])
def test_worker_cannot_claim_incomplete_legacy_scheduler_state(workspace, tmp_path, old_state):
    from llm_analysis.files import IntegrityError

    agent, _, _ = pair(workspace, tmp_path)
    bind_storage(agent.root, workspace.storage)
    store = agent.store.path
    store.mkdir()
    if old_state == "plans":
        (store / old_state).mkdir()
    elif old_state == "current.json":
        (store / old_state).symlink_to(tmp_path / "unavailable")
    else:
        write_json(store / old_state, {"schema_version": 1})
    with pytest.raises((IntegrityError, Conflict)):
        agent.restore()
    assert not agent.data.exists() and not (agent.root / ".llm-analysis-volumes.json").exists()
