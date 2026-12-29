"""Frozen verifier repositories, from immutable preparation to offline evidence."""

import copy
import os
import runpy
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from conftest import EXAMPLES
from pydantic import ValidationError
from test_initialization import fake_image, packages

from llm_analysis.bench import harbor, images, mirror, snapshots, wheelhouse
from llm_analysis.bench.guard import Guard
from llm_analysis.bench.models import Locked, Manifest, Recipe
from llm_analysis.bench.ownership import ROLE
from llm_analysis.files import (
    Invalid,
    canonical,
    file_digest,
    load_config,
    read_json,
    write_json,
)
from llm_analysis.installation import load_workspace
from llm_analysis.protocols import DatasetRef

DEMO = runpy.run_path(str(EXAMPLES / "make_mirror.py"))
NAME = "mirror-smoke"
VERIFIER = "verifier/main"
ID = "a" * 64


@pytest.fixture
def recipe(tmp_path):
    DEMO["create"](tmp_path / "data")
    return load_config(EXAMPLES / "mirror-recipe.yaml", Recipe)


@pytest.mark.parametrize(
    "mode",
    [
        "no_permission",
        "no_snapshot",
        "no_id",
        "offline",
        "registered",
        "agent",
        "fallback",
        "credential",
        "escape",
        "file",
        "ambiguous",
        "empty",
    ],
)
def test_require_explicit_permission_and_identity(recipe, mode):
    raw = recipe.model_dump()
    repo = raw["verifier_repository"]
    if mode == "no_permission":
        raw["changes"] = {}
    elif mode == "no_snapshot":
        del raw["verifier_repository"]
    elif mode == "no_id":
        del raw["environment"]["verifier_mirror"]
    elif mode == "offline":
        raw["environment"]["network"]["verifier"] = "offline"
    elif mode == "registered":
        raw["source"] = {"harbor": "example/official@test-1"}
    elif mode == "agent":
        raw["environment"]["network"]["agent"] = "dependency_mirror"
    elif mode == "fallback":
        repo["repository"]["upstream_fallback"] = True
    elif mode == "credential":
        repo["repository"]["url"] = "https://local:credential@example.invalid/"
    elif mode == "escape":
        repo["directory"] = "../other"
    elif mode == "file":
        repo["wheels"] = {"../data.whl": ID}
    elif mode == "ambiguous":
        repo["requested"][NAME].append("LOCAL_score")
    elif mode == "empty":
        repo["requested"][NAME] = []
    with pytest.raises(ValidationError):
        Recipe.model_validate(raw)


@pytest.mark.parametrize(
    "mode",
    [
        "empty",
        "altered",
        "extra",
        "missing",
        "transitive",
        "requested",
        "missing-file",
        "link",
        "sibling",
        "two-versions",
        "zip",
        "record",
        "name",
        "version",
        "url",
        "extras",
        "marker",
        "incompatible",
    ],
)
def test_incomplete_or_dynamic_snapshot_is_rejected(recipe, tmp_path, mode):
    repo = recipe.verifier_repository
    directory = tmp_path / "data/wheels"
    path = next(directory.glob("local_factor*"))
    if mode == "empty":
        for file in directory.iterdir():
            file.unlink()
    elif mode == "altered":
        path.write_bytes(b"change")
    elif mode == "extra":
        (directory / "new").touch()
    elif mode in ("missing", "transitive"):
        if mode == "transitive":
            del repo.wheels[path.name]
        path.unlink()
    elif mode == "requested":
        repo.requested[NAME] = ["missing"]
    elif mode == "missing-file":
        directory.rename(tmp_path / "gone")
    elif mode in ("link", "sibling"):
        other = tmp_path / "external"
        path.rename(other)
        if mode == "link":
            path.symlink_to(other)
        else:
            os.link(other, path)
    elif mode == "two-versions":
        other = DEMO["build"](directory, "local-factor", "VALUE=1", version="2.0")
        repo.wheels[other.name] = file_digest(other)
    elif mode == "zip":
        path.write_bytes(b"not a wheel")
        repo.wheels[path.name] = file_digest(path)
    elif mode in ("record", "name", "version"):
        with ZipFile(path) as old:
            files = {f: old.read(f) for f in old.namelist()}
        with ZipFile(path, "w") as new:
            for file, data in files.items():
                if mode == "record" and file.endswith("/RECORD"):
                    continue
                if file.endswith("/METADATA"):
                    if mode == "name":
                        data = data.replace(b"local-factor", b"other-name")
                    elif mode == "version":
                        data = data.replace(b"1.0", b"1.1")
                new.writestr(file, data)
        repo.wheels[path.name] = file_digest(path)
    else:
        path = next(directory.glob("local_score*"))
        path.unlink()
        requirement = {
            "url": "local-factor @ https://example.invalid/a.whl",
            "extras": "local-factor[feature]",
            "marker": 'local-factor; python_version >= "3.10"',
            "incompatible": "local-factor>=1.1",
        }[mode]
        DEMO["build"](directory, "local-score", "", requirement)
        repo.wheels[path.name] = file_digest(path)
    with pytest.raises(Invalid):
        wheelhouse.resolve(directory, repo)


def native():
    spec = {"os": "linux", "memory_mb": 256, "cpus": 1, "docker_image": "python:3.12-slim"}
    return {
        "path": NAME,
        "agent": {},
        "verifier": {"environment": {"network_mode": "no-network"}},
        "environment": {**spec, "network_mode": "public"},
        "explicit": {"environment": ["network_mode"]},
        "verifier_environment": {
            "directory": "environment",
            "config": {**spec, "network_mode": "no-network"},
            "explicit": ["network_mode"],
        },
        "network": {
            role: {
                "network_mode": "public" if role.startswith("agent") else "no-network",
                "allowed_hosts": [],
            }
            for role in ("agent", "agent_setup", "verifier", "verifier_setup")
        },
    }


def inventory(tmp_path, recipe, info, monkeypatch):
    monkeypatch.setattr(harbor, "probe", lambda *a: {NAME: copy.deepcopy(info)})
    monkeypatch.setattr(harbor, "job_settings", lambda *a: {})
    monkeypatch.setattr(images, "inspect", lambda name: {**fake_image(), "Config": {}})
    monkeypatch.setattr(images.Images, "auxiliary", lambda *a: {})
    manager = images.Images("linux/amd64", tmp_path, False)
    _, units = harbor.inventory(recipe, tmp_path, tmp_path, manager, "1")
    return manager.items, units


@pytest.mark.parametrize(
    "mode",
    [
        "shared",
        "unselected",
        "root",
        "ancestor",
        "public",
        "setup",
        "pip",
        "pip_exec",
        "verifier_helper",
    ],
)
def test_no_mirror_substitution_in_conflicting_protocols(tmp_path, recipe, monkeypatch, mode):
    info = native()
    if mode == "shared":
        info["verifier_environment"] = None
        info["verifier"]["network_mode"] = "no-network"
    elif mode == "unselected":
        recipe.verifier_repository.requested["unknown"] = ["local-score"]
    elif mode == "root":
        info["path"] = "."
    elif mode == "ancestor":
        info["path"] = "WHEELS/task"
    elif mode == "public":
        info["network"]["verifier"]["network_mode"] = "public"
        info["verifier_environment"]["config"]["network_mode"] = "public"
    elif mode == "setup":
        info["network"]["verifier_setup"]["network_mode"] = "public"
    elif mode == "pip":
        info["verifier_environment"]["config"]["env"] = {"PIP_INDEX_URL": "conflict"}
    elif mode == "pip_exec":
        info["verifier"]["env"] = {"PIP_NO_INDEX": "0"}
    else:
        original = harbor.components

        def add(*args):
            components, refs = original(*args)
            if args[1] == "verifier":
                refs["verifier/helper"] = refs["verifier/main"]
            return components, refs

        monkeypatch.setattr(harbor, "components", add)
    with pytest.raises(Invalid):
        inventory(tmp_path, recipe, info, monkeypatch)


@pytest.fixture
def example(tmp_path, recipe, monkeypatch):
    table, units = inventory(tmp_path, recipe, native(), monkeypatch)
    archive = tmp_path / "snapshot.tar"
    snapshots.pack(tmp_path / "data", archive)
    m = Manifest(
        recipe=Recipe.model_validate({**recipe.identity(), "venv": "external"}),
        units=units,
        dataset=DatasetRef(id="demo", revision="test-1", sha256=file_digest(archive)),
        bytes=archive.stat().st_size,
        packages=packages(),
        applications={},
        configuration={},
        images=table,
    )
    unit = units[NAME]
    lock = Locked.seal(m)
    root = tmp_path.resolve() / "trial"
    root.mkdir()
    mirror.materialize(archive, root, m, unit)
    repo = recipe.verifier_repository
    plan = wheelhouse.validate_plan(unit, repo)
    obj = {"Id": ID, "Config": {"Labels": {ROLE: VERIFIER}, "Env": ["PATH=/usr/bin"]}, "Mounts": []}
    cfg = {}
    mirror.configure(root, repo, VERIFIER, obj["Config"], cfg)
    for bind in cfg["Binds"]:
        source, dest, mode = bind.split(":")
        obj["Mounts"].append(
            {"Destination": dest, "Source": source, "Type": "bind", "RW": mode == "rw"}
        )
    folder = tmp_path / "native"
    folder.mkdir()
    return SimpleNamespace(
        manifest=m,
        unit=unit,
        repo=repo,
        plan=plan,
        root=root,
        obj=obj,
        store=folder,
        lock=lock,
        report=mirror.mounts(root, repo)[mirror.REPORT][0],
    )


def test_frozen_inventory_and_installation(example, tmp_path):
    t = example
    assert t.unit.network["agent"]["mode"] == "public"
    assert t.unit.network["verifier"]["mode"] == "no-network"
    assert [(p.name, p.requested) for p in t.plan.packages] == [
        ("local-factor", False),
        ("local-score", True),
    ]
    assert t.lock == Locked.model_validate(t.lock.model_dump())
    write_json(tmp_path / "lock.json", t.lock.model_dump())
    write_json(
        tmp_path / "config.json",
        {
            "inventory": str(EXAMPLES / "prepared-worker.yaml"),
            "endpoints": [str(EXAMPLES / "prepared-endpoint.yaml")],
            "prepared": [{"lock": "lock.json", "venv": "harbor"}],
        },
    )
    ws = load_workspace(tmp_path / "config.json")
    assert ws.network("local-wheel-check")["mirror"]["inventory_sha256"] == t.plan.inventory_sha256
    assert ws.environments.mirrors["demo-packages"] == t.repo.repository


@pytest.mark.parametrize(
    "change", ["network", "requested", "inconsistent", "path", "shared", "sidecar", "artifact"]
)
def test_even_resealed_lock_needs_matching_inventory(example, change):
    data = example.manifest.model_dump()
    unit = data["units"][NAME]
    if change == "network":
        unit["network"]["verifier"]["setup"]["network_mode"] = "public"
    elif change == "requested":
        data["recipe"]["verifier_repository"]["requested"]["other"] = ["one"]
    elif change == "inconsistent":
        unit["network"]["verifier"]["wheelhouse"]["packages"][1]["requested"] = False
    elif change == "path":
        unit["path"] = "wheels"
    elif change == "shared":
        unit["native"]["verifier_environment"] = None
    elif change == "sidecar":
        unit["images"]["verifier/other"] = unit["images"]["verifier/main"]
    else:
        unit["network"]["verifier"]["wheelhouse"]["packages"][1]["sha256"] = ID
    with pytest.raises(ValidationError):
        Manifest.model_validate(data)


def test_only_verifier_can_read_immutable_snapshot(example):
    t = example
    for role in ("agent/main", "agent/helper", "infrastructure/egress", "infrastructure/probe"):
        cfg = {}
        request = {}
        mirror.configure(t.root, t.repo, role, request, cfg)
        assert not request and not cfg
        for path in (
            t.root,
            t.root / mirror.PRIVATE,
            t.report,
            t.root / mirror.PRIVATE / "snapshot" / t.repo.directory,
        ):
            with pytest.raises(Invalid):
                mirror.configure(t.root, t.repo, role, {}, {"Binds": [str(path) + ":/exposed"]})
    assert t.obj["Mounts"][0]["RW"] is False
    assert "PIP_NO_INDEX=1" in t.obj["Config"]["Env"]
    assert t.report.read_bytes() == b""
    mirror.configure(t.root, t.repo, VERIFIER, {}, {"Binds": [str(t.root / "jobs") + ":/logs:rw"]})


@pytest.mark.parametrize(
    "mode", ["pip", "volume", "parent", "sub", "tmpfs", "relative", "combined", "multiple", "bind"]
)
def test_no_existing_overrides(example, mode):
    t = example
    request = {}
    cfg = {}
    if mode == "pip":
        request = {"Env": ["PIP_REPORT=/elsewhere"]}
    elif mode == "volume":
        request = {"Volumes": {mirror.MOUNT: {}}}
    elif mode == "tmpfs":
        cfg = {"Tmpfs": {mirror.MOUNT: "size=4k"}}
    elif mode == "bind":
        cfg = {"Mounts": [{"Type": "bind", "Source": str(t.root), "Target": "/other"}]}
    else:
        dest = {
            "parent": "/",
            "sub": mirror.MOUNT + "/hidden",
            "relative": "relative",
            "combined": "/folder/../" + mirror.REPORT,
            "multiple": "//llm-analysis-wheels",
        }[mode]
        cfg = {"Binds": ["volume:" + dest]}
    with pytest.raises(Invalid):
        mirror.configure(t.root, t.repo, VERIFIER, request, cfg)


def test_guard_attests_exact_container_before_start(example, monkeypatch):
    t = example
    g = Guard("owner", t.root, t.store, t.manifest, t.unit)
    monkeypatch.setattr("llm_analysis.bench.guard.object_info", lambda *a: t.obj)
    assert g.authorize("POST", f"/containers/{ID}/start", b"") == (b"", VERIFIER)
    assert read_json(t.store / mirror.ATTESTATION) == mirror.proof(t.plan, ID)
    with pytest.raises(Invalid):
        g.authorize("POST", f"/containers/{ID}/exec", canonical({"Env": ["PIP_INDEX_URL=other"]}))


@pytest.mark.parametrize(
    "mode",
    [
        "writable",
        "hidden",
        "extra",
        "missing",
        "switch",
        "config",
        "duplicate",
        "agent",
        "tamper",
        "stale",
    ],
)
def test_inspect_binding_required_before_start(example, mode):
    t = example
    obj = t.obj
    mounts = obj["Mounts"]
    if mode == "writable":
        mounts[0]["RW"] = True
    elif mode == "hidden":
        mounts.append({"Destination": mirror.MOUNT + "/nested"})
    elif mode == "extra":
        mounts.append(dict(mounts[0]))
    elif mode == "missing":
        mounts.clear()
    elif mode == "switch":
        mounts[0]["Source"] = "/another"
    elif mode == "config":
        obj["Config"]["Env"].append("PIP_FIND_LINKS=other")
    elif mode == "duplicate":
        obj["Config"]["Env"].append("PIP_NO_INDEX=1")
    elif mode == "agent":
        mounts[0]["Type"] = "volume"
    elif mode == "tamper":
        next(Path(mounts[0]["Source"]).iterdir()).write_bytes(b"changed")
    elif mode == "stale":
        t.report.write_text("{}")
    with pytest.raises(Invalid):
        mirror.attest(t.root, t.repo, t.unit, obj, t.store)
    assert not (t.store / mirror.ATTESTATION).exists()


def report(plan):
    return {
        "version": "1",
        "pip_version": "25.0.1",
        "environment": {"python_version": "3.12"},
        "install": [
            {
                "metadata": {
                    "name": p.name,
                    "version": p.version,
                    "project_url": "https://private:secret@example.invalid/",
                },
                "is_direct": False,
                "is_yanked": False,
                "requested": p.requested,
                "download_info": {
                    "url": "file://" + mirror.MOUNT + "/" + p.file,
                    "archive_info": {"hash": "sha256=" + p.sha256, "hashes": {"sha256": p.sha256}},
                },
            }
            for p in reversed(plan.packages)
        ],
    }


def evidence(t):
    mirror.attest(t.root, t.repo, t.unit, t.obj, t.store)
    write_json(t.report, report(t.plan))
    states = [{"id": ID, "role": VERIFIER, "restarts": 0}]
    mirror.capture(t.root, t.store, t.repo, t.unit)
    return states


def test_private_report_only_keeps_checked_package_evidence(example, tmp_path):
    t = example
    states = evidence(t)
    record = mirror.confirmed(t.store, t.repo, t.unit, states)
    assert record["report_sha256"] == file_digest(t.report)
    assert record["pip_version"] == "25.0.1"
    assert record["snapshot"] == "demo-snapshot-1"
    assert [r["requested"] for r in record["packages"]] == [False, True]
    assert b"secret" not in canonical(record)
    assert b"secret" not in (t.store / mirror.PROJECTION).read_bytes()
    # Interrupted collection before outcome publication is idempotent.
    mirror.capture(t.root, t.store, t.repo, t.unit)
    assert mirror.confirmed(t.store, t.repo, t.unit, states) == record
    new = tmp_path.resolve() / "other"
    new.mkdir()
    mirror.materialize(tmp_path / "snapshot.tar", new, t.manifest, t.unit)
    assert mirror.mounts(new, t.repo)[mirror.REPORT][0].read_bytes() == b""
    with pytest.raises(FileExistsError):
        mirror.materialize(tmp_path / "snapshot.tar", new, t.manifest, t.unit)


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "partial",
        "malformed",
        "version",
        "pip",
        "repeat",
        "direct",
        "transitive",
        "url",
        "alternative",
        "wrong_origin",
        "sha",
        "hash",
        "named",
        "extras",
        "yanked",
        "path",
        "readonly",
        "changed",
        "unknown",
        "credentials",
        "numeric",
        "same",
        "absent",
        "before",
    ],
)
def test_unconfirmed_resolutions_cannot_grant_a_grade(example, bad):
    t = example
    mirror.attest(t.root, t.repo, t.unit, t.obj, t.store)
    states = [{"id": ID, "role": VERIFIER, "restarts": 0}]
    raw = report(t.plan)
    row = raw["install"][0]
    source = row["download_info"]
    if bad == "version":
        raw["version"] = "2"
    elif bad == "pip":
        raw["pip_version"] = "private:secret"
    elif bad == "repeat":
        raw["install"].append(row)
    elif bad == "direct":
        row["requested"] = False
    elif bad == "transitive":
        raw["install"].pop()
    elif bad == "url":
        row["is_direct"] = True
    elif bad == "alternative":
        source["url"] = "file:///elsewhere/" + t.plan.packages[-1].file
    elif bad == "wrong_origin":
        source["url"] = "https://example.invalid/a.whl"
    elif bad == "sha":
        source["archive_info"]["hashes"]["sha256"] = ID
    elif bad == "hash":
        source["archive_info"]["hash"] = "sha256=" + ID
    elif bad == "named":
        row["metadata"]["name"] = "other"
    elif bad == "extras":
        row["requested_extras"] = ["extra"]
    elif bad == "yanked":
        row["is_yanked"] = True
    elif bad == "path":
        source["url"] += "?key=secret"
    elif bad == "credentials":
        source["url"] = "file://user:secret@" + source["url"][7:]
    elif bad == "changed":
        row["metadata"]["version"] = "2.0"
    elif bad == "numeric":
        row["requested"] = 1
    elif bad == "unknown":
        source["url"] = None
    elif bad == "same":
        row["metadata"]["version"] = 1
    elif bad == "absent":
        del row["download_info"]
    elif bad == "before":
        del raw["environment"]
    elif bad == "readonly":
        next(Path(t.obj["Mounts"][0]["Source"]).iterdir()).write_bytes(b"bad")
    if bad == "missing":
        t.report.unlink()
    elif bad == "partial":
        t.report.write_bytes(b'{"version":"1","install": [')
    elif bad == "malformed":
        t.report.write_bytes(b'{"version":"1","version":"1"}')
    else:
        write_json(t.report, raw)
    mirror.capture(t.root, t.store, t.repo, t.unit)
    assert not mirror.confirmed(t.store, t.repo, t.unit, states)
    assert read_json(t.store / mirror.PROJECTION) == {"role": "verifier", "status": "unknown"}


@pytest.mark.parametrize(
    "other", ["absence", "multiple", "restarted", "identity", "proof", "evidence"]
)
def test_missing_or_unrelated_mounts_cannot_authorize_report(example, other):
    t = example
    states = evidence(t)
    if other == "absence":
        states.clear()
    elif other == "multiple":
        states.append(states[0])
    elif other == "restarted":
        states[0]["restarts"] = 1
    elif other == "identity":
        states[0]["id"] = "another"
    elif other == "proof":
        (t.store / mirror.ATTESTATION).unlink()
    else:
        data = read_json(t.store / mirror.PROJECTION)
        data["packages"][1]["sha256"] = ID
        write_json(t.store / mirror.PROJECTION, data)
    assert mirror.confirmed(t.store, t.repo, t.unit, states) is None


def records(t):
    from llm_analysis.files import digest

    states = evidence(t)
    resolution = mirror.confirmed(t.store, t.repo, t.unit, states)
    index = {
        "verifier_resolution": resolution,
        "network": t.unit.network,
        "validation": [],
        "runtime_dependencies": {"verifier": "dependency_mirror"},
    }
    write_json(t.store / "initialization.json", t.lock.model_dump())
    write_json(t.store / "stopped.json", {"containers": states})
    protocol = SimpleNamespace(
        network={
            "initialization": {"sha256": t.lock.sha256},
            "verifier_mirror": "demo-packages",
            "mirror": {
                **t.repo.repository.model_dump(),
                "inventory_sha256": t.plan.inventory_sha256,
                "permission": t.manifest.recipe.changes["verifier_mirror"],
            },
        }
    )
    job = SimpleNamespace(task=NAME, task_checksum=digest([t.lock.sha256, t.unit.task.checksum]))
    return protocol, job, index


@pytest.mark.parametrize(
    "bad", ["lock", "approval", "missing", "binding", "resolution", "sha", "policy", "grade"]
)
def test_offline_verification_links_observation_and_plan(example, bad):
    from llm_analysis.environments import verify_repository
    from llm_analysis.files import IntegrityError

    t = example
    protocol, job, index = records(t)
    verify_repository(t.store, protocol, job, index, True)
    if bad == "lock":
        protocol.network["initialization"]["sha256"] = ID
    elif bad == "approval":
        protocol.network["mirror"]["permission"] = "another protocol"
    elif bad == "missing":
        (t.store / mirror.PROJECTION).unlink()
    elif bad == "binding":
        (t.store / mirror.ATTESTATION).unlink()
    elif bad == "resolution":
        index["runtime_dependencies"]["verifier"] = "offline"
    elif bad == "sha":
        index["verifier_resolution"]["report_sha256"] = ID
    elif bad == "policy":
        index["network"]["verifier"]["mode"] = "public"
    elif bad == "grade":
        index["validation"] = ["unverified_network"]
    with pytest.raises(IntegrityError):
        verify_repository(t.store, protocol, job, index, True)


def test_comparison_explains_grading_dependencies_even_without_matching_scores(example):
    from llm_analysis.analysis.pairs import dependency_warnings

    protocol, _, data = records(example)

    def sample(run):
        attempt = SimpleNamespace(
            id="attempt-" + run, verifier_resolution=copy.deepcopy(data["verifier_resolution"])
        )
        job = SimpleNamespace(
            task=NAME,
            job_id="job-" + run,
            attempts=[attempt],
            conditions={"environment": copy.deepcopy(protocol.network)},
        )
        return SimpleNamespace(
            measurement=SimpleNamespace(id=run), benchmarks={"b": SimpleNamespace(jobs=[job])}
        )

    a, b = sample("a"), sample("b")
    job = b.benchmarks["b"].jobs[0]
    job.attempts[0].verifier_resolution["report_sha256"] = ID
    assert dependency_warnings("b", [a, b]) == []
    job.attempts[0].verifier_resolution["packages"][0]["sha256"] = ID
    warnings = dependency_warnings("b", [a, b])
    assert len(warnings) == 1 and warnings[0]["reason"] == "different_verifier_dependencies"
    assert sorted(s["evidence"][0]["run"] for s in warnings[0]["variants"]) == ["a", "b"]


def test_restrictive_host_umask_allows_nonroot_verifier_only_on_private_mount(example, tmp_path):
    import stat

    root = tmp_path.resolve() / "mask"
    root.mkdir()
    original = os.umask(0o077)
    try:
        mirror.materialize(tmp_path / "snapshot.tar", root, example.manifest, example.unit)
    finally:
        os.umask(original)
    directory = mirror.mounts(root, example.repo)[mirror.MOUNT][0]
    assert stat.S_IMODE(directory.stat().st_mode) == 0o755
    assert stat.S_IMODE(directory.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(directory.parent.parent.stat().st_mode) == 0o700
    assert all(f.stat().st_mode & 4 for f in directory.iterdir())
    assert mirror.mounts(root, example.repo)[mirror.REPORT][0].stat().st_mode & 2


@pytest.mark.parametrize(
    "target",
    ["pip.json", "local_score-1.0-py3-none-any.whl", mirror.ATTESTATION, mirror.PROJECTION],
)
def test_transient_read_retains_scratch_and_claim_until_recovery(
    example, tmp_path, monkeypatch, target
):
    import errno

    from llm_analysis.bench import collect
    from llm_analysis.files import IntegrityError

    t = example
    states = evidence(t)
    record = read_json(t.store / mirror.PROJECTION)
    write_json(t.store / "initialization.json", t.lock.model_dump())
    write_json(t.store / "stopped.json", {"containers": states})
    # Exercise finish() between durable preservation and publication of the receipt.
    original = Path.open
    cleaned = []
    outcomes = []
    job = SimpleNamespace(task=NAME)
    active = SimpleNamespace(id="attempt")

    def read(path, *args, **kwargs):
        if path.name == target:
            raise OSError(errno.EIO, "temporary read failure")
        return original(path, *args, **kwargs)

    def harvest(*args):
        assert mirror.confirmed(t.store, t.repo, t.unit, states) == record
        outcomes.append("confirmed")

    monkeypatch.setattr(collect.network, "retry", lambda *a: None)
    monkeypatch.setattr(collect.ownership, "cleanup", lambda *a: cleaned.append(True))
    monkeypatch.setattr(collect, "collect", harvest)
    monkeypatch.setattr(collect, "recover_outcome", lambda *a: outcomes[-1] if outcomes else None)
    if target == mirror.PROJECTION:
        # Force the error on reads of the existing projection during confirmation.
        with monkeypatch.context() as m:
            m.setattr(Path, "open", read)
            with pytest.raises(OSError):
                mirror.confirmed(t.store, t.repo, t.unit, states)
    with monkeypatch.context() as m:
        m.setattr(Path, "open", read)
        with pytest.raises(IntegrityError, match="Cannot verify and release"):
            collect.finish(tmp_path, active, job, t.store, t.root)
    assert not cleaned and not outcomes and t.report.is_file()
    assert read_json(t.store / mirror.PROJECTION) == record
    assert collect.finish(tmp_path, active, job, t.store, t.root) == "confirmed"
    assert cleaned == [True] and not t.root.exists()


def test_recovery_does_not_replace_confirmed_observation(example):
    from llm_analysis.files import IntegrityError

    t = example
    states = evidence(t)
    prior = mirror.confirmed(t.store, t.repo, t.unit, states)
    t.report.write_bytes(b"partial")
    with pytest.raises(IntegrityError, match="changed during recovery"):
        mirror.capture(t.root, t.store, t.repo, t.unit)
    assert read_json(t.store / mirror.PROJECTION) == prior


@pytest.mark.parametrize(
    "mode", ["image", "compose", "compose-list", "mount", "volume", "receipt", "tmpfs"]
)
def test_conflicting_image_and_service_configuration_rejected_at_initialization(
    tmp_path, recipe, monkeypatch, mode
):
    from llm_analysis.bench import compose

    original = compose.services
    fake = {"Cfg": {}}

    def custom(folder, image, stage):
        rows = original(folder, image, stage)
        row = rows["main"]
        if mode == "compose":
            row["environment"] = {"PIP_INDEX_URL": "conflict"}
        elif mode == "compose-list":
            row["environment"] = ["PIP_CONFIG_FILE=other"]
        elif mode == "receipt":
            row["environment"] = ["LLM_ANALYSIS_PIP_RECEIPT=other"]
        elif mode == "mount":
            row["volumes"] = [{"target": mirror.REPORT}]
        elif mode == "tmpfs":
            row["tmpfs"] = [mirror.MOUNT + ":mode=0600"]
        return rows

    if mode == "image":
        fake["Cfg"] = {"Env": ["PIP_INDEX_URL=other"]}
    elif mode == "volume":
        fake["Cfg"] = {"Volumes": {mirror.REPORT: {}}}
    monkeypatch.setattr(compose, "services", custom)
    monkeypatch.setattr(harbor, "probe", lambda *a: {NAME: native()})
    monkeypatch.setattr(harbor, "job_settings", lambda *a: {})
    monkeypatch.setattr(images, "inspect", lambda name: {**fake_image(), "Config": fake["Cfg"]})
    monkeypatch.setattr(images.Images, "auxiliary", lambda *a: {})
    manager = images.Images("linux/amd64", tmp_path, False)
    with pytest.raises(Invalid):
        harbor.inventory(recipe, tmp_path, tmp_path, manager, "1")


def test_pip_report_alone_never_confirms_installation(example):
    t = example
    cfg = mirror.ENVIRONMENT
    assert cfg["PIP_REPORT"] != "" and cfg["PIP_REPORT"] != mirror.REPORT
    assert cfg["LLM_ANALYSIS_PIP_RECEIPT"] == mirror.REPORT
    mirror.attest(t.root, t.repo, t.unit, t.obj, t.store)
    assert cfg["PIP_REPORT"] not in {m["Destination"] for m in t.obj["Mounts"]}
    # A report emitted by pip exists only inside the disposable verifier. Until
    # the successful installer publishes its copy the host file is still empty.
    assert not t.report.read_bytes()
    mirror.capture(t.root, t.store, t.repo, t.unit)
    assert read_json(t.store / mirror.PROJECTION) == {"role": "verifier", "status": "unknown"}
