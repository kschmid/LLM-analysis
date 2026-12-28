import io
import tarfile
import tomllib
from pathlib import Path

import pytest
from conftest import EP, EXAMPLES
from pydantic import ValidationError

from llm_analysis.artifacts import DatasetCache
from llm_analysis.bench import evalscope, harbor, images, prepare
from llm_analysis.bench.compose import prepared_copy
from llm_analysis.bench.host import environment
from llm_analysis.bench.models import Locked, Packages, Recipe, Source
from llm_analysis.bench.snapshots import pack, tree, unpack
from llm_analysis.config import Plan, Storage
from llm_analysis.files import (
    Conflict,
    IntegrityError,
    Invalid,
    file_digest,
    load_config,
    read_json,
    write_json,
)
from llm_analysis.installation import load_workspace
from llm_analysis.planning import resolve

HASH = "a" * 64


def recipe_data(h=False):
    return {
        "definition": {
            "benchmark": "suite",
            "revision": "r1",
            "protocol": "test-v1",
            "provider": "harbor" if h else "evalscope",
        },
        "environment": {
            "revision": "r1",
            "network": {"agent": "benchmark_required", "verifier": "benchmark_required"}
            if h
            else {"runner": "offline"},
        },
        "source": {"directory": "source"},
        "venv": "venv",
        "platform": "linux/amd64",
        **(
            {"harbor": {"local_protocol": "native definition"}}
            if h
            else {"evalscope": {"dataset": "gpqa_diamond"}}
        ),
    }


def packages(*args):
    return Packages(
        python="3", interpreter=HASH, versions={"evalscope": "1.0", "harbor": "2"}, files=HASH
    )


def fake_probe(v, cwd, action, f):
    opts = read_json(cwd / f)
    return {
        "samples": {
            name: ["0", "1"]
            for name in opts["dataset_args"]["gpqa_diamond"].get("subset_list", ["red", "blue"])
        },
        "definition": {"metric_list": ["accuracy"], "evaluation_version": "v1"},
        "identities": {
            name: [HASH, "b" * 64]
            for name in opts["dataset_args"]["gpqa_diamond"].get("subset_list", ["red", "blue"])
        },
        "settings": {**opts, "repeats": 1},
    }


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "packages", packages)
    monkeypatch.setattr(evalscope, "probe", fake_probe)
    (tmp_path / "source").mkdir()
    (tmp_path / "source" / "items").write_text("one")
    config = tmp_path / "spec.json"
    write_json(config, recipe_data())
    output = tmp_path / "prepared.json"
    storage = Storage()
    root = tmp_path / "workspace"

    def run(apply=True):
        return prepare.initialize(config, output, root, storage, apply=apply)

    return run, output, root


def test_preview_initialize_verify_repair_and_reject_changes(tmp_path, prepared):
    run, output, root = prepared
    preview = run(False)
    assert preview["tasks"] == ["all"] and preview["samples"] == 4
    assert not output.exists() and not root.exists()
    init = run()
    assert init["ready"] and init["manifest"] == preview["manifest"]
    saved = output.read_bytes()
    assert str(tmp_path).encode() not in saved
    assert run()["operation"] == "verified" and output.read_bytes() == saved
    locked = load_config(output, Locked)
    dataset = DatasetCache(root / "artifacts/datasets").location(locked.manifest.dataset)
    dataset.unlink()
    assert run(False)["missing"] == ["dataset"]
    assert run()["ready"] and file_digest(dataset) == locked.manifest.dataset.sha256
    (tmp_path / "source" / "items").write_text("two")
    with pytest.raises(Conflict, match="Source"):
        run()
    assert output.read_bytes() == saved


def test_new_environment_new_manifest(prepared, monkeypatch):
    run, output, _ = prepared
    run()
    other = packages()
    other.files = "b" * 64
    monkeypatch.setattr(prepare, "packages", lambda *a: other)
    with pytest.raises(Conflict, match="application changed"):
        run()
    data = read_json(output)
    data["manifest"]["configuration"]["split_subsets"] = True
    write_json(output, data)
    with pytest.raises(Invalid, match="checksum mismatch"):
        load_config(output, Locked)


def test_native_inventory_and_exact_selection(tmp_path, prepared):
    run, output, _ = prepared
    spec = recipe_data()
    spec["evalscope"]["split_subsets"] = True
    write_json(tmp_path / "spec.json", spec)
    assert run()["tasks"] == ["red", "blue"]
    installation = tmp_path / "installation.json"
    write_json(
        installation,
        {
            "inventory": str(EXAMPLES / "workers.yaml"),
            "reasoning_effort": "medium",
            "endpoints": [str(EXAMPLES / "hosted.yaml")],
            "prepared": [{"lock": output.name, "venv": "external"}],
        },
    )
    ws = load_workspace(installation)
    selected = Plan.model_validate({"benchmarks": [{"name": "suite", "tasks": ["red"]}]})
    before = resolve(ws, selected, EP)
    assert len(before.jobs) == 1 and before.jobs[0].task == "red"
    assert (
        before.protocols["suite"].artifacts.datasets[0].sha256
        == read_json(output)["manifest"]["dataset"]["sha256"]
    )
    selected.benchmarks[0].tasks = ["0"]
    with pytest.raises(Invalid, match="Unknown task"):
        resolve(ws, selected, EP)


@pytest.mark.parametrize(
    "value",
    [
        {"url": "http://example.invalid", "sha256": HASH},
        {"url": "https://example.invalid"},
        {"url": "https://example.invalid/a", "sha256": HASH, "folder": "../bad"},
        {"directory": "src", "harbor": "x@v1"},
        {"harbor": "latest"},
        {},
    ],
)
def test_bad_sources(value):
    with pytest.raises(ValidationError):
        Source.model_validate(value)


def test_no_implicit_overrides_or_secrets(tmp_path, monkeypatch):
    spec = recipe_data(True)
    spec["harbor"]["agent_options"] = {"max_tokens": 12}
    with pytest.raises(ValidationError):
        Recipe.model_validate(spec)
    spec["harbor"]["agent_options"] = {"nested": {"api_key": "example"}}
    spec["changes"] = {"agent": "test"}
    with pytest.raises(ValidationError):
        Recipe.model_validate(spec)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-host-secret")
    monkeypatch.setenv("EXTERNAL_PASSWORD", "another-secret")
    env = environment(tmp_path, tmp_path)
    assert "secret" not in repr(env)
    assert env["HF_HUB_OFFLINE"] == "1"


def test_reject_wrong_subset_and_nonlocal_settings(tmp_path, monkeypatch):
    spec = recipe_data()
    spec["evalscope"]["subsets"] = ["blue"]
    requested = Recipe.model_validate(spec)

    def faulty(*args):
        return {**fake_probe(*args), "samples": {"red": ["1"]}}

    monkeypatch.setattr(evalscope, "probe", faulty)
    with pytest.raises(Invalid, match=r"selection|per-sample"):
        evalscope.inventory(requested, tmp_path, tmp_path)

    def limited(*args):
        raw = fake_probe(*args)
        raw["settings"]["limit"] = 1
        return raw

    monkeypatch.setattr(evalscope, "probe", limited)
    with pytest.raises(Invalid, match="defaults"):
        evalscope.inventory(requested, tmp_path, tmp_path)


def test_loca_published_tool_budget_separate_from_request():
    spec = recipe_data()
    spec["evalscope"]["dataset"] = "loca_bench_256k"
    spec["definition"]["tool_budget"] = 500
    config = evalscope.options(Recipe.model_validate(spec))
    assert config["timeout"] == 60
    assert config["dataset_args"]["loca_bench_256k"]["extra_params"] == {
        "max_tool_uses": 500,
        "harness_timeout": 3600,
    }
    assert "max_tokens" not in str(config)
    spec["definition"]["tool_budget"] = 501
    with pytest.raises(Invalid):
        evalscope.options(Recipe.model_validate(spec))


def test_tree_snapshot_deterministic_but_tracks_executable_bits(tmp_path):
    source = tmp_path / "tree"
    source.mkdir()
    (source / "empty").mkdir()
    p = source / "run"
    p.write_text("test")
    pack(source, tmp_path / "one")
    p.touch()
    pack(source, tmp_path / "two")
    assert file_digest(tmp_path / "one") == file_digest(tmp_path / "two")
    p.chmod(0o755)
    pack(source, tmp_path / "three")
    assert file_digest(tmp_path / "three") != file_digest(tmp_path / "two")
    unpack(tmp_path / "three", tmp_path / "out")
    assert tree(tmp_path / "out") == tree(source)
    (source / "linked").symlink_to(p)
    with pytest.raises(Invalid):
        pack(source, tmp_path / "four")


@pytest.mark.parametrize(
    "name,kind",
    [
        ("../out", tarfile.REGTYPE),
        ("/outside", tarfile.REGTYPE),
        ("link", tarfile.SYMTYPE),
        ("named", tarfile.FIFOTYPE),
        ("hard", tarfile.LNKTYPE),
    ],
)
def test_bad_tar_members(tmp_path, name, kind):
    path = tmp_path / "tree.tar"
    with tarfile.open(path, "w") as archive:
        member = tarfile.TarInfo(name)
        member.type = kind
        archive.addfile(member, io.BytesIO(b""))
    with pytest.raises((IntegrityError, Invalid)):
        unpack(path, tmp_path / "dest")
    assert not (tmp_path / "out").exists()


def fake_image(identity=HASH):
    return {
        "Id": "sha256:" + identity,
        "Os": "linux",
        "Architecture": "amd64",
        "Size": 1024,
        "RepoDigests": ["example@sha256:" + identity],
    }


def test_image_init_and_missing_replay(monkeypatch, tmp_path):
    store = {}
    actions = []
    monkeypatch.setattr(images, "inspect", store.get)

    def docker(argv, **kwargs):
        actions.append(argv)
        if argv[0] == "pull":
            data = fake_image()
            store[argv[-1]] = store[data["Id"]] = data
        elif argv[0] == "tag":
            store[argv[2]] = store[argv[1]]

    monkeypatch.setattr(images, "docker", docker)
    preview = images.Images("linux/amd64", tmp_path, False)
    preview.fetch("example:stable")
    assert preview.missing == {"example:stable"} and not actions
    manager = images.Images("linux/amd64", tmp_path, True)
    manager.fetch("example:stable")
    item = manager.items[manager.fetch("example:stable")]
    assert len(actions) == 2 and images.verify_image(item)
    store["example:stable"] = fake_image("b" * 64)
    assert images.verify_image(item)
    store[item.alias] = fake_image("b" * 64)
    with pytest.raises(IntegrityError):
        images.verify_image(item)
    store.clear()
    assert not images.verify_image(item) and len(actions) == 2
    assert images.restore(item)
    assert actions[-2][-1] == item.registry[0]
    with pytest.raises(Invalid):
        images.check(fake_image(), "linux/arm64")


def test_dockerfile_stages(tmp_path):
    f = tmp_path / "Dockerfile"
    f.write_text("ARG BASE=first:1\nFROM $BASE AS builder\nFROM builder AS test\nFROM final:1\n")
    assert images.parents(f, {"BASE": "other:1"}) == ["other:1", "final:1"]


def test_network_resolution():
    spec = recipe_data(True)
    info = {
        "environment": {"network_mode": "public"},
        "explicit": {"environment": []},
        "verifier_environment": None,
        "network": {
            role: {
                "network_mode": "no-network" if role == "verifier" else "public",
                "allowed_hosts": [],
            }
            for role in ("agent", "agent_setup", "verifier", "verifier_setup")
        },
        "agent": {},
        "verifier": {"network_mode": "no-network"},
    }
    result = harbor.network(info, Recipe.model_validate(spec), "test")
    assert result["agent"]["source"] == "harbor_default"
    assert result["verifier"]["source"] == "verifier"
    spec["environment"]["network"]["agent"] = "offline"
    with pytest.raises(Invalid):
        harbor.network(info, Recipe.model_validate(spec), "test")


def test_harbor_manifest_and_trial_binding(tmp_path, monkeypatch):
    data = tmp_path / "data" / "demo"
    (data / "environment").mkdir(parents=True)
    (data / "tests").mkdir()
    (data / "task.toml").write_text(
        '[environment]\ndocker_image="demo:latest"\n[agent]\ntimeout_sec=500\n[verifier.environment]\ndocker_image="grade:v1"\n'
    )
    info = {
        "path": "demo",
        "network": {
            role: {"network_mode": "public", "allowed_hosts": []}
            for role in ("agent", "agent_setup", "verifier", "verifier_setup")
        },
        "explicit": {"environment": ["docker_image"]},
        "agent": {"timeout_sec": 500},
        "environment": {
            "network_mode": "public",
            "docker_image": "demo:latest",
            "os": "linux",
            "memory_mb": 128,
            "cpus": 2,
        },
        "verifier": {"environment": {"docker_image": "grade:v1"}},
        "verifier_environment": {
            "directory": "tests",
            "explicit": [],
            "config": {
                "os": "linux",
                "network_mode": "public",
                "docker_image": "grade:v1",
                "cpus": 3,
            },
        },
    }
    monkeypatch.setattr(harbor, "probe", lambda *a: {"demo": info})
    monkeypatch.setattr(harbor, "job_settings", lambda *a: {})
    monkeypatch.setattr(images, "inspect", lambda name: fake_image())
    manager = images.Images("linux/amd64", tmp_path, False)
    recipe = Recipe.model_validate(recipe_data(True))
    _, units = harbor.inventory(recipe, tmp_path, tmp_path, manager, "1")
    unit = units["demo"]
    assert unit.task.timed
    assert unit.task.requirements.phases["agent"][0].maximum.cpu_vcpu == 2
    assert unit.task.requirements.phases["verifier"][1].maximum.cpu_vcpu == 3
    from types import SimpleNamespace

    prepared_copy(data, unit, SimpleNamespace(images=manager.items))
    bound = tomllib.loads((data / "task.toml").read_text())
    assert bound["agent"]["timeout_sec"] == 500
    assert bound["verifier"]["environment"]["docker_image"].startswith("llm-analysis:sha256-")
    assert bound["environment"]["docker_image"] == bound["verifier"]["environment"]["docker_image"]


@pytest.mark.parametrize(
    "option", ["api_base", "max_tokens", "reasoning_effort", "extra_body", "max_new_tokens"]
)
def test_nested_agent_policy_override(option):
    data = recipe_data(True)
    data["harbor"]["agent_options"] = {"llm_call_kwargs": {option: "test"}}
    data["changes"] = {"configuration": "documented"}
    with pytest.raises(ValidationError):
        Recipe.model_validate(data)


def test_evalscope_unpublished_limit(tmp_path, monkeypatch):
    def capped(*args):
        reply = fake_probe(*args)
        reply["settings"]["generation_config"] = {"max_tokens": 12}
        return reply

    monkeypatch.setattr(evalscope, "probe", capped)
    with pytest.raises(ValueError, match="generation policy"):
        evalscope.inventory(Recipe.model_validate(recipe_data()), tmp_path, tmp_path)


def test_release_content_binding(tmp_path, monkeypatch):
    import json

    spec = recipe_data(True)
    spec["harbor"] = {"official": "owner/suite@r1"}
    with pytest.raises(ValidationError):
        Recipe.model_validate(spec)
    spec["source"] = {"harbor": "owner/suite@r1"}
    recipe = Recipe.model_validate(spec)
    pinned = "sha256:" + HASH
    monkeypatch.setattr(
        harbor,
        "print_config",
        lambda *a: {"datasets": [{"name": "owner/suite", "ref": pinned}], "tasks": []},
    )
    value = {"name": "owner/suite", "digest": pinned, "tasks": [{"name": "o/a", "digest": pinned}]}

    def invoke(venv, stage, argv, online):
        assert argv[-1] == pinned and online
        return json.dumps(value)

    monkeypatch.setattr(harbor, "external", invoke)
    release = harbor.resolve_release(tmp_path, tmp_path, recipe)
    assert release["ref"] == "owner/suite@" + pinned
    harbor.check_release(release, {"o/a": {"digest": pinned}})
    with pytest.raises(Invalid, match="roster"):
        harbor.check_release(release, {"o/a": {"digest": "sha256:" + "c" * 64}})
    with pytest.raises(Invalid, match="roster"):
        harbor.check_release(release, {})
    value["digest"] = "sha256:" + "b" * 64
    with pytest.raises(Invalid, match="disagrees"):
        harbor.resolve_release(tmp_path, tmp_path, recipe)


def test_refuse_dynamic_network_helpers(monkeypatch, tmp_path):
    monkeypatch.setattr(
        images, "probe", lambda *a: {"probe": "alpine@sha256:" + HASH, "sidecar": "helper"}
    )
    manager = images.Images("linux/amd64", tmp_path, True)
    with pytest.raises(Invalid, match="differs"):
        manager.auxiliary(tmp_path, "wrong@sha256:" + HASH)


@pytest.mark.parametrize(
    "extra",
    [
        {"deploy": {"replicas": 4}},
        {"scale": 2},
        {"gpus": "all"},
        {"deploy": {"resources": {"reservations": {"devices": [{"capabilities": ["gpu"]}]}}}},
        {"device_cgroup_rules": ["example"]},
    ],
)
def test_unaccounted_sidecar_resources(extra):
    from llm_analysis.bench.compose import sidecar_component

    with pytest.raises(Invalid):
        sidecar_component("agent", "db", extra)


def test_sidecar_limits_and_floor():
    from llm_analysis.bench.compose import sidecar_component

    c = sidecar_component(
        "agent",
        "db",
        {
            "mem_reservation": 1024**2,
            "mem_limit": 2 * 1024**2,
            "deploy": {"resources": {"reservations": {"cpus": "0.2"}, "limits": {"cpus": "0.5"}}},
        },
    )
    assert (c.minimum.memory_mib, c.maximum.memory_mib) == (1, 2)
    assert (c.minimum.cpu_vcpu, c.maximum.cpu_vcpu) == (0.2, 0.5)


@pytest.mark.parametrize(
    "text",
    [
        "FROM scratch\nCOPY --from=elsewhere:tag /file /app\n",
        "FROM --platform=linux/arm64 busybox\n",
        "FROM test\nRUN --mount=from=other:tag bash\n",
        "FROM base\nADD https://example.invalid/test /app\n",
    ],
)
def test_external_build_dependencies(tmp_path, text):
    file = tmp_path / "Dockerfile"
    file.write_text(text)
    with pytest.raises(Invalid):
        images.parents(file, {}, "linux/amd64")


def test_repeated_init_checks_resolved_content_not_just_sequential_ids(prepared, monkeypatch):
    run, output, _ = prepared
    run()
    saved = output.read_bytes()

    def reordered(*args):
        reply = fake_probe(*args)
        reply["identities"]["red"].reverse()
        return reply

    monkeypatch.setattr(evalscope, "probe", reordered)
    with pytest.raises(IntegrityError, match="Effective"):
        run()
    assert output.read_bytes() == saved


def test_reject_manifest_in_source_and_insufficient_disk(tmp_path, prepared, monkeypatch):
    run, output, root = prepared
    with pytest.raises(Invalid, match="outside"):
        prepare.initialize(
            tmp_path / "spec.json", tmp_path / "source" / "lock.json", root, Storage(), apply=True
        )
    monkeypatch.setattr(prepare, "available", lambda *a: 12)
    assert not run(False)["disk"]["sufficient"]
    with pytest.raises(Invalid, match="headroom"):
        run()
    assert not output.exists()


def test_vanished_environment_unqualified_at_admission(prepared, tmp_path):
    from llm_analysis.execution import simulated_usage
    from llm_analysis.scheduler import Scheduler

    run, output, root = prepared
    summary = run()
    config = tmp_path / "install.json"
    write_json(
        config,
        {
            "inventory": str(EXAMPLES / "workers.yaml"),
            "endpoints": [str(EXAMPLES / "hosted.yaml")],
            "reasoning_effort": "low",
            "prepared": [{"lock": output.name, "venv": "absent"}],
        },
    )
    ws = load_workspace(config)
    engine = Scheduler(ws, root, simulated_usage)
    plan = Plan.model_validate({"benchmarks": [{"name": "suite"}]})
    preview = engine.prepare(plan, EP)
    assert "unverified_installation" in str(preview.problems)
    assert summary["manifest"] in resolve(ws, plan, EP).model_dump_json()


def test_nonisolated_venv_is_rejected(monkeypatch, tmp_path):
    import subprocess
    import venv

    from llm_analysis.bench import host

    base = tmp_path / "external"
    venv.EnvBuilder().create(base)
    executable = host.python(base)
    site = Path(
        subprocess.check_output(
            [*executable, "-c", "import sysconfig;print(sysconfig.get_path('purelib'))"], text=True
        ).strip()
    )
    (site / "external.pth").write_text(str(tmp_path) + "\n")
    with pytest.raises(Invalid):
        host.command([*executable, "-c", host._METADATA], tmp_path)
    (base / "pyvenv.cfg").write_text("include-system-site-packages = true\n")
    with pytest.raises(Invalid, match="isolated"):
        host.python(base)


@pytest.mark.parametrize(
    "options",
    [
        {"llm_call_kwargs": {"api_base": None}},
        {"llm_backend": "tinker"},
        {"max_thinking_tokens": 1},
        {"output_limit": None},
        {"settings": {"temperature": 1.9}},
        {"request_timeout": 60},
    ],
)
def test_authored_model_override_even_if_null(options):
    data = recipe_data(True)
    data["harbor"]["agent_options"] = options
    data["changes"] = {"agent": "test"}
    with pytest.raises(ValidationError):
        Recipe.model_validate(data)


def test_restore_tagged_digest_even_when_id_present(monkeypatch):
    item = images.Image(
        id="sha256:" + HASH, alias="alpine:v1@sha256:" + HASH, platform="linux/amd64", size=5
    )
    store = {item.id: fake_image()}
    monkeypatch.setattr(images, "inspect", store.get)

    def docker(argv, timeout):
        assert argv == ["pull", "--platform", item.platform, item.alias]
        store[item.alias] = fake_image()

    monkeypatch.setattr(images, "docker", docker)
    assert images.restore(item)


def test_pinned_build_frontend(tmp_path):
    file = tmp_path / "Dockerfile"
    file.write_text("# syntax=docker/dockerfile:1\nFROM scratch\n")
    with pytest.raises(Invalid):
        images.parents(file, {})
    file.write_text("# syntax=docker/dockerfile@sha256:" + HASH + "\nFROM scratch\n")
    assert images.parents(file, {}) == ["docker/dockerfile@sha256:" + HASH]


def test_remote_budget_enforced_before_streaming(tmp_path, monkeypatch):
    from llm_analysis.bench import snapshots

    source = Source(url="https://example.invalid/archive", sha256=HASH)
    monkeypatch.setattr(snapshots, "_fetch", lambda url, stream: stream.write(b"x" * 32768))
    with pytest.raises(Invalid, match="headroom"):
        snapshots.download(source, tmp_path, lambda: 1)
    assert (tmp_path / "download.tar").stat().st_size == 0


def test_recheck_space_before_extracting_remote_payload(tmp_path, monkeypatch):
    from llm_analysis.bench import snapshots

    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "item").write_bytes(b"0" * 4096)
    packed = tmp_path / "original.tar"
    pack(folder, packed)
    source = Source(url="https://example.invalid/archive", sha256=file_digest(packed))
    available = iter([10**6, 10**6, 1])
    monkeypatch.setattr(snapshots, "_fetch", lambda url, stream: stream.write(packed.read_bytes()))
    with pytest.raises(IntegrityError, match="space"):
        snapshots.download(source, tmp_path, lambda: next(available))
    assert not (tmp_path / "unpacked" / "item").exists()
