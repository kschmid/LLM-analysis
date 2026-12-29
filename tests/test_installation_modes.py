"""Independent worker extras, diagnostics and joint operation using synthetic inputs."""

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from base_helpers import configuration, run_base
from conftest import EXAMPLES
from test_initialization import packages, prepared, recipe_data  # noqa:F401
from test_native_execution import native  # noqa:F401

from llm_analysis.application import Execution
from llm_analysis.bench import host
from llm_analysis.bench.collection import initialize_set
from llm_analysis.bench.dependencies import require_adapter
from llm_analysis.bench.models import Recipe
from llm_analysis.bench.prepare import initialize
from llm_analysis.config import Plan, Storage
from llm_analysis.files import Invalid, file_digest, load_config, read_config, write_json
from llm_analysis.installation import load_workspace
from llm_analysis.remote.checks import client_error
from llm_analysis.scheduler import Scheduler


def test_native_helpers_only_in_worker_extras():
    info = tomllib.loads((EXAMPLES.parent / "pyproject.toml").read_text())["project"]
    extras = info["optional-dependencies"]
    assert set(extras["bench"]) == set(extras["harbor"]) | set(extras["evalscope"])
    for name in ["dockerfile-parse", "tomli-w", "tokenizers", "harbor", "evalscope", "ms-enclave"]:
        assert not any(d.startswith(name) for d in info["dependencies"])


def test_coordinator_and_offline_tools_do_not_import_worker_runners(tmp_path):
    source = EXAMPLES.parent / "src"
    code = """
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from llm_analysis.cli import parser
from llm_analysis.provenance import runtime
from llm_analysis.render import page
from llm_analysis.installation import load_workspace
directory=Path(sys.argv[2])
for name in ("installation","base-installation","remote-installation"):
    load_workspace(directory/(name+".yaml"))
parser().parse_args(["schema","result"])
assert page(directory/"comparison.json").html()
runtime()
for name in ["llm_analysis.base.runner","llm_analysis.bench.runner","llm_analysis.bench.prepare","tomli_w","dockerfile_parse","tokenizers","evalscope","harbor","ms_enclave"]:
    assert name not in sys.modules,name
"""
    subprocess.run(
        [sys.executable, "-I", "-c", code, str(source), str(EXAMPLES)],
        check=True,
        cwd=tmp_path,
        timeout=60,
    )


def unavailable(monkeypatch, *modules):
    for name in modules:
        monkeypatch.setitem(sys.modules, name, None)


def test_core_can_execute_a_without_any_b_extra(tmp_path, monkeypatch):
    unavailable(monkeypatch, "tomli_w", "dockerfile_parse", "tokenizers", "harbor", "evalscope")
    result = run_base(tmp_path, categories=["capacity", "retrieval"])[-1]
    assert result.complete


@pytest.mark.parametrize(
    "recipe,required",
    [
        ("evalscope", None),
        ("measurebench", None),
        ("scicode", "evalscope"),
        ("loca", "evalscope"),
        ("harbor", "harbor"),
    ],
)
def test_requested_adapter_only(monkeypatch, recipe, required):
    unavailable(monkeypatch, "tomli_w", "dockerfile_parse", "tokenizers")
    data = load_config(EXAMPLES / (recipe + "-recipe.yaml"), Recipe)
    if required:
        with pytest.raises(Invalid, match=r"llm-analysis\[" + required + r"\]"):
            require_adapter(data)
    else:
        require_adapter(data)


def test_missing_writer_fails_before_initialization(tmp_path, monkeypatch):
    unavailable(monkeypatch, "tomli_w")
    root = tmp_path / "new"
    with pytest.raises(Invalid, match=r"llm-analysis\[harbor\]"):
        initialize(
            EXAMPLES / "harbor-recipe.yaml", tmp_path / "output.json", root, Storage(), apply=True
        )
    assert not root.exists() and not (tmp_path / "output.json").exists()


def test_only_selected_extra_is_required_before_initializing_anything(
    request, monkeypatch, tmp_path
):
    _, _, root = request.getfixturevalue("prepared")
    unavailable(monkeypatch, "tomli_w", "dockerfile_parse")
    path = tmp_path / "choices.json"
    write_json(
        path,
        {
            "entries": {
                "text": {"recipe": "spec.json", "output": "text.json"},
                "shell": {"recipe": str(EXAMPLES / "harbor-recipe.yaml"), "output": "shell.json"},
            }
        },
    )
    with pytest.raises(Invalid, match="harbor"):
        initialize_set(path, root, Storage(), apply=True)
    assert not root.exists() and not (tmp_path / "text.json").exists()
    assert initialize_set(path, root, Storage(), only=["text"], apply=True)["ready"]
    assert not (tmp_path / "shell.json").exists()


def test_b_without_a_and_mixed_installation(request, monkeypatch, tmp_path):
    create, lock, root = request.getfixturevalue("prepared")
    unavailable(monkeypatch, "tomli_w", "dockerfile_parse", "tokenizers")
    create()
    monkeypatch.setattr(host, "packages", packages)
    path = configuration(tmp_path / "config")
    cfg = read_config(path)
    cfg["prepared"] = [{"lock": str(lock), "venv": "venv"}]
    cfg["endpoints"].append("bench.json")
    endpoint = read_config(path.parent / "endpoint.json")
    endpoint["id"] = "bench"
    endpoint["interface"] = {"input_mode": "chat", "count_route": "analysis/count"}
    write_json(path.parent / "bench.json", endpoint)
    only_b = path.parent / "only-b.json"
    write_json(only_b, {k: v for k, v in cfg.items() if k != "measurements"})
    worker = Execution(load_workspace(only_b), root)
    worker.initialize()
    assert worker.native and not worker.base and worker.native.runtime.ready
    cfg["inventory"] = str(EXAMPLES / "workers.yaml")
    write_json(path, cfg)
    workspace = load_workspace(path)
    both = Execution(workspace, root)
    both.initialize()
    assert both.base and both.native and both.native.runtime.ready
    # Worker inventory is synthetic to test concurrency with architecture restrictions.
    with Scheduler(
        workspace, root, lambda w: both.native.runtime.sample(w, preview=True)
    ).ownership() as engine:
        engine.submit(Plan.model_validate({"benchmarks": [{"name": "suite"}]}), "bench")
        engine.submit(load_config(EXAMPLES / "base-plan.yaml", Plan), "sample")
        first, second = engine.issue(), engine.issue()
        assert first and second
        assert {first.job.benchmark, second.job.benchmark} == {"suite", "base-analysis"}
        assert first.active.claim.plan != second.active.claim.plan


def test_malformed_tokenizer_is_detected_before_dispatch_only_for_a(tmp_path):
    pytest.importorskip("tokenizers")
    path = tmp_path / "malformed.json"
    path.write_text('{"invalid":"never-print-this"}')
    profile = load_workspace(
        configuration(
            tmp_path / "config",
            endpoint={
                "interface": {
                    "tokenizer": "tokenizers",
                    "tokenizer_file": str(path),
                    "tokenizer_sha256": file_digest(path),
                }
            },
        )
    ).profile("sample")
    assert client_error(profile, tokenizer=False) is None
    assert client_error(profile) == "invalid_tokenizer"
    path.write_text("changed")
    assert client_error(profile) == "tokenizer_checksum_mismatch"
    path.unlink()
    assert client_error(profile) == "missing_tokenizer_file"


@pytest.mark.parametrize("broken", ["missing", "namespace", "partial", "unusable"])
def test_worker_with_broken_tokenizer_keeps_other_endpoints_usable(tmp_path, monkeypatch, broken):
    from types import ModuleType, SimpleNamespace

    from llm_analysis.provenance import runtime
    from llm_analysis.remote.checks import describe

    bad = ModuleType("tokenizers")
    if broken == "partial":
        bad.Tokenizer = SimpleNamespace()
    if broken == "unusable":
        bad.Tokenizer = SimpleNamespace(from_buffer=None)
    monkeypatch.setitem(sys.modules, "tokenizers", None if broken == "missing" else bad)
    path = tmp_path / "vocab.json"
    path.write_text("{}")
    install = configuration(
        tmp_path / "client",
        endpoint={
            "interface": {
                "tokenizer": "tokenizers",
                "tokenizer_file": str(path),
                "tokenizer_sha256": file_digest(path),
            }
        },
    )
    workspace = load_workspace(install)
    workspace.endpoints["other"] = (
        load_workspace(configuration(tmp_path / "untouched"))
        .profile("sample")
        .model_copy(update={"id": "other"})
    )
    runtime.cache_clear()
    sample = describe(workspace, next(iter(workspace.workers.values())), "worker", None)
    assert sample.unavailable == {"sample": "missing_tokenizers_package"}
    assert client_error(workspace.profile("sample"), tokenizer=False) is None


@pytest.mark.parametrize(
    ("package", "attribute"),
    [
        ("tomli_w", "dumps"),
        ("dockerfile_parse", "DockerfileParser"),
        ("dockerfile_parse.parser", "image_from"),
    ],
)
def test_unusable_sandbox_helpers_disable_only_selected_provider(monkeypatch, package, attribute):
    from importlib import import_module

    monkeypatch.setattr(import_module(package), attribute, None)
    with pytest.raises(Invalid, match="harbor"):
        require_adapter(load_config(EXAMPLES / "harbor-recipe.yaml", Recipe))
    require_adapter(load_config(EXAMPLES / "evalscope-recipe.yaml", Recipe))


@pytest.mark.parametrize("kind", ["word", "unknown", "bpe"])
def test_unusable_vocabulary_fails_only_the_measurement_preflight(tmp_path, kind):
    t = pytest.importorskip("tokenizers")
    model = {
        "word": t.models.WordLevel(),
        "unknown": t.models.WordLevel(vocab={"hello": 0}, unk_token="[UNK]"),
        "bpe": t.models.BPE(),
    }[kind]
    path = tmp_path / "vocab.json"
    t.Tokenizer(model).save(str(path))
    ws = load_workspace(
        configuration(
            tmp_path / "client",
            endpoint={
                "interface": {
                    "tokenizer": "tokenizers",
                    "tokenizer_file": str(path),
                    "tokenizer_sha256": file_digest(path),
                }
            },
        )
    )
    from llm_analysis.execution import simulated_usage

    engine = Scheduler(ws, tmp_path / "state", simulated_usage)
    spec = engine.prepare(load_config(EXAMPLES / "base-plan.yaml", Plan), "sample")
    assert "invalid_tokenizer" in str(spec.summary())
    assert client_error(ws.profile("sample"), tokenizer=False) is None


@pytest.mark.parametrize(
    ("method", "arg"), [("encode", "text"), ("decode", [1]), ("valid_token", 1)]
)
def test_runtime_binding_error_is_an_input_error(method, arg):
    from llm_analysis.base.corpus import Codec
    from llm_analysis.config import Interface

    class Broken:
        def __getattr__(self, _):
            raise Exception("must-not-be-recorded")

    codec = Codec(Interface(tokenizer="bytes"))
    codec.backend = Broken()
    with pytest.raises(Invalid) as exc:
        getattr(codec, method)(arg)
    assert "must-not-be-recorded" not in str(exc.value)


def test_tokenizer_disappears_after_reservation(tmp_path):
    import asyncio

    from llm_analysis.application import application
    from llm_analysis.execution import execute, simulated_usage

    t = pytest.importorskip("tokenizers")
    path = tmp_path / "vocab.json"
    t.Tokenizer(t.models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]")).save(str(path))
    ws = load_workspace(
        configuration(
            tmp_path / "client",
            endpoint={
                "interface": {
                    "tokenizer": "tokenizers",
                    "tokenizer_file": str(path),
                    "tokenizer_sha256": file_digest(path),
                }
            },
        )
    )
    service = application(ws, tmp_path / "data")
    service.engine.usage = simulated_usage
    with service.engine.ownership() as engine:
        engine.submit(load_config(EXAMPLES / "base-plan.yaml", Plan), "sample")
        work = engine.issue()
        assert work
        path.unlink()
        outcome = asyncio.run(execute(work, service.runner, native=False))
        assert outcome.result.grade_validity == "ungraded"
        assert outcome.result.category == "configuration_error"
        engine.finish(work.active, outcome)


@pytest.mark.parametrize("kind", ["disappeared", "changed"])
@pytest.mark.parametrize("sample_before_start", [True, False])
def test_remote_tokenizer_change_blocks_only_a_before_launch(tmp_path, kind, sample_before_start):
    import asyncio

    from test_remote import pair

    from llm_analysis.execution import simulated_usage
    from llm_analysis.remote.protocol import Dispatch, Request, ticket

    t = pytest.importorskip("tokenizers")
    path = tmp_path / "vocab.json"
    t.Tokenizer(t.models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]")).save(str(path))
    original = path.read_bytes()
    ws = load_workspace(
        configuration(
            tmp_path / "client",
            endpoint={
                "interface": {
                    "tokenizer": "tokenizers",
                    "tokenizer_file": str(path),
                    "tokenizer_sha256": file_digest(path),
                }
            },
        )
    )
    agent, cluster, _ = pair(ws, tmp_path)
    assert cluster.local.base is None and agent.executor.base is not None
    agent.executor.usage = simulated_usage
    agent.restore()
    engine = cluster.engine
    plan = load_config(EXAMPLES / "base-plan.yaml", Plan)
    expected = "missing_tokenizer_file" if kind == "disappeared" else "tokenizer_checksum_mismatch"

    async def verify():
        with engine.ownership():
            cluster.coordinator(preview=False)
            await cluster.refresh(agent.worker.id)
            assert not agent.usage.agent.unavailable
            engine.submit(plan, "sample")
            work = engine.issue()
            assert work and work.active.claim.remote
            previous = await asyncio.to_thread(agent.reading)
            if kind == "disappeared":
                path.unlink()
            else:
                path.write_bytes(b"x" * len(original))
            if sample_before_start:
                agent.refresh()
                assert agent.usage.agent.unavailable == {"sample": expected}
            request = Request(
                action="dispatch", launch=Dispatch.from_work(work, True), ticket=ticket(work.active)
            )
            with pytest.raises(Invalid):
                await agent.handle(request)
            assert not agent.entries and not list(agent.live.iterdir())
            assert not agent.recovering and agent.usage.connection_error is None
            assert agent.usage.agent.unavailable == {"sample": expected}
            # A monitor poll taken before dispatch cannot clear a later
            # per-endpoint diagnosis or advance the age of host data.
            agent.refresh(previous)
            assert agent.usage.agent.unavailable == {"sample": expected}
            if not sample_before_start:
                assert agent.sample_time == previous[0]
            path.write_bytes(original)
            agent.refresh()
            assert not agent.usage.agent.unavailable and not agent.recovering

    asyncio.run(verify())


def test_idle_trial_directory_does_not_activate_native_runner(tmp_path):
    ws = load_workspace(configuration(tmp_path / "client"))
    (tmp_path / ".trials").mkdir()
    execution = Execution(ws, tmp_path)
    assert execution.base and execution.native is None


def test_recover_prior_b_before_switching_to_only_a(tmp_path, request):
    import fcntl

    from test_native_execution import stage

    old = request.getfixturevalue("native")
    worker, work, *_ = old
    scratch = stage(old)
    newer = Execution(load_workspace(configuration(tmp_path / "measurement")), worker.root)
    assert newer.base and not newer.native
    with (scratch / "lease").open("xb") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        assert not newer.stopped(work.active)
    assert newer.stopped(work.active)
    outcome = newer.recover(work.active, work.job, work.native)
    assert outcome.result.score == 0 and outcome.result.grade_validity == "valid"
    assert not scratch.exists() and not newer.native


@pytest.mark.parametrize("link", [False, True])
def test_cannot_use_scheduler_environment_for_external_application(tmp_path, link):
    target = Path(sys.prefix)
    if link:
        alias = tmp_path / "link"
        alias.symlink_to(target)
        target = alias
    with pytest.raises(Invalid, match="separate"):
        host.python(target)
    spec = recipe_data()
    spec["venv"] = str(target)
    write_json(tmp_path / "cfg.json", spec)
    with pytest.raises(Invalid, match="separate"):
        initialize(
            tmp_path / "cfg.json", tmp_path / "lock.json", tmp_path / "root", Storage(), apply=True
        )
    assert not (tmp_path / "root").exists()


def test_shared_python_binary_does_not_imply_shared_environment(tmp_path):
    keys = set()
    for name in ("left", "right"):
        env = tmp_path / name
        (env / "bin").mkdir(parents=True)
        (env / "bin/python").symlink_to(sys.executable)
        (env / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
        keys.add(host.environment_key(env))
        assert host.python(env)[0] == str(env / "bin/python")
    assert len(keys) == 2


def test_different_providers_cannot_initialize_one_venv(tmp_path):
    (tmp_path / "venv").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "venv")
    text = recipe_data()
    shell = recipe_data(True)
    shell["venv"] = "alias"
    write_json(tmp_path / "a.json", text)
    write_json(tmp_path / "b.json", shell)
    write_json(
        tmp_path / "batch.json",
        {
            "entries": {
                "one": {"recipe": "a.json", "output": "first.json"},
                "two": {"recipe": "b.json", "output": "next.json"},
            }
        },
    )
    with pytest.raises(Invalid, match="separate"):
        initialize_set(tmp_path / "batch.json", tmp_path / "root", Storage(), apply=True)
    assert not (tmp_path / "root").exists()


@pytest.mark.parametrize("kind", ["manifest", "root", "cache", "registry", "unwritable"])
@pytest.mark.parametrize("apply", [True, False])
def test_set_rejects_bad_parent_before_any_writes(tmp_path, request, kind, apply, monkeypatch):
    from llm_analysis import managed

    _, _, root = request.getfixturevalue("prepared")
    trouble = tmp_path / "bad"
    if kind == "root":
        trouble = root
    elif kind == "cache":
        trouble = root / "artifacts"
    elif kind == "registry":
        trouble = root / ".llm-analysis-locks"
    trouble.parent.mkdir(parents=True, exist_ok=True)
    if kind == "unwritable":
        trouble.mkdir()
        original = managed.os.access
        monkeypatch.setattr(
            managed.os, "access", lambda p, flags: False if p == trouble else original(p, flags)
        )
    else:
        trouble.write_text("regular file")
    write_json(
        tmp_path / "batch.json",
        {
            "entries": {
                "one": {"recipe": "spec.json", "output": "first.json"},
                "two": {"recipe": "spec.json", "output": "bad/sub/next.json"},
            }
        },
    )
    with pytest.raises(Invalid, match="directory"):
        initialize_set(tmp_path / "batch.json", root, Storage(), apply=apply)
    assert not (tmp_path / "first.json").exists()
    assert not (root / ".llm-analysis-storage.json").exists()


def test_inspect_valid_lock_without_writable_destination(request, monkeypatch):
    from llm_analysis import managed

    create, *_ = request.getfixturevalue("prepared")
    create()
    access = managed.os.access
    monkeypatch.setattr(
        managed.os, "access", lambda p, flags: not flags & managed.os.W_OK and access(p, flags)
    )
    assert create(False)["ready"]


def test_qualification_rejects_an_aliased_provider_environment(tmp_path, request):
    from test_native_execution import harbor_case

    from llm_analysis.bench.models import Locked

    runner, _, original, *_ = request.getfixturevalue("native")
    runtime = runner.runtime
    bindings = runtime.workspace.prepared
    assert original.sha256 in runtime.ready
    venv = bindings["suite"][1]
    venv.mkdir(exist_ok=True)
    alias = tmp_path / "linked"
    alias.symlink_to(venv)
    application, _ = harbor_case()
    bindings["other"] = Locked.seal(application), alias
    runtime.verify()
    assert not runtime.ready
    assert set(runtime.problems) == {"suite", "other"}
    assert all("separate" in message for message in runtime.problems.values())
    del bindings["other"]
    runtime.verify()
    assert original.sha256 in runtime.ready
    assert "suite" not in runtime.problems


@pytest.mark.parametrize("kind", ["file", "read_only", "parent_read_only", "blocked_leaf"])
@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("prior", [False, True])
def test_preflight_actual_dataset_hash_directory(
    tmp_path, request, monkeypatch, kind, apply, prior
):
    from llm_analysis import managed
    from llm_analysis.artifacts import DatasetCache
    from llm_analysis.bench.models import Locked

    create, output, root = request.getfixturevalue("prepared")
    create()
    target = DatasetCache(root / Storage().datasets.store).location(
        load_config(output, Locked).manifest.dataset
    )
    target.unlink()
    if not prior:
        output.unlink()
    blocked = target.parent
    if kind == "file":
        blocked.rmdir()
        blocked.write_text("not a directory")
    elif kind == "blocked_leaf":
        target.mkdir()
    else:
        if kind == "parent_read_only":
            blocked.rmdir()
            blocked = blocked.parent
        access = managed.os.access
        monkeypatch.setattr(
            managed.os,
            "access",
            lambda p, flags: (
                False if p == blocked and flags & managed.os.W_OK else access(p, flags)
            ),
        )
    with pytest.raises(Invalid, match=r"directory|regular file"):
        create(apply)
    assert output.exists() == prior and not target.is_file()


@pytest.mark.parametrize("name", ["tokenizers", "tomli-w", "dockerfile-parse"])
def test_unreadable_optional_metadata_does_not_block_an_unrelated_job(tmp_path, monkeypatch, name):
    from llm_analysis.planning import resolve
    from llm_analysis.provenance import runtime

    path = tmp_path / (name.replace("-", "_") + "-0.1.0.dist-info")
    path.mkdir()
    (path / "METADATA").write_bytes(b"Version: \xff")
    monkeypatch.syspath_prepend(str(tmp_path))
    runtime.cache_clear()
    try:
        ws = load_workspace(EXAMPLES / "installation.yaml")
        plan = load_config(EXAMPLES / "plan.yaml", Plan)
        result = resolve(ws, plan, next(iter(ws.endpoints)))
        assert result.submitted_with.dependencies[name] == "unknown"
    finally:
        runtime.cache_clear()
