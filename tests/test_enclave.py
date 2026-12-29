"""Host-side vision labels and the native verifier's multi-step grading protocol."""

import base64
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_initialization import recipe_data

from llm_analysis.base.workloads import swatch
from llm_analysis.bench import enclave, evalscope, network, ownership, probe, science, verdict
from llm_analysis.bench.attribution import SingleTurn
from llm_analysis.bench.guard import Guard
from llm_analysis.bench.models import Recipe, Unit
from llm_analysis.config import Component, Limits, Requirements
from llm_analysis.files import Invalid, digest, read_json, write_json
from llm_analysis.protocols import Task


def test_measurement_ground_truth_and_primary_metric():
    assert probe.native_target("") is None
    assert probe.native_target(["A", "B"]) == ["A", "B"]
    assert probe.native_target("A") == ["A"]
    assert verdict.item_metric("measure_bench", "accuracy", {"acc": 0}) == "acc"
    assert verdict.item_metric("other", "accuracy", {"acc": 0}) == "accuracy"
    with pytest.raises(Invalid):
        verdict.item_metric("measure_bench", "accuracy", {"acc": 0, "accuracy": 1})


def test_real_world_and_clock_ground_truth(monkeypatch):
    monkeypatch.setattr(probe, "decode_media", lambda data: data.startswith(b"\x89PNG"))
    probe.check_instrument(
        {"evaluator": "interval_matching", "evaluator_kwargs": '{"interval":[1,1.2],"units":["A"]}'}
    )
    probe.check_instrument(
        {
            "evaluator": "multi_interval_matching",
            "evaluator_kwargs": '{"intervals":[["01:05","01:06"],["13:05","13:06"]],"units":[[],[]]}',
        }
    )
    probe.check_media("mmmu_pro", {"input": [{"content": [{"type": "image", "image": swatch(0)}]}]})


@pytest.mark.parametrize("value", [None, [0], [], ["only", "ranges"], ["a", 3], [False, 1]])
def test_broken_ground_truth_cannot_be_scored_zero(value):
    with pytest.raises(ValueError):
        probe.check_instrument(
            {"evaluator": "interval_matching", "evaluator_kwargs": json.dumps({"interval": value})}
        )


@pytest.mark.parametrize("image", ["", "https://example.invalid/s.png", "data:image/png;base64,~~"])
def test_missing_or_unpinned_vision_input(image):
    with pytest.raises(ValueError):
        probe.check_media(
            "mmmu_pro",
            {"input": [{"content": [{"type": "image", "image": image}] if image else []}]},
        )


def metadata(step):
    return {
        "problem_id": "1",
        "sub_steps": [{"step_number": x, "test_cases": ["assert target"]} for x in step],
    }


LIMIT = {"network_enabled": False, "remove_on_exit": False, "memory_limit": "4g", "cpu_limit": 2.0}
IMAGE = "sha256:" + "d" * 64
ENVIRONMENTS = ["2024", "2025"]


def test_native_sandbox_settings():
    data = recipe_data()
    data["evalscope"]["dataset"] = "scicode_verified"
    recipe = Recipe.model_validate(data)
    assert recipe.uses_docker
    assert evalscope.options(recipe)["sandbox"] == enclave.options()
    assert enclave.limits({**LIMIT, "network": "bridge"}) == Limits(cpu_vcpu=2, memory_mib=4096)
    assert ownership.cpu_limit({"CpuQuota": 200000, "CpuPeriod": 100000}) == 2
    assert ownership.cpu_limit({"NanoCpus": 2000000000}) == 2


@pytest.mark.parametrize(
    "setting",
    [
        {"memory_limit": "2b"},
        {"memory_limit": None},
        {"cpu_limit": False},
        {"network_enabled": True},
        {"remove_on_exit": True},
        {"ports": [80]},
        {"env_vars": {"a": "b"}},
        {"entrypoint": "sh"},
    ],
)
def test_unqualified_enclave(setting):
    with pytest.raises(Invalid):
        enclave.limits({**LIMIT, **setting})


@pytest.fixture
def unit():
    requirements = Requirements(
        phases={
            "verifier": [Component(id="verifier", kind="sandbox", maximum=enclave.limits(LIMIT))]
        }
    )
    return Unit(
        task=Task(id="1", checksum="a" * 64, requirements=requirements),
        samples={"default": ["0"]},
        images={"verifier/main": "verified"},
        native={
            "problems": ["1"],
            "identities": {"default": ["b" * 64]},
            "sandbox": {
                "skipped": ["1.2"],
                "environments": ENVIRONMENTS,
                "per_environment_seconds": 1800,
            },
        },
        network={"runner": {"mode": "offline"}, "verifier": {"mode": "offline"}},
    )


def make_guard(tmp_path, unit):
    m = SimpleNamespace(
        recipe=SimpleNamespace(evalscope=True, verifier_repository=None),
        images={"verified": SimpleNamespace(alias="sample:v1", id=IMAGE)},
    )
    return Guard("a" * 64, tmp_path, tmp_path / "native", m, unit)


def create(**extra):
    return {
        "Image": "sample:v1",
        "HostConfig": {
            "NetworkMode": "none",
            "CpuQuota": 200000,
            "CpuPeriod": 100000,
            "Memory": 4096 << 20,
            **extra,
        },
    }


def test_only_one_isolated_verifier(tmp_path, unit):
    guard = make_guard(tmp_path, unit)
    settings = create()
    assert guard.create(settings) == "verifier/main"
    assert settings["Image"] == IMAGE
    assert settings["HostConfig"]["CgroupParent"] == "benchmarks.slice"
    assert network.complete(unit, guard.network_bindings, [])
    assert not network.complete(unit, [], [])
    with pytest.raises(Invalid):
        guard.create(create())


@pytest.mark.parametrize(
    "change",
    [
        {"NetworkMode": "bridge"},
        {"Memory": 0},
        {"CpuQuota": 300000},
        {"NanoCpus": 2000000000},
        {"PortBindings": {"80/tcp": []}},
        {"AutoRemove": True},
    ],
)
def test_external_verifier_mount_and_quota_drift(tmp_path, unit, change):
    with pytest.raises(Invalid):
        make_guard(tmp_path, unit).create(create(**change))


def step_grade(results, seconds=1.2):
    passed = any(results.values())
    lines = "".join(
        f"SCV_ENV {k} {'PASS' if v else 'FAIL'} {seconds}s\n" for k, v in results.items()
    )
    if not passed:
        lines += "--- last environment output (2025):\nSCV_ENV 2024 PASS 1.0s"
    return {
        "execution_result": {
            "output": lines,
            "status": "success" if passed else "error",
            "tool_name": "python_executor",
        },
        "per_env": results,
        "grading_seconds": dict.fromkeys(results, seconds),
        "grading_seconds_total": round(seconds * len(results), 1),
        "timed_out_envs": list(results) if seconds >= 1800 else [],
        "timed_out": not passed and seconds >= 1800,
    }


@pytest.mark.parametrize(
    "results", [{"2024": True}, {"2024": False, "2025": True}, {"2024": False, "2025": False}]
)
def test_native_grading_short_circuits_only_on_a_pass(results):
    assert science.verified_step(step_grade(results), ENVIRONMENTS, 1800) == any(results.values())


@pytest.mark.parametrize(
    "results", [{}, {"2024": False}, {"2025": True}, {"2024": True, "2025": False}]
)
def test_missing_environment_is_not_a_valid_failure(results):
    with pytest.raises(Invalid):
        science.verified_step(step_grade(results), ENVIRONMENTS, 1800)


def test_native_clock_in_grading_evidence():
    meta = step_grade(dict.fromkeys(ENVIRONMENTS, False), 1800.1)
    assert not science.verified_step(meta, ENVIRONMENTS, 1800)
    meta["timed_out_envs"] = []
    with pytest.raises(Invalid):
        science.verified_step(meta, ENVIRONMENTS, 1800)


def journal(root, i, prompt, response):
    write_json(
        root / "requests" / f"{i:06}.json",
        {
            "call": i,
            "parameters": {"messages": [prompt]},
            "response": [{"choices": [{"message": response}]}],
            "status": 200,
            "termination": "stop",
            "window": {"formatted_tokens": 20, "allowance": 80},
            "input_tokens": 20,
            "output_tokens": 5,
        },
    )


def prediction(history, meta):
    return {
        "model": "llm-analysis",
        "index": 0,
        "messages": history,
        "metadata": meta,
        "model_output": {"choices": [{"message": history[-1]}]},
    }


def launch(root: Path, meta: dict, **keys):
    proof = {"id": "0", "identity": "b" * 64, "metadata": digest(meta), **keys}
    write_json(root / "launch.json", {"binding": {"samples": {"default": [proof]}}})


@pytest.mark.parametrize("corrupted", ["sample", "prediction", None])
def test_measurebench_changed_annotation(tmp_path, unit, corrupted):
    data = {"evaluator_kwargs": '{"interval":[1,2]}'}
    prompt = {"role": "user", "content": "read the gauge"}
    response = {"role": "assistant", "content": "Answer: 2 V"}
    journal(tmp_path, 1, prompt, response)
    launch(tmp_path, data, request=digest([prompt]), review=digest([[prompt], None]))
    history = [prompt, response]
    pred = prediction(history, copy.deepcopy(data))
    row = {
        "index": 0,
        "messages": history,
        "target": None,
        "sample_score": {"sample_metadata": data, "score": {"prediction": response["content"]}},
    }
    if corrupted == "sample":
        data.clear()
    if corrupted == "prediction":
        pred["metadata"].clear()
    verify = SingleTurn(tmp_path, unit).verify
    if corrupted:
        with pytest.raises(Invalid):
            verify("default", 0, "b" * 64, row, pred)
    else:
        assert verify("default", 0, "b" * 64, row, pred) == 1


@pytest.fixture
def graded(tmp_path, unit):
    meta = metadata(["1.1", "1.2", "1.3"])
    history = []
    for i in [1, 2, 3]:
        prompt = {"role": "user", "content": f"prompt {i}"}
        response = {"role": "assistant", "content": f"code {i}"}
        history.extend([prompt, response])
        if i != 2:
            journal(tmp_path, 1 if i == 1 else 2, prompt, response)
    launch(tmp_path, meta)
    replay = tmp_path / "results" / "attribution" / (digest(["default", "0"]) + ".json")
    write_json(
        replay,
        {
            "metadata": digest(meta),
            "history": digest([[m["role"], m["content"]] for m in history]),
            "scored_steps": [0, 2],
            "wrapper": digest("_src = base64.b64decode('PAYLOAD').decode()"),
        },
    )
    native = {
        "prediction": "code 3",
        "metadata": {
            "1.1": step_grade({"2024": True}),
            "1.3": step_grade(dict.fromkeys(ENVIRONMENTS, False)),
        },
        "value": {"main_problem": 0.0, "1.1": 1.0, "1.3": 0.0},
        "status": "success",
    }
    row = {
        "index": 0,
        "messages": history,
        "target": None,
        "sample_score": {"sample_id": 0, "sample_metadata": meta, "score": native},
    }
    for i, step in enumerate(native["metadata"]):
        payload = base64.b64encode(
            f"targets = process_hdf5_to_tuple('{step}', 1)".encode()
        ).decode()
        code = f"_src = base64.b64decode('{payload}').decode()"
        native["metadata"][step]["executed_code"] = code
        script = {"name": f"file{i}.py", "sha256": hashlib.sha256(code.encode()).hexdigest()}
        for j, event in enumerate(
            [
                {"path": "/archive", "script": script, "status": 200},
                {"path": "/exec", "scripts": [script["name"]], "exec_id": str(i), "status": 201},
                {"path": f"/exec/{i}/start", "status": 101},
            ]
        ):
            write_json(
                tmp_path / "docker" / f"{i * 3 + j:06}.json", {"role": "verifier/main", **event}
            )
    return row, prediction(history, meta), replay


def metrics():
    return [
        {
            "identity": {"name": key + "_pass_rate", "aggregation": "identity", "dimensions": {}},
            "num": n,
            "score": grade,
        }
        for key, n, grade in [("main_problem", 1, 0), ("subproblem", 2, 0.5)]
    ]


def test_verified_cumulative_steps_and_distinct_denominators(tmp_path, unit, graded):
    row, pred, _ = graded
    importer = science.Science(tmp_path, unit)
    assert importer.verify("default", 0, "b" * 64, row, pred) == [1, 2]
    items = [{"metrics": row["sample_score"]["score"]["value"], "score": 0.0}]
    assert importer.summary(metrics(), items) == {"subproblems": 2, "subproblem_pass_rate": 0.5}
    for key, value in [("score", 0.0), ("num", 1), ("num_correct", 2)]:
        wrong = metrics()
        wrong[1][key] = value
        with pytest.raises(Invalid):
            importer.summary(wrong, items)


@pytest.mark.parametrize(
    "case", ["prompt", "answer", "target", "score", "step", "missing", "extra", "review", "wire"]
)
def test_step_recovery_cannot_invent_a_grade(tmp_path, unit, graded, case):
    row, pred, proof = graded
    if case == "prompt":
        row["messages"][0]["content"] = "changed"
    if case == "answer":
        row["messages"][3]["content"] = "changed"
    if case == "target":
        row["target"] = ["different"]
    if case == "score":
        row["sample_score"]["score"]["value"]["main_problem"] = 1
    if case == "step":
        row["sample_score"]["score"]["value"].pop("1.1")
    if case == "missing":
        proof.unlink()
    if case == "extra":
        write_json(proof, {**read_json(proof), "scored_steps": [0, 1, 2]})
    if case == "review":
        row["sample_score"]["sample_metadata"]["problem_id"] = "wrong"
    if case == "wire":
        (tmp_path / "requests/000001.json").unlink()
    with pytest.raises(Invalid):
        science.Science(tmp_path, unit).verify("default", 0, "b" * 64, row, pred)


@pytest.mark.parametrize(
    "value", [[2, 1], ["12:00", "11:59"], ["01:06:59", "01:06:58"], ["01:60", "02:00"]]
)
def test_bad_intervals(value):
    with pytest.raises(ValueError):
        probe.check_instrument(
            {"evaluator": "interval_matching", "evaluator_kwargs": json.dumps({"interval": value})}
        )


def test_each_expected_image_and_source_id_required(monkeypatch):
    def decode(data):
        if not data.startswith(b"\x89PNG"):
            raise ValueError("invalid test image")

    monkeypatch.setattr(probe, "decode_media", decode)
    data = {
        "metadata": {"id": "q"},
        "choices": ["ok", "bad"],
        "target": "A",
        "input": [{"content": [{"type": "image", "image": swatch(0)}]}],
    }
    for expected in [2, 0]:
        with pytest.raises(ValueError):
            probe.match_media("mmmu_pro", "math", data, {("math", "q"): expected})
    seen = {("math", "q"): 1}
    probe.match_media("mmmu_pro", "math", data, seen)
    assert not seen
    with pytest.raises(ValueError):
        probe.match_media("mmmu_pro", "math", data, seen)
    data["input"][0]["content"][0]["image"] = "data:image/png;base64,QQ=="
    with pytest.raises(ValueError):
        probe.match_media("mmmu_pro", "math", data, {("math", "q"): 1})


def test_raw_vision_inventory_includes_choice_placeholders(monkeypatch):
    import re
    from contextlib import nullcontext

    rows = [
        {
            "subject": "math",
            "id": "a",
            "question": "<image 1>",
            "options": "['<image_2>','<image 1>']",
        },
        {"subject": "history", "id": "b", "question": "unselected", "options": "[]"},
    ]
    dataset = SimpleNamespace(select_columns=lambda columns: rows)
    api = SimpleNamespace(
        DatasetHub=lambda **kw: SimpleNamespace(load=lambda **kw: nullcontext(dataset)),
        MEDIA_PLACEHOLDER_PATTERN=re.compile(r"<(image)[_ ](\d+)>"),
    )
    monkeypatch.setattr(probe, "importlib", SimpleNamespace(import_module=lambda name: api))
    bench = SimpleNamespace(
        dataset_id="data",
        dataset_hub="local",
        dataset_revision=None,
        subset_list=["math"],
        dataset_format="standard",
        default_subset="default",
        eval_split="test",
    )
    assert probe.raw_media("mmmu_pro", bench) == {("math", "a"): 3}
    bench.dataset_format = "vision"
    assert probe.raw_media("mmmu_pro", bench) == {("math", "a"): 1}
    rows.append(rows[0])
    with pytest.raises(ValueError):
        probe.raw_media("mmmu_pro", bench)


def test_native_instrument_metrics_agree():
    data = {"evaluator_kwargs": '{"units":["V"]}'}
    values = {"acc": 0, "number_acc": 1, "unit_acc": 0}
    assert verdict.item_score("measure_bench", "accuracy", values, data) == 0
    for extra in [{"number_acc": 0.4}, {"acc": 1}, {"unit_acc": 1}, {"unit_acc": True}]:
        with pytest.raises(Invalid):
            verdict.item_score("measure_bench", "accuracy", {**values, **extra}, data)
    del values["unit_acc"]
    with pytest.raises(KeyError):
        verdict.item_score("measure_bench", "accuracy", values, data)
    data = {"evaluator_kwargs": "{}"}
    values["acc"] = 1
    assert verdict.item_score("measure_bench", "accuracy", values, data) == 1
    counts = [
        {"identity": {"name": k, "aggregation": "mean", "dimensions": {}}, "score": 1, "num": 1}
        for k in ("accuracy", "number_acc")
    ]
    verdict.secondary_metrics("measure_bench", counts, [{"metrics": values}])
    counts[-1]["score"] = 0.7
    with pytest.raises(Invalid):
        verdict.secondary_metrics("measure_bench", counts, [{"metrics": values}])


@pytest.mark.parametrize(
    "case",
    [
        "changed code",
        "wrong verifier",
        "missing start",
        "wrong id",
        "changed response",
        "invalid status",
        "execution order",
    ],
)
def test_science_requires_actual_grading_script(tmp_path, unit, graded, case):
    row, pred, _ = graded
    root = tmp_path / "docker"
    events = sorted(root.glob("*.json"))

    def edit(i, values):
        write_json(events[i], {**read_json(events[i]), **values})

    if case == "wrong verifier":
        edit(1, {"role": "agent/main"})
    if case == "changed code":
        row["sample_score"]["score"]["metadata"]["1.1"]["executed_code"] = "other"
    if case == "missing start":
        events[2].unlink()
    if case == "wrong id":
        unit.task.id = "2"
    if case == "changed response":
        row["sample_score"]["score"]["prediction"] = "other"
    if case == "invalid status":
        edit(2, {"status": 500})
    if case == "execution order":
        events[2].rename(root / "000006.json")
    with pytest.raises(Invalid):
        science.Science(tmp_path, unit).verify("default", 0, "b" * 64, row, pred)


@pytest.mark.parametrize("ids", [[], ["1", "1"], ["1", 2], ["1", ""], ["2", "../unknown"], "3"])
def test_science_selection_cannot_skip_invalid_elements(ids):
    from pydantic import ValidationError

    config = recipe_data()
    config["changes"] = {"selection": "test IDs"}
    config["evalscope"] = {
        "dataset": "scicode_verified",
        "dataset_args": {"extra_params": {"problem_ids": ids}},
    }
    with pytest.raises(ValidationError):
        Recipe.model_validate(config)


def test_partial_problem_selection_is_rejected(monkeypatch, tmp_path):
    data = recipe_data()
    data["changes"] = {"selection": "test IDs"}
    data["evalscope"] = {
        "dataset": "scicode_verified",
        "dataset_args": {"extra_params": {"problem_ids": ["1", "missing"]}},
    }
    cfg = Recipe.model_validate(data)

    def reply(_v, cwd, command, filename):
        return {
            "settings": {**read_json(cwd / filename), "repeats": 1},
            "samples": {"default": ["0"]},
            "identities": {"default": ["a" * 64]},
            "definition": {"evaluation_version": "test"},
            "problems": ["1"],
        }

    monkeypatch.setattr(evalscope, "probe", reply)
    with pytest.raises(Invalid, match="problem selection"):
        evalscope.inventory(cfg, tmp_path, tmp_path)


def test_new_sandbox_cannot_accept_a_cached_or_retagged_build(monkeypatch):
    from llm_analysis.files import IntegrityError

    spec = {"context_hash": "c" * 64, "name_prefix": "verified-grader"}
    output = {
        "tag": "verified-grader:" + "c" * 24,
        "reused": True,
        "context_hash": spec["context_hash"],
    }
    entries = {output["tag"]: {"Os": "linux", "Architecture": "amd64", "Id": IMAGE}}
    monkeypatch.setattr(enclave.images, "inspect", entries.get)

    def tag(args):
        assert args[0] == "tag" and args[1] == IMAGE
        entries[args[2]] = entries[output["tag"]]

    monkeypatch.setattr(enclave.images, "docker", tag)

    def certify(**kw):
        return enclave.certify(spec, {**output, **kw}, [IMAGE], "tree", "linux/amd64")

    with pytest.raises(Invalid, match="verified build"):
        certify()
    with pytest.raises(IntegrityError):
        certify(tag="foreign:tag")
    with pytest.raises(IntegrityError):
        certify(tag="verified-grader:other")
    with pytest.raises(IntegrityError):
        certify(context_hash="a" * 64)
    _, _, key = certify(reused=False)
    assert key == certify()[2]
    entries[output["tag"]] = {**entries[output["tag"]], "Id": "sha256:" + "e" * 64}
    with pytest.raises(Invalid, match="verified build"):
        certify()


@pytest.mark.parametrize(
    "targets", [([], ""), (["a", "b"], "Z"), (["a", "b"], ["A", "B"]), (["a", ""], "A")]
)
def test_ungradable_mmmu(targets, monkeypatch):
    monkeypatch.setattr(probe, "check_media", lambda *a: 1)
    with pytest.raises(ValueError):
        probe.match_media(
            "mmmu_pro",
            "math",
            {"metadata": {"id": "1"}, "choices": targets[0], "target": targets[1]},
            {("math", "1"): 1},
        )


@pytest.mark.parametrize("units", [[], [[], []]])
def test_unitless_reading_rejects_spurious_unit_score(units):
    with pytest.raises(Invalid):
        verdict.item_score(
            "measure_bench",
            "accuracy",
            {"acc": 0, "number_acc": 1, "unit_acc": 0},
            {"evaluator_kwargs": json.dumps({"units": units})},
        )


@pytest.mark.parametrize("units", [[""], [" "], [["A"], [""]]])
def test_units_are_not_blank(units):
    with pytest.raises(ValueError):
        probe.check_instrument(
            {
                "evaluator": "multi_interval_matching",
                "evaluator_kwargs": json.dumps({"units": units, "intervals": [[1, 2], [5, 6]]}),
            }
        )


@pytest.mark.parametrize(
    "option",
    [
        {"system_prompt": "x"},
        {"prompt_template": "x"},
        {"extra_params": {"provide_background": "false"}},
    ],
)
def test_native_science_flags_are_effective(option):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Recipe.model_validate(
            {
                **recipe_data(),
                "changes": {"selection": "test"},
                "evalscope": {"dataset": "scicode_verified", "dataset_args": option},
            }
        )


@pytest.mark.parametrize("corrupt", ["empty", "repeated", "test", "all_skipped"])
def test_science_steps_require_valid_coverage(corrupt):
    row = metadata(["1.1", "1.2"])
    steps = row["sub_steps"]
    skipped = []
    probe.check_steps(row, skipped)
    if corrupt == "empty":
        steps.clear()
    if corrupt == "repeated":
        steps[1]["step_number"] = "1.1"
    if corrupt == "test":
        steps[1]["test_cases"] = []
    if corrupt == "all_skipped":
        skipped = ["1.1", "1.2"]
    with pytest.raises(ValueError):
        probe.check_steps(row, skipped)


@pytest.mark.parametrize("wrong", ["execution", "swap", "total", "order", "wrapper"])
def test_step_binding_requires_correct_test_data(tmp_path, unit, graded, wrong):
    row, pred, proof = graded
    native = row["sample_score"]["score"]["metadata"]
    paths = sorted((tmp_path / "docker").glob("*.json"))
    if wrong == "swap":
        saved = [native[s]["executed_code"] for s in ("1.3", "1.1")]
        for step, program, path in zip(("1.1", "1.3"), saved, (paths[0], paths[3]), strict=True):
            native[step]["executed_code"] = program
            item = read_json(path)
            item["script"]["sha256"] = hashlib.sha256(program.encode()).hexdigest()
            write_json(path, item)
    if wrong == "execution":
        write_json(paths[4], {**read_json(paths[4]), "exec_id": "0"})
        write_json(paths[5], read_json(paths[2]))
    if wrong == "wrapper":
        write_json(proof, {**read_json(proof), "wrapper": digest("other")})
    if wrong == "total":
        native["1.1"]["grading_seconds_total"] = 10
    if wrong == "order":
        write_json(paths[-1], read_json(paths[2]))
    with pytest.raises(Invalid):
        science.Science(tmp_path, unit).verify("default", 0, "b" * 64, row, pred)
