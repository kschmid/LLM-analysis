import json

import jsonschema
import pytest
import yaml
from conftest import EP, EXAMPLES
from pydantic import ValidationError

from llm_analysis.config import EndpointProfile, Plan, PublishedLimit, Storage
from llm_analysis.files import Invalid, digest, load_config, read_config
from llm_analysis.installation import SCHEMAS, load_workspace
from llm_analysis.planning import resolve, validate_resume
from llm_analysis.protocols import Result

INPUTS = {
    "installation": "installation",
    "capacity-review": "capacity-review",
    "harbor-recipe": "recipe",
    "mirror-recipe": "recipe",
    "prepared-plan": "plan",
    "prepared-endpoint": "endpoint",
    "prepared-worker": "inventory",
    "evalscope-recipe": "recipe",
    "scicode-recipe": "recipe",
    "loca-recipe": "recipe",
    "measurebench-recipe": "recipe",
    "workers": "inventory",
    "hosted": "endpoint",
    "minimal-endpoint": "endpoint",
    "plan": "plan",
    "single-task": "plan",
    "measurements": "plan",
    "fixtures": "fixtures",
    "environments": "environments",
    "storage": "storage",
    "resources": "resources",
    "recovery": "recovery",
    "benchmark": "benchmark",
    "text-benchmark": "benchmark",
    "timed-benchmark": "benchmark",
    "timed-plan": "plan",
    "benchmark-analysis": "benchmark-analysis",
    **{f"policies/{p.stem}": "policy" for p in (EXAMPLES / "policies").glob("*.yaml")},
}


@pytest.mark.parametrize("filename,kind", INPUTS.items())
def test_example_schemas(filename, kind):
    path = EXAMPLES / f"{filename}.yaml"
    model = SCHEMAS[kind]
    schema = model.model_json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(read_config(path), schema)
    load_config(path, model)


@pytest.mark.parametrize(
    "raw",
    [
        "a: 1\na: 2",
        "a: {b: 1, b: 2}",
        "a: &x [1]\nb: *x",
        "a: .inf",
        "a: !!python/object/apply:os.system ['false']",
        "[]",
        "a: .nan",
        "date: 2026-02-02",
        "5: foo",
        "bad: [x",
        "a: {nested: 1, nested: 2}",
    ],
)
def test_bad_yaml(tmp_path, raw):
    f = tmp_path / "input.yaml"
    f.write_text(raw)
    with pytest.raises(Invalid):
        read_config(f)


@pytest.mark.parametrize("raw", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', "null"])
def test_bad_json(tmp_path, raw):
    f = tmp_path / "input.json"
    f.write_text(raw)
    with pytest.raises(Invalid):
        read_config(f)


def test_secrets_and_routing(tmp_path, workspace, single):
    ep = workspace.endpoints[EP]
    before = resolve(workspace, single, EP)
    ep.endpoint.credential_env = None
    private = ep.model_dump()
    private["endpoint"].update(api_key="private-value", base_url="https://other.invalid:777/v1")
    changed = EndpointProfile.model_validate(private)
    workspace.endpoints[EP] = changed
    assert "private-value" not in repr(changed)
    assert "private-value" not in changed.model_dump_json()
    assert "private-value" not in resolve(workspace, single, EP).model_dump_json()
    assert "other.invalid" not in resolve(workspace, single, EP).model_dump_json()
    validate_resume(workspace, before)
    private["endpoint"]["credential_env"] = "DUP"
    f = tmp_path / "bad.yaml"
    f.write_text(yaml.safe_dump(private))
    with pytest.raises(Invalid) as err:
        load_config(f, EndpointProfile)
    assert "private-value" not in str(err.value)


@pytest.mark.parametrize(
    "url",
    [
        "http://user:pass@a",
        "file:///local",
        "https://a/?key=x",
        "https://a/#token",
        "http://host:99999",
        "http://",
        "bad",
    ],
)
def test_invalid_urls(workspace, url):
    data = workspace.endpoints[EP].model_dump()
    data["endpoint"]["base_url"] = url
    with pytest.raises(ValidationError):
        EndpointProfile.model_validate(data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 2),
        ("schema_version", True),
        ("benchmarks", []),
        ("benchmarks", [{"name": "x", "parallelism": True}]),
        ("benchmarks", [{"name": "x", "repetitions": 0}]),
        ("benchmarks", [{"name": "x", "tasks": ["two", "two"]}]),
        ("benchmarks", [{"name": "x", "tasks": []}]),
        ("benchmarks", [{"name": "x", "max_tokens": 2}]),
        ("endpoints", ["x", "y"]),
        ("measurements", [{"name": "x"}]),
    ],
)
def test_invalid_plan(single, field, value):
    with pytest.raises(ValidationError):
        Plan.model_validate({**single.model_dump(), field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("archive", "../../x"),
        ("catalog", "/tmp/r.csv"),
        ("archive", "."),
        ("scheduler_state", "archive/state"),
        ("catalog", "analysis"),
    ],
)
def test_storage_disjoint(field, value):
    with pytest.raises(ValidationError):
        Storage.model_validate({field: value})


def test_resolution(workspace, mixed):
    spec = resolve(workspace, mixed, EP)
    assert len(spec.jobs) == 12
    assert len({j.observation for j in spec.jobs}) == 12
    assert {j.task for j in spec.jobs[:4]} == {
        "example-isolated-grading",
        "example-public-environment",
    }
    assert spec.jobs[0].requirements.worker.arch == "x86_64"
    assert spec.jobs[-1].repetition == 4
    assert spec.jobs[-1].generation.reasoning_effort == "medium"
    assert spec.jobs[-1].generation.published_token_limits == []
    assert spec.execution_signature() == resolve(workspace, mixed, EP).execution_signature()
    assert digest(spec.model_dump()) != digest(resolve(workspace, mixed, EP).model_dump())


def test_overlapping_unknown_or_missing_inputs(workspace, single):
    single.benchmarks *= 2
    with pytest.raises(Invalid, match="Overlapping"):
        resolve(workspace, single, EP)
    single.benchmarks = single.benchmarks[:1]
    single.benchmarks[0].tasks = ["unknown"]
    with pytest.raises(Invalid, match="Unknown task"):
        resolve(workspace, single, EP)
    single.benchmarks[0].name = "missing"
    with pytest.raises(Invalid, match="Unknown benchmark"):
        resolve(workspace, single, EP)
    with pytest.raises(Invalid, match="Unknown endpoint"):
        resolve(workspace, single, "other")


def test_declared_effort_and_cap(workspace, single):
    bm = workspace.definitions["example-text"]
    bm.generation.published_token_limits = [
        PublishedLimit(scope="per_response", tokens=333, source="https://rules.example.invalid")
    ]
    bm.required_repetitions = 2
    single.benchmarks[0].reasoning_effort = "high"
    jobs = resolve(workspace, single, EP, effort="low").jobs
    assert len(jobs) == 2 and jobs[0].generation.reasoning_effort == "low"
    assert jobs[1].generation.published_token_limits[0].tokens == 333
    assert jobs[0].identity != resolve(workspace, single, EP).jobs[0].identity
    single.benchmarks[0].repetitions = 1
    with pytest.raises(Invalid, match="requires 2"):
        resolve(workspace, single, EP)
    with pytest.raises(ValidationError):
        PublishedLimit(scope="per_response", tokens=500, source="just-an-example")


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_revision", "other"),
        ("engine", "other"),
        ("engine_version", "1.7"),
        ("hardware", "other"),
        ("quantization", "other"),
        ("serving_settings", {"kv_cache": "other"}),
    ],
)
def test_identity_change(workspace, single, field, value):
    before = resolve(workspace, single, EP)
    setattr(workspace.profile(EP).deployment, field, value)
    after = resolve(workspace, single, EP)
    assert before.jobs[0].identity != after.jobs[0].identity
    assert before.jobs[0].calibration_key == after.jobs[0].calibration_key
    with pytest.raises(Invalid):
        validate_resume(workspace, before)


def test_identity_example(workspace, single):
    cases = read_config(EXAMPLES / "identity.yaml")
    ids = []
    for case in [{"changes": {}, "reuse": True}, *cases["cases"]]:
        base = {**cases["baseline"], **case["changes"]}
        profile = workspace.profile(EP)
        profile.endpoint.base_url = base.pop("location")
        profile.endpoint.model = base.pop("model")
        profile.deployment = profile.deployment.model_copy(update=base)
        ids.append(resolve(workspace, single, EP).jobs[0].identity)
        assert (ids[0] == ids[-1]) == case["reuse"]


def test_unknown_version_or_conflicting_declaration(tmp_path):
    def manifest(name):
        return str(EXAMPLES / f"{name}.yaml")

    data = read_config(EXAMPLES / "installation.yaml")
    data.update(
        inventory=manifest("workers"),
        endpoints=[manifest("hosted")] * 2,
        fixtures=manifest("fixtures"),
        definitions=[manifest("text-benchmark"), manifest("benchmark")],
    )
    f = tmp_path / "invalid.json"
    f.write_text(json.dumps(data))
    with pytest.raises(Invalid, match="Duplicate"):
        load_workspace(f)


def test_result_validity():
    assert Result(grade_validity="valid", score=0).score == 0
    for row in [
        {"grade_validity": "ungraded", "score": 0, "category": "unknown"},
        {"grade_validity": "valid", "category": "endpoint_unavailable", "score": 0},
        {"grade_validity": "valid", "score": 0, "retryable": True},
        {"grade_validity": "valid", "score": float("inf")},
        {"grade_validity": "ungraded", "category": "published_limit", "retryable": True},
    ]:
        with pytest.raises(ValidationError):
            Result.model_validate(row)


def test_all_exported_schemas():
    from llm_analysis.cli import CONTRACTS

    for model in CONTRACTS.values():
        jsonschema.Draft202012Validator.check_schema(model.model_json_schema())
    for plan in [
        {},
        {"benchmarks": [{"name": "a"}], "measurements": [{"name": "b"}]},
        {"benchmarks": [{"name": "a", "tasks": ["same", "same"]}]},
    ]:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(plan, Plan.model_json_schema())
    data = read_config(EXAMPLES / "hosted.yaml")
    data["endpoint"]["api_key"] = "private"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(data, EndpointProfile.model_json_schema())


def test_one_benchmark_host_can_use_multiple_inference_endpoints():
    from llm_analysis.cli import parser
    from llm_analysis.config import Inventory
    from llm_analysis.installation import Installation

    setup = read_config(EXAMPLES / "installation.yaml")
    assert len(Installation.model_validate(setup).endpoints) == 2
    with pytest.raises(ValidationError):
        Installation.model_validate(
            {**setup, "remotes": {"elsewhere": {"host": "other", "root": "/tmp"}}}
        )
    inventory = read_config(EXAMPLES / "workers.yaml")
    inventory["workers"].append({**inventory["workers"][0], "id": "second"})
    with pytest.raises(ValidationError):
        Inventory.model_validate(inventory)
    for cmd in (
        ["serve-worker"],
        ["worker-channel"],
        ["worker-storage"],
        ["storage", "--worker", "other"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser().parse_args(cmd)
        assert exc.value.code == 2
