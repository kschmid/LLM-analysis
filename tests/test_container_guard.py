"""Resource policy and ownership control at the actual Docker boundary."""

from pathlib import Path

import pytest
from test_native_execution import harbor_case

from llm_analysis.bench import ownership
from llm_analysis.bench.guard import Guard, split
from llm_analysis.files import IntegrityError, Invalid, canonical, loads

OWNER = "0" * 64
ID = "1" * 64


@pytest.fixture
def guard(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "llm_analysis.bench.network.object_info",
        lambda *a: {
            "Id": "net",
            "Driver": "bridge",
            "Labels": {"com.docker.compose.project": "case"},
        },
    )
    m, u = harbor_case()
    return Guard(OWNER, tmp_path, tmp_path / "native", m, u)


def creation(**updates):
    return {
        "Image": "verified:hello",
        "Labels": {"com.docker.compose.service": "main", "com.docker.compose.project": "case"},
        "HostConfig": {
            "Memory": 128 << 20,
            "NanoCpus": 10**9,
            "NetworkMode": "case_default",
            **updates,
        },
    }


def test_only_bound_image_and_exact_resource_limits(guard):
    data, role = guard.authorize("POST", "/containers/create", canonical(creation()))
    item = loads(data)
    assert item["Image"] == "sha256:" + "c" * 64
    assert role == "agent/main" and item["Labels"][ownership.OWNER] == OWNER
    assert item["HostConfig"] == {
        "CgroupParent": "benchmarks.slice",
        "NetworkMode": "case_default",
        "Memory": 128 << 20,
        "NanoCpus": 10**9,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"CgroupParent": "unrelated.slice"},
        {"Memory": 256 << 20},
        {"NanoCpus": 2000000000},
        {"Privileged": True},
        {"AutoRemove": True},
        {"Binds": ["/var/run/docker.sock:/tmp/docker"]},
        {"VolumesFrom": ["other"]},
        {"NetworkMode": "host"},
        {"Devices": ["worker"]},
        {"IpcMode": "host"},
    ],
)
def test_unqualified_controls_are_rejected(guard, change):
    with pytest.raises(Invalid):
        guard.create(creation(**change))


@pytest.mark.parametrize(
    "method,route",
    [
        ("POST", "/v1.45/images/create"),
        ("POST", "/build"),
        ("POST", "/containers/prune"),
        ("GET", "/distribution/unknown/json"),
        ("POST", "/exec/a123/start"),
        ("POST", "/v1.46/networks/delete"),
        ("DELETE", "/images/base"),
    ],
)
def test_no_pull_build_unowned_exec_or_global_cleanup(guard, method, route):
    with pytest.raises(Invalid):
        guard.authorize(method, split(route.encode()), b"")


def test_wrong_tag_mapping_is_not_reused(guard):
    data = creation()
    data["Image"] = "changed:main"
    with pytest.raises(Invalid):
        guard.create(data)


def test_sidecar_can_never_assume_the_main_service_id(guard):
    data = creation()
    data["Labels"]["com.docker.compose.service"] = "db"
    with pytest.raises(Invalid):
        guard.create(data)


def test_no_cleanup_without_verified_ownership(monkeypatch):
    def docker(args):
        if args[:2] == ["container", "ls"]:
            return ID
        if args[:2] == ["container", "inspect"]:
            return '[{"Config":{"Labels":{"org.llm-analysis.attempt":"different"}}}]'
        raise AssertionError(args)

    monkeypatch.setattr(ownership, "docker", docker)
    with pytest.raises(IntegrityError):
        ownership.cleanup(OWNER)


def test_cannot_remove_network_with_an_unrelated_attachment(monkeypatch):
    monkeypatch.setattr(ownership, "owned", lambda kind, owner: [ID] if kind == "network" else [])
    monkeypatch.setattr(
        ownership, "object_info", lambda *a: {"Id": ID, "Containers": {"unrelated": {}}}
    )
    with pytest.raises(Invalid):
        ownership.cleanup(OWNER)


def make_group(root: Path):
    (root / "cgroup.controllers").write_text("memory cpu")
    group = root / "benchmarks.slice" / "docker-test.scope"
    group.mkdir(parents=True)
    (group.parent / "memory.swap.max").write_text("0")
    for name, value in {
        "memory.max": 8192 << 20,
        "memory.swap.max": 8192 << 20,
        "memory.swap.current": 0,
        "memory.current": 100,
        "memory.peak": 200,
        "memory.events": "oom 0\noom_kill 0\n",
        "cpu.max": "125000 100000",
        "cpu.stat": "usage_usec 53000\nthrottled_usec 120",
    }.items():
        (group / name).write_text(str(value))
    return ownership.Container(
        ID, "agent/main", "/benchmarks.slice/docker-test.scope", 8192 << 20, "image", 1.25, root
    ), group


def test_effective_ancestor_protection_allows_positive_child_limit(tmp_path):
    item, _ = make_group(tmp_path)
    sample = item.sample()
    assert sample["ancestor_swap_max"] == 0 and sample["memory_swap_max"] == 8192 << 20
    assert (
        sample["memory_peak_bytes"] == 200
        and sample["cpu_vcpu"] == 1.25
        and sample["swap_bytes"] == 0
    )


@pytest.mark.parametrize(
    "file,value",
    [
        ("../memory.swap.max", "max"),
        ("memory.max", "max"),
        ("memory.swap.current", "4096"),
        ("cpu.max", "max 100000"),
    ],
)
def test_any_unverified_runtime_limit_blocks_scoring(tmp_path, file, value):
    item, group = make_group(tmp_path)
    (group / file).write_text(value)
    with pytest.raises(Invalid):
        item.sample()


def test_override_in_actual_process_group_rejected(tmp_path):
    path = tmp_path / "112"
    path.mkdir()
    (path / "cgroup").write_text("0::/system.slice/docker-fake.scope")
    with pytest.raises(Invalid):
        ownership.group_of(112, tmp_path)


@pytest.mark.parametrize("mode", ["bridge", "case_default", "default", "container:alien"])
def test_restricted_container_requires_the_egress_helper(guard, mode):
    guard.unit.network["agent"] = {"mode": "no-network", "setup": {"network_mode": "no-network"}}
    with pytest.raises(Invalid):
        guard.create(creation(NetworkMode=mode))


def test_dynamic_network_changes_must_be_verified(guard):
    from llm_analysis.bench.network import complete

    guard.unit.network["verifier"] = {"mode": "no-network", "setup": {"network_mode": "public"}}
    bindings = [
        {
            "domain": "agent",
            "role": "infrastructure/egress",
            "initial": {"mode": "public", "hosts": []},
        },
        {"domain": "agent", "role": "agent/main"},
    ]
    change = {"domain": "agent", "policy": {"mode": "no-network", "hosts": []}}
    assert not complete(guard.unit, bindings, [])
    assert not complete(guard.unit, bindings, [change])
    assert complete(guard.unit, bindings, [{**change, "verified": True}])


def test_guard_rejects_duplicate_role_instances(guard):
    guard.create(creation())
    with pytest.raises(Invalid):
        guard.create(creation())


def test_retry_network_verification_before_stopping_controller(tmp_path, monkeypatch):
    from llm_analysis.bench import network
    from llm_analysis.files import read_json, write_json

    path = tmp_path / "network.json"
    write_json(path, {"bindings": [], "transitions": [{"id": "a", "verified": False}]})
    monkeypatch.setattr(
        network, "confirm", lambda owner, change: owner == OWNER and change["id"] == "a"
    )
    network.retry(OWNER, tmp_path)
    assert read_json(path)["transitions"][0]["verified"] is True


def test_harbor_kernel_probe_can_dispose_only_its_own_diagnostic(guard):
    guard.unit.images["infrastructure/probe"] = guard.unit.images["agent/main"]
    request = {"Image": "verified:hello", "HostConfig": {"AutoRemove": True}}
    assert guard.create(request) == "infrastructure/probe"
    assert request["HostConfig"]["CgroupParent"] == "benchmarks.slice"
    assert request["Labels"][ownership.OWNER] == OWNER
    with pytest.raises(Invalid):
        guard.create(creation(AutoRemove=True))
