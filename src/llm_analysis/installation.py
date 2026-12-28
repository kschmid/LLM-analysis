"""Resolve installation files relative to the file that references them."""

from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from pydantic import Field

from .config import (
    Definition,
    EndpointProfile,
    Environments,
    Inventory,
    Name,
    Plan,
    Recovery,
    Resources,
    Schema,
    Storage,
    Text,
    Versioned,
    Worker,
)
from .files import Invalid, digest, load_config
from .protocols import BenchmarkAnalysis, Fixtures, Policy, Suite, Task


class Installation(Versioned):
    inventory: Text
    endpoints: list[Text] = Field(min_length=1)
    definitions: list[Text] = Field(min_length=1)
    reasoning_effort: Name | None = None
    fixtures: Text | None = None
    suites: list[Text] = Field(default_factory=list)


@dataclass(frozen=True)
class Workspace:
    """Resolved nonpersistent context. Only an endpoint profile can contain credentials."""

    endpoints: dict[str, EndpointProfile]
    definitions: dict[str, Definition]
    suites: dict[str, Suite]
    workers: dict[str, Worker]
    resources: Resources
    recovery: Recovery
    storage: Storage
    environments: Environments
    reasoning_effort: str | None
    fixtures: Fixtures | None

    def profile(self, name: str) -> EndpointProfile:
        if name not in self.endpoints:
            raise Invalid(f"Unknown endpoint {name}")
        return self.endpoints[name]

    def network(self, name: str) -> dict:
        env = self.environments.benchmarks[name]
        data = env.model_dump()
        if env.verifier_mirror:
            data["mirror"] = self.environments.mirrors[env.verifier_mirror].model_dump()
        return data


T = TypeVar("T", bound=Schema)


def _index(root: Path, paths: list[str], model: type[T], key: str) -> dict[str, T]:
    out = {}
    for location in paths:
        obj = load_config(root / location, model)
        name = getattr(obj, key)
        if name in out:
            raise Invalid(f"Duplicate {key} {name}")
        out[name] = obj
    return out


def load_workspace(path: Path) -> Workspace:
    config = load_config(path, Installation)
    root = path.parent
    inventory = load_config(root / config.inventory, Inventory)
    base = (root / config.inventory).parent
    workers = {w.id: w for w in inventory.workers}
    profiles = _index(root, config.endpoints, EndpointProfile, "id")
    definitions = _index(root, config.definitions, Definition, "benchmark")
    suites = _index(root, config.suites, Suite, "benchmark")
    environments = load_config(base / inventory.environment_policy, Environments)
    resources = load_config(base / inventory.resource_policy, Resources)
    fixtures = load_config(root / config.fixtures, Fixtures) if config.fixtures else None
    if fixtures:
        for name, fixture in fixtures.benchmarks.items():
            if (
                name in suites
                or name not in definitions
                or definitions[name].provider != "example-provider"
            ):
                raise Invalid("Fixtures require a dedicated example-provider definition")
            suites[name] = Suite(
                benchmark=name,
                revision=fixture.revision,
                harness="llm-analysis-fixture",
                harness_version="1",
                scorer="recorded-verdict-v1",
                tasks=[
                    Task(id=t.id, requirements=t.requirements, checksum=digest(t.model_dump()))
                    for t in fixture.tasks
                ],
            )
    if set(suites) != set(definitions):
        raise Invalid("Expected one initialized task inventory for each definition")
    for name, bm in definitions.items():
        env = environments.benchmarks.get(name)
        if not env or env.revision != bm.revision or suites[name].revision != bm.revision:
            raise Invalid(f"Missing environment or inconsistent revision for {name}")
    for worker in workers.values():
        h = resources.headroom
        cap = worker.capacity
        if (
            cap.cpu_vcpu <= h.cpu_vcpu
            or cap.memory_mib <= h.memory_mib
            or cap.disk_mib * (100 - h.disk_percent) < 100
        ):
            raise Invalid(f"Headroom exhausts {worker.id}")
    return Workspace(
        profiles,
        definitions,
        suites,
        workers,
        resources,
        load_config(base / inventory.recovery_policy, Recovery),
        load_config(base / inventory.storage_policy, Storage),
        environments,
        config.reasoning_effort,
        fixtures,
    )


# These names are also accepted by the machine-readable schema command.
SCHEMAS: dict[str, type[Schema]] = {
    "installation": Installation,
    "endpoint": EndpointProfile,
    "inventory": Inventory,
    "resources": Resources,
    "recovery": Recovery,
    "storage": Storage,
    "environments": Environments,
    "plan": Plan,
    "benchmark": Definition,
    "suite": Suite,
    "fixtures": Fixtures,
    "policy": Policy,
    "benchmark-analysis": BenchmarkAnalysis,
}
