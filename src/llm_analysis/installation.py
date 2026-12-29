"""Resolve installation files relative to the file that references them."""

import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from pydantic import Field, field_validator

from .base.corpus import Corpus, generate
from .base.review import EngineeringReview, PreparedReview, ReviewSource
from .base.settings import BASE, VERSION, MeasurementProfile
from .bench.bindings import prepared, suite
from .bench.models import Binding, Locked, Recipe
from .config import (
    Definition,
    EndpointProfile,
    Environment,
    Environments,
    Generation,
    Infrastructure,
    Inventory,
    Name,
    Plan,
    Recovery,
    Requirements,
    Resources,
    Schema,
    Storage,
    Text,
    Versioned,
    Worker,
)
from .files import Invalid, digest, file_digest, load_config
from .protocols import BenchmarkAnalysis, Fixtures, Policy, Suite, Task


class Replay(Schema):
    archive: Text
    attempt_id: Name


class Remote(Schema):
    """Transport locations stay in the local installation and never enter a plan."""

    host: Name
    root: Text
    executable: Text = "llm-analysis"
    ssh_config: Text | None = None
    timeout_seconds: int = Field(default=15, ge=1, le=600)
    poll_seconds: int = Field(default=2, ge=1, le=60)

    @field_validator("root")
    @classmethod
    def absolute_root(cls, value: str) -> str:
        if not Path(value).is_absolute():
            raise ValueError("Worker root must be an absolute path")
        return value

    @field_validator("root", "executable", "ssh_config")
    @classmethod
    def clean_path(cls, value: str | None) -> str | None:
        if value is not None and (value.startswith("-") or any(ord(c) < 32 for c in value)):
            raise ValueError("Invalid worker location")
        return value


class Installation(Versioned):
    inventory: Text
    capacity_reviews: dict[Name, ReviewSource] = Field(default_factory=dict)
    endpoints: list[Text] = Field(min_length=1)
    definitions: list[Text] = Field(default_factory=list)
    measurements: Text | None = None
    replay: Replay | None = None
    reasoning_effort: Name | None = None
    fixtures: Text | None = None
    suites: list[Text] = Field(default_factory=list)
    prepared: list[Binding] = Field(default_factory=list)
    remotes: dict[Name, Remote] = Field(default_factory=dict)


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
    measurements: MeasurementProfile | None = None
    replay: Replay | None = None

    prepared: dict[str, tuple[Locked, Path | None]] = field(default_factory=dict)
    remotes: dict[str, Remote] = field(default_factory=dict)
    replay_run: str | None = None
    corpus_digest: str | None = None
    capacity_reviews: dict[str, PreparedReview] = field(default_factory=dict)

    def profile(self, name: str) -> EndpointProfile:
        if name not in self.endpoints:
            raise Invalid(f"Unknown endpoint {name}")
        return self.endpoints[name]

    def network(self, name: str) -> dict:
        env = self.environments.benchmarks[name]
        data = env.model_dump()
        if name in self.prepared:
            data["initialization"] = {
                "sha256": self.prepared[name][0].sha256,
                "adapter": self.prepared[name][0].manifest.adapter,
            }
        if env.verifier_mirror:
            data["mirror"] = self.environments.mirrors[env.verifier_mirror].model_dump()
            if name in self.prepared:
                recipe = self.prepared[name][0].manifest.recipe
                if recipe.verifier_repository:
                    data["mirror"]["inventory_sha256"] = digest(
                        recipe.verifier_repository.model_dump()
                    )
                    data["mirror"]["permission"] = recipe.changes["verifier_mirror"]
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


@dataclass(frozen=True)
class Maintenance:
    storage: Storage
    resources: Resources
    remotes: dict[str, Remote]
    prepared: dict[str, tuple[Locked, Path | None]]
    replay: Replay | None


def _inventory(path: Path) -> tuple[Installation, Inventory, dict[str, Worker]]:
    config = load_config(path, Installation)
    root = path.parent
    inventory = load_config(root / config.inventory, Inventory)
    workers = {w.id: w for w in inventory.workers}
    for worker in workers.values():
        if worker.id in config.remotes and "native" in (worker.os, worker.arch):
            raise Invalid("Declare the remote operating system and architecture explicitly")
        if worker.os == "native":
            worker.os = platform.system().lower()
        if worker.arch == "native":
            worker.arch = platform.machine().lower()
    if config.remotes.keys() - workers.keys():
        raise Invalid("Remote IDs must match the worker inventory")
    for remote in config.remotes.values():
        if remote.ssh_config:
            remote.ssh_config = str((root / remote.ssh_config).resolve())
    return config, inventory, workers


def load_maintenance(path: Path) -> Maintenance:
    """Maintenance stays available without replay data, endpoint profiles or runtimes."""
    config, inventory, _ = _inventory(path)
    root = path.parent
    base = (root / config.inventory).parent
    native = {}
    for binding in config.prepared:
        saved, venv = prepared(root, binding)
        native[saved.sha256] = (saved, venv)
    if config.replay:
        config.replay.archive = str((root / config.replay.archive).resolve())
    return Maintenance(
        load_config(base / inventory.storage_policy, Storage),
        load_config(base / inventory.resource_policy, Resources),
        config.remotes,
        native,
        config.replay,
    )


def load_workspace(path: Path) -> Workspace:
    config, inventory, workers = _inventory(path)
    root = path.parent
    base = (root / config.inventory).parent
    profiles = {}
    for filename in config.endpoints:
        owner = root / filename
        endpoint = load_config(owner, EndpointProfile)
        if endpoint.id in profiles:
            raise Invalid(f"Duplicate id {endpoint.id}")
        interface = endpoint.interface
        if interface and interface.tokenizer_file:
            interface.tokenizer_file = str((owner.parent / interface.tokenizer_file).resolve())
        profiles[endpoint.id] = endpoint
    definitions = _index(root, config.definitions, Definition, "benchmark")
    suites = _index(root, config.suites, Suite, "benchmark")
    environments = (
        load_config(base / inventory.environment_policy, Environments)
        if inventory.environment_policy
        else Environments(infrastructure=Infrastructure(), benchmarks={})
    )
    measurements = (
        load_config(root / config.measurements, MeasurementProfile) if config.measurements else None
    )
    native = {}
    for binding in config.prepared:
        saved, venv = prepared(root, binding)
        if not venv and not config.remotes:
            raise Invalid("A local provider requires its external application environment")
        recipe = saved.manifest.recipe
        key = recipe.definition.benchmark
        if key in definitions or key in suites or key in native:
            raise Invalid(f"Duplicate native benchmark {key}")
        if key in environments.benchmarks and environments.benchmarks[key] != recipe.environment:
            raise Invalid(f"Network policy differs from the prepared environment for {key}")
        if config.fixtures:
            raise Invalid("Native providers and fixtures need distinct installations")
        native[key] = (saved, venv)
        definitions[key] = recipe.definition
        suites[key] = suite(saved)
        if recipe.verifier_repository:
            mirror = recipe.environment.verifier_mirror
            assert mirror
            repo = recipe.verifier_repository.repository
            if environments.mirrors.setdefault(mirror, repo) != repo:
                raise Invalid(f"Repository differs from the prepared snapshot for {key}")
        environments.benchmarks[key] = recipe.environment
    reviews = {}
    if config.capacity_reviews:
        if config.replay or not measurements or "capacity" not in measurements.categories:
            raise Invalid(
                "Capacity reviews require a fresh A protocol with capacity checks enabled"
            )
        if set(config.capacity_reviews) - profiles.keys():
            raise Invalid("Unknown endpoint for capacity review")
        reviews = {
            name: PreparedReview.load(root, binding, profiles[name], measurements)
            for name, binding in config.capacity_reviews.items()
        }
    replay_run = None
    if config.replay and not measurements:
        raise Invalid("A replay requires a measurement profile")
    if measurements:
        if BASE in definitions or BASE in suites or config.fixtures:
            raise Invalid("Base measurements require a dedicated definition without fixtures")
        evidence = None
        if config.replay:
            from .base.replay import source_attempt

            config.replay.archive = str((root / config.replay.archive).resolve())
            origin = source_attempt(Path(config.replay.archive), config.replay.attempt_id)
            from .state import LivePlan, checked

            replay_run = checked(Path(config.replay.archive) / "status.json", LivePlan).id
            evidence = file_digest(origin / "index.json")
            corpus = load_config(origin / "corpus.json", Corpus)
            if load_config(origin / "measurement.json", MeasurementProfile) != measurements:
                raise Invalid("Replaying a different protocol requires a supplemental measurement")
        else:
            corpus = generate(measurements)
        definitions[BASE] = Definition(
            provider="llm-analysis",
            benchmark=BASE,
            revision=VERSION,
            protocol="standard",
            generation=Generation(seed=measurements.seed, temperature=0),
            requirements=Requirements(exclusive=True),
            retries_allowed=True,
        )
        suites[BASE] = Suite(
            benchmark=BASE,
            revision=VERSION,
            harness=BASE,
            harness_version=VERSION,
            scorer="observations-v1",
            tasks=[
                Task(
                    id=measurements.id,
                    checksum=digest(
                        {
                            "settings": measurements.model_dump(),
                            "corpus": digest(corpus.model_dump()),
                            "replay": evidence,
                        }
                    ),
                )
            ],
        )
        environments.benchmarks[BASE] = Environment(
            revision=VERSION, network={"client": "benchmark_required"}
        )
    if not definitions:
        raise Invalid("Supply a measurement profile or at least one benchmark definition")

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
        measurements,
        config.replay,
        native,
        config.remotes,
        replay_run,
        digest(corpus.model_dump()) if measurements else None,
        reviews,
    )


# These names are also accepted by the machine-readable schema command.
SCHEMAS: dict[str, type[Schema]] = {
    "installation": Installation,
    "recipe": Recipe,
    "prepared": Locked,
    "measurement-profile": MeasurementProfile,
    "capacity-review": EngineeringReview,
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
