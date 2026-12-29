"""Public version-one input models. Unknown settings and implicit type coercion fail."""

import itertools
import re
import unicodedata
from pathlib import PurePath, PurePosixPath
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")]
Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
Positive = Annotated[int, Field(gt=0)]
Count = Annotated[int, Field(ge=0)]
Quantity = Annotated[float, Field(ge=0)]
ResourceKind = Literal["runner_fixed", "sandbox", "api_request", "sidecar"]
LLMActivity = Literal["high", "low", "unknown"]
Scalar = str | int | float | bool


class Schema(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        hide_input_in_errors=True,
        validate_default=True,
    )


class Versioned(Schema):
    schema_version: Literal[1] = 1

    @field_validator("schema_version", mode="before")
    @classmethod
    def version_number(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("expected integer schema version")
        return value


def check_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        if (
            parts.scheme in ("https", "http")
            and parts.hostname
            and parts.username is None
            and parts.password is None
            and not parts.fragment
            and not parts.query
            and not re.search(r"\s", value)
            and parts.port != 0
        ):
            return value
    except ValueError:
        pass
    raise ValueError("expected an HTTP(S) URL without credentials, query or fragment")


class Credentials(Schema):
    model_config = ConfigDict(
        json_schema_extra={
            "not": {
                "required": ["api_key", "credential_env"],
                "properties": {"api_key": {"type": "string"}, "credential_env": {"type": "string"}},
            }
        }
    )
    api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    credential_env: Name | None = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="after")
    def one_key(self) -> Self:
        if self.api_key is not None and (not self.api_key or self.credential_env is not None):
            raise ValueError("use one nonempty local API key or an environment variable")
        return self


class Endpoint(Credentials):
    base_url: Text
    model: Text
    _url = field_validator("base_url")(check_url)


class Monitoring(Credentials):
    adapter: Name
    url: Text
    poll_seconds: Positive = 10
    stale_after_seconds: Positive = 30
    _url = field_validator("url")(check_url)

    @model_validator(mode="after")
    def valid_interval(self) -> Self:
        if self.stale_after_seconds < self.poll_seconds:
            raise ValueError("stale interval shorter than polling interval")
        return self


class Point(Schema):
    parallelism: Positive
    context: Positive


def supported(points: list[Point], streams: int) -> int:
    return max((p.context for p in points if p.parallelism >= streams), default=0)


def boundaries(declared: list[Point], restrictions: list[Point]) -> list[Point]:
    """Intersect the two staircases, without inventing performance measurements."""
    if not restrictions:
        return sorted(declared, key=lambda p: p.parallelism)
    counts = {p.parallelism for p in declared + restrictions}
    result = []
    for p in sorted(counts):
        context = min(supported(declared, p), supported(restrictions, p))
        if context:
            result.append(Point(parallelism=p, context=context))
    return result


class Deployment(Schema):
    model_revision: Text
    engine: Text
    engine_version: Text
    quantization: Text
    hardware: Text | None = None
    serving_settings: dict[Name, Scalar] = Field(default_factory=dict)

    @field_validator("serving_settings")
    @classmethod
    def settings_keys(cls, value: dict[str, Scalar]) -> dict[str, Scalar]:
        allowed = {
            "kv_cache",
            "kv_type_k",
            "kv_type_v",
            "cache_policy",
            "prefix_cache",
            "batch_size",
            "microbatch_size",
            "context_length",
            "parallelism",
            "attention",
            "flash_attention",
            "device_layout",
            "gpu_count",
            "tensor_parallelism",
            "pipeline_parallelism",
            "dtype",
            "runtime",
            "driver",
            "compiler",
            "build",
            "model_checksum",
            "weights",
            "tokenizer",
            "tokenizer_revision",
            "template",
            "template_revision",
            "vision",
            "vision_projector",
            "speculative_decoding",
            "api_version",
            "provider",
            "relay_revision",
            "serving_config_sha256",
            "kernel_revision",
            "sampling_backend",
            "rope_scaling",
        }
        if not value.keys() <= allowed:
            raise ValueError(
                "use supported serving fields or a digest of non-secret serving settings"
            )
        return value


class Interface(Schema):
    """Declared protocol features. File paths and credentials remain private."""

    tokenizer: Literal["tokenizers", "bytes", "unavailable"] = "unavailable"
    tokenizer_file: Text | None = Field(default=None, exclude=True, repr=False)
    tokenizer_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    input_mode: Literal["completion_ids", "completion_text", "chat"] = "completion_ids"
    framing_tokens: Count = 0
    output_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    stream: bool = True
    send_seed: bool = True
    send_temperature: bool = True
    probabilities: bool = True
    decode_trace: bool = False
    residency_trace: bool = False
    slot_control: bool = False
    cached_token_counts: bool = False
    # Count all formatted text, tools and images before generation.
    count_route: Literal["tokenize", "../tokenize", "analysis/count"] | None = None
    fixed_input_bounds: dict[Name, Positive] = Field(default_factory=dict)

    @model_validator(mode="after")
    def consistent_tokenizer(self) -> Self:
        if self.tokenizer == "tokenizers":
            if not self.tokenizer_file or not self.tokenizer_sha256:
                raise ValueError("supply the tokenizer file and its SHA-256")
        elif self.tokenizer_file or self.tokenizer_sha256:
            raise ValueError("tokenizer files require the tokenizers adapter")
        return self


CAPACITY_CONFLICTS = ("non_monotonic", "unknown_length_capacity_rejection")
SERVER_CONFLICTS = ("server_fingerprint_changed", "unverified_server_fingerprint")
INVALID_CAPACITY = frozenset(CAPACITY_CONFLICTS + SERVER_CONFLICTS)


class CapacityEvidence(Schema):
    run_id: Name
    attempt_id: Name
    observed_at: Text
    deployment_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    uncertainties: list[Text] = Field(default_factory=list)


class EndpointProfile(Versioned):
    id: Name
    endpoint: Endpoint
    deployment: Deployment | None = None
    operating_points: list[Point] = Field(min_length=1)
    monitoring: Monitoring | None = None
    interface: Interface | None = None
    operator_limits: list[Point] = Field(default_factory=list)
    capacity_evidence: CapacityEvidence | None = None
    reasoning_effort: Name | None = None
    supports_effort: bool = True
    output_ceiling: Positive | None = None
    omitted_output: Literal["uses_remaining_context"] | None = None

    @model_validator(mode="after")
    def unique_points(self) -> Self:
        for points in [self.operating_points, self.operator_limits]:
            if len({p.parallelism for p in points}) != len(points):
                raise ValueError("duplicate parallelism in operating points")
            ordered = sorted(points, key=lambda p: p.parallelism)
            if any(a.context < b.context for a, b in itertools.pairwise(ordered)):
                raise ValueError("context cannot increase with concurrency")
        return self

    def prior_verified(self) -> bool:
        from .files import digest

        evidence = self.capacity_evidence
        return bool(
            evidence
            and INVALID_CAPACITY.isdisjoint(evidence.uncertainties)
            and evidence.deployment_sha256 == digest(self.identity())
        )

    def points(self) -> list[Point]:
        return boundaries(self.operating_points, self.operator_limits)

    def identity(self) -> dict:
        return {
            **(
                {
                    "operator_limits": [
                        p.model_dump()
                        for p in sorted(self.operator_limits, key=lambda p: p.parallelism)
                    ],
                    "declared_points": [
                        p.model_dump()
                        for p in sorted(self.operating_points, key=lambda p: p.parallelism)
                    ],
                }
                if self.operator_limits
                else {}
            ),
            **({"interface": self.interface.model_dump()} if self.interface else {}),
            "model": self.endpoint.model,
            "deployment": self.deployment.model_dump() if self.deployment else None,
            "operating_points": sorted(
                (p.model_dump() for p in self.points()), key=lambda x: x["parallelism"]
            ),
            "supports_effort": self.supports_effort,
            "output_ceiling": self.output_ceiling,
            **({"omitted_output": self.omitted_output} if self.omitted_output else {}),
        }


class PublishedLimit(Schema):
    tokens: Positive
    scope: Literal["per_response", "task", "episode"]
    source: str = Field(pattern=r"^https://[^\s]+$")
    unit: Literal["generated_tokens"] = "generated_tokens"
    revision: Text | None = None
    _url = field_validator("source")(check_url)


class Generation(Schema):
    reasoning_effort: Name | None = None
    published_token_limits: list[PublishedLimit] = Field(default_factory=list)
    output_budget: Literal["remaining_context_with_endpoint_ceiling"] = (
        "remaining_context_with_endpoint_ceiling"
    )
    temperature: Quantity | None = None
    top_p: Annotated[float, Field(gt=0, le=1)] | None = None
    seed: int | None = None

    @model_validator(mode="after")
    def distinct_limits(self) -> Self:
        if len({a.scope for a in self.published_token_limits}) != len(self.published_token_limits):
            raise ValueError("duplicate published limit for one scope")
        return self


class Amount(Schema):
    cpu_vcpu: Quantity
    memory_mib: Count
    disk_mib: Count


class Capacity(Amount):
    cpu_vcpu: Annotated[float, Field(gt=0)]
    memory_mib: Positive
    disk_mib: Positive


class Limits(Schema):
    cpu_vcpu: Annotated[float, Field(gt=0)] | None = None
    memory_mib: Positive | None = None
    disk_mib: Positive | None = None


class Component(Schema):
    id: Name
    kind: Literal["sandbox", "api_request", "sidecar"]
    minimum: Limits = Field(default_factory=Limits)
    maximum: Limits = Field(default_factory=Limits)
    dedicated: bool = False

    @model_validator(mode="after")
    def consistent(self) -> Self:
        for name in Limits.model_fields:
            low = getattr(self.minimum, name)
            high = getattr(self.maximum, name)
            if low is not None and high is not None and low > high:
                raise ValueError("minimum requirement exceeds limit")
        return self


def architecture(arch: str) -> str:
    name = arch.lower()
    return {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(name, name)


class Processor(Schema):
    cpu_vendor: Name | None = Field(default=None, exclude_if=lambda s: s is None)
    instructions: list[Name] = Field(default_factory=list, exclude_if=lambda s: not s)


class WorkerRequirements(Processor):
    os: Name | None = None
    arch: Name | None = None
    capabilities: list[Name] = Field(default_factory=list)


class Requirements(Schema):
    worker: WorkerRequirements = Field(default_factory=WorkerRequirements)
    context: Positive = 1
    streams: Positive = 1
    exclusive: bool = False
    locks: list[Text] = Field(default_factory=list)
    phases: dict[Name, Annotated[list[Component], Field(min_length=1)]] = Field(
        default_factory=lambda: {"execution": [Component(id="request", kind="api_request")]},
        min_length=1,
    )

    @field_validator("phases")
    @classmethod
    def unique_components(cls, value: dict[str, list[Component]]) -> dict[str, list[Component]]:
        for components in value.values():
            if len({c.id for c in components}) != len(components):
                raise ValueError("duplicate component in a phase")
        return value


class RequestDeadline(Schema):
    kind: Literal["published", "framework", "local"]
    source: str | None = Field(default=None, pattern=r"^https://[^\s]+$")
    revision: Text | None = None

    @model_validator(mode="after")
    def documented(self) -> Self:
        if self.source:
            check_url(self.source)
        if self.kind == "published" and not (self.source and self.revision):
            raise ValueError("A published request deadline needs its source and revision")
        return self


class Definition(Versioned):
    provider: Name
    benchmark: Name
    revision: Text
    protocol: Text
    requirements: Requirements = Field(default_factory=Requirements)
    generation: Generation = Field(default_factory=Generation)
    required_repetitions: Positive | None = None
    llm_activity: LLMActivity = "unknown"
    timed: bool = False  # Upstream enforces a deadline even when it owns the numeric value.
    request_timeout_seconds: Positive | None = None
    request_timeout_policy: RequestDeadline | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    task_timeout_seconds: Positive | None = None
    tool_budget: Positive | None = None
    retries_allowed: bool = True

    @model_validator(mode="after")
    def request_policy(self) -> Self:
        if self.request_timeout_policy and not self.request_timeout_seconds:
            raise ValueError("A request deadline policy requires request_timeout_seconds")
        return self


class Selection(Schema):
    name: Name
    tasks: list[Text] | None = Field(
        default=None, min_length=1, json_schema_extra={"uniqueItems": True}
    )
    repetitions: Positive | None = None
    parallelism: Positive | None = None
    reasoning_effort: Name | None = None

    @field_validator("tasks")
    @classmethod
    def distinct(cls, tasks: list[str] | None) -> list[str] | None:
        if tasks is not None and len(set(tasks)) != len(tasks):
            raise ValueError("duplicate task in selection")
        return tasks


class Plan(Versioned):
    model_config = ConfigDict(
        json_schema_extra={
            "oneOf": [
                {
                    "required": ["benchmarks"],
                    "properties": {
                        "benchmarks": {"type": "array"},
                        "measurements": {"type": "null"},
                    },
                },
                {
                    "required": ["measurements"],
                    "properties": {
                        "benchmarks": {"type": "null"},
                        "measurements": {"type": "array"},
                    },
                },
            ]
        }
    )
    benchmarks: list[Selection] | None = Field(default=None, min_length=1)
    measurements: list[Selection] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def one_kind(self) -> Self:
        if (self.benchmarks is None) == (self.measurements is None):
            raise ValueError("choose either measurements or benchmarks")
        return self

    @property
    def entries(self) -> list[Selection]:
        return self.measurements or self.benchmarks or []


class Worker(Processor):
    id: Name
    os: Name
    arch: Name
    capacity: Capacity
    capabilities: list[Name] = Field(default_factory=list)


class Inventory(Versioned):
    workers: list[Worker] = Field(min_length=1)
    resource_policy: Text
    storage_policy: Text
    recovery_policy: Text
    environment_policy: Text | None = None

    @model_validator(mode="after")
    def distinct(self) -> Self:
        if len({w.id for w in self.workers}) != len(self.workers):
            raise ValueError("duplicate worker ID")
        return self


class Headroom(Schema):
    cpu_vcpu: Quantity
    memory_mib: Count
    disk_percent: Annotated[float, Field(ge=0, lt=100)]


PressureThreshold = Annotated[float, Field(gt=0, le=100)]


class PressurePolicy(Schema):
    cpu_some_percent: PressureThreshold | None = 90.0
    memory_full_percent: PressureThreshold | None = 10.0
    io_full_percent: PressureThreshold | None = 20.0
    require_metrics: bool = False


class Resources(Versioned):
    headroom: Headroom
    pressure: PressurePolicy = Field(
        default_factory=PressurePolicy, exclude_if=lambda p: p == PressurePolicy()
    )
    measurement_factor: Annotated[float, Field(ge=1)] = 1.3
    minimum_completed_runs: Positive = 3
    reviewed_estimates: dict[Name, Limits] = Field(default_factory=dict)
    fallbacks: dict[ResourceKind, Capacity]

    @field_validator("fallbacks")
    @classmethod
    def require_fixed(cls, value: dict[ResourceKind, Capacity]) -> dict[ResourceKind, Capacity]:
        if "runner_fixed" not in value:
            raise ValueError("missing fixed runner estimate")
        return value


class Restart(Schema):
    explicitly_paused: Literal["stay_paused"] = "stay_paused"
    interrupted_active: Literal["resume_after_reconciliation"] = "resume_after_reconciliation"
    cancelled: Literal["stay_cancelled"] = "stay_cancelled"


class Retries(Schema):
    max_retries_per_job: Count = 2


class IncidentPolicy(Schema):
    handling: Literal["diagnostics_only"] = "diagnostics_only"
    retry: Literal["shared_infrastructure_budget_if_eligible"] = (
        "shared_infrastructure_budget_if_eligible"
    )
    resolve_on: list[Literal["successful_run", "verified_restart"]] = Field(
        default=["successful_run", "verified_restart"], min_length=1
    )
    on_api_or_deployment_change: Literal["compare_declared_identity"] = "compare_declared_identity"
    include_in_scoring: Literal[False] = False
    include_in_reliability: Literal[False] = False


class Recovery(Versioned):
    pause_mode: Literal["graceful"] = "graceful"
    cancel_mode: Literal["graceful"] = "graceful"
    on_restart: Restart = Field(default_factory=Restart)
    infrastructure_retries: Retries = Field(default_factory=Retries)
    endpoint_unavailable: IncidentPolicy = Field(default_factory=IncidentPolicy)


class DatasetStore(Schema):
    store: Text
    checksum: Literal["sha256"] = "sha256"


class ImageStore(Schema):
    store: Literal["runtime"] = "runtime"
    export: Literal["disabled"] = "disabled"
    on_missing: Literal["report_and_block_replay"] = "report_and_block_replay"


class Retention(Schema):
    measurements: Literal["indefinite"] = "indefinite"
    evidence: Literal["indefinite"] = "indefinite"
    cleanup: Literal["disposable_only"] = "disposable_only"


def path_key(path: PurePath) -> PurePosixPath:
    """Compare managed path components conservatively across host filesystems."""
    return PurePosixPath(unicodedata.normalize("NFD", str(path).casefold()))


class Storage(Versioned):
    scheduler_state: Text = "state"
    archive: Text = "archive"
    catalog: Text = "results.csv"
    derived: Text = "analysis"
    datasets: DatasetStore = Field(default_factory=lambda: DatasetStore(store="artifacts/datasets"))
    images: ImageStore = Field(default_factory=ImageStore)
    retention: Retention = Field(default_factory=Retention)

    @model_validator(mode="after")
    def independent_paths(self) -> Self:
        seen: list[PurePosixPath] = []
        for raw in [
            self.scheduler_state,
            self.archive,
            self.catalog,
            self.derived,
            self.datasets.store,
        ]:
            path = PurePosixPath(raw)
            key = path_key(path)
            if key.parts and (
                key.parts[0].startswith(".llm-analysis-")
                or key.parts[0] in {".llm-worker", ".trials"}
            ):
                raise ValueError("reserved scheduler metadata path")
            if path.is_absolute() or ".." in path.parts or raw != str(path) or not path.parts:
                raise ValueError("storage paths must be relative and normalized")
            if any(key.is_relative_to(p) or p.is_relative_to(key) for p in seen):
                raise ValueError("storage paths overlap")
            seen.append(key)
        return self


class Infrastructure(Schema):
    network: Literal["offline"] = "offline"
    image_pull: Literal["never"] = "never"
    on_missing_dependency: Literal["block"] = "block"


class Mirror(Schema):
    snapshot: Text
    url: Text
    upstream_fallback: Literal[False] = False
    _url = field_validator("url")(check_url)


class Environment(Schema):
    revision: Text
    network: dict[Name, Literal["offline", "benchmark_required", "dependency_mirror"]] = Field(
        min_length=1
    )
    verifier_mirror: Name | None = None


class Environments(Versioned):
    infrastructure: Infrastructure
    mirrors: dict[Name, Mirror] = Field(default_factory=dict)
    benchmarks: dict[Name, Environment]

    @model_validator(mode="after")
    def verify_mirrors(self) -> Self:
        for policy in self.benchmarks.values():
            if (
                policy.verifier_mirror is not None
                and policy.network.get("verifier") != "dependency_mirror"
            ):
                raise ValueError("a verifier mirror requires the dependency_mirror policy")
            for role, mode in policy.network.items():
                if mode == "dependency_mirror" and (
                    role != "verifier" or policy.verifier_mirror not in self.mirrors
                ):
                    raise ValueError("unknown or unsupported repository mirror")
        return self
