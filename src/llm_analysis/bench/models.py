"""Local installation paths live outside portable initialization manifests."""

import re
from typing import Any, Literal, Self

from pydantic import Field, field_validator, model_validator

from ..config import (
    Definition,
    Environment,
    Mirror,
    Name,
    Positive,
    Schema,
    Text,
    Versioned,
    check_url,
)
from ..files import Invalid, digest
from ..protocols import SHA, DatasetRef, ImageRef, Task

ADAPTER = "native-1"
Platform = Literal["linux/amd64", "linux/arm64"]


def check_options(value: Any) -> Any:
    """Portable options must be literal JSON without credentials or runtime substitutions."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or re.search(
                r"(?i)(api[_-]?key|password|credential|secret|access[_-]?token|authorization|auth_token|headers|^env$)",
                key,
            ):
                raise ValueError(
                    "credentials and environment variables belong outside the protocol"
                )
            check_options(item)
    elif isinstance(value, list):
        for item in value:
            check_options(item)
    elif isinstance(value, str):
        if "$" + "{" in value or re.search(r"://[^/]*@|(?i:bearer )", value):
            raise ValueError("dynamic or credential-bearing native options are unsupported")
    elif value is not None and type(value) not in (int, float, bool):
        raise ValueError("expected literal JSON options")
    return value


LIMIT_FIELDS = frozenset(
    [
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "max_new_tokens",
        "max_response_tokens",
        "max_length",
        "max_thinking_tokens",
        "reasoning_tokens",
        "output_limit",
    ]
)


def check_model_options(value: Any, *, defaults: bool = False) -> Any:
    """Reject alternate routes or output policy smuggled inside native adapter options."""
    forbidden = {
        *LIMIT_FIELDS,
        "base_url",
        "api_url",
        "api_base",
        "endpoint",
        "model",
        "model_name",
        "model_id",
        "reasoning_effort",
        "reasoning",
        "extra_body",
        "generation_config",
        "custom_llm_provider",
        "proxy",
        "endpoint_url",
        "model_info",
        "extra_headers",
        "extra_query",
        "use_responses_api",
        "api_version",
        "max_input_tokens",
        "max_context_tokens",
        "context_length",
        "llm_call_kwargs",
        "llm_kwargs",
        "api_key_name",
        "client",
        "base_address",
        "http_client",
    }
    if not defaults:
        forbidden.update(
            {
                "seed",
                "top_p",
                "temperature",
                "timeout",
                "max_retries",
                "request_timeout",
                "n",
                "stream",
                "top_k",
                "stop",
                "stop_seqs",
            }
        )
    if isinstance(value, dict):
        for key, item in value.items():
            name = key.lower().replace("-", "_")
            if name == "llm_backend" and item != "litellm":
                raise ValueError("the adapter requires the litellm backend")
            if name in forbidden and (not defaults or item is not None):
                raise ValueError("use the endpoint and generation policy for model settings")
            check_model_options(item, defaults=defaults)
    elif isinstance(value, list):
        for item in value:
            check_model_options(item, defaults=defaults)
    return value


class Source(Schema):
    """Local source, checksum-verified tar file, or a released Harbor dataset."""

    directory: Text | None = None
    url: Text | None = None
    sha256: SHA | None = None
    harbor: Text | None = None
    folder: Text | None = None

    @model_validator(mode="after")
    def distinct(self) -> Self:
        if sum(bool(x) for x in (self.directory, self.url, self.harbor)) != 1:
            raise ValueError("select one source")
        if self.url:
            if not self.sha256 or not check_url(self.url).startswith("https://"):
                raise ValueError("remote archives require HTTPS and a SHA-256 checksum")
        elif self.sha256 or self.folder:
            raise ValueError("archive options require a URL")
        if self.harbor and not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*@[a-zA-Z0-9._-]+", self.harbor
        ):
            raise ValueError("expected a versioned Harbor dataset")
        if self.folder and (self.folder.startswith("/") or ".." in self.folder.split("/")):
            raise ValueError("unsafe archive folder")
        return self


class Harbor(Schema):
    agent: Literal["terminus-2", "oracle"] = "terminus-2"
    official: Text | None = None
    local_protocol: Text | None = None
    agent_options: dict[str, Any] = Field(default_factory=dict)
    metric: Name = "reward"
    reward_scale: Literal["binary", "fraction", "native"] | None = Field(
        default=None, exclude_if=lambda s: s is None
    )
    network_probe: str | None = Field(default=None, pattern=r"^[^@\s]+@sha256:[a-f0-9]{64}$")
    _safe = field_validator("agent_options")(check_options)

    @model_validator(mode="after")
    def origin(self) -> Self:
        if bool(self.official) == bool(self.local_protocol):
            raise ValueError("select official name@version or identify the local protocol")
        if self.official:
            Source(harbor=self.official)
        if self.agent == "oracle" and (self.agent_options or self.official):
            raise ValueError("oracle is for local compatibility checks only")
        check_model_options(self.agent_options)
        return self


class EvalScope(Schema):
    dataset: Name
    subsets: list[Text] | None = Field(default=None, min_length=1)
    dataset_args: dict[str, Any] = Field(default_factory=dict)
    split_subsets: bool = False
    episode_memory_mib: dict[Name, Positive] = Field(
        default_factory=dict, exclude_if=lambda m: not m
    )
    _safe = field_validator("dataset_args")(check_options)

    @model_validator(mode="after")
    def selection(self) -> Self:
        check_model_options(self.dataset_args)
        if self.episode_memory_mib and self.dataset != "loca_bench_256k":
            raise ValueError("per-environment memory is only available for LOCA")
        if self.dataset == "loca_bench_256k":
            if self.split_subsets:
                raise ValueError("LOCA already selects one environment and seed per episode")
            if set(self.dataset_args) - {"extra_params"}:
                raise ValueError("the official LOCA adapter supplies the prompts")
            extra = self.dataset_args.get("extra_params", {})
            if (
                not isinstance(extra, dict)
                or set(extra) - {"max_tool_uses", "max_context_size", "harness_timeout"}
                or any(type(v) is not int or v < 1 for v in extra.values())
            ):
                raise ValueError("invalid LOCA registry settings")
        if self.dataset == "scicode_verified":
            if set(self.dataset_args) - {"extra_params"}:
                raise ValueError("SciCode official mode controls prompt and example selection")
            fields = self.dataset_args.get("extra_params", {})
            if not isinstance(fields, dict) or set(fields) - {
                "problem_ids",
                "provide_background",
                "prompt_mode",
                "grading_envs",
            }:
                raise ValueError("unsupported SciCode parameter")
            if "provide_background" in fields and type(fields["provide_background"]) is not bool:
                raise ValueError("provide_background requires a boolean")
            if self.split_subsets:
                raise ValueError("SciCode is always split by problem")
            keys = fields.get("problem_ids")
            if "problem_ids" in fields and (
                not keys
                or not isinstance(keys, list)
                or any(
                    not isinstance(k, str)
                    or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", k)
                    for k in keys
                )
                or len(keys) != len(set(keys))
            ):
                raise ValueError("expected unique SciCode problem IDs")
        if self.subsets and len(set(self.subsets)) != len(self.subsets):
            raise ValueError("duplicate native subset")
        if set(self.dataset_args).difference(
            {"few_shot_num", "extra_params", "system_prompt", "prompt_template"}
        ):
            raise ValueError("unsupported dataset argument or implicit selection")
        return self


class WheelRepository(Schema):
    """A local snapshot carried in the same immutable dataset as the tasks."""

    repository: Mirror
    directory: Name
    wheels: dict[Text, SHA] = Field(min_length=1)
    requested: dict[Name, list[Name]] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if any(
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._+-]*[.]whl", name) for name in self.wheels
        ):
            raise ValueError("use wheel filenames without paths")
        for requirements in self.requested.values():
            if not requirements or len(
                {re.sub(r"[-_.]+", "-", r.lower()) for r in requirements}
            ) != len(requirements):
                raise ValueError("specify each requested distribution exactly once per task")
        return self


class Recipe(Versioned):
    definition: Definition
    environment: Environment
    source: Source
    venv: Text
    platform: Platform
    required_version: Text | None = None
    harbor: Harbor | None = None
    evalscope: EvalScope | None = None
    changes: dict[Text, Text] = Field(default_factory=dict)
    verifier_repository: WheelRepository | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @model_validator(mode="after")
    def consistent(self) -> Self:
        bm = self.definition
        if bm.revision != self.environment.revision:
            raise ValueError("environment revision differs from benchmark")
        if bool(self.harbor) == bool(self.evalscope) or bm.provider != (
            "harbor" if self.harbor else "evalscope"
        ):
            raise ValueError("expected exactly the adapter named by the definition")
        if self.source.harbor and not self.harbor:
            raise ValueError("Harbor exports require the Harbor adapter")
        for release in (self.source.harbor, self.harbor.official if self.harbor else None):
            if release and (
                release.split("@")[-1] in ("head", "latest", "main")
                or release.split("@")[-1] != bm.revision
            ):
                raise ValueError("use the exact release from the benchmark definition")
        if self.harbor and self.harbor.official and self.harbor.official != self.source.harbor:
            raise ValueError("official configuration and dataset release differ")
        roles = self.environment.network
        if self.harbor:
            if set(roles) != {"agent", "verifier"}:
                raise ValueError("declare the agent and verifier separately")
            if bm.task_timeout_seconds or bm.tool_budget:
                raise ValueError("Harbor task files own the agent, tool and verification budgets")
        elif roles != {"runner": "offline"}:
            raise ValueError("the EvalScope process requires an offline runner")
        if (
            (self.harbor and self.harbor.agent_options)
            or (
                self.evalscope
                and (self.evalscope.dataset_args or self.evalscope.episode_memory_mib)
            )
        ) and not self.changes:
            raise ValueError("document native overrides in changes")
        if (
            self.environment.verifier_mirror
            or self.verifier_repository
            or "dependency_mirror" in roles.values()
        ) and not (
            self.harbor
            and self.harbor.local_protocol
            and not self.source.harbor
            and self.environment.verifier_mirror
            and self.verifier_repository
            and roles.get("verifier") == "dependency_mirror"
            and roles.get("agent") != "dependency_mirror"
            and self.changes.get("verifier_mirror")
        ):
            raise ValueError("an unverified mirror cannot replace the published verifier network")
        return self

    @property
    def uses_docker(self) -> bool:
        return self.harbor is not None or (
            self.evalscope is not None
            and self.evalscope.dataset in {"scicode_verified", "loca_bench_256k"}
        )

    def identity(self) -> dict[str, Any]:
        data = self.model_dump(exclude={"venv"})
        if self.source.directory:
            data["source"]["directory"] = "local"
        return data


class Packages(Schema):
    python: Text
    interpreter: SHA
    versions: dict[Text, Text]
    files: SHA


class Image(Schema):
    id: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    alias: Text
    origin: Text | None = None
    registry: list[Text] = Field(default_factory=list)
    platform: Platform
    size: int = Field(ge=0)
    build: SHA | None = None
    bases: list[Text] = Field(default_factory=list)
    certificate: Text | None = Field(default=None, exclude_if=lambda value: value is None)


class Unit(Schema):
    task: Task
    path: Text | None = None
    native: dict[str, Any]
    network: dict[str, Any]
    images: dict[Text, Text] = Field(default_factory=dict)
    samples: dict[Text, list[Text]] = Field(default_factory=dict)


class Manifest(Versioned):
    adapter: Literal["native-1"] = "native-1"
    recipe: Recipe
    dataset: DatasetRef
    bytes: Positive
    packages: Packages
    applications: dict[Text, Text]
    configuration: dict[str, Any]
    images: dict[Text, Image]
    units: dict[Text, Unit] = Field(min_length=1)

    @model_validator(mode="after")
    def linked(self) -> Self:
        if self.recipe.venv != "external" or self.recipe.source.directory not in {None, "local"}:
            raise ValueError("local installation paths cannot enter a manifest")
        if self.recipe.definition.provider not in self.packages.versions:
            raise ValueError("application missing from package inventory")
        if self.recipe.definition.revision != self.dataset.revision:
            raise ValueError("dataset revision mismatch")
        if any(image.platform != self.recipe.platform for image in self.images.values()):
            raise ValueError("wrong image platform")
        repo = self.recipe.verifier_repository
        if repo and set(repo.requested) != set(self.units):
            raise ValueError("mirror task roster differs from the prepared tasks")
        for name, unit in self.units.items():
            if repo:
                from .wheelhouse import validate_plan

                validate_plan(unit, repo)
            elif "wheelhouse" in unit.network.get("verifier", {}):
                raise ValueError("unexpected verifier package inventory")
            if name != unit.task.id or set(unit.images.values()).difference(self.images):
                raise ValueError("invalid native unit references")
            if self.recipe.harbor and (not unit.path or not unit.images):
                raise ValueError("missing Harbor environment")
            if self.recipe.evalscope and self.recipe.uses_docker and not unit.images:
                raise ValueError("missing EvalScope sandbox")
            if self.recipe.evalscope and (not unit.samples or not all(unit.samples.values())):
                raise ValueError("missing EvalScope selection")
        return self

    def refs(self, task: str | None = None) -> list[ImageRef]:
        refs: dict[tuple[str, str], ImageRef] = {}
        for name, unit in self.units.items():
            if task is None or name == task:
                for role, key in unit.images.items():
                    item = self.images[key]
                    refs[role, item.id] = ImageRef(
                        role=role, platform=item.platform, reference=item.id
                    )
        return list(refs.values())


class Locked(Versioned):
    sha256: SHA
    manifest: Manifest

    @model_validator(mode="after")
    def verify(self) -> Self:
        if self.sha256 != digest(self.manifest.model_dump()):
            raise ValueError("initialization manifest checksum mismatch")
        return self

    @classmethod
    def seal(cls, manifest: Manifest) -> Self:
        return cls(sha256=digest(manifest.model_dump()), manifest=manifest)


class Binding(Schema):
    lock: Text
    venv: Text | None = None


def checked_path(value: str) -> str:
    if (
        value.startswith("/")
        or "\\" in value
        or any(p in {"", ".", ".."} for p in value.split("/"))
    ):
        raise Invalid("expected normalized relative artifact path")
    return value
