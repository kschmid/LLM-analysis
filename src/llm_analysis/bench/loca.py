"""LOCA ReAct episodes through EvalScope's native application and CLI."""

import copy
import io
import json
import re
import subprocess
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path

from ..artifacts import DatasetCache
from ..config import Component, Requirements, WorkerRequirements
from ..files import (
    IntegrityError,
    Invalid,
    atomic_bytes,
    canonical,
    digest,
    file_digest,
    loads,
    read_json,
    regular,
    write_json,
)
from . import enclave, host, images, ownership
from .models import Locked, Manifest, Recipe, Unit

NAME = "loca_bench_256k"
BUDGET = 500
CONTEXT = 262144
SECONDS = 60
LAYER = r"""ENV TIKTOKEN_CACHE_DIR=/opt/llm-analysis/tiktoken
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"
RUN for tool in @modelcontextprotocol/server-memory @modelcontextprotocol/server-filesystem; do npm exec --yes --package="$tool" -- true || exit 1; done
ENV npm_config_offline=true UV_OFFLINE=1
RUN --network=none for tool in @modelcontextprotocol/server-memory @modelcontextprotocol/server-filesystem; do npm exec --yes --package="$tool" -- true || exit 1; done
RUN printf 'offline=true\n' >> /root/.npmrc && mkdir -p /root/.config/uv && printf 'offline = true\n' > /root/.config/uv/uv.toml
RUN python -m pip uninstall -y mcp mcp-types fastmcp fastmcp-slim excel-mcp-server && python -m pip install --no-cache-dir 'mcp>=1,<2' 'fastmcp>=2,<3' excel-mcp-server && python -m pip check
RUN --network=none cd /opt/loca && python -c "from mcp.server import Server; assert callable(Server.list_tools); from inference.run_react import run_config_combinations"
RUN for tool in cli-mcp-server pdf-tools-mcp; do UV_OFFLINE=0 uv tool install --python 3.12 --with 'mcp>=1,<2' "$tool" || exit 1; done
RUN cd /opt/loca/mcp_convert && export UV_OFFLINE=0 && uv lock --upgrade-package 'mcp<2' && uv sync --locked
RUN --network=none uv --directory /opt/loca/mcp_convert run python -c "from mcp.server import Server; assert callable(Server.list_tools); import pandas"
RUN --network=none for tool in cli-mcp-server pdf-tools-mcp; do ALLOWED_DIR=/workspace ALLOWED_COMMANDS=ls uvx "$tool" --help </dev/null >/dev/null || exit 1; done
"""
# A single socket in a networkless container. The assigned model and credentials
# stay with the host relay. The process sees only its local placeholder.
MOUNT = "/run/llm-analysis"
SOCKET = MOUNT + "/model.sock"
BRIDGE = MOUNT + "/namespace.py"
COMMAND = ["python", "-I", "-B", BRIDGE, SOCKET]


def bridge(scratch: Path, sockets: Path) -> Path:
    # Docker reconstructs bind mounts when copying files from a stopped
    # container. A single socket disappears at shutdown, a private directory
    # survives until the archive has been checked and the sandbox released.
    path = scratch.resolve() / "relay"
    path.mkdir(mode=0o700)
    atomic_bytes(
        path / "namespace.py", Path(__file__).with_name("namespace.py").read_bytes(), replace=False
    )
    short = sockets / "relay"
    short.symlink_to(path, target_is_directory=True)
    return short


def protocol(recipe: Recipe) -> dict:
    definition = recipe.definition
    spec = recipe.evalscope
    assert spec
    if definition.requirements.streams != 1:
        raise Invalid("LOCA requires one serial stream")
    if definition.generation.published_token_limits:
        raise Invalid("No published generation cap applies to this LOCA 256K protocol")
    params = spec.dataset_args.get("extra_params", {})
    if (
        definition.tool_budget != BUDGET
        or params.get("max_tool_uses", BUDGET) != BUDGET
        or params.get("max_context_size", CONTEXT) != CONTEXT
    ):
        raise Invalid("LOCA 256K requires the native 262144 context and 500-tool budget")
    seconds = definition.request_timeout_seconds or SECONDS
    episode = definition.task_timeout_seconds or 3600
    if definition.request_timeout_policy and definition.request_timeout_policy.kind != "framework":
        raise Invalid("The LOCA request deadline belongs to the original client")
    if seconds != SECONDS:
        raise Invalid("The installed ReAct client uses a fixed 60-second transport deadline")
    if params.get("harness_timeout", episode) != episode or (
        episode != 3600 and not recipe.changes.get("timing")
    ):
        raise Invalid("Declare the separate timing protocol and matching episode deadline")
    return {
        "context": CONTEXT,
        "tools": BUDGET,
        "request_seconds": seconds,
        "episode_seconds": episode,
        "clock_source": "LOCA HTTP client and EvalScope harness",
        "tool_policy": "guarded-batch-v1",
        "history_output_reserve": 0,
        "wire_generation": "remaining_context_with_endpoint_ceiling",
        "environment": "offline-mcp1",
        "overlay": digest(LAYER),
        "bridge": file_digest(Path(__file__).with_name("namespace.py")),
    }


def materialize(stage: Path, selection: dict) -> None:
    name = selection["directory"]
    if not re.fullmatch("episode-[0-9]+", name):
        raise Invalid("Unrecognized episode path")
    directory = stage / name
    directory.mkdir()
    # Only the one unmodified source row is visible to the original data loader.
    write_json(directory / "default_test.jsonl", selection["row"], replace=False)


def selections(
    whole: dict,
    recipe: Recipe,
    venv: Path,
    stage: Path,
    alias: str,
    check: Callable[[dict, dict], dict],
) -> dict[str, dict]:
    assert recipe.evalscope
    ram = recipe.evalscope.episode_memory_mib
    if set(ram).difference(whole["samples"]) or (ram and "benchmark_memory" in whole["sandbox"]):
        raise Invalid(
            "Memory settings require a selected environment without a benchmark-owned limit"
        )
    selected: list[tuple[str, str, int, dict, dict]] = []
    names = []
    for subset, ids in whole["samples"].items():
        rows = whole["episodes"][subset]
        if len(rows) != len(ids):
            raise Invalid("Inconsistent source episode count")
        for idx, row in enumerate(rows):
            config = loads(row["configuration_json"])
            if not isinstance(config, dict) or not isinstance(config.get("env_params"), dict):
                raise Invalid("LOCA requires an environment configuration")
            ToolBudget(config)
            seed = config["env_params"].get("seed")
            if not (
                row["name"] == subset == config["name"]
                and re.fullmatch(r"[a-zA-Z0-9_]+", subset)
                and row["env_class"] == config["env_class"]
                and type(seed) is int
            ):
                raise Invalid("Unexpected native episode")
            key = f"{subset}.{seed}"
            n = len(selected)
            selection = {"directory": f"episode-{n}", "row": row, "source_id": ids[idx]}
            materialize(stage, selection)
            request = copy.deepcopy(whole["requested"])
            args = request["dataset_args"][NAME]
            args.update(subset_list=[subset], local_path=selection["directory"])
            # This argument is used inside LOCA's history trimmer. The relay removes
            # the placeholder before counting or sending an endpoint request.
            request.setdefault("generation_config", {}).update(max_tokens=0, timeout=SECONDS)
            request["sandbox"]["default_config"].update(image=alias, command=COMMAND)
            if subset in ram:
                settings = whole["sandbox"]["settings"]
                default = enclave.limits(settings).memory_mib
                if not default or ram[subset] < default:
                    raise Invalid("Do not reduce the provider sandbox memory limit")
                request["sandbox"]["default_config"]["memory_limit"] = f"{ram[subset]}m"
            filename = f"trial-{n}.json"
            write_json(stage / filename, request)
            names.append(filename)
            selected.append((key, subset, idx, selection, request))
    write_json(stage / "episode-list.json", names)
    replies = host.probe(venv, stage, "loca-units", "episode-list.json")["units"]
    if not selected or len(selected) != len(replies):
        raise Invalid("Unexpected LOCA episode coverage")
    result = {}
    for (key, subset, idx, selection, request), reply in zip(selected, replies, strict=True):
        data = check(request, reply)
        expected = copy.deepcopy(whole["sandbox"])
        expected["settings"].update(image=alias, command=COMMAND)
        if subset in ram:
            expected["settings"]["memory_limit"] = f"{ram[subset]}m"
        if (
            key in result
            or data["episodes"] != {subset: [selection["row"]]}
            or data["identities"] != {subset: [whole["identities"][subset][idx]]}
            or data["sandbox"] != expected
            or data["definition"]["extra_params"] != whole["definition"]["extra_params"]
        ):
            raise Invalid("Original episode changed under native selection")
        data["selection"] = selection
        data["protocol"] = protocol(recipe)
        result[key] = data
    return result


def resolve(recipe: Recipe, data: dict, manager: images.Images) -> tuple[Requirements, dict, dict]:
    policy = protocol(recipe)
    spec = data["sandbox"]
    settings = spec["settings"]
    expected = data["definition"]["extra_params"]
    if (
        "docker" not in data["definition"].get("execution_environments", [])
        or settings["working_dir"] != "/workspace"
        or set(settings.get("tools_config") or {}) != {"shell_executor"}
        or expected.get("max_tool_uses") != policy["tools"]
        or expected.get("max_context_size") != policy["context"]
        or expected.get("harness_timeout") != policy["episode_seconds"]
    ):
        raise Invalid("Installed LOCA defaults are incompatible")
    component = Component(id="agent", kind="sandbox", maximum=enclave.limits(settings))
    required = Requirements(
        context=CONTEXT,
        streams=1,
        worker=WorkerRequirements(
            os="linux", arch=host.native_arch(recipe.platform), capabilities=["docker"]
        ),
        phases={"agent": [component, Component(id="request", kind="api_request")]},
    )
    source = manager.stage / "provider-build"
    if file_digest(source / "Dockerfile") != spec["dockerfile"]:
        raise IntegrityError("LOCA build definition changed")
    base = manager.build(source, source / "Dockerfile", {})
    key = base
    if base in manager.items:
        overlay = manager.stage / "loca-build"
        overlay.mkdir()
        file = overlay / "Dockerfile"
        file.write_text("FROM " + manager.items[base].alias + "\n" + LAYER, encoding="utf-8")
        key = manager.build(overlay, file, {})
    return (
        required,
        {"agent/main": key},
        {"agent": {"mode": "offline", "source": "sandbox.default_config.network_enabled"}},
    )


def resources(default: Requirements, data: dict) -> Requirements:
    requirements = default.model_copy(deep=True)
    settings = data["sandbox"]["settings"]
    if settings.get("command") != COMMAND:
        raise Invalid("Unexpected LOCA command")
    limits = enclave.limits({**settings, "command": None})
    requirements.phases["agent"][0].maximum = limits
    return requirements


def attest(data: dict, unit: Unit, manifest: Manifest) -> None:
    spec = data["sandbox"]
    if (
        spec != unit.native["sandbox"]
        or spec["settings"].get("image") != manifest.images[unit.images["agent/main"]].alias
        or unit.native["protocol"] != protocol(manifest.recipe)
    ):
        raise Invalid("LOCA command, image or policy drift")


def configuration(unit: Unit) -> dict:
    conf = loads(unit.native["selection"]["row"]["configuration_json"])
    if (
        set(unit.samples) != {conf["name"]}
        or sum(map(len, unit.samples.values())) != 1
        or unit.task.id != f"{conf['name']}.{conf['env_params']['seed']}"
        or not re.fullmatch(r"[a-zA-Z0-9_]+", conf["name"])
    ):
        raise Invalid("LOCA task identity changed")
    return conf


class ToolBudget:
    """Bound the executable prefix before the native wrapper handles a batch."""

    def __init__(self, configuration: dict):
        servers = configuration.get("mcp_servers")
        if not isinstance(servers, dict) or any(
            not isinstance(name, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]+", name)
            or not isinstance(server, dict)
            or type(server.get("enabled", True)) is not bool
            or not isinstance(server.get("params", {}), dict)
            or not isinstance(server.get("type", name), str)
            for name, server in servers.items()
        ):
            raise Invalid("Malformed LOCA MCP server configuration")
        self.required = {
            name
            for name, server in configuration["mcp_servers"].items()
            if server.get("enabled", True)
        }
        if not self.required:
            raise Invalid("Empty LOCA tool environment")
        if any(a.startswith(b + "_") for a in self.required for b in self.required if a != b):
            raise Invalid("Ambiguous LOCA server prefixes")
        self.claims = {
            name
            for name in self.required
            if configuration["mcp_servers"][name].get("type", name) == "claim_done"
        }
        self.used = 0
        self.overflow = False
        self.pending: str | None = None
        self.request_id = ""
        self.catalog: str | None = None
        self.names: set[str] = set()

    def request(self, body: dict) -> None:
        if self.overflow:
            raise Invalid("No further requests after an overflowing LOCA batch")
        if body.get("stream") or body.get("max_tokens") != 0 or not body.get("messages"):
            raise Invalid("Unexpected LOCA client request")
        tools = body.get("tools") or []
        names = {tool["function"]["name"] for tool in tools}
        if (
            len(names) != len(tools)
            or any(not any(n.startswith(server + "_") for n in names) for server in self.required)
            or not all(any(n.startswith(server + "_") for server in self.required) for n in names)
        ):
            raise Invalid("Required LOCA tool group unavailable")
        catalog = digest(sorted(tools, key=lambda t: t["function"]["name"]))
        if self.catalog and catalog != self.catalog:
            raise Invalid("LOCA tools changed during the episode")
        self.request_id = digest(body)
        if self.pending and self.request_id != self.pending:
            raise Invalid("Native LOCA retry changed its request")
        self.names = names
        self.catalog = catalog

    def counted(self, call: dict) -> bool:
        # The installed wrapper handles unknown tools and invalid JSON as
        # model mistakes without consuming an environment action.
        fields = call["function"]
        if fields["name"] not in self.names:
            return False
        raw = fields.get("arguments", "{}")
        if isinstance(raw, dict) or raw == "":
            return True
        try:
            json.loads(raw)
        except (ValueError, TypeError):
            return False
        return True

    def claimed(self, call: dict) -> bool:
        name = call["function"]["name"]
        return (
            self.counted(call)
            and "claim_done" in name
            and any(name.startswith(server + "_") for server in self.claims)
        )

    def deliver(self, packet: dict, record: dict) -> dict | None:
        if not self.catalog:
            raise Invalid("No verified LOCA catalog")
        result = copy.deepcopy(packet)
        (choice,) = result["choices"]
        message = choice["message"]
        if message.get("role") != "assistant":
            raise Invalid("Non-assistant LOCA answer")
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list):
            raise Invalid("Unexpected LOCA tool batch")
        finish = choice["finish_reason"]
        # The ReAct client retries these successful HTTP responses before
        # presenting anything to the environment. Preserve the generated tokens.
        if finish in ("length", "error") or (
            not calls and not (message.get("content") or "").strip()
        ):
            self.pending = self.request_id
            record["loca"] = {
                "catalog": self.catalog,
                "budget": BUDGET,
                "before": self.used,
                "after": self.used,
                "offered": len(calls),
                "delivered": 0,
                "blocked": 0,
                "discarded": finish if finish in ("length", "error") else "empty",
                "forwarded_message": digest(message),
            }
            return result
        self.pending = None
        before = self.used
        kept = 0
        seen = set()
        for call in calls:
            if not call.get("id") or call["id"] in seen:
                raise Invalid("Ambiguous LOCA tool identity")
            seen.add(call["id"])
            arguments = call["function"].get("arguments")
            if isinstance(arguments, dict):
                # The wrapper accepts both forms. Its result converter needs the
                # chat API's string form. Preserve the endpoint payload unchanged.
                call["function"]["arguments"] = canonical(arguments).decode()
            if self.counted(call):
                if self.used >= BUDGET:
                    break
                self.used += 1
            kept += 1
        dropped = len(calls) - kept
        if dropped:
            self.overflow = True
            message["tool_calls"] = calls[:kept]
        record["loca"] = {
            "catalog": self.catalog,
            "budget": BUDGET,
            "before": before,
            "after": self.used,
            "offered": len(calls),
            "delivered": kept,
            "blocked": dropped,
            "forwarded_message": digest(message) if not dropped or kept else None,
        }
        # A native direct final answer remains legal at exactly 500. Never
        # manufacture an answer, tool result, claim or grade for a refused batch.
        return result if not dropped or kept else None


def replay(
    native: Path, locked: Locked, unit: Unit, cache: DatasetCache, venv: Path, scratch: Path
) -> None:
    path = native / "episode" / "trajectory.json"
    dest = path.with_name("attribution.json")
    if not regular(path) or regular(dest):
        return
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as name:
        stage = Path(name)
        m = locked.manifest
        if host.packages(venv, m.recipe, stage) != m.packages or not cache.available(m.dataset):
            raise Invalid("LOCA verification requires the original adapter and data")
        proof = host.probe(
            venv, stage, "loca-replay", str(path.resolve()), unit.native["settings"]["model"]
        )
        write_json(dest, proof, replace=False)


def collect(native: Path, unit: Unit, owner: str) -> None:
    """Copy the upstream evaluator's own files before releasing the stopped sandbox."""
    states = read_json(native / "stopped.json")
    target = native / "episode"
    if states["owner"] != owner:
        raise IntegrityError("LOCA ownership changed during recovery")
    if len(states["containers"]) != 1:
        return
    state = states["containers"][0]
    if state["role"] != "agent/main":
        return
    ident = state["id"]
    info = ownership.object_info("container", ident, owner)
    if info["Id"] != ident or info["State"]["Running"]:
        raise IntegrityError("The LOCA sandbox is not quiescent")
    name = configuration(unit)["name"]
    source = f"output/tasks/{name}/state0/"
    files = {
        "config.json": "config.json",
        "config_react.json": "output/config_react.json",
        "task_mapping.json": "output/tasks/task_mapping.json",
        "token_stats.json": source + "token_stats.json",
        "all_trajectories.json": "output/all_trajectories.json",
        "results.json": "output/results.json",
        "eval.json": source + "eval.json",
        "trajectory.json": source + "trajectory.json",
        "env.log": source + "logs/env.log",
    }
    for filename, path in files.items():
        dest = target / filename
        if regular(dest):
            continue
        try:
            proc = subprocess.run(
                ["docker", "cp", f"{ident}:/workspace/{path}", "-"],
                env=images.docker_env(),
                capture_output=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            raise Invalid("Timed out preserving the LOCA evaluator evidence") from exc
        if proc.returncode:
            if (
                b"could not find the file" in proc.stderr.lower()
                or b"no such file" in proc.stderr.lower()
            ):
                continue
            raise Invalid("Docker could not preserve the LOCA evaluator evidence")
        try:
            content = read_member(proc.stdout, filename)
        except (tarfile.TarError, EOFError) as exc:
            raise Invalid("Corrupt LOCA evidence archive") from exc
        atomic_bytes(dest, content, replace=False)


def read_member(data: bytes, filename: str) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        entry = archive.next()
        if not entry or not entry.isreg() or entry.name != filename:
            raise Invalid("Unexpected LOCA evidence file")
        stream = archive.extractfile(entry)
        if not stream:
            raise Invalid("Missing LOCA file")
        content = stream.read()
        if archive.next() is not None or len(content) != entry.size:
            raise Invalid("Incomplete LOCA evidence file")
        return content
