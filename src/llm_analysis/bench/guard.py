"""Per-attempt Docker socket for a trusted, external CLI.

This is an infrastructure policy check inside the worker trust boundary. It is
not a general sandbox for untrusted host applications.
"""

import asyncio
import contextlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import h11

from ..files import (
    IntegrityError,
    Invalid,
    canonical,
    file_digest,
    joined,
    loads,
    mkdir,
    now,
    write_json,
)
from ..monitoring import Activity
from . import loca, mirror, network
from .models import Manifest, Unit
from .namespace import pipe
from .ownership import OWNER, ROLE, SLICE, Container, cpu_limit, object_info, started
from .streams import Peer, Server

SOCKET = Path("/var/run/docker.sock")


def split(target: bytes) -> str:
    path = unquote(urlsplit(target.decode("ascii")).path)
    if not path.startswith("/") or "//" in path or any(p in (".", "..") for p in path.split("/")):
        raise Invalid("Invalid Docker route")
    return re.sub(r"^/v\d+\.\d+(?=/)", "", path)


class Guard:
    def __init__(self, owner: str, root: Path, store: Path, manifest: Manifest, unit: Unit):
        self.activity: Activity | None = None
        self.owner = owner
        self.root = root.resolve()
        self.store = store
        self.unit = unit
        self.manifest = manifest
        self.projects: dict[str, str] = {}
        self.containers: dict[str, Container] = {}
        self.samples: dict[str, dict] = {}
        self.sampling = asyncio.Lock()
        self.concurrency: Callable[[], dict[str, int]] = dict
        self.events: list[dict[str, Any]] = []
        self.denied: list[str] = []
        self.allowed = {manifest.images[key].id for key in unit.images.values()}
        self.executions: set[str] = set()
        self.network_bindings: list[dict] = []
        self.roles: set[tuple[str, str]] = set()
        self.create_lock = asyncio.Lock()
        self.episode_oom = asyncio.Event()
        self.changes: list[dict] = []
        self.checked: dict[str, dict] = {}
        self.socket = Server(root / "docker.sock", self.handle)

    def bindings(self, request: dict) -> str:
        selected = request["Image"]
        labels = request.get("Labels") or {}
        service = labels.get("com.docker.compose.service")
        project = labels.get("com.docker.compose.project")
        options = {}
        for role, key in self.unit.images.items():
            item = self.manifest.images[key]
            if selected in (item.id, item.alias):
                options[role] = item
        if not options:
            raise Invalid("Uninitialized image")
        if self.manifest.recipe.evalscope:
            if len(options) != 1 or service or project:
                raise Invalid("Ambiguous sandbox ownership")
            role = next(iter(options))
        elif "infrastructure/probe" in options and not service:
            role = "infrastructure/probe"
        elif (
            "infrastructure/egress" in options and service == "harbor-docker-egress-control-sidecar"
        ):
            role = "infrastructure/egress"
        else:
            if not project or not service:
                raise Invalid("A Compose service identity is required")
            if project not in self.projects:
                phase = "agent" if not self.projects else "verifier"
                if phase in self.projects.values() or (
                    phase == "verifier" and not self.unit.native.get("verifier_environment")
                ):
                    raise Invalid("Unexpected additional Compose environment")
                self.projects[project] = phase
            role = self.projects[project] + "/" + service
        if role == network.EGRESS and project not in self.projects:
            if not project or (self.projects and not self.unit.native.get("verifier_environment")):
                raise Invalid("Unexpected network project")
            self.projects[project] = "agent" if not self.projects else "verifier"
        if role not in options:
            raise Invalid("Service image differs from the prepared role")
        # A tag change after qualification must not change the root filesystem.
        request["Image"] = options[role].id
        return role

    def create(self, request: dict) -> str:
        role = self.bindings(request)
        cfg = request.get("HostConfig") or {}
        if cfg.get("CgroupParent") not in (None, "", SLICE):
            raise Invalid("Explicit alternate cgroup parent")
        if (
            cfg.get("Privileged")
            # Harbor uses docker run --rm for its short-lived kernel capability probe.
            or (cfg.get("AutoRemove") and role != "infrastructure/probe")
            or cfg.get("VolumesFrom")
            or cfg.get("Devices")
            or cfg.get("NetworkMode") == "host"
            or cfg.get("PidMode") == "host"
            or cfg.get("IpcMode") == "host"
        ):
            raise Invalid("Unverified host resource access")
        cfg["CgroupParent"] = SLICE
        mounts = [(value.split(":")[0], "auto") for value in (cfg.get("Binds") or [])]
        mounts.extend((m.get("Source", ""), m["Type"]) for m in cfg.get("Mounts") or [])
        for source, kind in mounts:
            if kind == "tmpfs":
                continue
            if kind == "bind" or source.startswith("/"):
                if not Path(source).resolve().is_relative_to(self.root):
                    raise Invalid("Unexpected bind outside private scratch")
            elif source:
                object_info("volume", source, self.owner)
        if self.manifest.recipe.verifier_repository:
            mirror.configure(
                self.root, self.manifest.recipe.verifier_repository, role, request, cfg
            )
        labels = request.get("Labels") or {}
        if OWNER in labels or ROLE in labels:
            raise Invalid("Unexpected ownership labels")
        if not role.startswith("infrastructure/"):
            domain, service = role.split("/", 1)
            key = domain if service == "main" else domain + "-" + service
            req = self.unit.task.requirements
            assert req
            component = next((c for c in req.phases[domain] if c.id == key), None)
            if component is None:
                raise Invalid("No matching resource reservation for this service")
            mem = component.maximum.memory_mib
            if mem and cfg.get("Memory") != mem * 1048576:
                raise Invalid("Published RAM limit was not applied")
            cpu = component.maximum.cpu_vcpu
            if cpu and abs((cpu_limit(cfg) or 0) - cpu) > 0.001:
                raise Invalid("Published CPU limit was not applied")
        if self.manifest.recipe.evalscope:
            if (
                self.roles
                or mounts
                or cfg.get("NetworkMode") != "none"
                or cfg.get("PortBindings")
                or cfg.get("PublishAllPorts")
                or cfg.get("CapAdd")
                or (request.get("NetworkingConfig") or {}).get("EndpointsConfig")
            ):
                raise Invalid("Expected one isolated grading sandbox")
            domain = role.split("/")[0]
            if role == "agent/main":
                if (
                    request.get("Cmd") != loca.COMMAND
                    or request.get("WorkingDir") != "/workspace"
                    or request.get("Entrypoint")
                ):
                    raise Invalid("Unrecognized offline agent")
                directory = self.root / "relay"
                if (
                    directory.is_symlink()
                    or not (directory / "model.sock").is_socket()
                    or (directory / "model.sock").is_symlink()
                    or (directory / "namespace.py").is_symlink()
                    or file_digest(directory / "namespace.py")
                    != self.unit.native["protocol"]["bridge"]
                    or {f.name for f in directory.iterdir()} != {"namespace.py", "model.sock"}
                    or ":" in str(directory)
                ):
                    raise Invalid("Missing scoped model relay")
                cfg["Binds"] = [f"{directory}:{loca.MOUNT}:ro"]
            self.roles.add((domain, role))
            self.network_bindings.append({"domain": domain, "role": role, "mode": "none"})
        elif role != "infrastructure/probe":
            project = labels[network.PROJECT]
            domain = self.projects[project]
            if (domain, role) in self.roles:
                raise Invalid("Unexpected extra service instance")
            self.roles.add((domain, role))
            helper = self.unit.images.get(network.EGRESS)
            self.network_bindings.append(
                network.check(
                    self.unit,
                    self.owner,
                    domain,
                    role,
                    request,
                    self.manifest.images[helper].id if helper else None,
                )
            )
        labels.update({OWNER: self.owner, ROLE: role})
        request["Labels"] = labels
        request["HostConfig"] = cfg
        return role

    def authorize(
        self, method: str, path: str, body: bytes, evidence: dict[str, Any] | None = None
    ) -> tuple[bytes, str | None]:
        if method in {"GET", "HEAD"} and re.fullmatch(
            r"/(?:_ping|version|info|events|system/df|containers/[^/]+(?:/(?:json|logs|archive|changes|stats|top))?|images/.+|networks(?:/[^/]+)?|volumes(?:/[^/]+)?|exec/[^/]+/json|distribution/[^/]+/json)",
            path,
        ):
            if path.startswith("/distribution/"):
                raise Invalid("Registry discovery during execution")
            return body, None
        if method == "POST" and path in (
            "/networks/create",
            "/volumes/create",
            "/containers/create",
        ):
            request = loads(body)
            if path == "/containers/create":
                role = self.create(request)
            else:
                role = "infrastructure/" + path.split("/")[1]
                labels = request.get("Labels") or {}
                if OWNER in labels or not labels.get("com.docker.compose.project"):
                    raise Invalid("Expected private Compose project")
                request["Labels"] = {**labels, OWNER: self.owner, ROLE: role}
            return canonical(request), role
        match = re.fullmatch(
            r"/containers/([^/]+)(?:/(start|stop|wait|kill|resize|exec|attach|archive))?", path
        )
        if match:
            name, action = match.groups()
            if name in {"prune", "create", "json"} or (action is None and method != "DELETE"):
                raise Invalid("Global Docker operations are forbidden")
            obj = object_info("container", name, self.owner)
            role = obj["Config"]["Labels"][ROLE]
            repo = self.manifest.recipe.verifier_repository
            if repo and role == "verifier/main" and method == "POST":
                if action == "start":
                    mirror.attest(self.root, repo, self.unit, obj, self.store)
                elif action == "exec":
                    mirror.check_overrides(loads(body).get("Env") or [])
            if evidence is not None and (method == "DELETE" or action in ("stop", "kill")):
                evidence["container"] = obj["Id"]
            if (
                (method == "PUT" and action == "archive")
                or (method == "POST" and action not in (None, "archive"))
                or (
                    method == "DELETE"
                    and not action
                    and (
                        role == "infrastructure/probe"
                        or (
                            role in {"verifier/main", "agent/main"}
                            and self.manifest.recipe.evalscope
                        )
                    )
                )
            ):
                return body, role
        match = re.fullmatch(r"/exec/([a-f0-9]+)/(?:start|resize)", path)
        if method == "POST" and match and match[1] in self.executions:
            return body, None
        raise Invalid("Docker operation outside the verified trial")

    def record(self, raw: dict) -> None:
        self.events.append(raw)
        write_json(self.store / "docker" / f"{len(self.events):06}.json", raw, replace=False)

    def _capture(self, item: Container, closing: bool, counts: dict[str, int]) -> dict:
        current = item.sample()
        current.update(counts)
        current["closing"] = closing
        current["domain"] = (
            self.projects.get(item.project or "")
            if item.role.startswith("infrastructure/")
            else item.role.split("/")[0]
        )
        path = self.store / "containers" / (item.id + ".jsonl")
        mkdir(path.parent)
        with path.open("ab") as log:
            log.write(canonical(current) + b"\n")
        return current

    async def sample(self, item: Container, *, closing: bool = False) -> None:
        async with self.sampling:
            try:
                current = await joined(self._capture, item, closing, self.concurrency())
            except Invalid:
                self.record(
                    {
                        "at": now(),
                        "blocked": "unverified_cgroup",
                        "affected": item.role,
                        "container": item.id,
                        "domain": self.projects.get(item.project or ""),
                    }
                )
                raise
            # Keep only the live reading. The append-only journal owns history.
            self.samples[item.id] = current
            if (
                self.manifest.recipe.evalscope
                and item.role == "agent/main"
                and current["events"].get("oom_kill")
            ):
                self.episode_oom.set()

    async def observe(self, *, closing: bool = False, ident: str | None = None) -> None:
        for item in list(self.containers.values()):
            if ident is not None and item.id != ident:
                continue
            try:
                await self.sample(item, closing=closing)
            except FileNotFoundError:
                # A stopped container can lose its scope before the next sample.
                self.containers.pop(item.id, None)
            except (Invalid, OSError, ValueError, KeyError):
                self.denied.append("unverified_cgroup")
                return

    async def verify_network(self) -> None:
        for change in self.changes:
            if not change.get("verified"):
                change["verified"] = await asyncio.to_thread(network.confirm, self.owner, change)
        self.save_network()

    def save_network(self) -> None:
        write_json(
            self.store / "network.json",
            {"bindings": self.network_bindings, "transitions": self.changes},
        )

    async def monitor(self) -> None:
        while not self.denied:
            await self.observe()
            await asyncio.sleep(0.25)

    async def handle(self, peer: Peer, request: h11.Request, body: bytes) -> None:
        path = split(request.target)
        method = request.method.decode("ascii")
        item: dict[str, Any] = {"at": now(), "method": method, "path": path}
        try:
            if path == "/containers/create":
                async with self.create_lock:
                    content, role = await asyncio.to_thread(self.authorize, method, path, body)
            else:
                content, role = await asyncio.to_thread(self.authorize, method, path, body, item)
            item["role"] = role or ""
            if role and (
                method == "DELETE" or (method == "POST" and path.endswith(("/stop", "/kill")))
            ):
                await self.observe(closing=True, ident=item["container"])
            if self.manifest.recipe.evalscope and role == "verifier/main":
                if method == "PUT" and path.endswith("/archive"):
                    from .enclave import upload

                    item["script"] = upload(content)
                if method == "POST" and path.endswith("/exec"):
                    command = loads(content).get("Cmd") or []
                    item["scripts"] = re.findall(
                        r"/tmp/([a-zA-Z0-9._-]+[.]py)\b", " ".join(command)
                    )
            if (
                self.manifest.recipe.evalscope
                and role == "agent/main"
                and method == "POST"
                and path.endswith("/exec")
            ):
                item["command"] = loads(content)["Cmd"]
            if (
                method == "DELETE"
                and role in {"agent/main", "verifier/main"}
                and self.manifest.recipe.evalscope
            ):
                # ms-enclave can request removal during pool teardown. Keep the stopped
                # container until its terminal state and the native output are verified.
                ident = path.split("/")[2]
                info = await asyncio.to_thread(object_info, "container", ident, self.owner)
                if info["State"]["Running"]:
                    from .images import docker

                    await asyncio.to_thread(docker, ["container", "stop", info["Id"]])
                self.record({**item, "deferred_until_collection": True})
                await peer.begin(204, "application/json")
                await peer.finish()
                return
            if path == "/containers/create":
                self.save_network()
            if method == "POST" and role == network.EGRESS and path.endswith("/exec"):
                command = loads(content).get("Cmd") or []
                if command and command[0] == "network-policy":
                    current = await asyncio.to_thread(
                        object_info, "container", path.split("/")[2], self.owner
                    )
                    project = current["Config"]["Labels"][network.PROJECT]
                    domain = self.projects[project]
                    policy = network.instruction(command)
                    if policy not in network.policies(self.unit, domain):
                        raise Invalid("Unapproved network policy transition")
                    item["transition"] = {
                        "domain": domain,
                        "policy": policy,
                        "container": current["Id"],
                    }
            if method == "POST" and path.endswith("/start") and path.startswith("/exec/"):
                token = path.split("/")[2]
                if token in self.checked:
                    self.changes.append(self.checked.pop(token))
                    self.save_network()
            await self.forward(peer, request, content, path, role, item)
            if path.startswith("/exec/") and path.endswith(("/start", "/json")):
                ident = path.split("/")[2]
                if any(c["id"] == ident and not c.get("verified") for c in self.changes):
                    await self.verify_network()
        except (Invalid, IntegrityError, ValueError, KeyError, StopIteration, TypeError) as error:
            reason = (
                str(error) if isinstance(error, (Invalid, IntegrityError)) else type(error).__name__
            )
            self.denied.append(reason)
            self.record({**item, "blocked": reason})
            if not peer.sent:
                await peer.json(403, {"message": "Trial policy blocked this operation"})

    async def forward(
        self, peer: Peer, request: h11.Request, body: bytes, path: str, role: str | None, item: dict
    ) -> None:
        reader, writer = await asyncio.open_unix_connection(SOCKET)
        try:
            headers = [
                (k, v)
                for k, v in request.headers
                if k not in (b"content-length", b"transfer-encoding", b"expect", b"connection")
            ]
            upgrade = any(k == b"upgrade" for k, _ in headers)
            headers.extend(
                [
                    (b"connection", b"Upgrade" if upgrade else b"close"),
                    (b"content-length", str(len(body)).encode()),
                ]
            )
            outgoing = h11.Connection(h11.CLIENT)
            writer.write(
                outgoing.send(
                    h11.Request(method=request.method, target=request.target, headers=headers)
                )
                or b""
            )
            if body:
                writer.write(outgoing.send(h11.Data(data=body)) or b"")
            writer.write(outgoing.send(h11.EndOfMessage()) or b"")
            await writer.drain()
            head = await reader.readuntil(b"\r\n\r\n")
            status = int(head.split()[1])
            item["status"] = status
            if (
                status in (200, 201, 204)
                and path.startswith("/containers/")
                and path.endswith("/start")
                and role != "infrastructure/probe"
            ):
                container = await asyncio.to_thread(
                    started, path.split("/")[2], self.owner, self.allowed
                )
                await self.sample(container)
                self.containers[container.id] = container
                if self.activity and container.role.split("/")[0] in ("agent", "verifier"):
                    self.activity.mark(container.role.split("/")[0], "container")
            inspecting = (
                self.manifest.recipe.evalscope is not None
                and self.manifest.recipe.evalscope.dataset == loca.NAME
                and status == 200
                and path.startswith("/exec/")
                and path.endswith("/json")
                and request.method == b"GET"
                and path.split("/")[2] in self.executions
            )
            waiting_for_exec = (path.endswith("/exec") and status == 201) or inspecting
            if not waiting_for_exec:
                self.record(item)
            peer.sent = True
            peer.writer.write(head)
            if status == 101:
                await peer.writer.drain()
                await asyncio.gather(pipe(peer.reader, writer), pipe(reader, peer.writer))
            elif waiting_for_exec:
                payload = await reader.read()
                result = h11.Connection(h11.CLIENT)
                result.send(h11.Request(method="POST", target="/", headers=[("host", "docker")]))
                result.send(h11.EndOfMessage())
                result.receive_data(head + payload)
                data = bytearray()
                while True:
                    event = result.next_event()
                    if isinstance(event, h11.Data):
                        data.extend(event.data)
                    elif isinstance(event, h11.EndOfMessage):
                        break
                    elif event is h11.NEED_DATA:
                        raise Invalid("Incomplete exec identity")
                reply = loads(bytes(data))
                if inspecting:
                    key = path.split("/")[2]
                    if reply.get("ID") != key or reply.get("ContainerID") not in self.samples:
                        raise Invalid("Ambiguous native exec result")
                    item["execution"] = {
                        "id": key,
                        "container": reply["ContainerID"],
                        "running": reply["Running"],
                        "exit": reply["ExitCode"],
                    }
                    self.record(item)
                else:
                    exec_id = reply["Id"]
                    item["exec_id"] = exec_id
                    self.record(item)
                    self.executions.add(exec_id)
                    if "transition" in item:
                        prefix = request.target.decode("ascii").split("/containers/", 1)[0]
                        self.checked[exec_id] = {
                            **item["transition"],
                            "id": exec_id,
                            "path": prefix + "/exec/" + exec_id + "/json",
                        }
                peer.writer.write(payload)
                await peer.writer.drain()
            else:
                await pipe(reader, peer.writer)
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()
