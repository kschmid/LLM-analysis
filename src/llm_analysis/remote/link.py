"""An SSH stdio channel to a user-private worker socket. No inbound port required."""

import asyncio
import contextlib
import shlex
import socket
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

from ..files import CoreError, Invalid, canonical, loads
from ..installation import Remote
from ..service import address
from .protocol import MAX_LINE, Request


class LinkError(CoreError):
    """Only transport status codes, never raw connection details."""


def command(remote: Remote, *, maintenance: bool = False) -> list[str]:
    args = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ClearAllForwardings=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"ConnectTimeout={remote.timeout_seconds}",
    ]
    if remote.ssh_config:
        args += ["-F", remote.ssh_config]
    return [
        *args,
        "--",
        remote.host,
        shlex.join(
            [
                remote.executable,
                "--root",
                remote.root,
                "worker-storage" if maintenance else "worker-channel",
            ]
        ),
    ]


def bridge(root: Path) -> None:
    """On the worker, pass one request and response at a time without parsing credentials."""
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(str(address(root / ".llm-worker")))
        with sock.makefile("rb") as reader:
            while line := sys.stdin.buffer.readline(MAX_LINE):
                if not line.endswith(b"\n"):
                    raise Invalid("Incomplete worker command")
                sock.sendall(line)
                data = reader.readline(MAX_LINE)
                if not data.endswith(b"\n"):
                    raise Invalid("Incomplete worker reply")
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()


class Link:
    def __init__(
        self, remote: Remote, *, may_launch: Callable[[Request], Awaitable[bool]] | None = None
    ):
        self.remote = remote
        self.may_launch = may_launch
        self.lock = asyncio.Lock()
        self.process: asyncio.subprocess.Process | None = None

    async def close(self) -> None:
        process, self.process = self.process, None
        if not process:
            return
        if process.stdin:
            process.stdin.close()
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=2)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()

    async def exchange(self, request: Request, deadline: asyncio.Timeout) -> dict:
        data = canonical(request.model_dump())
        if len(data) >= MAX_LINE:
            raise LinkError("assignment_too_large")
        if self.process is None or self.process.returncode is not None:
            self.process = await asyncio.create_subprocess_exec(
                *command(self.remote),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                limit=MAX_LINE,
            )
        reader, writer = self.process.stdout, self.process.stdin
        assert reader and writer
        # A dispatch may have queued behind a heartbeat or an SSH handshake.
        # Apply controls at the last non-suspending point before transmission.
        if request.action == "dispatch" and self.may_launch:
            # The scheduler can be publishing another plan. Time spent waiting
            # for local state must never count as a failed worker transmission.
            loop = asyncio.get_running_loop()
            until = deadline.when()
            assert until is not None
            remaining = until - loop.time()
            if remaining <= 0:
                raise TimeoutError
            deadline.reschedule(None)
            allowed = await self.may_launch(request)
            deadline.reschedule(loop.time() + remaining)
            if not allowed:
                data = canonical(Request(action="observe", ticket=request.ticket).model_dump())
        writer.write(data + b"\n")
        await writer.drain()
        line = await reader.readline()
        if not line.endswith(b"\n"):
            raise LinkError("worker_unreachable")
        response = loads(line)
        if not isinstance(response, dict):
            raise LinkError("invalid_worker_reply")
        if isinstance(response.get("result"), dict):
            return response["result"]
        error = response.get("error")
        raise LinkError(
            error
            if error
            in ("worker_conflict", "invalid_assignment", "worker_io_error", "response_too_large")
            else "invalid_worker_reply"
        )

    async def __call__(self, request: Request) -> dict:
        async with self.lock:
            try:
                async with asyncio.timeout(self.remote.timeout_seconds) as deadline:
                    return await self.exchange(request, deadline)
            except (asyncio.CancelledError, LinkError):
                await self.close()
                raise
            except (OSError, ValueError, Invalid, TimeoutError):
                await self.close()
                raise LinkError("worker_unreachable") from None
