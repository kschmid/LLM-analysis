"""HTTP framing for private one-request connections in a trial's Unix socket directory."""

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import TracebackType

import h11

from ..files import Invalid, canonical


class Peer:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.reader = reader
        self.writer = writer
        self.protocol = h11.Connection(h11.SERVER, max_incomplete_event_size=65536)
        self.sent = False

    async def receive(self) -> tuple[h11.Request, bytes]:
        request = None
        body = bytearray()
        while True:
            event = self.protocol.next_event()
            if event is h11.NEED_DATA:
                self.protocol.receive_data(await self.reader.read(65536))
            elif isinstance(event, h11.Request):
                request = event
                if self.protocol.they_are_waiting_for_100_continue:
                    self.writer.write(
                        self.protocol.send(h11.InformationalResponse(status_code=100, headers=[]))
                        or b""
                    )
                    await self.writer.drain()
            elif isinstance(event, h11.Data):
                body.extend(event.data)
            elif isinstance(event, h11.EndOfMessage) and request:
                return request, bytes(body)
            elif isinstance(event, h11.ConnectionClosed):
                raise EOFError
            else:
                raise Invalid("Unsupported HTTP request")

    async def begin(self, code: int, kind: str) -> None:
        self.sent = True
        reply = h11.Response(
            status_code=code, headers=[("Content-Type", kind), ("Connection", "close")]
        )
        self.writer.write(self.protocol.send(reply) or b"")
        await self.writer.drain()

    async def data(self, value: bytes) -> None:
        self.writer.write(self.protocol.send(h11.Data(data=value)) or b"")
        await self.writer.drain()

    async def finish(self) -> None:
        self.writer.write(self.protocol.send(h11.EndOfMessage()) or b"")
        await self.writer.drain()

    async def json(self, code: int, value: dict) -> None:
        await self.begin(code, "application/json")
        await self.data(canonical(value))
        await self.finish()


class Server:
    def __init__(self, path: Path, handler: Callable[[Peer, h11.Request, bytes], Awaitable[None]]):
        self.path = path
        self.handler = handler
        self.pending: set[asyncio.Task] = set()
        self.failures: list[str] = []

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task
        self.pending.add(task)
        peer = Peer(reader, writer)
        try:
            async with asyncio.timeout(90):
                request, body = await peer.receive()
            await self.handler(peer, request, body)
        except (ConnectionError, EOFError):
            pass
        except Exception as exc:
            self.failures.append(type(exc).__name__)
            if not peer.sent:
                with contextlib.suppress(ConnectionError, h11.ProtocolError):
                    await peer.json(400, {"message": "Invalid or unsupported trial request"})
        finally:
            writer.close()
            self.pending.discard(task)

    async def __aenter__(self) -> "Server":
        self.listener = await asyncio.start_unix_server(self.serve, path=self.path)
        self.path.chmod(0o600)
        return self

    async def __aexit__(
        self, kind: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.listener.close()
        for task in self.pending:
            task.cancel()
        await asyncio.gather(*self.pending, return_exceptions=True)
        await self.listener.wait_closed()
        self.path.unlink(missing_ok=True)
