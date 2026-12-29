"""Small child supervisor run under unshare -Urn. Only a loopback route exists."""

import asyncio
import subprocess
import sys


async def pipe(source: asyncio.StreamReader, destination: asyncio.StreamWriter) -> None:
    while data := await source.read(65536):
        destination.write(data)
        await destination.drain()
    if destination.can_write_eof():
        destination.write_eof()


async def proxy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        upstream, other = await asyncio.open_unix_connection(sys.argv[1])
        try:
            await asyncio.gather(pipe(reader, other), pipe(upstream, writer))
        finally:
            other.close()
    except (OSError, ConnectionError):
        pass
    finally:
        writer.close()


async def supervise() -> int:
    if len(sys.argv) > 2:
        subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    # sysfs can still describe the host. The kernel view below is per network namespace.
    import socket

    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("unexpected network interface in application namespace")
    listener = await asyncio.start_server(proxy, "127.0.0.1", 18080)
    async with listener:
        command = sys.argv[2:]
        if not command:
            await listener.serve_forever()
            return 0
        process = await asyncio.create_subprocess_exec(*command, stdin=subprocess.DEVNULL)
        return await process.wait()


if __name__ == "__main__":
    sys.exit(asyncio.run(supervise()))
