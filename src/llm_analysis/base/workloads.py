"""Fixed functional cases and tiny deterministic vision test data."""

import base64
import struct
import zlib
from collections.abc import Iterator

from ..transport import Json
from .settings import MeasurementProfile


def swatch(repetition: int = 0) -> str:
    """A red square on white. Edge spacing varies to exercise fresh images."""

    def block(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    size = 64
    pixels = bytearray()
    for y in range(size):
        pixels.append(0)
        for x in range(size):
            # Encode the workload ID as near-white border pixels so cached
            # decoded images also differ across cold cases.
            if y == 0 and repetition:
                pixels.extend((255, 255, 255 - ((repetition >> x) & 1)))
                continue
            inset = 6 + repetition % 7
            pixels.extend(
                (255, 0, 0) if inset <= x < size - inset and 10 <= y < 54 else (255, 255, 255)
            )
    raw = (
        b"\x89PNG\r\n\x1a\n"
        + block(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + block(b"IDAT", zlib.compress(bytes(pixels), level=0))
        + block(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def chat(content: str | list[Json], **settings: object) -> Json:
    return {"messages": [{"role": "user", "content": content}], **settings}


def vision(index: int = 0) -> Json:
    return chat(
        [
            {
                "type": "text",
                "text": (f"Sample {index:016x}. " if index else "")
                + "Which color is the square? Answer with one color word.",
            },
            {"type": "image_url", "image_url": {"url": swatch(index)}},
        ]
    )


def fixed(profile: MeasurementProfile) -> Iterator[tuple[str, Json]]:
    yield "text", chat("In the sequence 4, 9, 14, 19, what comes next? Return only the number.")
    if profile.tools:
        yield (
            "tools",
            chat(
                "Use check_locker for locker B7 in the north hall.",
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "check_locker",
                            "description": "Look up one storage locker.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "locker": {"type": "string"},
                                    "hall": {"type": "string"},
                                },
                                "required": ["locker", "hall"],
                                "additionalProperties": False,
                            },
                        },
                    }
                ],
                tool_choice={"type": "function", "function": {"name": "check_locker"}},
            ),
        )
    if profile.structured_output:
        yield (
            "structured",
            chat(
                'Return a JSON object with the integer field "count" equal to 3.',
                response_format={"type": "json_object"},
            ),
        )
    if profile.vision:
        yield "vision", vision()


def performance_task(name: str, length: int, stream: int, repetition: int) -> str:
    key = f"{name}-{length}-{stream}-{repetition}"
    if name == "code":
        return f"\nWrite a Python program for survey {key} that prints a table of cumulative rainfall. Include tests.\n"
    return f"\nWrite a detailed field report for survey {key}. Include the observations and next steps.\n"
