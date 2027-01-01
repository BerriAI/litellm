import binascii
import json
import struct
from collections.abc import Mapping
from typing import Final


def typed_event_stream_frame(frame_headers: Mapping[str, str], payload: bytes) -> bytes:
    def header(name: str, value: str) -> bytes:
        return bytes([len(name)]) + name.encode() + bytes([7]) + struct.pack(">H", len(value)) + value.encode()

    headers: Final = b"".join(header(name, value) for name, value in frame_headers.items())
    prelude: Final = struct.pack(">II", 12 + len(headers) + len(payload) + 4, len(headers))
    body: Final = prelude + struct.pack(">I", binascii.crc32(prelude)) + headers + payload
    return body + struct.pack(">I", binascii.crc32(body))


def event_stream_frame(event_type: str, payload: bytes) -> bytes:
    return typed_event_stream_frame(
        {":event-type": event_type, ":content-type": "application/json", ":message-type": "event"}, payload
    )


def converse_event_frame(event_type: str, body: Mapping[str, object]) -> bytes:
    return event_stream_frame(event_type, json.dumps(body).encode())
