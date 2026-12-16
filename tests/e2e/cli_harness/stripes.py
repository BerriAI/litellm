from __future__ import annotations

import re
import struct
import zlib
from typing import Final

PALETTE: Final = (
    ("red", (220, 20, 20)),
    ("green", (20, 160, 20)),
    ("blue", (20, 40, 220)),
    ("yellow", (240, 220, 20)),
    ("black", (0, 0, 0)),
)
STRIPES: Final = 3
STRIPE_SIDE: Final = 96
COLOR_NAME: Final = re.compile(rf"\b(?:{'|'.join(name for name, _ in PALETTE)})\b")


def stripes_png(colors: tuple[tuple[int, int, int], ...]) -> bytes:
    row: Final = b"\x00" + b"".join(bytes(rgb) * STRIPE_SIDE for rgb in colors)
    header: Final = struct.pack(">IIBBBBB", STRIPE_SIDE * len(colors), STRIPE_SIDE, 8, 2, 0, 0, 0)
    return b"".join(
        (
            b"\x89PNG\r\n\x1a\n",
            _png_chunk(b"IHDR", header),
            _png_chunk(b"IDAT", zlib.compress(row * STRIPE_SIDE)),
            _png_chunk(b"IEND", b""),
        )
    )


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
