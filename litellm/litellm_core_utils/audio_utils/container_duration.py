import math
import struct
from collections.abc import Iterator
from itertools import islice
from typing import Final

_EBML_MAGIC: Final = b"\x1a\x45\xdf\xa3"
_SEGMENT: Final = b"\x18\x53\x80\x67"
_INFO: Final = b"\x15\x49\xa9\x66"
_TIMESTAMP_SCALE: Final = b"\x2a\xd7\xb1"
_DURATION: Final = b"\x44\x89"
_CLUSTER: Final = b"\x1f\x43\xb6\x75"
_CLUSTER_TIMESTAMP: Final = b"\xe7"
_BLOCK_GROUP: Final = b"\xa0"
_BLOCKS: Final = frozenset({b"\xa1", b"\xa3"})
_WEBM_PARENTS: Final = frozenset({_SEGMENT, _INFO, _CLUSTER, _BLOCK_GROUP})
_DEFAULT_TIMESTAMP_SCALE_NS: Final = 1_000_000
_MAX_WEBM_ELEMENTS: Final = 1_000_000
_MAX_MP4_BOXES: Final = 10_000


def _mp4_box(content: bytes, box_type: bytes, start: int, end: int) -> tuple[int, int] | None:
    offset = start  # rebind-ok: walks boxes whose sizes are only known as each one is read
    for _ in range(_MAX_MP4_BOXES):
        if offset + 8 > end:
            return None
        size = int.from_bytes(content[offset : offset + 4], "big")
        header = 16 if size == 1 else 8
        length = (
            end - offset
            if size == 0
            else int.from_bytes(content[offset + 8 : offset + 16], "big")
            if size == 1
            else size
        )
        if length < header or offset + length > end:
            return None
        if content[offset + 4 : offset + 8] == box_type:
            return offset + header, offset + length
        offset += length
    return None


def mp4_duration_seconds(content: bytes) -> float | None:
    """Reads the movie duration from the `moov/mvhd` box of an MP4, M4A, MOV or 3GP file."""
    moov: Final = _mp4_box(content, b"moov", 0, len(content))
    mvhd: Final = _mp4_box(content, b"mvhd", *moov) if moov else None
    if not mvhd or mvhd[0] == mvhd[1]:
        return None
    timescale_at: Final = mvhd[0] + (20 if content[mvhd[0]] == 1 else 12)
    duration_end: Final = timescale_at + (12 if content[mvhd[0]] == 1 else 8)
    if duration_end > mvhd[1]:
        return None
    timescale: Final = int.from_bytes(content[timescale_at : timescale_at + 4], "big")
    duration_field: Final = content[timescale_at + 4 : duration_end]
    duration: Final = int.from_bytes(duration_field, "big")
    is_known: Final = duration > 0 and duration_field.count(0xFF) < len(duration_field)
    return duration / timescale if timescale > 0 and is_known else None


def _vint_width(first_byte: int) -> int:
    return 9 - first_byte.bit_length()


def _webm_elements(content: bytes) -> Iterator[tuple[bytes, int, int]]:
    """Yields (id, data start, data end) and steps into parents, whose size a live recording leaves unknown."""
    offset = 0  # rebind-ok: walks elements whose sizes are only known as each one is read
    while offset < len(content):
        size_at = offset + _vint_width(content[offset])
        if size_at >= len(content) or content[offset] == 0 or content[size_at] == 0:
            return
        data_at = size_at + _vint_width(content[size_at])
        size = int.from_bytes(content[size_at:data_at], "big") & ((1 << 7 * (data_at - size_at)) - 1)
        element_id = content[offset:size_at]
        if element_id not in _WEBM_PARENTS and data_at + size > len(content):
            return
        yield element_id, data_at, data_at + size
        offset = data_at if element_id in _WEBM_PARENTS else data_at + size


def _webm_float(field: bytes) -> float:
    return struct.unpack(">f" if len(field) == 4 else ">d", field)[0] if len(field) in (4, 8) else 0.0


def _webm_block_timestamp(content: bytes, start: int, end: int) -> int:
    timestamp_at: Final = start + _vint_width(content[start]) if start < end else end
    return int.from_bytes(content[timestamp_at : timestamp_at + 2], "big", signed=True)


def webm_duration_seconds(content: bytes) -> float | None:
    """Reads the stated duration of a WebM or MKV file, or the last block's timestamp when it states none."""
    scale_ns = _DEFAULT_TIMESTAMP_SCALE_NS  # rebind-ok: the file may override the default
    stated = 0.0  # rebind-ok: read from the header when present
    cluster_at = 0  # rebind-ok: block timestamps are relative to the cluster being walked
    last_block_at = 0  # rebind-ok: running maximum over every block
    for element_id, start, end in islice(_webm_elements(content), _MAX_WEBM_ELEMENTS):
        if element_id == _TIMESTAMP_SCALE:
            scale_ns = int.from_bytes(content[start:end], "big")
        elif element_id == _DURATION:
            stated = _webm_float(content[start:end])
        elif element_id == _CLUSTER and stated > 0:
            break
        elif element_id == _CLUSTER_TIMESTAMP:
            cluster_at = int.from_bytes(content[start:end], "big")
        elif element_id in _BLOCKS:
            last_block_at = max(last_block_at, cluster_at + _webm_block_timestamp(content, start, end))
    ticks: Final = stated if 0 < stated < math.inf else last_block_at
    return ticks * scale_ns / 1_000_000_000 if ticks > 0 and scale_ns > 0 else None


def container_duration_seconds(content: bytes) -> float | None:
    """Duration of the containers libsndfile cannot open, or None for any other file."""
    if content[4:8] == b"ftyp":
        return mp4_duration_seconds(content)
    if content.startswith(_EBML_MAGIC):
        return webm_duration_seconds(content)
    return None
