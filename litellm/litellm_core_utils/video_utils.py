import base64
import binascii
import math
from collections.abc import Iterator
from itertools import accumulate, pairwise, repeat, takewhile
from typing import Final

VIDEO_TOKENS_PER_SECOND: Final = 263
DEFAULT_VIDEO_TOKEN_ESTIMATE: Final = 10 * VIDEO_TOKENS_PER_SECOND
_VIDEO_BYTES_PER_SECOND: Final = 125_000
_MAX_VIDEO_ESTIMATE_BYTES: Final = 16 * 1024 * 1024
_BOX_HEADER: Final = 8
_LARGE_BOX_HEADER: Final = 16


def estimate_video_tokens(url: str | None) -> int:
    payload: Final = _inline_base64_payload(url or "")
    if not payload:
        return DEFAULT_VIDEO_TOKEN_ESTIMATE
    seconds: Final = video_duration_seconds(payload)
    if seconds is None:
        size_seconds: Final = len(payload) * 3 // 4 / _VIDEO_BYTES_PER_SECOND
        return max(math.ceil(size_seconds * VIDEO_TOKENS_PER_SECOND), DEFAULT_VIDEO_TOKEN_ESTIMATE)
    return max(1, math.ceil(seconds * VIDEO_TOKENS_PER_SECOND))


def _inline_base64_payload(url: str) -> str | None:
    header, separator, payload = url.partition(",")
    is_base64_data_url: Final = separator == "," and header.startswith("data:") and header.endswith(";base64")
    return payload if is_base64_data_url else None


def video_duration_seconds(data: str) -> float | None:
    if len(data) * 3 // 4 > _MAX_VIDEO_ESTIMATE_BYTES:
        return None
    try:
        video: Final = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error):
        return None
    duration: Final = _iso_bmff_duration(video)
    return duration if duration is not None and math.isfinite(duration) and duration > 0 else None


def _box_size(data: bytes, offset: int, end: int) -> int:
    if offset + _BOX_HEADER > end:
        return 0
    declared: Final = int.from_bytes(data[offset : offset + 4], "big")
    if declared == 0:
        return end - offset
    size: Final = int.from_bytes(data[offset + 8 : offset + 16], "big") if declared == 1 else declared
    return size if _box_header(data, offset) <= size <= end - offset else 0


def _box_header(data: bytes, offset: int) -> int:
    return _LARGE_BOX_HEADER if int.from_bytes(data[offset : offset + 4], "big") == 1 else _BOX_HEADER


def _boxes(data: bytes, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    offsets: Final = accumulate(repeat(0), lambda offset, _: offset + _box_size(data, offset, end), initial=start)
    spans: Final = takewhile(lambda bounds: bounds[0] < bounds[1], pairwise(offsets))
    return ((data[box + 4 : box + 8], box + _box_header(data, box), box_end) for box, box_end in spans)


def _child_box(data: bytes, box_type: bytes, start: int, end: int) -> tuple[int, int] | None:
    return next(((payload, box_end) for found, payload, box_end in _boxes(data, start, end) if found == box_type), None)


def _iso_bmff_duration(video: bytes) -> float | None:
    moov: Final = _child_box(video, b"moov", 0, len(video))
    mvhd: Final = _child_box(video, b"mvhd", *moov) if moov is not None else None
    if mvhd is None:
        return None
    start, end = mvhd
    long_fields: Final = video[start] == 1
    timescale_at: Final = start + (20 if long_fields else 12)
    duration_width: Final = 8 if long_fields else 4
    if timescale_at + 4 + duration_width > end:
        return None
    timescale: Final = int.from_bytes(video[timescale_at : timescale_at + 4], "big")
    duration: Final = int.from_bytes(video[timescale_at + 4 : timescale_at + 4 + duration_width], "big")
    unknown: Final = duration == (1 << (8 * duration_width)) - 1
    return None if timescale == 0 or unknown else duration / timescale
