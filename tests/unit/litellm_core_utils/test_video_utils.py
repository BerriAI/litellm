import base64
import struct
from typing import Final

import pytest

from litellm.litellm_core_utils.video_utils import (
    DEFAULT_VIDEO_TOKEN_ESTIMATE,
    VIDEO_TOKENS_PER_SECOND,
    estimate_video_tokens,
)


def _box(box_type: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + box_type + payload


def _data_url(video: bytes) -> str:
    return "data:video/mp4;base64," + base64.b64encode(video).decode()


def _mvhd(timescale: int, duration: int) -> bytes:
    return _box(b"mvhd", struct.pack(">B3xIIII", 0, 0, 0, timescale, duration) + bytes(80))


def test_a_moov_box_after_a_large_size_mdat_box_is_still_read() -> None:
    mdat: Final = struct.pack(">I", 1) + b"mdat" + struct.pack(">Q", 16 + 1024) + bytes(1024)
    video: Final = _box(b"ftyp", b"isom") + mdat + _box(b"moov", _mvhd(30, 300))

    assert estimate_video_tokens(_data_url(video)) == 10 * VIDEO_TOKENS_PER_SECOND


@pytest.mark.parametrize(
    "video",
    [
        _box(b"ftyp", b"isom") + _box(b"moov", _box(b"mvhd", bytes(8))),
        _box(b"ftyp", b"isom") + _box(b"moov", _mvhd(0, 300)),
        _box(b"ftyp", b"isom") + _box(b"moov", _mvhd(1000, 0xFFFFFFFF)),
        _box(b"ftyp", b"isom") + struct.pack(">I", 4096) + b"moov" + _mvhd(1000, 4000),
        b"\x1a\x45\xdf\xa3" + bytes(64),
    ],
    ids=["truncated-mvhd", "zero-timescale", "unknown-duration", "box-past-the-end", "webm"],
)
def test_a_video_without_a_readable_length_falls_back_to_the_default_estimate(video: bytes) -> None:
    assert estimate_video_tokens(_data_url(video)) == DEFAULT_VIDEO_TOKEN_ESTIMATE


def test_an_unreadable_video_is_estimated_from_its_size_once_it_outgrows_the_default() -> None:
    small: Final = estimate_video_tokens(_data_url(b"\x1a\x45\xdf\xa3" + bytes(1024 * 1024)))
    large: Final = estimate_video_tokens(_data_url(b"\x1a\x45\xdf\xa3" + bytes(8 * 1024 * 1024)))

    assert small == DEFAULT_VIDEO_TOKEN_ESTIMATE
    assert large > DEFAULT_VIDEO_TOKEN_ESTIMATE
