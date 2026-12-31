import asyncio
import re
from collections.abc import AsyncIterator, Sequence
from typing import Final

import pytest

from litellm.proxy.guardrails.guardrail_hooks.presidio import (
    _coalesce_first_sse_frame,
    _decoded_reading_merged,
    _escape_runs_before_a_value,
    _merged_readings,
)
from litellm.types.proxy.guardrails.guardrail_hooks.presidio import PresidioAnalyzeResponseItem

LEADING_NON_OBJECT_READS: Final = tuple(b"data: 5\n\n" for _ in range(6000)) + (b'data: {"type": "ping"}\n\n',)
LARGE_FIRST_FRAME: Final = b'data: {"type": "message_start", "pad": "' + b"x" * 48_000 + b'"}\n\n'
LARGE_FIRST_FRAME_READS: Final = tuple(LARGE_FIRST_FRAME[i : i + 16] for i in range(0, len(LARGE_FIRST_FRAME), 16))
LONG_ESCAPE_RUN_BEFORE_A_WORD: Final = "\\n" * 20_000 + "x"
PHONES_AFTER_ESCAPES: Final = "\\n212-555-0147" * 20_000
PHONE_RUNS: Final = _escape_runs_before_a_value(PHONES_AFTER_ESCAPES)
PHONE_DETECTIONS: Final = tuple(
    PresidioAnalyzeResponseItem(entity_type="PHONE_NUMBER", start=end, end=end + 12, score=0.75)
    for _, end in PHONE_RUNS
)
PHONES_ON_THEIR_OWN_LINES: Final = "\n212-555-0147" * 20_000
PHONES_ON_THEIR_OWN_LINES_FOUND: Final = tuple(
    PresidioAnalyzeResponseItem(entity_type="PHONE_NUMBER", start=start, end=start + 12, score=0.75)
    for start in range(1, len(PHONES_ON_THEIR_OWN_LINES), 13)
)
PHONE_PIECES: Final = tuple(
    (offset, PHONES_ON_THEIR_OWN_LINES[offset : offset + 8192]) for offset in range(0, len(PHONES_ON_THEIR_OWN_LINES), 7680)
)
PHONE_PIECES_FOUND: Final = tuple(
    tuple(
        PresidioAnalyzeResponseItem(entity_type="PHONE_NUMBER", start=match.start(), end=match.end(), score=0.75)
        for match in re.finditer(r"\d{3}-\d{3}-\d{4}", piece)
    )
    for _, piece in PHONE_PIECES
)


async def _first_sse_frame(reads: Sequence[bytes]) -> list[object]:
    async def upstream() -> AsyncIterator[object]:
        for chunk in reads:
            yield chunk

    return [chunk async for chunk in _coalesce_first_sse_frame(upstream())]


@pytest.mark.benchmark
def test_presidio_first_frame_wait_over_many_leading_non_object_reads() -> None:
    assert asyncio.run(_first_sse_frame(LEADING_NON_OBJECT_READS)) == [b"".join(LEADING_NON_OBJECT_READS)]


@pytest.mark.benchmark
def test_presidio_first_frame_wait_over_a_frame_split_into_many_reads() -> None:
    assert asyncio.run(_first_sse_frame(LARGE_FIRST_FRAME_READS)) == [LARGE_FIRST_FRAME]


@pytest.mark.benchmark
def test_presidio_escape_runs_over_a_long_run_before_a_lowercase_letter() -> None:
    assert _escape_runs_before_a_value(LONG_ESCAPE_RUN_BEFORE_A_WORD) == ()


@pytest.mark.benchmark
def test_presidio_merge_of_both_readings_over_many_values_after_escapes() -> None:
    assert len(_merged_readings(PHONE_DETECTIONS, PHONE_DETECTIONS, PHONE_RUNS, PHONE_RUNS)) == len(PHONE_RUNS)


@pytest.mark.benchmark
def test_presidio_decoded_reading_merge_over_many_values_in_one_piece() -> None:
    one_piece: Final = ((0, PHONES_ON_THEIR_OWN_LINES),)
    assert len(_decoded_reading_merged(one_piece, (PHONES_ON_THEIR_OWN_LINES_FOUND,))) == 20_000


@pytest.mark.benchmark
def test_presidio_decoded_reading_merge_over_many_values_across_pieces() -> None:
    assert len(_decoded_reading_merged(PHONE_PIECES, PHONE_PIECES_FOUND)) == 20_000
