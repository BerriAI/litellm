import json
import re
import traceback
from collections.abc import AsyncIterator
from typing import Final

import pytest

from litellm.llms.cohere.common_utils import CohereV2ModelResponseIterator, ModelResponseIterator


def test_stream_parses_object_chunks_and_rejects_a_chunk_that_is_not_an_object() -> None:
    stream: Final = ModelResponseIterator(
        streaming_response=iter(['{"text": "Hi", "index": 1}', "[1, 2]"]),
        sync_stream=True,
    )

    first: Final = next(stream)

    assert (first["text"], first["index"], first["is_finished"]) == ("Hi", 1, False)
    with pytest.raises(AttributeError, match=r"^'list' object has no attribute 'get'$"):
        next(stream)


def test_v2_stream_parses_object_chunks_and_rejects_a_chunk_that_is_not_an_object() -> None:
    stream: Final = CohereV2ModelResponseIterator(
        streaming_response=iter(
            [
                '{"type": "content-delta", "index": 0, "delta": {"message": {"content": {"text": "Hi"}}}}',
                "[1, 2]",
            ]
        ),
        sync_stream=True,
    )

    first: Final = next(stream)

    assert (first["text"], first["index"], first["is_finished"]) == ("Hi", 0, False)
    with pytest.raises(RuntimeError):
        next(stream)


_REPLY_TEXT: Final = "CANARY-REPLY-TEXT"
_TRUNCATED_LINE: Final = f'{{"event_type": "text-generation", "text": "{_REPLY_TEXT}'


async def _lines_async(*lines: str) -> AsyncIterator[str]:
    for line in lines:
        yield line


async def _first_stream_item(
    iterator_class: type[ModelResponseIterator] | type[CohereV2ModelResponseIterator], sync_stream: bool
) -> object:
    if sync_stream:
        return next(iterator_class(streaming_response=iter([_TRUNCATED_LINE]), sync_stream=True))
    return await anext(aiter(iterator_class(streaming_response=_lines_async(_TRUNCATED_LINE), sync_stream=False)))


@pytest.mark.parametrize("iterator_class", [ModelResponseIterator, CohereV2ModelResponseIterator], ids=["v1", "v2"])
@pytest.mark.parametrize("sync_stream", [True, False], ids=["sync", "async"])
async def test_stream_line_that_fails_to_parse_keeps_the_line_out_of_the_error(
    iterator_class: type[ModelResponseIterator] | type[CohereV2ModelResponseIterator], sync_stream: bool
) -> None:
    with pytest.raises(RuntimeError, match=r"^Error parsing chunk: JSONDecodeError") as raised:
        await _first_stream_item(iterator_class, sync_stream)

    assert _REPLY_TEXT not in str(raised.value)
    assert _REPLY_TEXT not in "".join(traceback.format_exception(raised.value))


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        (json.dumps({"type": "content-delta", "index": _REPLY_TEXT}), "ValueError in chunk_parser (common_utils.py)"),
        (json.dumps([_REPLY_TEXT]), "'list' object has no attribute 'get'"),
    ],
    ids=["unreadable-index", "not-an-object"],
)
def test_v2_chunk_that_fails_to_parse_keeps_the_chunk_out_of_the_error(line: str, reason: str) -> None:
    iterator: Final = CohereV2ModelResponseIterator(streaming_response=iter(()), sync_stream=True)

    with pytest.raises(ValueError, match=f"^Failed to parse v2 chunk: {re.escape(reason)}$") as raised:
        iterator.convert_str_chunk_to_generic_chunk(line)

    assert _REPLY_TEXT not in str(raised.value)
    assert _REPLY_TEXT not in "".join(traceback.format_exception(raised.value))


@pytest.mark.parametrize("sync_stream", [True, False], ids=["sync", "async"])
async def test_v2_stream_chunk_that_fails_to_parse_names_why_without_the_chunk(sync_stream: bool) -> None:
    line: Final = json.dumps({"type": "content-delta", "index": 0, "delta": {"message": _REPLY_TEXT}})
    stream: Final = (
        CohereV2ModelResponseIterator(streaming_response=iter([line]), sync_stream=True)
        if sync_stream
        else CohereV2ModelResponseIterator(streaming_response=_lines_async(line), sync_stream=False)
    )

    with pytest.raises(RuntimeError) as raised:
        _ = next(stream) if sync_stream else await anext(aiter(stream))

    assert str(raised.value) == (
        "Error parsing chunk: Failed to parse v2 chunk: AttributeError in _parse_content_delta (common_utils.py)"
    )
    assert _REPLY_TEXT not in "".join(traceback.format_exception(raised.value))
