import json
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import datetime
from itertools import chain
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest

from litellm.google_genai.streaming_iterator import (
    AsyncGoogleGenAIGenerateContentStreamingIterator,
    GoogleGenAIGenerateContentStreamingIterator,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType


@pytest.mark.parametrize(
    "custom_llm_provider, expected_endpoint_type",
    [("gemini", EndpointType.GEMINI), ("vertex_ai", EndpointType.VERTEX_AI)],
)
@pytest.mark.parametrize(
    "iterator_cls",
    [
        AsyncGoogleGenAIGenerateContentStreamingIterator,
        GoogleGenAIGenerateContentStreamingIterator,
    ],
)
def test_streaming_logging_targets_the_provider_that_served_the_request(
    iterator_cls: type,
    custom_llm_provider: str,
    expected_endpoint_type: EndpointType,
):
    """Routing every google stream through the vertex handler bills gemini/* at vertex_ai/ rates."""
    iterator = iterator_cls(
        response=MagicMock(),
        model="gemini-3.1-flash-image",
        logging_obj=MagicMock(spec=LiteLLMLoggingObj),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider=custom_llm_provider,
    )

    assert iterator.endpoint_type is expected_endpoint_type


def _large_inline_data_event() -> str:
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": "A" * 20000,
                            }
                        }
                    ]
                }
            }
        ]
    }
    return f"data: {json.dumps(payload)}"


@pytest.mark.asyncio
async def test_async_streaming_iterator_yields_complete_sse_events():
    """Large inlineData must not be split across byte-chunk boundaries."""
    mock_response = MagicMock()

    async def _aiter_lines():
        yield _large_inline_data_event()

    mock_response.aiter_lines = _aiter_lines

    iterator = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=mock_response,
        model="gemini-3.1-flash-image-preview",
        logging_obj=MagicMock(spec=LiteLLMLoggingObj),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )

    chunk = await iterator.__anext__()
    assert chunk.startswith(b"data: ")
    assert chunk.endswith(b"\n\n")
    assert (
        json.loads(chunk[len(b"data: ") : -2])["candidates"][0]["content"]["parts"][0]["inlineData"]["mimeType"]
        == "image/jpeg"
    )


def test_sync_streaming_iterator_yields_complete_sse_events():
    mock_response = MagicMock()
    mock_response.iter_lines.return_value = iter([_large_inline_data_event()])

    iterator = GoogleGenAIGenerateContentStreamingIterator(
        response=mock_response,
        model="gemini-3.1-flash-image-preview",
        logging_obj=MagicMock(spec=LiteLLMLoggingObj),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )

    chunk = next(iterator)
    assert chunk.startswith(b"data: ")
    assert chunk.endswith(b"\n\n")
    assert json.loads(chunk[len(b"data: ") : -2])["candidates"][0]["content"]["parts"][0]["inlineData"][
        "data"
    ].startswith("A")


@pytest.mark.asyncio
async def test_async_streaming_iterator_preserves_multi_field_sse_event():
    mock_response = MagicMock()

    async def _aiter_lines():
        yield "event: message"
        yield 'data: {"text":"hi"}'
        yield ""

    mock_response.aiter_lines = _aiter_lines

    iterator = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=mock_response,
        model="gemini-test",
        logging_obj=MagicMock(spec=LiteLLMLoggingObj),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )

    chunk = await iterator.__anext__()
    assert chunk == b'event: message\ndata: {"text":"hi"}\n\n'


@pytest.mark.asyncio
async def test_async_streaming_iterator_forwards_sse_comment_events():
    mock_response = MagicMock()

    async def _aiter_lines():
        yield ": keepalive"
        yield ""

    mock_response.aiter_lines = _aiter_lines

    iterator = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=mock_response,
        model="gemini-test",
        logging_obj=MagicMock(spec=LiteLLMLoggingObj),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )

    chunk = await iterator.__anext__()
    assert chunk == b": keepalive\n\n"


_GEMINI_STREAM_REQUEST: Final = httpx.Request(
    "POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse"
)


def _gemini_event_lines(candidates: Sequence[tuple[str, str | None]]) -> tuple[str, str]:
    payload: Final = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "index": index,
                **({"finishReason": finish_reason} if finish_reason else {}),
            }
            for index, (text, finish_reason) in enumerate(candidates)
        ]
    }
    return f"data: {json.dumps(payload)}", ""


def _logging_obj() -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="gemini-3.8-flash",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="agenerate_content_stream",
        start_time=datetime.now(),
        litellm_call_id="google-genai-stream-cut",
        function_id="google-genai-stream-cut",
    )
    logging_obj.update_environment_variables(
        model="gemini-3.8-flash",
        user="",
        optional_params={},
        litellm_params={"custom_llm_provider": "gemini"},
        custom_llm_provider="gemini",
    )
    return logging_obj


def _async_stream_cut_after(events: Sequence[tuple[str, str]]) -> AsyncGoogleGenAIGenerateContentStreamingIterator:
    async def _aiter_lines() -> AsyncIterator[str]:
        for line in chain.from_iterable(events):
            yield line
        raise httpx.ReadError("Response payload is not completed", request=_GEMINI_STREAM_REQUEST)

    response: Final = MagicMock()
    response.aiter_lines = _aiter_lines
    return AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=response,
        model="gemini-3.8-flash",
        logging_obj=_logging_obj(),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )


def _sync_stream_cut_after(events: Sequence[tuple[str, str]]) -> GoogleGenAIGenerateContentStreamingIterator:
    def _iter_lines() -> Iterator[str]:
        yield from chain.from_iterable(events)
        raise httpx.RemoteProtocolError(
            "peer closed connection without sending complete message body", request=_GEMINI_STREAM_REQUEST
        )

    response: Final = MagicMock()
    response.iter_lines.return_value = _iter_lines()
    return GoogleGenAIGenerateContentStreamingIterator(
        response=response,
        model="gemini-3.8-flash",
        logging_obj=_logging_obj(),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )


def _encoded(events: Sequence[tuple[str, str]]) -> list[bytes]:
    return [f"{data}\n\n".encode() for data, _ in events]


_FINISHED_STREAMS: Final = (
    pytest.param((_gemini_event_lines((("Hel", None),)), _gemini_event_lines((("lo", "STOP"),))), id="one-candidate"),
    pytest.param(
        (
            _gemini_event_lines((("A1", None), ("B1", None))),
            _gemini_event_lines((("A2", "STOP"), ("B2", None))),
            _gemini_event_lines((("", None), ("B3", "STOP"))),
        ),
        id="two-candidates-in-separate-events",
    ),
)
_UNFINISHED_STREAMS: Final = (
    pytest.param((), id="before-any-event"),
    pytest.param((_gemini_event_lines((("Hel", None),)),), id="before-any-finish"),
    pytest.param(
        (_gemini_event_lines((("Hel", None),)), _gemini_event_lines((("lo", "FINISH_REASON_UNSPECIFIED"),))),
        id="unspecified-finish",
    ),
    pytest.param(
        (_gemini_event_lines((("A1", None), ("B1", None))), _gemini_event_lines((("A2", "STOP"), ("B2", None)))),
        id="second-unfinished",
    ),
    pytest.param(
        ((f"data: {json.dumps({'candidates': [{'finishReason': 'STOP'}, {}]})}", ""),),
        id="second-unfinished-without-index",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("events", _FINISHED_STREAMS)
async def test_async_stream_cut_after_every_candidate_finishes_ends_normally(
    events: Sequence[tuple[str, str]],
) -> None:
    assert [chunk async for chunk in _async_stream_cut_after(events)] == _encoded(events)


@pytest.mark.parametrize("events", _FINISHED_STREAMS)
def test_sync_stream_cut_after_every_candidate_finishes_ends_normally(events: Sequence[tuple[str, str]]) -> None:
    assert list(_sync_stream_cut_after(events)) == _encoded(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("events", _UNFINISHED_STREAMS)
async def test_async_stream_cut_before_every_candidate_finishes_still_raises(
    events: Sequence[tuple[str, str]],
) -> None:
    with pytest.raises(httpx.ReadError):
        _ = [chunk async for chunk in _async_stream_cut_after(events)]


@pytest.mark.parametrize("events", _UNFINISHED_STREAMS)
def test_sync_stream_cut_before_every_candidate_finishes_still_raises(events: Sequence[tuple[str, str]]) -> None:
    with pytest.raises(httpx.RemoteProtocolError):
        _ = list(_sync_stream_cut_after(events))
