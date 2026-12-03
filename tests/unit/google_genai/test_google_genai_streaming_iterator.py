import asyncio
import json
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import datetime
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest

from litellm.google_genai.streaming_iterator import (
    AsyncGoogleGenAIGenerateContentStreamingIterator,
    GoogleGenAIGenerateContentStreamingIterator,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from tests.unit.litellm_core_utils.weakly_parked_logger import weakly_parked_logger


class _SuccessRecorder(CustomLogger):
    def __init__(self):
        super().__init__()
        self.logged: list[tuple[datetime, object]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged.append((start_time, kwargs.get("completion_start_time")))


def _logging_obj(
    start_time: datetime = datetime(2026, 10, 9, 12, 0, 0), recorder: CustomLogger | None = None
) -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="gemini-3.1-flash",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="agenerate_content_stream",
        start_time=start_time,
        litellm_call_id="google-genai-stream",
        function_id="google-genai-stream",
        dynamic_async_success_callbacks=[recorder] if recorder else None,
    )
    logging_obj.update_environment_variables(
        model="gemini-3.1-flash",
        user="",
        optional_params={},
        litellm_params={"custom_llm_provider": "gemini"},
        custom_llm_provider="gemini",
    )
    return logging_obj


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
    iterator_cls: (
        type[AsyncGoogleGenAIGenerateContentStreamingIterator] | type[GoogleGenAIGenerateContentStreamingIterator]
    ),
    custom_llm_provider: str,
    expected_endpoint_type: EndpointType,
):
    """Routing every google stream through the vertex handler bills gemini/* at vertex_ai/ rates."""
    iterator = iterator_cls(
        response=MagicMock(),
        model="gemini-3.1-flash-image",
        logging_obj=_logging_obj(),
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


def _sse_response(body: str) -> httpx.Response:
    return httpx.Response(200, stream=httpx.ByteStream(body.encode()))


@pytest.mark.asyncio
async def test_async_streaming_iterator_yields_complete_sse_events():
    """Large inlineData must not be split across byte-chunk boundaries."""
    iterator = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=_sse_response(_large_inline_data_event() + "\n\n"),
        model="gemini-3.1-flash-image-preview",
        logging_obj=_logging_obj(),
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
    iterator = GoogleGenAIGenerateContentStreamingIterator(
        response=_sse_response(_large_inline_data_event() + "\n\n"),
        model="gemini-3.1-flash-image-preview",
        logging_obj=_logging_obj(),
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
    iterator = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=_sse_response('event: message\ndata: {"text":"hi"}\n\n'),
        model="gemini-test",
        logging_obj=_logging_obj(),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )

    chunk = await iterator.__anext__()
    assert chunk == b'event: message\ndata: {"text":"hi"}\n\n'


@pytest.mark.asyncio
async def test_async_streaming_iterator_forwards_sse_comment_events():
    iterator = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=_sse_response(": keepalive\n\n"),
        model="gemini-test",
        logging_obj=_logging_obj(),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )

    chunk = await iterator.__anext__()
    assert chunk == b": keepalive\n\n"


_LINE_SEPARATED_TEXT: Final = "before\u2028between\u2029after"


async def _first_chunk(
    iterator: GoogleGenAIGenerateContentStreamingIterator | AsyncGoogleGenAIGenerateContentStreamingIterator,
) -> bytes:
    if isinstance(iterator, AsyncGoogleGenAIGenerateContentStreamingIterator):
        return await iterator.__anext__()
    return next(iterator)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "iterator_cls",
    [AsyncGoogleGenAIGenerateContentStreamingIterator, GoogleGenAIGenerateContentStreamingIterator],
)
async def test_streaming_iterator_keeps_unicode_line_separators_inside_the_event(
    iterator_cls: (
        type[AsyncGoogleGenAIGenerateContentStreamingIterator] | type[GoogleGenAIGenerateContentStreamingIterator]
    ),
) -> None:
    payload: Final = {"candidates": [{"content": {"parts": [{"text": _LINE_SEPARATED_TEXT}]}}]}
    event: Final = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    iterator: Final = iterator_cls(
        response=_sse_response(event),
        model="gemini-3.8-flash",
        logging_obj=_logging_obj(),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )

    chunk: Final = await _first_chunk(iterator)

    assert chunk == event.encode()
    assert (
        json.loads(chunk[len(b"data: ") : -2])["candidates"][0]["content"]["parts"][0]["text"] == _LINE_SEPARATED_TEXT
    )


def _gemini_event(text: str, finish_reason: str | None = None) -> str:
    candidate: Final = {"content": {"role": "model", "parts": [{"text": text}]}, "index": 0}
    payload: Final = {
        "candidates": [{**candidate, "finishReason": finish_reason} if finish_reason else candidate],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
        "modelVersion": "gemini-3.1-flash",
    }
    return f"data: {json.dumps(payload)}\n\n"


@pytest.mark.asyncio
async def test_async_stream_logs_its_first_chunk_time_measured_from_the_call_start():
    call_start: Final = datetime(2026, 10, 9, 12, 0, 0)
    recorder: Final = _SuccessRecorder()
    logging_obj: Final = _logging_obj(call_start, recorder)
    response: Final = httpx.Response(200, content=(_gemini_event("Hel") + _gemini_event("lo", "STOP")).encode())
    iterator: Final = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=response,
        model="gemini-3.1-flash",
        logging_obj=logging_obj,
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )
    tasks_before: Final = asyncio.all_tasks()

    _ = await iterator.__anext__()
    first_chunk_at: Final = logging_obj.completion_start_time
    _ = [chunk async for chunk in iterator]
    await asyncio.gather(*(asyncio.all_tasks() - tasks_before))

    assert first_chunk_at is not None
    assert recorder.logged == [(call_start, first_chunk_at)]


@pytest.mark.asyncio
async def test_async_stream_success_log_survives_garbage_collection_while_its_callback_is_pending():
    async with weakly_parked_logger() as logger:
        response: Final = httpx.Response(200, content=(_gemini_event("Hel") + _gemini_event("lo", "STOP")).encode())
        iterator: Final = AsyncGoogleGenAIGenerateContentStreamingIterator(
            response=response,
            model="gemini-3.1-flash",
            logging_obj=_logging_obj(recorder=logger),
            generate_content_provider_config=MagicMock(),
            litellm_metadata={},
            custom_llm_provider="gemini",
        )

        yielded: Final = len([chunk async for chunk in iterator])
        survived: Final = await logger.survives_collection()
        await drain_logging_tasks()

        assert (yielded, survived, logger.parks, logger.finished.is_set()) == (2, True, 1, True)


@pytest.mark.parametrize("chunks_read_before_disconnect, expected_success_logs", [(0, 0), (1, 1), (2, 1)])
@pytest.mark.asyncio
async def test_a_client_that_disconnects_mid_stream_is_logged_once_for_what_it_received(
    chunks_read_before_disconnect: int, expected_success_logs: int
):
    recorder: Final = _SuccessRecorder()
    logging_obj: Final = _logging_obj(recorder=recorder)
    response: Final = httpx.Response(200, content=(_gemini_event("Hel") + _gemini_event("lo", "STOP")).encode())
    iterator: Final = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=response,
        model="gemini-3.1-flash",
        logging_obj=logging_obj,
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )

    received: Final = [await iterator.__anext__() for _ in range(chunks_read_before_disconnect)]
    await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
        request=None,
        request_data={"litellm_logging_obj": logging_obj},
        response=iterator,
        client_disconnected=True,
    )
    await drain_logging_tasks()

    assert (len(received), len(recorder.logged)) == (chunks_read_before_disconnect, expected_success_logs)


@pytest.mark.asyncio
async def test_a_client_that_disconnects_after_the_stream_ended_is_not_logged_twice():
    recorder: Final = _SuccessRecorder()
    logging_obj: Final = _logging_obj(recorder=recorder)
    response: Final = httpx.Response(200, content=(_gemini_event("Hel") + _gemini_event("lo", "STOP")).encode())
    iterator: Final = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=response,
        model="gemini-3.1-flash",
        logging_obj=logging_obj,
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )

    yielded: Final = len([chunk async for chunk in iterator])
    await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
        request=None,
        request_data={"litellm_logging_obj": logging_obj},
        response=iterator,
        client_disconnected=True,
    )
    await drain_logging_tasks()

    assert (yielded, len(recorder.logged)) == (2, 1)


@pytest.mark.parametrize(
    "stream_body, success_event_dispatched",
    [
        (_gemini_event("Hel") + _gemini_event("lo", "STOP"), True),
        ('data: {"error": {"code": 500, "message": "boom", "status": "INTERNAL"}}\n\n', False),
    ],
)
@pytest.mark.asyncio
async def test_logging_a_collected_stream_reports_whether_a_success_event_was_dispatched(
    stream_body: str, success_event_dispatched: bool
):
    recorder: Final = _SuccessRecorder()
    iterator: Final = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=httpx.Response(200, content=stream_body.encode()),
        model="gemini-3.1-flash",
        logging_obj=_logging_obj(recorder=recorder),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )
    _ = await anext(iterator, None)

    reported: Final = (await iterator.log_collected_stream(), await iterator.log_collected_stream())
    await drain_logging_tasks()

    assert (reported, len(recorder.logged)) == (
        (success_event_dispatched, success_event_dispatched),
        int(success_event_dispatched),
    )


@pytest.mark.asyncio
async def test_a_disconnect_while_the_end_of_stream_log_is_in_flight_waits_for_its_success_event():
    recorder: Final = _SuccessRecorder()
    iterator: Final = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=httpx.Response(200, content=(_gemini_event("Hel") + _gemini_event("lo", "STOP")).encode()),
        model="gemini-3.1-flash",
        logging_obj=_logging_obj(recorder=recorder),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )
    _ = [chunk async for chunk in iterator]
    await asyncio.sleep(0)

    success_event_dispatched: Final = await iterator.log_collected_stream()
    await drain_logging_tasks()

    assert (success_event_dispatched, len(recorder.logged)) == (True, 1)


_GEMINI_STREAM_REQUEST: Final = httpx.Request(
    "POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:streamGenerateContent?alt=sse"
)


class _EventsThenConnectionLost(httpx.AsyncByteStream, httpx.SyncByteStream):
    def __init__(self, events: Sequence[str]) -> None:
        self.events: Final = events

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self.events:
            yield event.encode()
        raise httpx.ReadError("Response payload is not completed", request=_GEMINI_STREAM_REQUEST)

    def __iter__(self) -> Iterator[bytes]:
        yield from (event.encode() for event in self.events)
        raise httpx.RemoteProtocolError(
            "peer closed connection without sending complete message body", request=_GEMINI_STREAM_REQUEST
        )


def _two_candidate_event(finish_reasons: Sequence[str | None]) -> str:
    candidates: Final = tuple(
        {
            "content": {"role": "model", "parts": [{"text": f"answer {index}"}]},
            "index": index,
            **({"finishReason": finish_reason} if finish_reason else {}),
        }
        for index, finish_reason in enumerate(finish_reasons)
    )
    return f"data: {json.dumps({'candidates': candidates})}\n\n"


def _stream_cut_after(
    events: Sequence[str], recorder: CustomLogger | None = None
) -> AsyncGoogleGenAIGenerateContentStreamingIterator:
    return AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=httpx.Response(200, stream=_EventsThenConnectionLost(events)),
        model="gemini-3.8-flash",
        logging_obj=_logging_obj(recorder=recorder),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )


def _sync_stream_cut_after(events: Sequence[str]) -> GoogleGenAIGenerateContentStreamingIterator:
    return GoogleGenAIGenerateContentStreamingIterator(
        response=httpx.Response(200, stream=_EventsThenConnectionLost(events)),
        model="gemini-3.8-flash",
        logging_obj=_logging_obj(),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )


_FINISHED_STREAMS: Final = (
    pytest.param((_gemini_event("Hel"), _gemini_event("lo", "STOP")), id="one-candidate"),
    pytest.param(
        (_two_candidate_event((None, None)), _two_candidate_event(("STOP", None)), _two_candidate_event((None, "STOP"))),
        id="two-candidates-in-separate-events",
    ),
)
_UNFINISHED_STREAMS: Final = (
    pytest.param((), id="before-any-event"),
    pytest.param((_gemini_event("Hel"),), id="before-any-finish"),
    pytest.param((_gemini_event("Hel"), _gemini_event("lo", "FINISH_REASON_UNSPECIFIED")), id="unspecified-finish"),
    pytest.param((_two_candidate_event((None, None)), _two_candidate_event(("STOP", None))), id="second-unfinished"),
    pytest.param(
        (f"data: {json.dumps({'candidates': [{'finishReason': 'STOP'}, {}]})}\n\n",),
        id="second-unfinished-without-index",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("events", _FINISHED_STREAMS)
async def test_async_stream_cut_after_every_candidate_finishes_ends_normally_and_logs_success(
    events: Sequence[str],
) -> None:
    recorder: Final = _SuccessRecorder()
    iterator: Final = _stream_cut_after(events, recorder)

    received: Final = [chunk async for chunk in iterator]
    await drain_logging_tasks()

    assert received == [event.encode() for event in events]
    assert len(recorder.logged) == 1


@pytest.mark.parametrize("events", _FINISHED_STREAMS)
def test_sync_stream_cut_after_every_candidate_finishes_ends_normally(events: Sequence[str]) -> None:
    assert list(_sync_stream_cut_after(events)) == [event.encode() for event in events]


@pytest.mark.asyncio
@pytest.mark.parametrize("events", _UNFINISHED_STREAMS)
async def test_async_stream_cut_before_every_candidate_finishes_still_raises(events: Sequence[str]) -> None:
    iterator: Final = _stream_cut_after(events)

    with pytest.raises(httpx.ReadError):
        _ = [chunk async for chunk in iterator]


@pytest.mark.parametrize("events", _UNFINISHED_STREAMS)
def test_sync_stream_cut_before_every_candidate_finishes_still_raises(events: Sequence[str]) -> None:
    with pytest.raises(httpx.RemoteProtocolError):
        _ = list(_sync_stream_cut_after(events))
