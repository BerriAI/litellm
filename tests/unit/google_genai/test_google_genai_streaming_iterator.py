import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from datetime import datetime
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import JsonValue

import litellm
from litellm.google_genai.streaming_iterator import (
    AsyncCustomGenerateContentStreamingIterator,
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


@pytest.mark.asyncio
async def test_concurrent_aclose_closes_google_genai_response_and_cleanup_once():
    close_started: Final = asyncio.Event()
    release_close: Final = asyncio.Event()
    events: Final[list[str]] = []

    class _SlowCloseStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _gemini_event("Hel", "STOP").encode()

        async def aclose(self) -> None:
            events.append("response_aclose_start")
            close_started.set()
            await release_close.wait()
            events.append("response_aclose_end")

    async def on_aclose() -> None:
        events.append("cleanup_aclose")

    iterator: Final = AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=httpx.Response(200, stream=_SlowCloseStream()),
        model="gemini-3.1-flash",
        logging_obj=_logging_obj(),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )
    iterator.async_stream_cleanup.set_async_stream_close_callback(on_aclose)

    first: Final = asyncio.create_task(iterator.aclose())
    await close_started.wait()
    second: Final = asyncio.create_task(iterator.aclose())
    await asyncio.sleep(0)
    assert not second.done(), "concurrent aclose must wait for the in-flight close to finish"

    release_close.set()
    await asyncio.gather(first, second)

    assert events == ["response_aclose_start", "response_aclose_end", "cleanup_aclose"]



_ROUTED_LITELLM_PARAMS: Final = {
    "custom_llm_provider": "gemini",
    "metadata": {
        "api_base": "https://relay.example/gemini",
        "model_group": "gemini-alias",
        "deployment": "gemini/gemini-3.8-flash",
    },
}


def _routed_logging_obj() -> LiteLLMLoggingObj:
    logging_obj: Final = _logging_obj()
    logging_obj.update_environment_variables(
        model="gemini-3.8-flash",
        user="",
        optional_params={},
        litellm_params=_ROUTED_LITELLM_PARAMS,
        custom_llm_provider="gemini",
    )
    return logging_obj


def _assert_names_the_deployment(error: BaseException) -> None:
    debug_info: Final = getattr(error, "litellm_debug_info", None)
    assert isinstance(debug_info, str)
    assert "API Base: `https://relay.example/gemini`" in debug_info
    assert "model_group: `gemini-alias`" in debug_info
    assert "deployment: `gemini/gemini-3.8-flash`" in debug_info


class _CutStream(httpx.AsyncByteStream):
    def __init__(self, events: tuple[str, ...]) -> None:
        self.events: Final = events

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self.events:
            yield event.encode()
        raise httpx.ReadError("Response payload is not completed")


def _cut_stream_iterator(events: tuple[str, ...]) -> AsyncGoogleGenAIGenerateContentStreamingIterator:
    return AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=httpx.Response(200, stream=_CutStream(events)),
        model="gemini-3.8-flash",
        logging_obj=_routed_logging_obj(),
        generate_content_provider_config=MagicMock(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )


@pytest.mark.asyncio
async def test_a_stream_cut_after_its_first_event_raises_its_transport_error_naming_the_deployment() -> None:
    iterator: Final = _cut_stream_iterator((_gemini_event("Hel"),))
    received: Final = await iterator.__anext__()

    with pytest.raises(httpx.ReadError, match="Response payload is not completed") as raised:
        _ = await iterator.__anext__()

    assert received.startswith(b"data: ")
    _assert_names_the_deployment(raised.value)


@pytest.mark.asyncio
async def test_a_stream_cut_before_its_first_event_raises_an_error_naming_the_deployment() -> None:
    iterator: Final = _cut_stream_iterator(())

    with pytest.raises(litellm.InternalServerError, match="before its first event") as raised:
        await iterator.read_first_event()
    await drain_logging_tasks()

    _assert_names_the_deployment(raised.value)


async def _custom_chunks_cut_after_one() -> AsyncGenerator[Mapping[str, JsonValue], None]:
    yield {"candidates": [{"content": {"parts": [{"text": "Hel"}], "role": "model"}}]}
    raise ConnectionResetError("Connection reset by peer")


@pytest.mark.asyncio
async def test_a_custom_provider_stream_cut_mid_way_raises_an_error_naming_the_deployment() -> None:
    iterator: Final = AsyncCustomGenerateContentStreamingIterator(
        chunks=_custom_chunks_cut_after_one(),
        source=None,
        logging_obj=_routed_logging_obj(),
        model="stream-model",
        custom_llm_provider="native_stream_test",
        count_prompt_tokens=lambda: 0,
    )
    _ = await iterator.__anext__()

    with pytest.raises(litellm.APIConnectionError, match="Connection reset by peer") as raised:
        _ = await iterator.__anext__()
    await drain_logging_tasks()

    _assert_names_the_deployment(raised.value)
