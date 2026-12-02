import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Awaitable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from litellm.redis.stores.connection import connect
from litellm.redis.stores.spend_counters import SpendCounterStore
from pydantic import TypeAdapter

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.interactions.background_cost_polling import PollSchedule
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import SpendLogsPayload
from litellm.proxy.pass_through_endpoints.background_response_creator import PrismaBackgroundResponseCreatorStore
from litellm.proxy.pass_through_endpoints.background_response_polling import (
    BackgroundResponsePoller,
    BackgroundResponsePollRequest,
    Fetched,
    FetchOutcome,
)
from litellm.proxy.pass_through_endpoints.background_response_settlement import (
    PrismaBackgroundResponseSettlementStore,
)
from litellm.proxy.pass_through_endpoints.streaming_handler import (
    PassThroughStreamingHandler,
)
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
)
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    EndpointType,
    PassthroughStandardLoggingPayload,
)
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome
from tests.unit.proxy.spend_tracking.native_budgets_replica import native_reservation


# Helper function to mock async iteration
async def aiter_mock(iterable):
    for item in iterable:
        yield item


@pytest.mark.usefixtures("_drain_logging_worker", "_vcr_outcome_gate")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint_type,url_route",
    [
        (
            EndpointType.VERTEX_AI,
            "v1/projects/pathrise-convert-1606954137718/locations/us-central1/publishers/google/models/gemini-1.0-pro:generateContent",
        ),
        (EndpointType.ANTHROPIC, "/v1/messages"),
    ],
)
async def test_chunk_processor_yields_raw_bytes(endpoint_type, url_route):
    """
    Test that the chunk_processor yields raw bytes

    This is CRITICAL for pass throughs streaming with Vertex AI and Anthropic
    """
    # Mock inputs
    response = AsyncMock(spec=httpx.Response)
    response.status_code = 200
    raw_chunks = [
        b'{"id": "1", "content": "Hello"}',
        b'{"id": "2", "content": "World"}',
        b'\n\ndata: {"id": "3"}',  # Testing different byte formats
    ]

    # Mock aiter_bytes to return an async generator
    async def mock_aiter_bytes():
        for chunk in raw_chunks:
            yield chunk

    response.aiter_bytes = mock_aiter_bytes

    request_body = {"key": "value"}
    litellm_logging_obj = MagicMock()
    start_time = datetime.now()
    passthrough_success_handler_obj = MagicMock()
    litellm_logging_obj.async_success_handler = AsyncMock()

    # Capture yielded chunks and perform detailed assertions
    received_chunks = []
    async for chunk in PassThroughStreamingHandler.chunk_processor(
        response=response,
        request_body=request_body,
        litellm_logging_obj=litellm_logging_obj,
        endpoint_type=endpoint_type,
        start_time=start_time,
        passthrough_success_handler_obj=passthrough_success_handler_obj,
        url_route=url_route,
    ):
        # Assert each chunk is bytes
        assert isinstance(chunk, bytes), f"Chunk should be bytes, got {type(chunk)}"
        # Assert no decoding/encoding occurred (chunk should be exactly as input)
        assert chunk in raw_chunks, (
            f"Chunk {chunk} was modified during processing. For pass throughs streaming, chunks should be raw bytes"
        )
        received_chunks.append(chunk)

    # Assert all chunks were processed
    assert len(received_chunks) == len(raw_chunks), "Not all chunks were processed"

    # collected chunks all together
    assert b"".join(received_chunks) == b"".join(raw_chunks), "Collected chunks do not match raw chunks"


@pytest.mark.usefixtures("_drain_logging_worker", "_vcr_outcome_gate")
@pytest.mark.asyncio
async def test_route_streaming_logging_runs_async_handler_for_sdk_passthrough():
    """
    SDK pass-through streaming (anthropic_messages, google generate_content) must run
    the async success handler so async-only loggers record the assembled stream.

    Regression for duplicate-trace dedupe: dispatch_success_handlers treated these as
    sync SDK requests because call_type is not ``pass_through_endpoint`` and
    litellm_params carries no ``acompletion`` flag, so only the sync success_handler
    ran and CustomLogger.async_log_success_event never fired.
    """
    import time

    from litellm.types.utils import CallTypes

    logging_obj = LiteLLMLoggingObj(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type=CallTypes.anthropic_messages.value,
        start_time=time.time(),
        litellm_call_id="test-id",
        function_id="fn",
    )
    logging_obj.model_call_details["litellm_params"] = {"anthropic_messages": True}

    with (
        patch.object(
            PassThroughStreamingHandler,
            "_build_passthrough_logging_result",
            return_value=({"id": "slp"}, {}),
        ),
        patch.object(logging_obj, "async_success_handler", new_callable=AsyncMock) as mock_async,
        patch.object(logging_obj, "success_handler", new_callable=MagicMock) as mock_sync,
        patch.object(
            logging_obj,
            "_should_run_sync_callbacks_for_async_calls",
            return_value=False,
        ),
    ):
        await PassThroughStreamingHandler._route_streaming_logging_to_handler(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/v1/messages",
            request_body={},
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            raw_bytes=[],
            end_time=datetime.now(),
        )

    mock_async.assert_awaited_once()
    mock_sync.assert_not_called()


@pytest.mark.usefixtures("_drain_logging_worker", "_vcr_outcome_gate")
@pytest.mark.asyncio
async def test_handle_logging_runs_async_handler_for_passthrough():
    """
    Non-streaming pass-through logging (_handle_logging) must always run the
    async success handler so async-only loggers (e.g. the proxy spend logger)
    record the request.

    _handle_logging is only ever reached from pass_through_async_success_handler
    (an async context), so it forces async dispatch via prefer_async_handlers.
    This pins that contract independent of the call-type classification: even a
    call_type that _is_sync_litellm_request would classify as sync (here
    "completion" with no async marker in litellm_params) must still reach
    async_success_handler. Without prefer_async_handlers=True the sync-only
    branch would return early and async_log_success_event would never fire.
    """
    import time

    from litellm.types.utils import CallTypes

    logging_obj = LiteLLMLoggingObj(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type=CallTypes.completion.value,
        start_time=time.time(),
        litellm_call_id="test-id",
        function_id="fn",
    )
    logging_obj.model_call_details["litellm_params"] = {}

    handler = PassThroughEndpointLogging()

    with (
        patch.object(logging_obj, "async_success_handler", new_callable=AsyncMock) as mock_async,
        patch.object(logging_obj, "success_handler", new_callable=MagicMock) as mock_sync,
        patch.object(
            logging_obj,
            "_should_run_sync_callbacks_for_async_calls",
            return_value=False,
        ),
    ):
        await handler._handle_logging(
            logging_obj=logging_obj,
            standard_logging_response_object={"id": "slp"},
            result="",
            start_time=datetime.now(),
            end_time=datetime.now(),
            cache_hit=False,
        )

    mock_async.assert_awaited_once()
    mock_sync.assert_not_called()


@pytest.mark.usefixtures("_drain_logging_worker", "_vcr_outcome_gate")
@pytest.mark.asyncio
async def test_unhandled_route_passes_passthrough_payload_to_custom_logger():
    class _PayloadLogger(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.payload: PassthroughStandardLoggingPayload | None = None

        async def async_log_success_event(
            self,
            kwargs: dict[str, object],
            response_obj: object,
            start_time: datetime,
            end_time: datetime,
        ) -> None:
            self.payload = TypeAdapter(PassthroughStandardLoggingPayload).validate_python(
                kwargs["passthrough_logging_payload"]
            )

    start_time: Final = datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    end_time: Final = datetime(2025, 1, 2, 3, 4, 9, tzinfo=timezone.utc)
    url: Final = "https://upstream.example/v1/moderations"
    request_body: Final = {"model": "omni-moderation-latest", "input": "check this"}
    response_body: Final = {"id": "moderation-1", "results": [{"flagged": False}]}
    payload: Final = PassthroughStandardLoggingPayload(
        url=url,
        request_body=request_body,
        request_method="POST",
        response_body=response_body,
    )
    logger: Final = _PayloadLogger()
    logging_obj: Final = LiteLLMLoggingObj(
        model="omni-moderation-latest",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=start_time,
        litellm_call_id="moderation-1",
        function_id="moderations",
        dynamic_async_success_callbacks=[logger],
    )
    response: Final = httpx.Response(200, request=httpx.Request("POST", url), json=response_body)

    await PassThroughEndpointLogging().pass_through_async_success_handler(
        httpx_response=response,
        response_body=response_body,
        logging_obj=logging_obj,
        url_route="/v1/moderations",
        result="",
        start_time=start_time,
        end_time=end_time,
        cache_hit=False,
        request_body=request_body,
        passthrough_logging_payload=payload,
    )

    assert logger.payload == payload


@pytest.mark.usefixtures("_drain_logging_worker", "_vcr_outcome_gate")
def test_convert_raw_bytes_to_str_lines():
    """
    Test that the _convert_raw_bytes_to_str_lines method correctly converts raw bytes to a list of strings
    """
    # Test case 1: Single chunk
    raw_bytes = [b'data: {"content": "Hello"}\n']
    result = PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes)
    assert result == ['data: {"content": "Hello"}']

    # Test case 2: Multiple chunks
    raw_bytes = [b'data: {"content": "Hello"}\n', b'data: {"content": "World"}\n']
    result = PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes)
    assert result == ['data: {"content": "Hello"}', 'data: {"content": "World"}']

    # Test case 3: Empty input
    raw_bytes = []
    result = PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes)
    assert result == []

    # Test case 4: Chunks with empty lines
    raw_bytes = [b'data: {"content": "Hello"}\n\n', b'\ndata: {"content": "World"}\n']
    result = PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_bytes)
    assert result == ['data: {"content": "Hello"}', 'data: {"content": "World"}']


@pytest.fixture()
async def _drain_logging_worker():
    """
    The logging queue is bound to the running loop, so anything left queued when a test's loop
    goes away is carried onto the next loop and fires against that test's callbacks.
    """
    GLOBAL_LOGGING_WORKER.start()
    try:
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    except asyncio.TimeoutError:
        pass
    await GLOBAL_LOGGING_WORKER.stop()
    yield


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.mark.usefixtures("_drain_logging_worker", "_vcr_outcome_gate")
@pytest.mark.asyncio
async def test_vertex_ai_anthropic_streaming_cost_injection_enabled():
    """
    Test that cost is injected into Vertex AI streamRawPredict streaming chunks
    when include_cost_in_streaming_usage is enabled.
    """
    # Enable cost injection
    original_value = getattr(litellm, "include_cost_in_streaming_usage", False)
    litellm.include_cost_in_streaming_usage = True

    try:
        # Mock response with Anthropic SSE format chunks
        response = AsyncMock(spec=httpx.Response)
        response.status_code = 200

        # Create chunks with message_delta event containing usage
        chunks_with_usage = [
            b'data: {"type": "content_block_delta", "delta": {"text": "Hello"}}\n\n',
            b'data: {"type": "message_delta", "usage": {"input_tokens": 10, "output_tokens": 5}}\n\n',
            b'data: {"type": "content_block_delta", "delta": {"text": " world"}}\n\n',
        ]

        async def mock_aiter_bytes():
            for chunk in chunks_with_usage:
                yield chunk

        response.aiter_bytes = mock_aiter_bytes

        # Setup logging object with model info
        litellm_logging_obj = MagicMock(spec=LiteLLMLoggingObj)
        litellm_logging_obj.model = "claude-sonnet-4@20250514"
        litellm_logging_obj.litellm_params = {}
        litellm_logging_obj.model_call_details = {"model": "claude-sonnet-4@20250514"}
        litellm_logging_obj.completion_start_time = None
        litellm_logging_obj.async_success_handler = AsyncMock()

        request_body = {"model": "claude-sonnet-4@20250514"}
        start_time = datetime.now()
        passthrough_success_handler_obj = MagicMock(spec=PassThroughEndpointLogging)

        url_route = "v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4@20250514:streamRawPredict"

        # Mock completion_cost to return a test cost value
        with patch("litellm.completion_cost", return_value=0.00015):
            received_chunks = []
            async for chunk in PassThroughStreamingHandler.chunk_processor(
                response=response,
                request_body=request_body,
                litellm_logging_obj=litellm_logging_obj,
                endpoint_type=EndpointType.VERTEX_AI,
                start_time=start_time,
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                url_route=url_route,
            ):
                received_chunks.append(chunk)

        # Verify that cost was injected into the message_delta chunk
        cost_injected = False
        for chunk in received_chunks:
            if isinstance(chunk, bytes):
                chunk_str = chunk.decode("utf-8", errors="ignore")
                if "message_delta" in chunk_str and "cost" in chunk_str:
                    # Parse the chunk to verify cost was added
                    for line in chunk_str.split("\n"):
                        if line.startswith("data:") and "message_delta" in line:
                            json_part = line.split("data:", 1)[1].strip()
                            if json_part and json_part != "[DONE]":
                                try:
                                    obj = json.loads(json_part)
                                    if obj.get("type") == "message_delta" and "usage" in obj and "cost" in obj["usage"]:
                                        assert obj["usage"]["cost"] == 0.00015
                                        cost_injected = True
                                except json.JSONDecodeError:
                                    pass

        assert cost_injected, "Cost was not injected into message_delta chunk"

    finally:
        # Restore original value
        litellm.include_cost_in_streaming_usage = original_value


@pytest.mark.usefixtures("_drain_logging_worker", "_vcr_outcome_gate")
@pytest.mark.asyncio
async def test_vertex_ai_anthropic_streaming_cost_injection_disabled():
    """
    Test that cost is NOT injected when include_cost_in_streaming_usage is disabled.
    """
    # Disable cost injection
    original_value = getattr(litellm, "include_cost_in_streaming_usage", False)
    litellm.include_cost_in_streaming_usage = False

    try:
        # Mock response with Anthropic SSE format chunks
        response = AsyncMock(spec=httpx.Response)
        response.status_code = 200

        chunks_with_usage = [
            b'data: {"type": "message_delta", "usage": {"input_tokens": 10, "output_tokens": 5}}\n\n',
        ]

        async def mock_aiter_bytes():
            for chunk in chunks_with_usage:
                yield chunk

        response.aiter_bytes = mock_aiter_bytes

        litellm_logging_obj = MagicMock(spec=LiteLLMLoggingObj)
        litellm_logging_obj.litellm_params = {}
        litellm_logging_obj.model_call_details = {"model": "claude-sonnet-4@20250514"}
        litellm_logging_obj.completion_start_time = None
        litellm_logging_obj.async_success_handler = AsyncMock()

        request_body = {"model": "claude-sonnet-4@20250514"}
        start_time = datetime.now()
        passthrough_success_handler_obj = MagicMock(spec=PassThroughEndpointLogging)

        url_route = "v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4@20250514:streamRawPredict"

        received_chunks = []
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body=request_body,
            litellm_logging_obj=litellm_logging_obj,
            endpoint_type=EndpointType.VERTEX_AI,
            start_time=start_time,
            passthrough_success_handler_obj=passthrough_success_handler_obj,
            url_route=url_route,
        ):
            received_chunks.append(chunk)

        # Verify that cost was NOT injected
        cost_found = False
        for chunk in received_chunks:
            if isinstance(chunk, bytes):
                chunk_str = chunk.decode("utf-8", errors="ignore")
                if "cost" in chunk_str:
                    cost_found = True

        assert not cost_found, "Cost should not be injected when feature is disabled"

    finally:
        # Restore original value
        litellm.include_cost_in_streaming_usage = original_value


@pytest.mark.usefixtures("_drain_logging_worker", "_vcr_outcome_gate")
@pytest.mark.asyncio
async def test_vertex_ai_anthropic_streaming_cost_injection_no_usage_chunk():
    """
    Test that chunks without usage are not modified.
    """
    original_value = getattr(litellm, "include_cost_in_streaming_usage", False)
    litellm.include_cost_in_streaming_usage = True

    try:
        response = AsyncMock(spec=httpx.Response)
        response.status_code = 200

        # Chunks without usage (should not be modified)
        chunks_without_usage = [
            b'data: {"type": "content_block_delta", "delta": {"text": "Hello"}}\n\n',
            b'data: {"type": "content_block_start", "index": 0}\n\n',
        ]

        async def mock_aiter_bytes():
            for chunk in chunks_without_usage:
                yield chunk

        response.aiter_bytes = mock_aiter_bytes

        litellm_logging_obj = MagicMock(spec=LiteLLMLoggingObj)
        litellm_logging_obj.litellm_params = {}
        litellm_logging_obj.model_call_details = {"model": "claude-sonnet-4@20250514"}
        litellm_logging_obj.completion_start_time = None
        litellm_logging_obj.async_success_handler = AsyncMock()

        request_body = {"model": "claude-sonnet-4@20250514"}
        start_time = datetime.now()
        passthrough_success_handler_obj = MagicMock(spec=PassThroughEndpointLogging)

        url_route = "v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4@20250514:streamRawPredict"

        received_chunks = []
        async for chunk in PassThroughStreamingHandler.chunk_processor(
            response=response,
            request_body=request_body,
            litellm_logging_obj=litellm_logging_obj,
            endpoint_type=EndpointType.VERTEX_AI,
            start_time=start_time,
            passthrough_success_handler_obj=passthrough_success_handler_obj,
            url_route=url_route,
        ):
            received_chunks.append(chunk)

        # Verify chunks remain unchanged (no cost injection attempted)
        assert len(received_chunks) == len(chunks_without_usage)
        # Chunks should be exactly as input since they don't contain usage
        for i, chunk in enumerate(received_chunks):
            assert chunk == chunks_without_usage[i]

    finally:
        litellm.include_cost_in_streaming_usage = original_value


@pytest.mark.usefixtures("_drain_logging_worker", "_vcr_outcome_gate")
@pytest.mark.asyncio
async def test_vertex_ai_anthropic_streaming_model_extraction():
    """
    Test that model name is correctly extracted for cost calculation.
    """
    original_value = getattr(litellm, "include_cost_in_streaming_usage", False)
    litellm.include_cost_in_streaming_usage = True

    try:
        response = AsyncMock(spec=httpx.Response)
        response.status_code = 200

        chunks = [
            b'data: {"type": "message_delta", "usage": {"input_tokens": 10, "output_tokens": 5}}\n\n',
        ]

        async def mock_aiter_bytes():
            for chunk in chunks:
                yield chunk

        response.aiter_bytes = mock_aiter_bytes

        litellm_logging_obj = MagicMock(spec=LiteLLMLoggingObj)
        litellm_logging_obj.model = "claude-sonnet-4@20250514"
        litellm_logging_obj.litellm_params = {}
        litellm_logging_obj.model_call_details = {}
        litellm_logging_obj.completion_start_time = None
        litellm_logging_obj.async_success_handler = AsyncMock()

        # Test model extraction from request body
        request_body = {"model": "claude-sonnet-4@20250514"}
        start_time = datetime.now()
        passthrough_success_handler_obj = MagicMock(spec=PassThroughEndpointLogging)

        url_route = "v1/projects/test-project/locations/us-east5/publishers/anthropic/models/claude-sonnet-4@20250514:streamRawPredict"

        with patch("litellm.completion_cost") as mock_cost:
            mock_cost.return_value = 0.0001
            received_chunks = []
            async for chunk in PassThroughStreamingHandler.chunk_processor(
                response=response,
                request_body=request_body,
                litellm_logging_obj=litellm_logging_obj,
                endpoint_type=EndpointType.VERTEX_AI,
                start_time=start_time,
                passthrough_success_handler_obj=passthrough_success_handler_obj,
                url_route=url_route,
            ):
                received_chunks.append(chunk)

            # Verify completion_cost was called with the correct model
            assert mock_cost.called
            call_args = mock_cost.call_args
            assert call_args[1]["model"] == "claude-sonnet-4@20250514"

    finally:
        litellm.include_cost_in_streaming_usage = original_value


_LIVE_ROUTE: Final = "/vertex_ai/live"
_LIVE_MODEL: Final = "gemini-live-2.5-flash"
_START: Final = datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
_END: Final = datetime(2025, 1, 2, 3, 4, 9, tzinfo=timezone.utc)
_FIRST_TURN_USAGE: Final = {"promptTokenCount": 10, "candidatesTokenCount": 4, "totalTokenCount": 14}
_SECOND_TURN_USAGE: Final = {"promptTokenCount": 30, "candidatesTokenCount": 6, "totalTokenCount": 36}


def _logging_obj() -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model="unknown",
        messages=[{"role": "user", "content": "WebSocket connection"}],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=_START,
        litellm_call_id="call-live",
        function_id="websocket_passthrough",
    )


def _normalize_live_session(response_body: dict | list[dict[str, object]] | None) -> dict:
    return PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=httpx.Response(200, request=httpx.Request("GET", f"https://proxy.example.test{_LIVE_ROUTE}")),
        response_body=response_body,
        request_body={},
        logging_obj=_logging_obj(),
        url_route=_LIVE_ROUTE,
        result="websocket_connection_successful",
        start_time=_START,
        end_time=_END,
        cache_hit=False,
        model=_LIVE_MODEL,
    )


@pytest.mark.usefixtures("local_model_cost_map")
def test_vertex_ai_live_route_sums_usage_of_every_turn_in_the_websocket_frames() -> None:
    normalized = _normalize_live_session(
        [
            {"setupComplete": {}},
            {"serverContent": {"modelTurn": {"parts": [{"text": "hello"}]}}},
            {"usageMetadata": _FIRST_TURN_USAGE},
            {"serverContent": {"modelTurn": {"parts": [{"text": "goodbye"}]}}},
            {"usageMetadata": _SECOND_TURN_USAGE},
        ]
    )

    response = normalized["standard_logging_response_object"]
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (40, 10, 50)
    assert response.model == _LIVE_MODEL
    assert normalized["kwargs"] == {"model": _LIVE_MODEL, "custom_llm_provider": "vertex_ai"}


@pytest.mark.parametrize(
    "response_body",
    [
        pytest.param({"usageMetadata": _FIRST_TURN_USAGE}, id="single-json-object"),
        pytest.param(None, id="no-body"),
        pytest.param([{"setupComplete": {}}], id="frames-without-usage"),
    ],
)
@pytest.mark.usefixtures("local_model_cost_map")
def test_vertex_ai_live_route_without_usage_frames_yields_no_logging_response(
    response_body: dict | list[dict[str, object]] | None,
) -> None:
    normalized = _normalize_live_session(response_body)

    assert normalized["standard_logging_response_object"] is None
    assert normalized["kwargs"] == {"model": _LIVE_MODEL}


REALTIME_FRAMES: Final = [
    {"type": "session.created", "session": {"id": "sess_fake", "model": "gpt-realtime-2.1"}},
    {
        "type": "response.done",
        "response": {
            "usage": {
                "input_tokens": 33,
                "output_tokens": 16,
                "total_tokens": 49,
                "input_token_details": {"text_tokens": 33, "audio_tokens": 0, "cached_tokens": 0},
                "output_token_details": {"text_tokens": 16, "audio_tokens": 0},
            }
        },
    },
]


def _normalize(url_route: str, response_body: dict[str, object] | list[dict[str, object]]) -> dict:
    logging_obj: Final = MagicMock(model_call_details={}, litellm_call_id="call-fake")
    return PassThroughEndpointLogging().normalize_llm_passthrough_logging_payload(
        httpx_response=MagicMock(spec=httpx.Response),
        response_body=response_body,
        request_body={},
        logging_obj=logging_obj,
        url_route=url_route,
        result="websocket_connection_successful",
        start_time=_START,
        end_time=_END,
        cache_hit=False,
        litellm_call_id="call-fake",
    )


@pytest.mark.parametrize("url_route", ["/openai/v1/realtime", "/openai_passthrough/v1/realtime"])
def test_openai_websocket_frames_reach_the_websocket_cost_handler(url_route):
    normalized: Final = _normalize(url_route, REALTIME_FRAMES)

    assert normalized["kwargs"]["model"] == "gpt-realtime-2.1"
    assert normalized["kwargs"]["custom_llm_provider"] == "openai"
    prices: Final = litellm.model_cost["gpt-realtime-2.1"]
    assert normalized["kwargs"]["response_cost"] == pytest.approx(
        33 * prices["input_cost_per_token"] + 16 * prices["output_cost_per_token"]
    )
    assert normalized["standard_logging_response_object"].usage.total_tokens == 49


def test_openai_http_passthrough_bodies_are_left_to_the_http_handlers():
    normalized: Final = _normalize("/openai/v1/responses", {"model": "gpt-5.4-mini", "usage": {"input_tokens": 13}})

    assert normalized["standard_logging_response_object"] is None
    assert normalized["kwargs"] == {"litellm_call_id": "call-fake"}


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_mode", ["once", "twice", "scope", "none"])
@pytest.mark.parametrize("cancel_phase", ["allocation", "lock"])
async def test_completed_passthrough_cancellation_preserves_accounting(
    monkeypatch: pytest.MonkeyPatch, cancel_mode: str, cancel_phase: str, native_budgets_on: None
) -> None:
    from unittest.mock import create_autospec

    import anyio

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.spend_tracking.budget_reservation import release_unbound_budget_reservation
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

    class AllowanceCounter:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.calls = 0
            self.units = 0.0

        async def async_increment(self, key: str, value: float, ttl: int | None = None) -> float:
            self.started.set()
            await self.release.wait()
            self.calls += 1
            self.units += value
            return self.units

    now: Final = datetime(2026, 10, 20, tzinfo=timezone.utc)
    model: Final = "passthrough-cancellation-test"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "litellm_provider": "vertex_ai",
            "mode": "chat",
            "input_cost_per_token": 0.01,
            "output_cost_per_token": 0.02,
            "web_search_billing_unit": "per_query",
            "search_context_cost_per_query": {"search_context_size_medium": 0.01},
            "search_free_requests": {"count": 2, "period": "month", "shared_group": "cancelled-pass-through"},
        },
    )
    monkeypatch.setattr(litellm, "apply_search_free_tier", True)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    counters: Final = SpendCounterStore(connect(None).spend_counters())
    for key in ("spend:key:pass-through-key", "spend:team:pass-through-team"):
        counters.set_local(key, 1.5)
    monkeypatch.setattr(proxy_server, "spend_counter_store", counters)
    reservation: Final = await native_reservation(
        counters,
        UserAPIKeyAuth(api_key="pass-through-key", team_id="pass-through-team"),
        [
            {"counter_key": key, "entity_type": "Key", "entity_id": key}
            for key in ("spend:key:pass-through-key", "spend:team:pass-through-team")
        ],
        0.4,
    )
    assert reservation["callback_bound"] is False
    for key in ("spend:key:pass-through-key", "spend:team:pass-through-team"):
        assert counters.get_local(key) == pytest.approx(1.9)
    writer: Final = create_autospec(DBSpendUpdateWriter, instance=True)
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging.db_spend_update_writer = writer
    allowance: Final = AllowanceCounter()
    monkeypatch.setattr(proxy_logging.internal_usage_cache.dual_cache, "redis_cache", allowance)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    logging_obj: Final = LiteLLMLoggingObj(
        model=model,
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=now,
        litellm_call_id="cancelled-pass-through",
        function_id="cancelled-pass-through",
    )
    logging_obj.add_dynamic_callback(ProxyDBLogger(spend_writer=lambda: writer))
    logging_obj.update_environment_variables(
        model=model,
        custom_llm_provider="vertex_ai",
        optional_params={},
        litellm_params={
            "metadata": {
                "user_api_key": "pass-through-key",
                "user_api_key_user_id": "pass-through-user",
                "user_api_key_team_id": "pass-through-team",
                "user_api_key_budget_reservation": reservation,
            }
        },
    )
    result: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=PromptTokensDetailsWrapper(web_search_requests=3),
        ),
    )
    result._hidden_params["response_cost"] = 0.5
    scope: Final = anyio.CancelScope()
    entered: Final = asyncio.Event()

    async def dispatch() -> None:
        with scope:
            entered.set()
            await PassThroughEndpointLogging().handle_logging(
                logging_obj=logging_obj,
                standard_logging_response_object=result,
                result="",
                start_time=now,
                end_time=now,
                cache_hit=False,
                finalize_before_dispatch=True,
            )

    if cancel_phase == "lock":
        await logging_obj.cost_finalization_lock.acquire()
    pending: Final = asyncio.create_task(dispatch())
    await entered.wait()
    if cancel_phase == "allocation":
        await allowance.started.wait()
    if cancel_mode == "scope":
        scope.cancel()
    elif cancel_mode != "none":
        pending.cancel()
        await asyncio.sleep(0)
        if cancel_mode == "twice":
            pending.cancel()
    if cancel_phase == "lock":
        logging_obj.cost_finalization_lock.release()
    allowance.release.set()
    if cancel_mode in ("once", "twice"):
        with pytest.raises(asyncio.CancelledError):
            await pending
    else:
        await pending
        assert scope.cancelled_caught is (cancel_mode == "scope")
    assert reservation["callback_bound"] is True
    await release_unbound_budget_reservation(reservation)
    await GLOBAL_LOGGING_WORKER.flush()
    assert allowance.calls == 1
    assert allowance.units == 3
    assert writer.update_database.await_count == 1
    recorded: Final = writer.update_database.call_args.kwargs
    assert recorded["response_cost"] == pytest.approx(0.48)
    payload: Final = recorded["kwargs"]["standard_logging_object"]
    assert payload["cost_finalized"] is True
    assert (payload["prompt_tokens"], payload["completion_tokens"]) == (10, 5)
    assert reservation["finalized"] is True
    for key in ("spend:key:pass-through-key", "spend:team:pass-through-team"):
        assert counters.get_local(key) == pytest.approx(1.98)


_BACKGROUND_MODEL: Final = "gemini-omni-1.2-flash"
_CREATOR_COLLECTION: Final = (
    "https://aiplatform.googleapis.com/v1beta1/projects/proj-creator/locations/global/interactions"
)
_INTERACTION_ID: Final = "v1_ChdpbnRlcmFjdGlvbi1iYWNrZ3JvdW5k"
_INTERACTION_URL: Final = f"{_CREATOR_COLLECTION}/{_INTERACTION_ID}"
_CREATE_CALL_ID: Final = "0d4b7e19-6a2c-4f83-9e51-2c8a7f3b6d40"
_READ_CALL_ID: Final = "c71e5a93-2f0d-4b68-a4c9-8e3d1b7f2a05"
_UPSTREAM_AUTHORIZATION: Final = "Bearer ya29.creator-token"
_DISPATCH_TIME: Final = datetime(2026, 12, 2, 17, 52, 47)
_POLLS: Final = PollSchedule(initial_interval_seconds=0.001, max_interval_seconds=0.001, timeout_seconds=5.0)
_CREATOR_METADATA: Final = {
    "user_api_key": "88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b",
    "user_api_key_team_id": "team-creator",
    "user_api_key_user_id": "user-creator",
}
_READER_METADATA: Final = {
    "user_api_key": "4a5ec0ad6c1e9b3fd0a8b2c7e91f3d6a5b4c2e1f0a9b8c7d6e5f4a3b2c1d0e9f",
    "user_api_key_team_id": "team-reader",
    "user_api_key_user_id": "user-reader",
}
_BACKGROUND_USAGE: Final = {
    "total_input_tokens": 8,
    "input_tokens_by_modality": [{"modality": "text", "tokens": 8}],
    "total_output_tokens": 32,
    "output_tokens_by_modality": [{"modality": "text", "tokens": 32}],
    "total_thought_tokens": 986,
    "total_tokens": 1026,
}
_BACKGROUND_REQUEST: Final = {"model": _BACKGROUND_MODEL, "input": "Write a haiku", "background": True, "store": True}


def _interaction(status: str, usage: Mapping[str, object] | None = None) -> dict[str, object]:
    body: Final = {"id": _INTERACTION_ID, "model": _BACKGROUND_MODEL, "object": "interaction", "status": status}
    return body if usage is None else {**body, "service_tier": "standard", "steps": [], "usage": dict(usage)}


class _SettlementTable:
    def __init__(self) -> None:
        self.claimed: Final[set[str]] = set()

    async def create_many(self, data: Sequence[Mapping[str, str]], *, skip_duplicates: bool) -> int:
        new_ids: Final = {row["response_id"] for row in data} - self.claimed
        self.claimed.update(new_ids)
        return len(new_ids)

    async def delete_many(self, *, where: Mapping[str, str]) -> int:
        released: Final = where["response_id"] in self.claimed
        self.claimed.discard(where["response_id"])
        return int(released)

    def unblock(self) -> None:
        return None


class _ClaimsMeet(_SettlementTable):
    def __init__(self, parties: int) -> None:
        super().__init__()
        self.parties: Final = parties
        self.attempts: Final[list[str]] = []
        self.all_arrived: Final = asyncio.Event()

    async def create_many(self, data: Sequence[Mapping[str, str]], *, skip_duplicates: bool) -> int:
        self.attempts.extend(row["response_id"] for row in data)
        if len(self.attempts) >= self.parties:
            self.all_arrived.set()
        await self.all_arrived.wait()
        return await super().create_many(data, skip_duplicates=skip_duplicates)

    def unblock(self) -> None:
        self.all_arrived.set()


class _FirstClaimHeld(_SettlementTable):
    def __init__(self) -> None:
        super().__init__()
        self.first_inserted: Final = asyncio.Event()
        self.release: Final = asyncio.Event()
        self.later_claim_lost: Final = asyncio.Event()

    async def create_many(self, data: Sequence[Mapping[str, str]], *, skip_duplicates: bool) -> int:
        inserted: Final = await super().create_many(data, skip_duplicates=skip_duplicates)
        if self.first_inserted.is_set():
            if not inserted:
                self.later_claim_lost.set()
            return inserted
        self.first_inserted.set()
        await self.release.wait()
        return inserted

    def unblock(self) -> None:
        self.release.set()


class _FirstClaimUnrecorded(_SettlementTable):
    def __init__(self) -> None:
        super().__init__()
        self.refused: Final[list[str]] = []

    async def create_many(self, data: Sequence[Mapping[str, str]], *, skip_duplicates: bool) -> int:
        if not self.refused:
            self.refused.extend(row["response_id"] for row in data)
            raise ConnectionResetError("server closed the connection unexpectedly")
        return await super().create_many(data, skip_duplicates=skip_duplicates)


@dataclass(frozen=True, slots=True)
class _CreatorRow:
    response_id: str
    upstream_url: str
    create_context: object


class _CreatorTable:
    def __init__(self, lookups_fail: bool = False) -> None:
        self.rows: Final[dict[str, _CreatorRow]] = {}
        self.lookups_fail: Final = lookups_fail

    async def create(self, *, data: Mapping[str, object]) -> _CreatorRow:
        stored_context: Final = data["create_context"]
        row: Final = _CreatorRow(
            response_id=str(data["response_id"]),
            upstream_url=str(data["upstream_url"]),
            create_context=json.loads(json.dumps(getattr(stored_context, "data", stored_context))),
        )
        self.rows[row.response_id] = row
        return row

    async def find_unique(self, *, where: Mapping[str, str]) -> _CreatorRow | None:
        if self.lookups_fail:
            raise ConnectionResetError("server closed the connection unexpectedly")
        return self.rows.get(where["response_id"])

    async def update_many(self, *, data: Mapping[str, object], where: Mapping[str, object]) -> int:
        return int(str(where["response_id"]) in self.rows)

    async def delete_many(self, *, where: Mapping[str, object]) -> int:
        return int(self.rows.pop(str(where["response_id"]), None) is not None)


class _ScriptedFetch:
    def __init__(self) -> None:
        self.outcomes: Final[asyncio.Queue[FetchOutcome]] = asyncio.Queue()
        self.requests: Final[list[BackgroundResponsePollRequest]] = []
        self.entered: Final = asyncio.Event()

    async def __call__(self, request: BackgroundResponsePollRequest) -> FetchOutcome:
        self.requests.append(request)
        self.entered.set()
        return await self.outcomes.get()


class _SpendRows:
    def __init__(self) -> None:
        self.rows: Final[list[SpendLogsPayload]] = []

    async def __call__(
        self,
        *,
        logging_obj: LiteLLMLoggingObj,
        standard_logging_response_object: object,
        result: str,
        start_time: datetime,
        end_time: datetime,
        cache_hit: bool,
        **kwargs: object,
    ) -> None:
        await PassThroughEndpointLogging().handle_logging(
            logging_obj=logging_obj,
            standard_logging_response_object=standard_logging_response_object,
            result=result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=cache_hit,
            **kwargs,
        )
        await GLOBAL_LOGGING_WORKER.flush()
        self.rows.append(
            get_logging_payload(
                kwargs=logging_obj.model_call_details,
                response_obj=standard_logging_response_object,
                start_time=start_time,
                end_time=end_time,
            )
        )

    def billed(self) -> tuple[SpendLogsPayload, ...]:
        return tuple(row for row in self.rows if row["spend"])

    def logged_for(self, team_id: str) -> tuple[SpendLogsPayload, ...]:
        return tuple(row for row in self.rows if row["team_id"] == team_id)


@dataclass(frozen=True, slots=True)
class _BackgroundInteractions:
    rows: _SpendRows
    settlements: _SettlementTable
    settlement_store: PrismaBackgroundResponseSettlementStore
    creators: _CreatorTable
    fetch: _ScriptedFetch
    logging: PassThroughEndpointLogging

    def poll(self) -> "asyncio.Task[None]":
        return self.logging.background_response_poller.active[_INTERACTION_ID]


def _background_interactions(
    polls: bool, settlements: _SettlementTable | None = None, creators: _CreatorTable | None = None
) -> _BackgroundInteractions:
    rows: Final = _SpendRows()
    settlement_table: Final = _SettlementTable() if settlements is None else settlements
    settlement_store: Final = PrismaBackgroundResponseSettlementStore(table=lambda: settlement_table, timeout_seconds=5)
    creator_table: Final = _CreatorTable() if creators is None else creators
    fetch: Final = _ScriptedFetch()
    return _BackgroundInteractions(
        rows=rows,
        settlements=settlement_table,
        settlement_store=settlement_store,
        creators=creator_table,
        fetch=fetch,
        logging=PassThroughEndpointLogging(
            log_dispatch=rows,
            background_response_settlement=settlement_store,
            background_response_creators=PrismaBackgroundResponseCreatorStore(
                table=lambda: creator_table, timeout_seconds=5
            ),
            background_response_poller=BackgroundResponsePoller(
                fetch=fetch, schedule=_POLLS, database_configured=lambda: polls, now=lambda: _DISPATCH_TIME
            ),
        ),
    )


@contextlib.asynccontextmanager
async def _cancelled_on_exit(
    interactions: _BackgroundInteractions, *tasks: "asyncio.Task[None]"
) -> AsyncIterator[None]:
    try:
        yield
    finally:
        interactions.settlements.unblock()
        pending: Final = (*tasks, *interactions.logging.background_response_poller.active.values())
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await asyncio.gather(*interactions.settlement_store.late_claims, return_exceptions=True)


def _keyed_logging_obj(litellm_call_id: str, metadata: Mapping[str, object]) -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="unknown",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=_DISPATCH_TIME,
        litellm_call_id=litellm_call_id,
        function_id="vertex-interactions",
    )
    logging_obj.update_environment_variables(
        model="unknown",
        user="unknown",
        optional_params={},
        litellm_params={"metadata": dict(metadata)},
        call_type="pass_through_endpoint",
    )
    return logging_obj


async def _passed_through(
    interactions: _BackgroundInteractions,
    request: httpx.Request,
    request_body: dict[str, object],
    response_body: dict[str, object],
    litellm_call_id: str,
    metadata: Mapping[str, object],
) -> None:
    url_route: Final = str(request.url)
    await interactions.logging.pass_through_async_success_handler(
        httpx_response=httpx.Response(200, json=response_body, request=request),
        response_body=response_body,
        logging_obj=_keyed_logging_obj(litellm_call_id, metadata),
        url_route=url_route,
        result="",
        start_time=_DISPATCH_TIME,
        end_time=_DISPATCH_TIME,
        cache_hit=False,
        request_body=request_body,
        passthrough_logging_payload=PassthroughStandardLoggingPayload(
            url=url_route, request_body=request_body, request_method=request.method
        ),
        custom_llm_provider=None,
        finalize_before_dispatch=True,
    )


async def _created(
    interactions: _BackgroundInteractions, request_body: Mapping[str, object] = _BACKGROUND_REQUEST
) -> None:
    created_body: Final = (
        _interaction("in_progress")
        if request_body.get("background") is True
        else _interaction("completed", _BACKGROUND_USAGE)
    )
    await _passed_through(
        interactions,
        httpx.Request(
            "POST", _CREATOR_COLLECTION, headers={"authorization": _UPSTREAM_AUTHORIZATION}, json=dict(request_body)
        ),
        dict(request_body),
        created_body,
        _CREATE_CALL_ID,
        _CREATOR_METADATA,
    )


async def _read(
    interactions: _BackgroundInteractions, response_body: dict[str, object], url: str = _INTERACTION_URL
) -> None:
    await _passed_through(
        interactions,
        httpx.Request("GET", url, headers={"authorization": "Bearer ya29.reader-token"}),
        {},
        response_body,
        _READ_CALL_ID,
        _READER_METADATA,
    )


async def _bounded(awaitable: Awaitable[object]) -> None:
    await asyncio.wait_for(awaitable, timeout=5)


async def _foreground_spend() -> float:
    foreground: Final = _background_interactions(polls=False)
    await _created(foreground, {**_BACKGROUND_REQUEST, "background": False})
    (row,) = foreground.rows.rows
    return row["spend"]


def _assert_billed_once_to_the_creator(interactions: _BackgroundInteractions, foreground_spend: float) -> None:
    (billed,) = interactions.rows.billed()
    create_row: Final = interactions.rows.rows[0]
    assert billed["team_id"] == _CREATOR_METADATA["user_api_key_team_id"]
    assert billed["user"] == _CREATOR_METADATA["user_api_key_user_id"]
    assert billed["api_key"] == create_row["api_key"]
    assert billed["request_id"] == f"{create_row['request_id']}_background_cost"
    assert (billed["prompt_tokens"], billed["completion_tokens"], billed["total_tokens"]) == (8, 1018, 1026)
    assert billed["spend"] == pytest.approx(foreground_spend)
    assert foreground_spend > 0
    assert not any(row["spend"] for row in interactions.rows.logged_for(_READER_METADATA["user_api_key_team_id"]))


class TestVertexBackgroundInteractionCreatorBilling:
    @pytest.mark.asyncio
    async def test_a_finished_read_by_another_key_bills_the_creator_once(self, local_model_cost_map):
        interactions: Final = _background_interactions(polls=False)

        await _created(interactions)
        await _read(interactions, _interaction("in_progress"))
        await _read(interactions, _interaction("completed", _BACKGROUND_USAGE))
        await _read(interactions, _interaction("completed", _BACKGROUND_USAGE))

        _assert_billed_once_to_the_creator(interactions, await _foreground_spend())
        assert len(interactions.rows.logged_for(_READER_METADATA["user_api_key_team_id"])) == 3
        assert interactions.creators.rows == {}

    @pytest.mark.asyncio
    async def test_readers_that_both_reach_the_claim_bill_the_creator_once(self, local_model_cost_map):
        claims: Final = _ClaimsMeet(parties=2)
        interactions: Final = _background_interactions(polls=False, settlements=claims)
        await _created(interactions)
        readers: Final = tuple(
            asyncio.create_task(_read(interactions, _interaction("completed", _BACKGROUND_USAGE))) for _ in range(2)
        )

        async with _cancelled_on_exit(interactions, *readers):
            await _bounded(claims.all_arrived.wait())
            await _bounded(asyncio.gather(*readers))

        assert claims.attempts == [_INTERACTION_ID, _INTERACTION_ID]
        _assert_billed_once_to_the_creator(interactions, await _foreground_spend())

    @pytest.mark.asyncio
    async def test_a_read_that_loses_the_claim_to_the_poll_bills_nothing_while_the_poll_bills_the_creator(
        self, local_model_cost_map
    ):
        claims: Final = _FirstClaimHeld()
        interactions: Final = _background_interactions(polls=True, settlements=claims)
        await _created(interactions)

        async with _cancelled_on_exit(interactions):
            await _bounded(interactions.fetch.entered.wait())
            poll: Final = interactions.poll()
            interactions.fetch.outcomes.put_nowait(Fetched(body=_interaction("completed", _BACKGROUND_USAGE)))
            await _bounded(claims.first_inserted.wait())

            await _read(interactions, _interaction("completed", _BACKGROUND_USAGE))

            assert claims.later_claim_lost.is_set()
            assert interactions.rows.billed() == ()
            claims.release.set()
            await _bounded(poll)

        _assert_billed_once_to_the_creator(interactions, await _foreground_spend())

    @pytest.mark.asyncio
    async def test_a_poll_that_loses_the_claim_to_a_read_ends_while_the_read_bills_the_creator(
        self, local_model_cost_map
    ):
        claims: Final = _FirstClaimHeld()
        interactions: Final = _background_interactions(polls=True, settlements=claims)
        await _created(interactions)

        async with _cancelled_on_exit(interactions):
            await _bounded(interactions.fetch.entered.wait())
            poll: Final = interactions.poll()
            reader: Final = asyncio.create_task(_read(interactions, _interaction("completed", _BACKGROUND_USAGE)))
            async with _cancelled_on_exit(interactions, reader):
                await _bounded(claims.first_inserted.wait())
                interactions.fetch.outcomes.put_nowait(Fetched(body=_interaction("completed", _BACKGROUND_USAGE)))
                await _bounded(poll)

                assert claims.later_claim_lost.is_set()
                assert interactions.rows.billed() == ()
                claims.release.set()
                await _bounded(reader)

        _assert_billed_once_to_the_creator(interactions, await _foreground_spend())

    @pytest.mark.asyncio
    async def test_a_read_whose_claim_cannot_be_recorded_defers_the_creator_bill_to_a_later_read(
        self, local_model_cost_map
    ):
        claims: Final = _FirstClaimUnrecorded()
        interactions: Final = _background_interactions(polls=False, settlements=claims)
        await _created(interactions)

        await _read(interactions, _interaction("completed", _BACKGROUND_USAGE))

        assert claims.refused == [_INTERACTION_ID]
        assert interactions.rows.billed() == ()
        assert set(interactions.creators.rows) == {_INTERACTION_ID}

        await _read(interactions, _interaction("completed", _BACKGROUND_USAGE))

        _assert_billed_once_to_the_creator(interactions, await _foreground_spend())
        assert interactions.creators.rows == {}

    @pytest.mark.asyncio
    async def test_a_background_interaction_nobody_reads_is_billed_once_by_its_poll(self, local_model_cost_map):
        interactions: Final = _background_interactions(polls=True)
        await _created(interactions)

        async with _cancelled_on_exit(interactions):
            await _bounded(interactions.fetch.entered.wait())
            poll: Final = interactions.poll()
            interactions.fetch.outcomes.put_nowait(Fetched(body=_interaction("in_progress")))
            interactions.fetch.outcomes.put_nowait(Fetched(body=_interaction("completed", _BACKGROUND_USAGE)))
            await _bounded(poll)

        _assert_billed_once_to_the_creator(interactions, await _foreground_spend())
        assert [request.url for request in interactions.fetch.requests] == [httpx.URL(_INTERACTION_URL)] * 2
        assert ("authorization", _UPSTREAM_AUTHORIZATION) in interactions.fetch.requests[0].headers
        assert interactions.creators.rows == {}

    @pytest.mark.asyncio
    async def test_a_poll_that_finds_the_interaction_ended_without_usage_forgets_it_unbilled(
        self, local_model_cost_map
    ):
        interactions: Final = _background_interactions(polls=True)
        await _created(interactions)

        async with _cancelled_on_exit(interactions):
            await _bounded(interactions.fetch.entered.wait())
            poll: Final = interactions.poll()
            interactions.fetch.outcomes.put_nowait(Fetched(body=_interaction("cancelled")))
            await _bounded(poll)

        assert interactions.rows.billed() == ()
        assert interactions.settlements.claimed == set()
        assert interactions.creators.rows == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "usage", "bills"),
        [
            ("cancelled", _BACKGROUND_USAGE, True),
            ("incomplete", _BACKGROUND_USAGE, True),
            ("failed", _BACKGROUND_USAGE, True),
            ("cancelled", None, False),
            ("failed", None, False),
            ("queued", None, False),
        ],
    )
    async def test_a_read_bills_the_creator_only_when_the_interaction_stopped_with_usage(
        self, local_model_cost_map, status: str, usage: Mapping[str, object] | None, bills: bool
    ):
        interactions: Final = _background_interactions(polls=False)
        await _created(interactions)

        await _read(interactions, _interaction(status, usage))

        if bills:
            _assert_billed_once_to_the_creator(interactions, await _foreground_spend())
            return
        assert interactions.rows.billed() == ()
        assert interactions.settlements.claimed == set()
        assert set(interactions.creators.rows) == {_INTERACTION_ID}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("recorded", ["foreground_create", "unknown_to_the_proxy", "creator_lookup_fails"])
    async def test_a_finished_read_without_a_recorded_background_creator_bills_nobody(
        self, local_model_cost_map, recorded: str
    ):
        interactions: Final = _background_interactions(
            polls=False, creators=_CreatorTable(lookups_fail=recorded == "creator_lookup_fails")
        )
        if recorded == "foreground_create":
            await _created(interactions, {**_BACKGROUND_REQUEST, "background": False})
        if recorded == "creator_lookup_fails":
            await _created(interactions)

        await _read(interactions, _interaction("completed", _BACKGROUND_USAGE))

        (read_row,) = interactions.rows.logged_for(_READER_METADATA["user_api_key_team_id"])
        assert not read_row["spend"]
        assert len(interactions.rows.billed()) == (1 if recorded == "foreground_create" else 0)
        assert interactions.settlements.claimed == set()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "read_url",
        [
            _INTERACTION_URL.replace("aiplatform.googleapis.com", "us-central1-aiplatform.googleapis.com"),
            _INTERACTION_URL.replace("proj-creator", "proj-reader"),
            _INTERACTION_URL.replace("locations/global", "locations/us-central1"),
        ],
        ids=["other_host", "same_host_other_project", "same_host_other_location"],
    )
    async def test_a_finished_read_of_another_collection_does_not_bill_the_creator(
        self, local_model_cost_map, read_url: str
    ):
        interactions: Final = _background_interactions(polls=False)
        await _created(interactions)

        await _read(interactions, _interaction("completed", _BACKGROUND_USAGE), url=read_url)

        assert interactions.rows.billed() == ()
        assert interactions.settlements.claimed == set()
        assert set(interactions.creators.rows) == {_INTERACTION_ID}

    @pytest.mark.asyncio
    async def test_a_finished_interaction_deleted_through_the_proxy_bills_its_creator_first(
        self, local_model_cost_map
    ):
        interactions: Final = _background_interactions(polls=False)
        await _created(interactions)
        interactions.fetch.outcomes.put_nowait(Fetched(body=_interaction("completed", _BACKGROUND_USAGE)))

        await interactions.logging.settle_background_response_before_delete(
            "DELETE", _INTERACTION_URL, {"authorization": "Bearer ya29.reader-token"}
        )

        _assert_billed_once_to_the_creator(interactions, await _foreground_spend())
        assert [request.url for request in interactions.fetch.requests] == [httpx.URL(_INTERACTION_URL)]

    @pytest.mark.asyncio
    async def test_a_delete_of_another_projects_interaction_does_not_settle_the_creator(self, local_model_cost_map):
        interactions: Final = _background_interactions(polls=False)
        await _created(interactions)

        await interactions.logging.settle_background_response_before_delete(
            "DELETE", _INTERACTION_URL.replace("proj-creator", "proj-reader"), {}
        )

        assert interactions.fetch.requests == []
        assert interactions.rows.billed() == ()
        assert set(interactions.creators.rows) == {_INTERACTION_ID}

    @pytest.mark.asyncio
    async def test_without_a_proxy_database_a_background_create_is_never_polled_or_billed(self, local_model_cost_map):
        rows: Final = _SpendRows()
        fetch: Final = _ScriptedFetch()
        settlement_store: Final = PrismaBackgroundResponseSettlementStore(table=lambda: None)
        passthrough_logging: Final = PassThroughEndpointLogging(
            log_dispatch=rows,
            background_response_settlement=settlement_store,
            background_response_creators=PrismaBackgroundResponseCreatorStore(table=lambda: None),
            background_response_poller=BackgroundResponsePoller(fetch=fetch, database_configured=lambda: False),
        )
        interactions: Final = _BackgroundInteractions(
            rows, _SettlementTable(), settlement_store, _CreatorTable(), fetch, passthrough_logging
        )

        await _created(interactions)
        await _read(interactions, _interaction("completed", _BACKGROUND_USAGE))

        assert passthrough_logging.background_response_poller.active == {}
        assert fetch.requests == []
        assert rows.billed() == ()
