"""Regression tests for LIT-4185 — /v1/responses streaming must stamp
completion_start_time on the first chunk so downstream TTFT consumers
(Prometheus, OTEL, SpendLogs completionStartTime) do not fall back to
completion_start_time = end_time."""

import asyncio, importlib
import copy
import functools
import gc
import json
import logging
import threading
import time
import weakref
from pathlib import Path
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from datetime import datetime
from typing import Final, Literal, Optional
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
from fastapi import HTTPException
import websockets.exceptions
from pydantic import BaseModel, TypeAdapter
from pydantic_core import PydanticSerializationError

import litellm
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import UPSTREAM_USAGE_COST, billed_usage_cost
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj, StandardLoggingPayloadSetup
from litellm.litellm_core_utils.model_cost_table import changed_in_place
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.llms.bigmodel.responses.transformation import BigModelResponsesAPIConfig
from litellm.llms.volcengine.responses.transformation import VolcEngineResponsesAPIConfig
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.utils import ProxyLogging
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.responses.streaming_iterator import (
    CachedResponsesAPIStreamingIterator,
    MockResponsesAPIStreamingIterator,
    ResponsesAPIStreamingIterator,
    SyncResponsesAPIStreamingIterator,
    _estimate_usage_from_text,
)
from litellm.types.llms.openai import (
    ResponseAPIUsage,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseIncompleteEvent,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
    ResponsesAPIStreamingResponse,
)
from contextlib import suppress
from litellm.responses import streaming_iterator as streaming_module
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.utils import CallTypes
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome
from types import SimpleNamespace


def _sse_event(payload: dict) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def _mock_config() -> Mock:
    mock_config = Mock(spec=BaseResponsesAPIConfig)
    mock_responses_api_response = ResponsesAPIResponse(
        id="resp_ttft",
        created_at=0,
        status="completed",
        model="gpt-4o-mini",
        object="response",
        output=[],
        usage=ResponseAPIUsage(input_tokens=1, output_tokens=1, total_tokens=2),
    )

    def _transform(model, parsed_chunk, logging_obj):
        evt_type = parsed_chunk.get("type")
        if evt_type == "response.completed":
            return ResponseCompletedEvent(
                type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
                response=mock_responses_api_response,
            )
        stub = Mock()
        stub.type = evt_type
        return stub

    mock_config.transform_streaming_response.side_effect = _transform
    return mock_config


def _make_iterator(
    *,
    sse_events: list[bytes],
    logging_obj: LiteLLMLoggingObj,
    trailing_error: Optional[Exception] = None,
    config: Mock | None = None,
    request_data: dict | None = None,
    litellm_metadata: dict[str, object] | None = None,
    headers: dict[str, str] | None = None,
) -> ResponsesAPIStreamingIterator:
    async def aiter_bytes():
        for evt in sse_events:
            yield evt
        if trailing_error is not None:
            raise trailing_error

    mock_response = Mock()
    mock_response.headers = headers or {}
    mock_response.aiter_bytes = aiter_bytes

    return ResponsesAPIStreamingIterator(
        response=mock_response,
        model="gpt-4o-mini",
        responses_api_provider_config=config or _mock_config(),
        logging_obj=logging_obj,
        litellm_metadata=litellm_metadata or {},
        custom_llm_provider="openai",
        request_data=request_data,
    )


def _make_sync_iterator(
    *,
    sse_events: list[bytes],
    logging_obj: LiteLLMLoggingObj,
    trailing_error: Optional[Exception] = None,
    headers: dict[str, str] | None = None,
) -> SyncResponsesAPIStreamingIterator:
    def iter_bytes():
        for evt in sse_events:
            yield evt
        if trailing_error is not None:
            raise trailing_error

    mock_response = Mock()
    mock_response.headers = headers or {}
    mock_response.iter_bytes = iter_bytes

    return SyncResponsesAPIStreamingIterator(
        response=mock_response,
        model="gpt-4o-mini",
        responses_api_provider_config=_mock_config(),
        logging_obj=logging_obj,
        litellm_metadata={},
        custom_llm_provider="openai",
    )


def _logging_obj_stub() -> Mock:
    logging_obj = Mock(spec=LiteLLMLoggingObj)
    logging_obj.completion_start_time = None
    logging_obj.model_call_details = {"litellm_params": {}}
    return logging_obj


@pytest.mark.asyncio
async def test_responses_streaming_stamps_completion_start_time_on_first_chunk():
    """Without the fix, `logging_obj.completion_start_time` stays None across the
    entire stream and _success_handler_helper_fn falls back to end_time — collapsing
    the reported TTFT to full generation time."""
    logging_obj = Mock(spec=LiteLLMLoggingObj)
    logging_obj.completion_start_time = None
    logging_obj.model_call_details = {"litellm_params": {}}
    stamped: list[datetime] = []

    def _update(*, completion_start_time):
        stamped.append(completion_start_time)
        logging_obj.completion_start_time = completion_start_time
        logging_obj.model_call_details["completion_start_time"] = completion_start_time

    logging_obj.update_completion_start_time.side_effect = _update

    iterator = _make_iterator(
        sse_events=[
            _sse_event({"type": "response.created"}),
            _sse_event({"type": "response.output_text.delta", "delta": "hi"}),
            _sse_event({"type": "response.completed"}),
        ],
        logging_obj=logging_obj,
    )

    async for _ in iterator:
        pass

    assert len(stamped) == 1, (
        f"Expected exactly one first-chunk stamp; got {len(stamped)}. "
        "Later chunks must not re-stamp completion_start_time."
    )
    assert isinstance(stamped[0], datetime)


@pytest.mark.asyncio
async def test_responses_streaming_does_not_reset_prior_completion_start_time():
    """If `completion_start_time` is already set (e.g. by an outer wrapper), the
    iterator must not overwrite it — otherwise TTFT would collapse to
    time-to-last-chunk under contention."""
    prior = datetime(2020, 1, 1, 0, 0, 0)
    logging_obj = Mock(spec=LiteLLMLoggingObj)
    logging_obj.completion_start_time = prior
    logging_obj.model_call_details = {"litellm_params": {}}

    iterator = _make_iterator(
        sse_events=[
            _sse_event({"type": "response.created"}),
            _sse_event({"type": "response.completed"}),
        ],
        logging_obj=logging_obj,
    )

    async for _ in iterator:
        pass

    logging_obj.update_completion_start_time.assert_not_called()
    assert logging_obj.completion_start_time == prior


_COMPLETE_STREAM_EVENTS = [
    _sse_event({"type": "response.created"}),
    _sse_event({"type": "response.output_text.delta", "delta": "hi"}),
    _sse_event({"type": "response.completed"}),
]

_TRAILING_ERRORS = [
    httpx.ReadError("Response payload is not completed"),
    httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
]

_TRAILING_ERRORS_AFTER_COMPLETED = [*_TRAILING_ERRORS, httpx.ReadTimeout("Timeout on reading data from socket")]


@pytest.mark.asyncio
@pytest.mark.parametrize("trailing_error", _TRAILING_ERRORS_AFTER_COMPLETED, ids=type)
async def test_transport_error_after_completed_event_ends_stream_cleanly(trailing_error):
    """A sloppy connection close after `response.completed` must not turn a
    complete stream into an error (regression guard for the transport no longer
    swallowing ClientPayloadError/TransferEncodingError)."""
    iterator = _make_iterator(
        sse_events=_COMPLETE_STREAM_EVENTS,
        logging_obj=_logging_obj_stub(),
        trailing_error=trailing_error,
    )

    seen = [event.type async for event in iterator]

    assert ResponsesAPIStreamEvents.RESPONSE_COMPLETED in seen


@pytest.mark.asyncio
async def test_transport_error_before_completed_event_raises():
    """A connection lost before any terminal event is a real failure and must
    surface, not end the stream as if it completed."""
    iterator = _make_iterator(
        sse_events=_COMPLETE_STREAM_EVENTS[:-1],
        logging_obj=_logging_obj_stub(),
        trailing_error=httpx.ReadError("Response payload is not completed"),
    )

    with pytest.raises(httpx.ReadError):
        async for _ in iterator:
            pass


@pytest.mark.parametrize("trailing_error", _TRAILING_ERRORS_AFTER_COMPLETED, ids=type)
def test_sync_transport_error_after_completed_event_ends_stream_cleanly(trailing_error):
    iterator = _make_sync_iterator(
        sse_events=_COMPLETE_STREAM_EVENTS,
        logging_obj=_logging_obj_stub(),
        trailing_error=trailing_error,
    )

    seen = [event.type for event in iterator]

    assert ResponsesAPIStreamEvents.RESPONSE_COMPLETED in seen


def test_sync_transport_error_before_completed_event_raises():
    iterator = _make_sync_iterator(
        sse_events=_COMPLETE_STREAM_EVENTS[:-1],
        logging_obj=_logging_obj_stub(),
        trailing_error=httpx.ReadError("Response payload is not completed"),
    )

    with pytest.raises(httpx.ReadError):
        for _ in iterator:
            pass


_DONE_MARKER: Final = b"data: [DONE]\n\n"
_CREATED_EVENT: Final = _sse_event({"type": "response.created"})
_IN_PROGRESS_EVENT: Final = _sse_event({"type": "response.in_progress"})
_PARTIAL_OUTPUT_EVENTS: Final = _COMPLETE_STREAM_EVENTS[:-1]
_PRE_OUTPUT_PREFIXES: Final = [
    pytest.param([], True, id="nothing-yielded"),
    pytest.param([_CREATED_EVENT], False, id="created"),
    pytest.param([_CREATED_EVENT, _IN_PROGRESS_EVENT], False, id="created-and-in-progress"),
]


def _failure_tracking_logging_obj() -> Mock:
    logging_obj: Final = _logging_obj_stub()
    logging_obj.async_failure_handler = AsyncMock()
    return logging_obj


def _assert_failure_logged_once(logging_obj: Mock, exception: Exception) -> None:
    assert logging_obj.async_failure_handler.await_count == 1
    assert logging_obj.async_failure_handler.await_args.kwargs["exception"] is exception


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix, pre_first_chunk", _PRE_OUTPUT_PREFIXES)
@pytest.mark.parametrize("trailing_error", _TRAILING_ERRORS, ids=type)
async def test_transport_error_before_any_output_raises_fallback_error(prefix, pre_first_chunk, trailing_error):
    """A connection lost while only lifecycle events (response.created / response.in_progress)
    have streamed is fallback-eligible, so it must surface as the MidStreamFallbackError the
    router re-routes, carrying the raw transport error and no generated content."""
    logging_obj: Final = _failure_tracking_logging_obj()
    iterator: Final = _make_iterator(sse_events=prefix, logging_obj=logging_obj, trailing_error=trailing_error)

    with pytest.raises(MidStreamFallbackError) as exc_info:
        async for _ in iterator:
            pass

    assert exc_info.value.original_exception is trailing_error
    assert exc_info.value.is_pre_first_chunk is pre_first_chunk
    assert exc_info.value.generated_content == ""
    _assert_failure_logged_once(logging_obj, trailing_error)


@pytest.mark.asyncio
async def test_transport_error_after_output_started_is_not_fallback_eligible():
    logging_obj: Final = _failure_tracking_logging_obj()
    trailing_error: Final = httpx.ReadError("Response payload is not completed")
    iterator: Final = _make_iterator(
        sse_events=_PARTIAL_OUTPUT_EVENTS, logging_obj=logging_obj, trailing_error=trailing_error
    )

    with pytest.raises(httpx.ReadError) as exc_info:
        async for _ in iterator:
            pass

    assert exc_info.value is trailing_error
    _assert_failure_logged_once(logging_obj, trailing_error)


_READ_TIMEOUT_PREFIXES: Final = [
    pytest.param([], id="before-output"),
    pytest.param(_PARTIAL_OUTPUT_EVENTS, id="after-output"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", _READ_TIMEOUT_PREFIXES)
async def test_transport_read_timeout_raises_litellm_timeout(prefix):
    logging_obj: Final = _failure_tracking_logging_obj()
    stall: Final = httpx.ReadTimeout("")
    iterator: Final = _make_iterator(sse_events=prefix, logging_obj=logging_obj, trailing_error=stall)

    with pytest.raises(litellm.Timeout) as exc_info:
        async for _ in iterator:
            pass

    assert exc_info.value.status_code == 408
    assert "Request timed out. Error_str: ReadTimeout" in str(exc_info.value)
    assert exc_info.value.__cause__ is stall
    _assert_failure_logged_once(logging_obj, stall)


@pytest.mark.parametrize("prefix", _READ_TIMEOUT_PREFIXES)
def test_sync_transport_read_timeout_raises_litellm_timeout(prefix):
    iterator: Final = _make_sync_iterator(
        sse_events=prefix, logging_obj=_logging_obj_stub(), trailing_error=httpx.ReadTimeout("")
    )

    with pytest.raises(litellm.Timeout) as exc_info:
        for _ in iterator:
            pass

    assert exc_info.value.status_code == 408
    assert "Request timed out. Error_str: ReadTimeout" in str(exc_info.value)


def _logged_provider_request_id(error: Exception) -> object:
    return StandardLoggingPayloadSetup.get_error_information(error).get("error_provider_request_id")


_BROKEN_STREAM_ERRORS: Final = [
    pytest.param(httpx.ReadTimeout(""), id="read-timeout"),
    pytest.param(httpx.RemoteProtocolError("peer closed connection"), id="connection-cut"),
    pytest.param(None, id="ends-early"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", _READ_TIMEOUT_PREFIXES)
@pytest.mark.parametrize("trailing_error", _BROKEN_STREAM_ERRORS)
async def test_a_broken_stream_reports_the_provider_request_id_on_the_logged_and_the_raised_error(
    prefix: list[bytes], trailing_error: Exception | None
) -> None:
    logging_obj: Final = _failure_tracking_logging_obj()
    logging_obj.call_type = "aresponses"
    iterator: Final = _make_iterator(
        sse_events=prefix,
        logging_obj=logging_obj,
        trailing_error=copy.copy(trailing_error),
        headers={"x-request-id": "req_broken", "x-served-by": "edge"},
    )

    with pytest.raises(Exception) as exc_info:  # noqa: PT011  # each break raises its own class
        async for _ in iterator:
            pass
    await asyncio.sleep(0)

    logged: Final = logging_obj.async_failure_handler.call_args.kwargs["exception"]
    assert _logged_provider_request_id(logged) == "req_broken"
    assert _logged_provider_request_id(exc_info.value) == "req_broken"
    assert "x-served-by" not in exc_info.value.litellm_response_headers


@pytest.mark.parametrize("trailing_error", _BROKEN_STREAM_ERRORS)
def test_a_broken_sync_stream_reports_the_provider_request_id(trailing_error: Exception | None) -> None:
    logging_obj: Final = _logging_obj_stub()
    logging_obj.call_type = "responses"
    iterator: Final = _make_sync_iterator(
        sse_events=_PARTIAL_OUTPUT_EVENTS,
        logging_obj=logging_obj,
        trailing_error=copy.copy(trailing_error),
        headers={"apim-request-id": "azure-broken"},
    )

    with pytest.raises(Exception) as exc_info:  # noqa: PT011  # each break raises its own class
        for _ in iterator:
            pass

    assert _logged_provider_request_id(exc_info.value) == "azure-broken"


@pytest.mark.asyncio
async def test_a_chat_call_bridged_to_responses_keeps_the_error_headers_its_client_gets() -> None:
    logging_obj: Final = _failure_tracking_logging_obj()
    logging_obj.call_type = "acompletion"
    iterator: Final = _make_iterator(
        sse_events=[],
        logging_obj=logging_obj,
        trailing_error=httpx.ReadTimeout(""),
        headers={"x-request-id": "req_bridged"},
    )

    with pytest.raises(litellm.Timeout) as exc_info:
        await anext(iterator)

    assert not getattr(exc_info.value, "litellm_response_headers", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", _READ_TIMEOUT_PREFIXES)
@pytest.mark.parametrize("error_class", [httpx.ReadError, httpx.RemoteProtocolError])
async def test_transport_cut_error_names_the_deployment(prefix, error_class):
    logging_obj: Final = _logging_obj_stub()
    logging_obj.model_call_details = {
        "litellm_params": {
            "metadata": {
                "api_base": "https://relay.example/openai/v1",
                "model_group": "responses-alias",
                "deployment": "openai/gpt-4o-mini",
            }
        }
    }
    trailing_error: Final = error_class("peer closed connection without sending complete message body")
    iterator: Final = _make_iterator(sse_events=prefix, logging_obj=logging_obj, trailing_error=trailing_error)

    with pytest.raises((error_class, MidStreamFallbackError)) as exc_info:
        async for _ in iterator:
            pass

    debug_info: Final = exc_info.value.litellm_debug_info
    assert isinstance(debug_info, str)
    assert "API Base: `https://relay.example/openai/v1`" in debug_info
    assert "model_group: `responses-alias`" in debug_info
    assert "deployment: `openai/gpt-4o-mini`" in debug_info


class _FailureDebugInfoRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.debug_info: object = None

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.debug_info = getattr(kwargs["exception"], "litellm_debug_info", None)


@pytest.mark.parametrize("prefix", _READ_TIMEOUT_PREFIXES)
def test_sync_transport_cut_failure_callbacks_see_the_deployment(prefix):
    recorder: Final = _FailureDebugInfoRecorder()
    logging_obj: Final = _real_logging_obj(
        call_type="responses",
        litellm_params={
            "metadata": {
                "api_base": "https://relay.example/openai/v1",
                "model_group": "responses-alias",
                "deployment": "openai/gpt-4o-mini",
            }
        },
        callbacks=(recorder,),
    )
    iterator: Final = _make_sync_iterator(
        sse_events=prefix,
        logging_obj=logging_obj,
        trailing_error=httpx.ReadError("peer closed connection without sending complete message body"),
    )

    with pytest.raises((httpx.ReadError, MidStreamFallbackError)):
        for _ in iterator:
            pass

    assert isinstance(recorder.debug_info, str)
    assert "API Base: `https://relay.example/openai/v1`" in recorder.debug_info
    assert "model_group: `responses-alias`" in recorder.debug_info


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", _READ_TIMEOUT_PREFIXES)
async def test_stream_ending_without_terminal_event_names_the_deployment(prefix):
    logging_obj: Final = _failure_tracking_logging_obj()
    logging_obj.model_call_details = {
        "litellm_params": {
            "metadata": {
                "api_base": "https://relay.example/openai/v1",
                "model_group": "responses-alias",
                "deployment": "openai/gpt-4o-mini",
            }
        }
    }
    iterator: Final = _make_iterator(sse_events=prefix, logging_obj=logging_obj)

    with pytest.raises((litellm.APIConnectionError, MidStreamFallbackError)) as exc_info:
        async for _ in iterator:
            pass

    debug_info: Final = exc_info.value.litellm_debug_info
    assert isinstance(debug_info, str)
    assert "API Base: `https://relay.example/openai/v1`" in debug_info
    assert "deployment: `openai/gpt-4o-mini`" in debug_info


_DEPLOYMENT_LITELLM_PARAMS: Final = {
    "metadata": {
        "api_base": "https://relay.example/openai/v1",
        "model_group": "responses-alias",
        "deployment": "openai/gpt-4o-mini",
    }
}


async def _drain_async(iterator: ResponsesAPIStreamingIterator) -> None:
    async for _ in iterator:
        pass


async def _drain_sync(iterator: SyncResponsesAPIStreamingIterator) -> None:
    for _ in iterator:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_iterator", "drain"), [(_make_iterator, _drain_async), (_make_sync_iterator, _drain_sync)]
)
async def test_max_streaming_duration_timeout_names_the_deployment(monkeypatch, make_iterator, drain):
    monkeypatch.setattr(streaming_module, "LITELLM_MAX_STREAMING_DURATION_SECONDS", 10.0)
    logging_obj: Final = _failure_tracking_logging_obj()
    logging_obj.model_call_details = {"litellm_params": _DEPLOYMENT_LITELLM_PARAMS}
    iterator: Final = make_iterator(sse_events=_PARTIAL_OUTPUT_EVENTS, logging_obj=logging_obj)
    iterator._stream_created_time = time.time() - 20

    with pytest.raises(litellm.Timeout, match="max streaming duration") as exc_info:
        await drain(iterator)

    debug_info: Final = exc_info.value.litellm_debug_info
    assert isinstance(debug_info, str)
    assert "API Base: `https://relay.example/openai/v1`" in debug_info
    assert "deployment: `openai/gpt-4o-mini`" in debug_info


@pytest.mark.asyncio
@pytest.mark.parametrize("trailer", [[], [_DONE_MARKER]], ids=["eof", "done-marker"])
async def test_stream_ending_after_partial_output_without_terminal_event_raises(trailer):
    """A clean EOF or `[DONE]` after output text but with no response.completed /
    response.incomplete / response.failed is a truncated answer: the partial events still
    reach the caller, then an explicit error follows instead of a normal end of stream."""
    logging_obj: Final = _failure_tracking_logging_obj()
    iterator: Final = _make_iterator(sse_events=[*_PARTIAL_OUTPUT_EVENTS, *trailer], logging_obj=logging_obj)

    created: Final = await iterator.__anext__()
    delta: Final = await iterator.__anext__()
    with pytest.raises(litellm.APIConnectionError) as exc_info:
        await iterator.__anext__()

    assert (created.type, delta.type) == ("response.created", "response.output_text.delta")
    assert not isinstance(exc_info.value, MidStreamFallbackError)
    assert exc_info.value.llm_provider == "openai"
    _assert_failure_logged_once(logging_obj, exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix, pre_first_chunk", _PRE_OUTPUT_PREFIXES)
@pytest.mark.parametrize("trailer", [[], [_DONE_MARKER]], ids=["eof", "done-marker"])
async def test_stream_ending_before_any_output_raises_fallback_error(prefix, pre_first_chunk, trailer):
    logging_obj: Final = _failure_tracking_logging_obj()
    iterator: Final = _make_iterator(sse_events=[*prefix, *trailer], logging_obj=logging_obj)

    with pytest.raises(MidStreamFallbackError) as exc_info:
        async for _ in iterator:
            pass

    assert isinstance(exc_info.value.original_exception, litellm.APIConnectionError)
    assert exc_info.value.is_pre_first_chunk is pre_first_chunk
    assert exc_info.value.generated_content == ""
    _assert_failure_logged_once(logging_obj, exc_info.value.original_exception)


@pytest.mark.asyncio
@pytest.mark.parametrize("trailer", [[], [_DONE_MARKER]], ids=["eof", "done-marker"])
async def test_complete_stream_still_ends_normally(trailer):
    logging_obj: Final = _failure_tracking_logging_obj()
    iterator: Final = _make_iterator(sse_events=[*_COMPLETE_STREAM_EVENTS, *trailer], logging_obj=logging_obj)

    seen: Final = [event.type async for event in iterator]

    assert seen[-1] == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    assert logging_obj.async_failure_handler.await_count == 0


@pytest.mark.asyncio
async def test_event_without_a_type_reaches_the_caller_instead_of_ending_the_stream():
    iterator: Final = _make_iterator(
        sse_events=[_CREATED_EVENT, _sse_event({"note": "hook output without a type"})],
        logging_obj=_failure_tracking_logging_obj(),
        config=OpenAIResponsesAPIConfig(),
    )

    await iterator.__anext__()
    untyped: Final = await iterator.__anext__()

    assert untyped.model_extra == {"note": "hook output without a type"}


_REASONING_ITEM_ID: Final = "rs_affinity"
_MESSAGE_ITEM_ID: Final = "msg_affinity"
_STREAMED_REASONING_ITEM: Final = {
    "id": _REASONING_ITEM_ID,
    "type": "reasoning",
    "summary": [{"type": "summary_text", "text": "thinking"}],
    "encrypted_content": "ciphertext",
}
_STREAMED_MESSAGE_ITEM: Final = {
    "id": _MESSAGE_ITEM_ID,
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
}
_REASONING_SCOPED_EVENT_TYPES: Final = (
    ResponsesAPIStreamEvents.CONTENT_PART_ADDED,
    "response.reasoning_text.delta",
    ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA,
)


def _reasoning_response_body(status: str, output: list[dict[str, object]]) -> dict[str, object]:
    return {
        "id": "resp_affinity",
        "object": "response",
        "created_at": 1,
        "status": status,
        "model": "gpt-5-mini",
        "output": output,
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }


_REASONING_STREAM_EVENTS: Final = [
    _sse_event(
        {"type": "response.created", "sequence_number": 0, "response": _reasoning_response_body("in_progress", [])}
    ),
    _sse_event(
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {"id": _REASONING_ITEM_ID, "type": "reasoning", "summary": []},
        }
    ),
    _sse_event(
        {
            "type": "response.content_part.added",
            "sequence_number": 2,
            "item_id": _REASONING_ITEM_ID,
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "reasoning_text", "text": ""},
        }
    ),
    _sse_event(
        {
            "type": "response.reasoning_text.delta",
            "sequence_number": 3,
            "item_id": _REASONING_ITEM_ID,
            "output_index": 0,
            "content_index": 0,
            "delta": "thinking",
        }
    ),
    _sse_event(
        {
            "type": "response.reasoning_summary_text.delta",
            "sequence_number": 4,
            "item_id": _REASONING_ITEM_ID,
            "output_index": 0,
            "summary_index": 0,
            "delta": "thinking",
        }
    ),
    _sse_event(
        {"type": "response.output_item.done", "sequence_number": 5, "output_index": 0, "item": _STREAMED_REASONING_ITEM}
    ),
    _sse_event(
        {
            "type": "response.output_text.delta",
            "sequence_number": 6,
            "item_id": _MESSAGE_ITEM_ID,
            "output_index": 1,
            "content_index": 0,
            "delta": "ok",
        }
    ),
    _sse_event(
        {"type": "response.output_item.done", "sequence_number": 7, "output_index": 1, "item": _STREAMED_MESSAGE_ITEM}
    ),
    _sse_event(
        {
            "type": "response.completed",
            "sequence_number": 8,
            "response": _reasoning_response_body("completed", [_STREAMED_REASONING_ITEM, _STREAMED_MESSAGE_ITEM]),
        }
    ),
]


_ITEM_RECORD: Final = TypeAdapter(dict[str, object])


def _item_record(item: object) -> dict[str, object]:
    return _ITEM_RECORD.validate_python(item.model_dump(exclude_none=True) if isinstance(item, BaseModel) else item)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "litellm_metadata, origin",
    [
        ({"encrypted_content_affinity_enabled": True, "model_info": {"id": "dep-1"}}, "dep-1"),
        ({"encrypted_content_affinity_enabled": False, "model_info": {"id": "dep-1"}}, None),
        ({"encrypted_content_affinity_enabled": True}, None),
    ],
    ids=["affinity-on", "affinity-off", "no-model-id"],
)
async def test_streamed_reasoning_item_keeps_one_id_and_replays_as_one_input_item(
    litellm_metadata: dict[str, object], origin: str | None
):
    iterator: Final = _make_iterator(
        sse_events=_REASONING_STREAM_EVENTS,
        logging_obj=_logging_obj_stub(),
        config=OpenAIResponsesAPIConfig(),
        litellm_metadata=litellm_metadata,
    )

    events: Final = [event async for event in iterator]

    item_events: Final = [
        _item_record(event.item)
        for event in events
        if event.type in (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
    ]
    completed: Final = next(
        event.response for event in events if event.type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    output_items: Final = [_item_record(item) for item in completed.output]
    scoped_item_ids: Final = {event.type: event.item_id for event in events if getattr(event, "item_id", None)}
    expected_reasoning_id: Final = (
        _REASONING_ITEM_ID
        if origin is None
        else ResponsesAPIRequestUtils._build_encrypted_item_id(origin, _REASONING_ITEM_ID)
    )
    assert {item["id"] for item in [*item_events, *output_items] if item["type"] == "reasoning"} | {
        scoped_item_ids[event_type] for event_type in _REASONING_SCOPED_EVENT_TYPES
    } == {expected_reasoning_id}
    assert {item["id"] for item in [*item_events, *output_items] if item["type"] == "message"} | {
        scoped_item_ids[ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA]
    } == {_MESSAGE_ITEM_ID}

    done_reasoning: Final = next(item for item in reversed(item_events) if item["type"] == "reasoning")
    completed_reasoning: Final = next(item for item in output_items if item["type"] == "reasoning")
    assert done_reasoning["encrypted_content"] == completed_reasoning["encrypted_content"]
    assert ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(
        str(done_reasoning["encrypted_content"])
    ) == (origin, "ciphertext")

    replayed: Final = list(
        {
            record["id"]: {key: record[key] for key in ("id", "type", "encrypted_content")}
            for record in (done_reasoning, completed_reasoning)
        }.values()
    )
    assert ResponsesAPIRequestUtils.restore_encrypted_content_item_ids_in_input(replayed) == [
        {"id": _REASONING_ITEM_ID, "type": "reasoning", "encrypted_content": "ciphertext"}
    ]


@pytest.mark.asyncio
async def test_output_item_added_without_an_item_streams_through_under_affinity():
    iterator: Final = _make_iterator(
        sse_events=[
            _sse_event({"type": "response.output_item.added", "sequence_number": 0, "output_index": 0, "item": None})
        ],
        logging_obj=_logging_obj_stub(),
        config=OpenAIResponsesAPIConfig(),
        litellm_metadata={"encrypted_content_affinity_enabled": True, "model_info": {"id": "dep-1"}},
    )

    added: Final = await iterator.__anext__()

    assert (added.type, added.output_index, added.item) == (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, 0, None)


def _faked_reasoning_stream(
    response: Mapping[str, object], litellm_metadata: dict[str, object]
) -> MockResponsesAPIStreamingIterator:
    return MockResponsesAPIStreamingIterator(
        response=httpx.Response(200, json=response),
        model="gpt-5-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_logging_obj_stub(),
        litellm_metadata=litellm_metadata,
        custom_llm_provider="openai",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "affinity, origin",
    [(True, "dep-1"), (False, None)],
    ids=["affinity-on", "affinity-off"],
)
async def test_faked_stream_carries_the_reasoning_and_response_ids_a_real_stream_carries(
    affinity: bool, origin: str | None
):
    iterator: Final = _faked_reasoning_stream(
        _reasoning_response_body("completed", [_STREAMED_REASONING_ITEM, _STREAMED_MESSAGE_ITEM]),
        {"encrypted_content_affinity_enabled": affinity, "model_info": {"id": "dep-1"}},
    )

    events: Final = [event async for event in iterator]

    item_records: Final = [
        _item_record(event.item)
        for event in events
        if event.type in (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
    ]
    completed: Final = next(
        event.response for event in events if event.type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    output_records: Final = [_item_record(item) for item in completed.output]
    summary_item_ids: Final = {
        event.item_id for event in events if event.type == ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA
    }
    expected_reasoning_id: Final = (
        _REASONING_ITEM_ID
        if origin is None
        else ResponsesAPIRequestUtils._build_encrypted_item_id(origin, _REASONING_ITEM_ID)
    )
    assert {
        record["id"] for record in [*item_records, *output_records] if record["type"] == "reasoning"
    } | summary_item_ids == {expected_reasoning_id}

    done_reasoning: Final = next(record for record in reversed(item_records) if record["type"] == "reasoning")
    completed_reasoning: Final = next(record for record in output_records if record["type"] == "reasoning")
    assert [
        ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(str(record["encrypted_content"]))
        for record in (done_reasoning, completed_reasoning)
    ] == [(origin, "ciphertext"), (origin, "ciphertext")]

    response_ids: Final = {event.response.id for event in events if getattr(event, "response", None) is not None}
    assert [ResponsesAPIRequestUtils.decode_responses_api_response_id(response_id) for response_id in response_ids] == [
        {"custom_llm_provider": "openai", "model_id": "dep-1", "response_id": "resp_affinity"}
    ]


@pytest.mark.asyncio
async def test_faked_stream_of_an_already_encoded_response_keeps_its_ids():
    litellm_metadata: Final[dict[str, object]] = {
        "encrypted_content_affinity_enabled": True,
        "model_info": {"id": "dep-1"},
    }
    encoded: Final = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
        responses_api_response=ResponsesAPIResponse.model_validate(
            _reasoning_response_body("completed", [_STREAMED_REASONING_ITEM, _STREAMED_MESSAGE_ITEM])
        ),
        custom_llm_provider="openai",
        litellm_metadata=litellm_metadata,
    )

    events: Final = [event async for event in _faked_reasoning_stream(encoded.model_dump(), litellm_metadata)]

    completed: Final = next(
        event.response for event in events if event.type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    assert completed.id == encoded.id
    assert [_item_record(item) for item in completed.output] == [_item_record(item) for item in encoded.output]


@pytest.mark.parametrize("trailing_error", _TRAILING_ERRORS, ids=type)
def test_sync_transport_error_before_any_output_raises_fallback_error(trailing_error):
    logging_obj: Final = _failure_tracking_logging_obj()
    iterator: Final = _make_sync_iterator(
        sse_events=[_CREATED_EVENT, _IN_PROGRESS_EVENT],
        logging_obj=logging_obj,
        trailing_error=trailing_error,
    )

    with pytest.raises(MidStreamFallbackError) as exc_info:
        for _ in iterator:
            pass

    assert exc_info.value.original_exception is trailing_error
    assert exc_info.value.is_pre_first_chunk is False
    assert exc_info.value.generated_content == ""
    _assert_failure_logged_once(logging_obj, trailing_error)


@pytest.mark.parametrize("trailer", [[], [_DONE_MARKER]], ids=["eof", "done-marker"])
def test_sync_stream_ending_after_partial_output_without_terminal_event_raises(trailer):
    logging_obj: Final = _failure_tracking_logging_obj()
    iterator: Final = _make_sync_iterator(sse_events=[*_PARTIAL_OUTPUT_EVENTS, *trailer], logging_obj=logging_obj)

    created: Final = next(iterator)
    delta: Final = next(iterator)
    with pytest.raises(litellm.APIConnectionError) as exc_info:
        next(iterator)

    assert (created.type, delta.type) == ("response.created", "response.output_text.delta")
    assert not isinstance(exc_info.value, MidStreamFallbackError)
    _assert_failure_logged_once(logging_obj, exc_info.value)


def test_sync_stream_ending_before_any_output_raises_fallback_error():
    logging_obj: Final = _failure_tracking_logging_obj()
    iterator: Final = _make_sync_iterator(sse_events=[_CREATED_EVENT], logging_obj=logging_obj)

    with pytest.raises(MidStreamFallbackError) as exc_info:
        for _ in iterator:
            pass

    assert isinstance(exc_info.value.original_exception, litellm.APIConnectionError)
    assert exc_info.value.is_pre_first_chunk is False
    _assert_failure_logged_once(logging_obj, exc_info.value.original_exception)


@pytest.mark.parametrize("trailer", [[], [_DONE_MARKER]], ids=["eof", "done-marker"])
def test_sync_complete_stream_still_ends_normally(trailer):
    logging_obj: Final = _failure_tracking_logging_obj()
    iterator: Final = _make_sync_iterator(sse_events=[*_COMPLETE_STREAM_EVENTS, *trailer], logging_obj=logging_obj)

    seen: Final = [event.type for event in iterator]

    assert seen[-1] == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    assert logging_obj.async_failure_handler.await_count == 0


class _LoopRecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failure_loop: asyncio.AbstractEventLoop | None = None
        self.failure_deployment_id: str | None = None
        self.failure_finished = False
        self.hook_loop: asyncio.AbstractEventLoop | None = None
        self.hook_finished = False

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.failure_loop = asyncio.get_running_loop()
        self.failure_deployment_id = kwargs["litellm_params"].get("model_info", {}).get("id")
        await asyncio.sleep(0.05)
        self.failure_finished = True

    async def async_post_call_success_deployment_hook(self, request_data, response, call_type):
        self.hook_loop = asyncio.get_running_loop()
        await asyncio.sleep(0.05)
        self.hook_finished = True
        return None


class _SyncOnlyRecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.sync_failure_finished = False

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.sync_failure_finished = True


class _OrderRecordingSyncLogger(CustomLogger):
    def __init__(self, async_recorder: _LoopRecordingLogger) -> None:
        super().__init__()
        self._async_recorder: Final = async_recorder
        self.async_failure_finished_first: bool | None = None

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.async_failure_finished_first = self._async_recorder.failure_finished


def _real_logging_obj(
    *,
    call_type: str = "aresponses",
    litellm_params: dict[str, object] | None = None,
    callbacks: tuple[CustomLogger, ...] | None = None,
    stream: bool = True,
) -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        call_type=call_type,
        start_time=datetime.now(),
        litellm_call_id="lit-8678-test",
        function_id="lit-8678-test",
        dynamic_async_success_callbacks=None if callbacks is None else list(callbacks),
        dynamic_async_failure_callbacks=None if callbacks is None else list(callbacks),
    )
    logging_obj.model_call_details["litellm_params"] = (
        dict(litellm_params) if litellm_params is not None else {"aresponses": True}
    )
    return logging_obj


async def _wait_until(condition: Callable[[], bool]) -> None:
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never became true")


@pytest.mark.asyncio
async def test_transport_error_failure_logging_runs_on_the_iterating_loop(monkeypatch):
    """LIT-8678: a stream failure used to run async_failure_handler on a helper loop in a
    worker thread and block the iterating loop until it finished, so a callback waiting on
    state bound to that loop (a batch logger's flush lock) stalled the whole proxy."""
    recorder: Final = _LoopRecordingLogger()
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    monkeypatch.setattr(litellm, "failure_callback", [])
    iterator: Final = _make_iterator(
        sse_events=_PARTIAL_OUTPUT_EVENTS,
        logging_obj=_real_logging_obj(),
        trailing_error=httpx.ReadError("Response payload is not completed"),
    )

    with pytest.raises(httpx.ReadError):
        async for _ in iterator:
            pass

    assert recorder.failure_finished is True
    assert recorder.failure_loop is asyncio.get_running_loop()


@pytest.mark.asyncio
async def test_failure_logging_finishes_before_the_error_reaches_the_consumer(monkeypatch):
    """The router's mid-stream fallback re-enters the same logging object for the next
    deployment as soon as it catches the error, so failure logging that still runs after
    the raise reads the fallback deployment's params and cools down the wrong deployment."""
    recorder: Final = _LoopRecordingLogger()
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    monkeypatch.setattr(litellm, "failure_callback", [])
    logging_obj: Final = _real_logging_obj(
        litellm_params={"aresponses": True, "model_info": {"id": "primary-deployment"}}
    )
    iterator: Final = _make_iterator(
        sse_events=[],
        logging_obj=logging_obj,
        trailing_error=httpx.ReadError("Response payload is not completed"),
    )

    with pytest.raises(MidStreamFallbackError):
        async for _ in iterator:
            pass
    logging_obj.model_call_details["litellm_params"]["model_info"] = {"id": "fallback-deployment"}
    await _wait_until(lambda: recorder.failure_finished)

    assert recorder.failure_deployment_id == "primary-deployment"


@pytest.mark.asyncio
async def test_sync_stream_failure_inside_a_running_loop_still_runs_sync_only_callbacks(monkeypatch):
    recorder: Final = _SyncOnlyRecordingLogger()
    monkeypatch.setattr(litellm, "failure_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    iterator: Final = _make_sync_iterator(
        sse_events=_PARTIAL_OUTPUT_EVENTS,
        logging_obj=_real_logging_obj(call_type="responses", litellm_params={}),
        trailing_error=httpx.ReadError("Response payload is not completed"),
    )

    with pytest.raises(httpx.ReadError):
        for _ in iterator:
            pass

    await _wait_until(lambda: recorder.sync_failure_finished)


@pytest.mark.asyncio
async def test_sync_failure_callbacks_run_after_async_failure_logging_finishes(monkeypatch):
    """Both handlers read the same logging object, so the sync one must not start while the
    async one is still running, which is the ordering the blocking dispatch used to give."""
    async_recorder: Final = _LoopRecordingLogger()
    sync_recorder: Final = _OrderRecordingSyncLogger(async_recorder)
    monkeypatch.setattr(litellm, "_async_failure_callback", [async_recorder])
    monkeypatch.setattr(litellm, "failure_callback", [sync_recorder])
    iterator: Final = _make_sync_iterator(
        sse_events=_PARTIAL_OUTPUT_EVENTS,
        logging_obj=_real_logging_obj(call_type="responses", litellm_params={}),
        trailing_error=httpx.ReadError("Response payload is not completed"),
    )

    with pytest.raises(httpx.ReadError):
        for _ in iterator:
            pass

    await _wait_until(lambda: sync_recorder.async_failure_finished_first is not None)

    assert sync_recorder.async_failure_finished_first is True


@pytest.mark.asyncio
async def test_completed_stream_success_deployment_hook_runs_on_the_iterating_loop(monkeypatch):
    recorder: Final = _LoopRecordingLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    iterator: Final = _make_iterator(sse_events=_COMPLETE_STREAM_EVENTS, logging_obj=_logging_obj_stub())

    async for _ in iterator:
        pass

    assert recorder.hook_finished is True
    assert recorder.hook_loop is asyncio.get_running_loop()


def test_stream_cache_write_completes_when_asyncio_run_closes_the_loop(monkeypatch):
    """
    Regression test for LIT-6184 on the /v1/responses streaming surface: the
    completed-stream cache write was dispatched as a bare fire-and-forget task,
    so asyncio.run cancelled it at loop close before the write landed. The
    write must survive loop shutdown just like the chat-completions one.
    """
    import asyncio
    from types import SimpleNamespace

    import litellm
    from litellm.types.utils import CallTypes

    writes = []

    class _SlowWriteCache:
        async def async_add_cache(self, result, dynamic_cache_object=None, **kwargs):
            await asyncio.sleep(0.2)
            writes.append(result)

        def add_cache(self, *args, **kwargs):
            raise AssertionError("sync write must not run on the async path")

    caching_handler = SimpleNamespace(
        request_kwargs={
            "model": "test-model",
            "input": "hello",
            "stream": True,
            "caching": True,
            "metadata": None,
            "custom_llm_provider": "openai",
        },
        preset_cache_key="responses-stream-cache-key",
        original_function=litellm.aresponses,
        dual_cache=None,
        _should_store_result_in_cache=lambda original_function, kwargs: True,
    )
    logging_obj = SimpleNamespace(
        model_call_details={"litellm_params": {}},
        llm_caching_handler=caching_handler,
    )
    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=Mock(spec=BaseResponsesAPIConfig),
        logging_obj=logging_obj,
        request_data=caching_handler.request_kwargs,
        call_type=CallTypes.aresponses.value,
    )
    iterator.completed_response = ResponseCompletedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
        response=ResponsesAPIResponse(
            id="resp_lit6184",
            created_at=int(datetime.now().timestamp()),
            status="completed",
            model="test-model",
            object="response",
            output=[
                {
                    "type": "message",
                    "id": "msg_lit6184",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "cached", "annotations": []}],
                }
            ],
        ),
    )
    monkeypatch.setattr(litellm, "cache", _SlowWriteCache())

    async def _short_lived_script():
        iterator._persist_completed_response_to_cache(is_async=True)

    asyncio.run(_short_lived_script())

    assert len(writes) == 1


def test_run_post_success_hooks_does_not_report_generation_time_as_overhead():
    """LIT-5466: the provider call is timed to first byte, so at stream completion the total minus
    that duration is token generation, not LiteLLM overhead."""
    logging_obj = _logging_obj_stub()
    logging_obj.stream = True
    logging_obj.model_call_details = {"litellm_params": {}, "llm_api_duration_ms": 200.0}
    logging_obj.caching_details = None
    logging_obj.response_timing_metrics = {"_response_ms": 300.0, "litellm_overhead_time_ms": 100.0}

    class _CompletedEvent:
        def __init__(self) -> None:
            self._hidden_params: dict = {}

    iterator = _make_iterator(sse_events=[], logging_obj=logging_obj)
    iterator.completed_response = _CompletedEvent()
    iterator.start_time = datetime(2025, 1, 1, 0, 0, 0)

    iterator._run_post_success_hooks(datetime(2025, 1, 1, 0, 0, 10))

    assert iterator.completed_response._hidden_params["_response_ms"] == 10000.0
    assert "litellm_overhead_time_ms" not in iterator.completed_response._hidden_params
    logging_obj.set_response_timing_metrics.assert_called_once_with(
        {"_response_ms": 10000.0, "litellm_overhead_time_ms": 100.0}
    )


def _mock_config_with_completed_response(response: ResponsesAPIResponse) -> Mock:
    mock_config = Mock(spec=BaseResponsesAPIConfig)

    def _transform(model, parsed_chunk, logging_obj):
        evt_type = parsed_chunk.get("type")
        if evt_type == "response.completed":
            return ResponseCompletedEvent(
                type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
                response=response,
            )
        stub = Mock()
        stub.type = evt_type
        if "delta" in parsed_chunk:
            stub.delta = parsed_chunk.get("delta")
        if "item" in parsed_chunk:
            stub.item = parsed_chunk.get("item")
        return stub

    mock_config.transform_streaming_response.side_effect = _transform
    return mock_config


def _responses_api_response_without_usage() -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_no_usage",
        created_at=int(datetime(2025, 1, 1).timestamp()),
        status="completed",
        model="gpt-4o-mini",
        object="response",
        output=[],
        usage=None,
    )


@pytest.mark.asyncio
async def test_completed_event_without_usage_gets_text_estimate():
    """A response.completed event carrying usage: null still bills: the
    iterator estimates usage from the request input and generated text."""
    response = _responses_api_response_without_usage()
    iterator = _make_iterator(
        sse_events=[
            _sse_event({"type": "response.output_text.delta", "delta": "hello world"}),
            _sse_event({"type": "response.completed", "response": {}}),
        ],
        logging_obj=_logging_obj_stub(),
        config=_mock_config_with_completed_response(response),
        request_data={"input": "count these input tokens please"},
    )

    async for _ in iterator:
        pass

    usage = iterator.completed_response.response.usage
    assert usage is not None
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0
    assert usage.total_tokens == usage.input_tokens + usage.output_tokens


@pytest.mark.asyncio
async def test_completed_event_with_usage_is_left_untouched():
    """Provider-reported usage on response.completed wins over the estimate."""
    response = _responses_api_response_with_usage()
    iterator = _make_iterator(
        sse_events=[
            _sse_event({"type": "response.output_text.delta", "delta": "hello world"}),
            _sse_event({"type": "response.completed", "response": {}}),
        ],
        logging_obj=_logging_obj_stub(),
        config=_mock_config_with_completed_response(response),
        request_data={"input": "count these input tokens please"},
    )

    async for _ in iterator:
        pass

    usage = iterator.completed_response.response.usage
    assert usage.input_tokens == 20
    assert usage.output_tokens == 60
    assert usage.total_tokens == 80


def _responses_api_response_with_usage() -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_lit6427",
        created_at=int(datetime(2025, 1, 1).timestamp()),
        status="completed",
        model="mantle-claude",
        object="response",
        output=[],
        usage=ResponseAPIUsage(input_tokens=20, output_tokens=60, total_tokens=80),
    )


@pytest.mark.parametrize(
    ("rates", "expected_cost"),
    [
        ({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}, 0.0),
        ({"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}, 140e-6),
        ({"input_cost_per_token": 0.0}, None),
        ({}, None),
        (
            {
                "input_cost_per_token": 0.01,
                "output_cost_per_token": 0.02,
                "tiered_pricing": [{"range": [0, 128000], "input_cost_per_token": 0.0, "output_cost_per_token": 0.0}],
            },
            0.0,
        ),
        (
            {"tiered_pricing": [{"range": [0, 128000], "input_cost_per_token": 0.0, "output_cost_per_token": 0.0}]},
            0.0,
        ),
    ],
)
def test_responses_stream_usage_distinguishes_free_from_unpriced_calls(
    monkeypatch: pytest.MonkeyPatch, rates: dict[str, object], expected_cost: float | None
) -> None:
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost

    model: Final = "responses-zero-cost-regression"
    monkeypatch.setitem(litellm.model_cost, model, {"litellm_provider": "openai", "mode": "chat", **rates})
    response: Final = _responses_api_response_with_usage().model_copy(update={"model": model})
    logging_obj: Final = LiteLLMLoggingObj(
        model=model,
        messages=[],
        stream=True,
        call_type="responses",
        start_time=1.0,
        litellm_call_id="free-response",
        function_id="test",
    )
    logging_obj.optional_params = {}
    logging_obj.litellm_params = {}
    logging_obj.model_call_details["custom_llm_provider"] = "openai"

    stamp_responses_usage_cost(response, logging_obj)

    assert getattr(response.usage, "cost", None) == (
        pytest.approx(expected_cost) if expected_cost is not None else None
    )


def test_streamed_usage_cost_prices_an_unpriced_azure_deployment_from_the_served_model_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost

    rates: Final = {"input_cost_per_token": 3e-6, "output_cost_per_token": 5e-6}
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/served-stream-cost-2026-01-01",
        {**rates, "litellm_provider": "azure", "mode": "responses"},
    )
    response: Final = _responses_api_response_with_usage().model_copy(update={"model": "team-suffixed-deployment"})
    logging_obj: Final = LiteLLMLoggingObj(
        model="azure/team-suffixed-deployment",
        messages=[],
        stream=True,
        call_type="responses",
        start_time=1.0,
        litellm_call_id="azure-served-model",
        function_id="test",
    )
    logging_obj.optional_params = {}
    logging_obj.litellm_params = {}
    logging_obj.model_call_details["custom_llm_provider"] = "azure"

    stamp_responses_usage_cost(response, logging_obj, {"x-ms-served-model": "served-stream-cost-2026-01-01"})

    usage: Final = response.usage
    assert usage is not None
    assert getattr(usage, "cost", None) == pytest.approx(
        usage.input_tokens * rates["input_cost_per_token"] + usage.output_tokens * rates["output_cost_per_token"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("status", ["completed", "incomplete"])
@pytest.mark.parametrize("served", [True, False], ids=["served_model", "missing_header"])
async def test_faked_azure_stream_reports_the_served_model_charge(
    monkeypatch: pytest.MonkeyPatch, sync: bool, status: str, served: bool
) -> None:
    from litellm.llms.azure.responses.transformation import AzureOpenAIResponsesAPIConfig

    deployment: Final = "team-suffixed-deployment"
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/served-stream-cost-2026-01-01",
        {"input_cost_per_token": 3e-6, "output_cost_per_token": 5e-6, "litellm_provider": "azure", "mode": "responses"},
    )
    recorder: Final = _SuccessRecordingLogger()
    logging_obj: Final = _real_logging_obj(callbacks=(recorder,))
    logging_obj.update_environment_variables(
        litellm_params={"aresponses": True},
        optional_params={},
        model=f"azure/{deployment}",
        custom_llm_provider="azure",
    )
    body: Final = {**_responses_api_response_with_usage().model_dump(), "model": deployment, "status": status}
    headers: Final = {"x-ms-served-model": "served-stream-cost-2026-01-01"} if served else {}
    stream: Final = MockResponsesAPIStreamingIterator(
        response=httpx.Response(200, json=body, headers=headers),
        model=deployment,
        responses_api_provider_config=AzureOpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        custom_llm_provider="azure",
    )

    events: Final = list(stream) if sync else [event async for event in stream]
    await _wait_until(lambda: len(recorder.logged_payloads) == 1)

    expected: Final = 20 * 3e-6 + 60 * 5e-6 if served else 0.0
    assert _billed(recorder.logged_payloads[0]) == (20, 60, 80, pytest.approx(expected))
    assert events[-1].type == f"response.{status}"
    assert events[-1].response.usage.cost == (pytest.approx(expected) if served else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("status", ["completed", "incomplete"])
@pytest.mark.parametrize(
    ("deployment_price", "price_at_replay", "replayed_cost"),
    [
        (None, None, None),
        (
            {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
            {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
            20 * 1e-6 + 60 * 2e-6,
        ),
        (
            {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
            {"input_cost_per_token": 2e-6, "output_cost_per_token": 4e-6},
            20 * 1e-6 + 60 * 2e-6,
        ),
        ({"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}, None, 20 * 1e-6 + 60 * 2e-6),
    ],
    ids=["unpriced_deployment", "priced_deployment", "price_raised_before_replay", "replay_on_unpriced_deployment"],
)
async def test_cache_hit_on_a_faked_azure_stream_shows_only_what_the_deployment_price_billed_first(
    monkeypatch: pytest.MonkeyPatch,
    sync: bool,
    status: str,
    deployment_price: dict[str, float] | None,
    price_at_replay: dict[str, float] | None,
    replayed_cost: float | None,
) -> None:
    from litellm.llms.azure.responses.transformation import AzureOpenAIResponsesAPIConfig

    deployment: Final = "team-suffixed-deployment"
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/served-stream-cost-2026-01-01",
        {"input_cost_per_token": 3e-6, "output_cost_per_token": 5e-6, "litellm_provider": "azure", "mode": "responses"},
    )
    if deployment_price is not None:
        monkeypatch.setitem(
            litellm.model_cost,
            f"azure/{deployment}",
            {**deployment_price, "litellm_provider": "azure", "mode": "responses"},
        )
    written: Final[list[str]] = []

    async def async_add_cache(result: str, **_: object) -> None:
        written.append(result)

    monkeypatch.setattr(
        litellm,
        "cache",
        SimpleNamespace(add_cache=lambda result, **_: written.append(result), async_add_cache=async_add_cache),
    )

    def azure_logging_obj() -> LiteLLMLoggingObj:
        logging_obj: Final = _real_logging_obj()
        logging_obj.update_environment_variables(
            litellm_params={"aresponses": True},
            optional_params={},
            model=f"azure/{deployment}",
            custom_llm_provider="azure",
        )
        logging_obj.llm_caching_handler = SimpleNamespace(
            request_kwargs={"model": deployment, "input": "hello", "stream": True},
            preset_cache_key="faked-azure-stream",
            original_function=litellm.aresponses,
            _should_store_result_in_cache=lambda original_function, kwargs: True,
        )
        return logging_obj

    body: Final = {
        **_responses_api_response_with_usage().model_dump(),
        "model": deployment,
        "status": status,
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello there", "annotations": []}],
            }
        ],
    }
    first: Final = MockResponsesAPIStreamingIterator(
        response=httpx.Response(200, json=body, headers={"x-ms-served-model": "served-stream-cost-2026-01-01"}),
        model=deployment,
        responses_api_provider_config=AzureOpenAIResponsesAPIConfig(),
        logging_obj=azure_logging_obj(),
        custom_llm_provider="azure",
    )
    first_events: Final = list(first) if sync else [event async for event in first]
    await _wait_until(lambda: len(written) == 1)

    if price_at_replay is None:
        monkeypatch.delitem(litellm.model_cost, f"azure/{deployment}", raising=False)
    else:
        monkeypatch.setitem(
            litellm.model_cost,
            f"azure/{deployment}",
            {**price_at_replay, "litellm_provider": "azure", "mode": "responses"},
        )
    changed_in_place()
    replay: Final = CachedResponsesAPIStreamingIterator(
        response=ResponsesAPIResponse(**json.loads(written[0])), logging_obj=azure_logging_obj()
    )
    replayed_events: Final = list(replay) if sync else [event async for event in replay]

    first_cost: Final = 20 * 3e-6 + 60 * 5e-6 if deployment_price is None else replayed_cost
    assert first_events[-1].response.usage.cost == pytest.approx(first_cost)
    assert replayed_events[-1].type == f"response.{status}"
    assert replayed_events[-1].response.usage.cost == (
        None if replayed_cost is None else pytest.approx(replayed_cost)
    )


def test_stamp_responses_usage_cost_stamps_computed_cost():
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost

    response = _responses_api_response_with_usage()
    logging_obj = Mock(spec=LiteLLMLoggingObj)
    logging_obj.model_call_details = {"custom_llm_provider": "openai"}
    logging_obj.response_cost_calculator.return_value = 0.000704

    stamp_responses_usage_cost(response, logging_obj)

    assert getattr(response.usage, "cost", None) == pytest.approx(0.000704)
    priced = logging_obj.response_cost_calculator.call_args.kwargs["result"]
    assert priced.usage.prompt_tokens == response.usage.input_tokens, (
        "priced in the chat usage shape the spend row uses"
    )


def test_stamp_responses_usage_cost_bills_the_spend_row_price_over_the_provider_reported_cost():
    from litellm.litellm_core_utils.core_helpers import response_cost_in_hidden_params
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost

    response = _responses_api_response_with_usage()
    setattr(response.usage, "cost", 0.5)
    logging_obj = Mock(spec=LiteLLMLoggingObj)
    logging_obj.model_call_details = {"custom_llm_provider": "openai"}
    logging_obj.response_cost_calculator.return_value = 0.00032

    stamp_responses_usage_cost(response, logging_obj)

    assert getattr(response.usage, "cost", None) == pytest.approx(0.00032), "the client sees what the row bills"
    priced = logging_obj.response_cost_calculator.call_args.kwargs["result"]
    assert response_cost_in_hidden_params(priced) == pytest.approx(0.5), "the reported cost reaches the calculator"


def _unvalidated_response_with_dict_usage(usage: dict) -> ResponsesAPIResponse:
    return ResponsesAPIResponse.model_construct(
        id="resp_lit7391",
        created_at=int(datetime(2025, 1, 1).timestamp()),
        status="completed",
        model="perplexity/deepseek-v4-flash-0731",
        object="response",
        output=[],
        truncation="",
        usage=usage,
    )


def test_stamp_responses_usage_cost_keeps_provider_cost_from_dict_usage():
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost

    response = _unvalidated_response_with_dict_usage(
        {
            "input_tokens": 29,
            "output_tokens": 120,
            "output_tokens_details": {"reasoning_tokens": 117},
            "total_tokens": 149,
            "cost": {"currency": "USD", "input_cost": 0, "output_cost": 3e-05, "total_cost": 3e-05},
        }
    )
    logging_obj = Mock(spec=LiteLLMLoggingObj)
    logging_obj.model_call_details = {"custom_llm_provider": "openai"}
    logging_obj.response_cost_calculator.return_value = 3e-05

    stamp_responses_usage_cost(response, logging_obj)

    assert isinstance(response.usage, ResponseAPIUsage)
    assert response.usage.cost == pytest.approx(3e-05)
    assert response.usage.output_tokens_details.reasoning_tokens == 117


def test_stamp_responses_usage_cost_computes_cost_for_dict_usage_without_cost():
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost

    response = _unvalidated_response_with_dict_usage({"input_tokens": 29, "output_tokens": 120, "total_tokens": 149})
    logging_obj = Mock(spec=LiteLLMLoggingObj)
    logging_obj.model_call_details = {"custom_llm_provider": "openai"}
    logging_obj.response_cost_calculator.return_value = 0.000704

    stamp_responses_usage_cost(response, logging_obj)

    assert isinstance(response.usage, ResponseAPIUsage)
    assert response.usage.cost == pytest.approx(0.000704)
    logging_obj.response_cost_calculator.assert_called_once()


def test_stamp_responses_usage_cost_survives_calculator_failure():
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost

    response = _responses_api_response_with_usage()
    logging_obj = Mock(spec=LiteLLMLoggingObj)
    logging_obj.model_call_details = {"custom_llm_provider": "openai"}
    logging_obj.response_cost_calculator.side_effect = RuntimeError("cost map unavailable")

    stamp_responses_usage_cost(response, logging_obj)

    assert getattr(response.usage, "cost", None) is None


def _capture_dispatch(logged: list):
    """Record the object handed to the success handlers.

    ``Mock(spec=LiteLLMLoggingObj).dispatch_success_handlers`` is an AsyncMock whose side effect
    only runs when the coroutine is awaited, so capture with a plain function instead.
    """

    async def _noop() -> None:
        return None

    def _dispatch(result, **kwargs):
        logged.append(result)
        return _noop()

    return _dispatch


def _headers_config(*, transform_hidden_params: dict | None = None, usage: dict | None = None) -> Mock:
    """Config whose completed event carries a real ResponsesAPIResponse, so the logging copy
    performs a genuine model_dump/model_validate round trip."""
    mock_config = Mock(spec=BaseResponsesAPIConfig)

    def _transform(model, parsed_chunk, logging_obj):
        evt_type = parsed_chunk.get("type")
        if evt_type != "response.completed":
            stub = Mock()
            stub.type = evt_type
            return stub
        response = ResponsesAPIResponse(
            id="resp_headers",
            created_at=1,
            output=[],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
            usage=usage,
        )
        if transform_hidden_params is not None:
            response._hidden_params.update(transform_hidden_params)
        return ResponseCompletedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            response=response,
        )

    mock_config.transform_streaming_response.side_effect = _transform
    return mock_config


def _make_header_iterator(
    *,
    headers: dict,
    config: Mock,
    logging_obj: LiteLLMLoggingObj,
) -> ResponsesAPIStreamingIterator:
    async def aiter_bytes():
        yield _sse_event({"type": "response.completed"})

    mock_response = Mock()
    mock_response.headers = headers
    mock_response.aiter_bytes = aiter_bytes

    return ResponsesAPIStreamingIterator(
        response=mock_response,
        model="gpt-4o-mini",
        responses_api_provider_config=config,
        logging_obj=logging_obj,
        litellm_metadata={},
        custom_llm_provider="azure",
    )


@pytest.mark.asyncio
async def test_streaming_logging_response_carries_provider_response_headers():
    """LIT-6055: the provider headers the iterator captured must reach the logged response, so
    custom loggers can read Azure's apim-request-id from the callback payload."""
    logging_obj = _logging_obj_stub()
    logged: list[object] = []
    logging_obj.dispatch_success_handlers = _capture_dispatch(logged)

    logging_obj._on_deferred_stream_complete = None

    iterator = _make_header_iterator(
        headers={"apim-request-id": "azure-correlation-1", "x-ms-region": "East US 2"},
        config=_headers_config(),
        logging_obj=logging_obj,
    )
    async for _ in iterator:
        pass

    assert len(logged) == 1
    hidden_params = logged[0].response._hidden_params
    assert hidden_params["additional_headers"]["llm_provider-apim-request-id"] == "azure-correlation-1"
    assert hidden_params["additional_headers"]["llm_provider-x-ms-region"] == "East US 2"
    assert hidden_params["headers"]["apim-request-id"] == "azure-correlation-1"
    # the proxy builds the client's response headers from the iterator's own dict, so the logged
    # response must hold copies rather than alias it
    assert hidden_params["additional_headers"] is not iterator._hidden_params["additional_headers"]
    assert hidden_params["headers"] is not iterator._raw_response_headers


@pytest.mark.asyncio
async def test_streaming_logging_copy_preserves_transform_hidden_params():
    """LIT-6055: model_validate(model_dump()) drops pydantic private attributes, so headers a
    provider transform already set on the response (fake_stream) must be re-applied."""
    logging_obj = _logging_obj_stub()
    logged: list[object] = []
    logging_obj.dispatch_success_handlers = _capture_dispatch(logged)

    logging_obj._on_deferred_stream_complete = None

    iterator = _make_header_iterator(
        headers={},
        config=_headers_config(
            transform_hidden_params={
                "additional_headers": {"llm_provider-apim-request-id": "from-transform"},
                "headers": {"apim-request-id": "from-transform"},
                "response_cost": 0.5,
            }
        ),
        logging_obj=logging_obj,
    )
    async for _ in iterator:
        pass

    assert len(logged) == 1
    hidden_params = logged[0].response._hidden_params
    assert hidden_params["additional_headers"]["llm_provider-apim-request-id"] == "from-transform"
    assert hidden_params["headers"]["apim-request-id"] == "from-transform"
    assert iterator.completed_response is not logged[0]
    # only the header keys travel: response_cost would short-circuit the cost calculator
    assert "response_cost" not in hidden_params


@pytest.mark.asyncio
async def test_streaming_logging_copy_keeps_the_stamped_bill_as_litellms_own():
    """The terminal event's usage.cost is litellm's bill. The logging copy must carry upstream_usage_cost
    beside it, or the spend row reads that bill back as an upstream charge (input 0, output total)."""
    logging_obj = _logging_obj_stub()
    logging_obj.response_cost_calculator.return_value = 0.00039
    logged: list[object] = []
    logging_obj.dispatch_success_handlers = _capture_dispatch(logged)
    logging_obj._on_deferred_stream_complete = None

    iterator = _make_header_iterator(
        headers={},
        config=_headers_config(usage={"input_tokens": 1840, "output_tokens": 412, "total_tokens": 2252}),
        logging_obj=logging_obj,
    )
    async for _ in iterator:
        pass

    assert len(logged) == 1
    event: Final = logged[0]
    assert isinstance(event, ResponseCompletedEvent), event
    logging_response: Final = event.response
    assert logging_response is not iterator.completed_response.response
    assert logging_response.usage is not None
    assert logging_response.usage.cost == 0.00039
    assert logging_response._hidden_params[UPSTREAM_USAGE_COST] is None
    assert logging_response._hidden_params["response_cost"] == 0.00039
    assert billed_usage_cost(logging_response, "openai") is None


@pytest.mark.asyncio
async def test_streaming_logging_copy_fallback_leaves_caller_event_untouched():
    """LIT-6055: when the logging copy falls back to the original event, the header restore must
    not stamp logging-only state onto the object the caller is iterating."""
    logging_obj = _logging_obj_stub()
    logged: list[object] = []
    logging_obj.dispatch_success_handlers = _capture_dispatch(logged)
    logging_obj._on_deferred_stream_complete = None

    iterator = _make_header_iterator(
        headers={"apim-request-id": "azure-correlation-1"},
        config=_headers_config(),
        logging_obj=logging_obj,
    )
    async for _ in iterator:
        pass

    assert len(logged) == 1
    iterator._completed_response_logged = False
    logged.clear()
    with patch.object(type(iterator.completed_response), "model_dump", side_effect=ValueError("cannot serialize")):
        iterator._log_completed_response(is_async=True)

    assert len(logged) == 1
    assert logged[0] is not iterator.completed_response
    assert logged[0].response is not iterator.completed_response.response
    assert logged[0].response._hidden_params["headers"]["apim-request-id"] == "azure-correlation-1"
    assert iterator.completed_response.response._hidden_params == {}


def _unvalidated_completed_config() -> Mock:
    """Config whose completed event carries a Perplexity-style response that fails validation
    (``truncation: ""``) and already holds the stamped ``ResponseAPIUsage``."""
    mock_config = Mock(spec=BaseResponsesAPIConfig)

    def _transform(model, parsed_chunk, logging_obj):
        response = _unvalidated_response_with_dict_usage(
            ResponseAPIUsage(input_tokens=29, output_tokens=373, total_tokens=402, cost={"total_cost": 0.0001})
        )
        return ResponseCompletedEvent(type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED, response=response)

    mock_config.transform_streaming_response.side_effect = _transform
    return mock_config


@pytest.mark.asyncio
async def test_streaming_logging_copy_keeps_client_usage_when_response_fails_validation():
    """LIT-7391: the logging copy cannot round-trip a response that fails validation, and logging
    rewrites the assembled response's usage to chat shape in place, so the event handed to logging
    must never be the one the caller receives."""
    logging_obj = _logging_obj_stub()
    logging_obj.stream = True
    logged: list[object] = []
    logging_obj.dispatch_success_handlers = _capture_dispatch(logged)
    logging_obj._on_deferred_stream_complete = None

    iterator = _make_header_iterator(headers={}, config=_unvalidated_completed_config(), logging_obj=logging_obj)
    events = [event async for event in iterator]

    assert len(logged) == 1
    now = datetime.now()
    LiteLLMLoggingObj._get_assembled_streaming_response(
        logging_obj, logged[0], start_time=now, end_time=now, is_async=True, streaming_chunks=[]
    )
    assert logged[0].response.usage["prompt_tokens"] == 29

    client_usage = events[-1].response.usage
    assert isinstance(client_usage, ResponseAPIUsage)
    assert client_usage.input_tokens == 29
    assert client_usage.cost == pytest.approx(0.0001)


@pytest.mark.asyncio
async def test_streaming_logging_copy_shares_no_output_item_with_the_caller_when_response_fails_validation():
    """The MCP auto-execute loop runs tools and builds its next round from the event the caller gets,
    so a callback rewriting a logged tool call (redaction does) must never reach that event."""
    arguments: Final = '{"text": "lavender field"}'
    tool_call: Final = {
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "reverse_text",
        "arguments": arguments,
        "status": "completed",
    }
    response: Final = {
        "id": "resp_tool_round",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "grok-4.7",
        "truncation": "",
        "output": [tool_call],
        "usage": {"input_tokens": 9, "output_tokens": 4, "total_tokens": 13},
    }
    logging_obj: Final = _logging_obj_stub()
    logged: Final[list[object]] = []
    logging_obj.dispatch_success_handlers = _capture_dispatch(logged)
    logging_obj._on_deferred_stream_complete = None
    iterator: Final = _make_iterator(
        sse_events=[_sse_event({"type": "response.completed", "response": response})],
        logging_obj=logging_obj,
        config=OpenAIResponsesAPIConfig(),
    )

    events: Final = [event async for event in iterator]
    logged[0].response.output[0].arguments = "rewritten by a callback"

    served: Final = json.loads(events[-1].model_dump_json(exclude_none=True, exclude_unset=True))
    assert served["response"]["output"][0]["arguments"] == arguments


class _SuccessRecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged_payloads: tuple[object, ...] = ()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged_payloads = (*self.logged_payloads, kwargs.get("standard_logging_object"))


def _openai_logging_obj(callbacks: tuple[CustomLogger, ...] | None = None) -> LiteLLMLoggingObj:
    logging_obj: Final = _real_logging_obj(callbacks=callbacks)
    logging_obj.update_environment_variables(
        litellm_params={"aresponses": True}, optional_params={}, model="gpt-4o-mini", custom_llm_provider="openai"
    )
    return logging_obj


class _ResponseUsageRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.usages: tuple[object, ...] = ()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.usages = (*self.usages, getattr(response_obj, "usage", None))


@pytest.mark.asyncio
async def test_a_streamed_reply_without_output_reaches_callbacks_with_chat_shaped_usage():
    recorder: Final = _ResponseUsageRecorder()
    reply_without_output: Final = {
        "id": "resp_no_output",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-4o-mini",
        "usage": {"input_tokens": 11, "output_tokens": 17, "total_tokens": 28},
    }

    _ = [
        event
        async for event in _make_iterator(
            sse_events=[_sse_event({"type": "response.completed", "response": reply_without_output})],
            logging_obj=_openai_logging_obj((recorder,)),
            config=OpenAIResponsesAPIConfig(),
        )
    ]
    await _wait_until(lambda: len(recorder.usages) == 1)

    usage: Final = recorder.usages[0]
    assert isinstance(usage, Mapping)
    assert (usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("total_tokens")) == (11, 17, 28)


def _billed(payload: object) -> tuple[object, ...]:
    assert isinstance(payload, dict)
    return (payload["prompt_tokens"], payload["completion_tokens"], payload["total_tokens"], payload["response_cost"])


_GUARDED_PROMPT: Final = "What is the capital of France?"
_GUARDED_REPLY: Final = "The capital of France is Paris."


def _estimated_counts() -> tuple[int, int]:
    return (
        litellm.token_counter(model="gpt-4o-mini", messages=[{"role": "user", "content": _GUARDED_PROMPT}]),
        litellm.token_counter(model="gpt-4o-mini", text=_GUARDED_REPLY, count_response_tokens=True),
    )


def _guarded_response(
    usage: Mapping[str, object],
    terminal_type: Literal["response.completed", "response.incomplete"] = "response.completed",
    response_fields: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    message: Final = {
        "type": "message",
        "id": "msg_guarded",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": _GUARDED_REPLY, "annotations": []}],
    }
    return {
        "id": "resp_guarded",
        "object": "response",
        "created_at": 1,
        "status": terminal_type.removeprefix("response."),
        "model": "gpt-4o-mini",
        "output": [message],
        "usage": usage,
        **(response_fields or {}),
    }


async def _stream_terminal_event(
    usage: Mapping[str, object],
    logging_obj: LiteLLMLoggingObj,
    *,
    guarded: bool = False,
    terminal_type: Literal["response.completed", "response.incomplete"] = "response.completed",
    reasoning: str = "",
    response_fields: Mapping[str, object] | None = None,
) -> object:
    completed: Final = _guarded_response(usage, terminal_type, response_fields)
    reasoning_events: Final = (
        [
            _sse_event(
                {
                    "type": "response.reasoning_summary_text.delta",
                    "item_id": "rs_guarded",
                    "output_index": 0,
                    "summary_index": 0,
                    "delta": reasoning,
                }
            )
        ]
        if reasoning
        else []
    )
    iterator: Final = _make_iterator(
        sse_events=[
            *reasoning_events,
            _sse_event(
                {
                    "type": "response.output_text.delta",
                    "delta": _GUARDED_REPLY,
                    "item_id": "msg_guarded",
                    "output_index": 0,
                    "content_index": 0,
                }
            ),
            _sse_event({"type": terminal_type, "response": completed}),
        ],
        logging_obj=logging_obj,
        config=OpenAIResponsesAPIConfig(),
        request_data={"input": _GUARDED_PROMPT},
    )
    if guarded:
        ProxyBaseLLMRequestProcessing(data={"litellm_logging_obj": logging_obj})._arm_deferred_stream_dispatch(
            iterator, "aresponses", UserAPIKeyAuth(), logging_obj
        )
    events: Final = [event async for event in iterator]
    return events[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "billed"),
    [
        (
            {"input_tokens": 12, "output_tokens": None, "total_tokens": None, "cost": 0.0042},
            lambda estimated_input, estimated_output: (12, estimated_output, 12 + estimated_output, 0.0042),
        ),
        (
            {"input_tokens": 12, "output_tokens": None, "total_tokens": 30, "cost": 0.0042},
            lambda estimated_input, estimated_output: (12, 18, 30, 0.0042),
        ),
        (
            {"input_tokens": None, "output_tokens": 30, "total_tokens": None, "cost": 0.0042},
            lambda estimated_input, estimated_output: (estimated_input, 30, estimated_input + 30, 0.0042),
        ),
        (
            {"input_tokens": 12, "output_tokens": "many", "total_tokens": None, "cost": 0.0042},
            lambda estimated_input, estimated_output: (12, estimated_output, 12 + estimated_output, 0.0042),
        ),
        (
            {"input_tokens": 12, "output_tokens": 30, "total_tokens": None, "cost": 0.0042},
            lambda estimated_input, estimated_output: (12, 30, 42, 0.0042),
        ),
        (
            {"input_tokens": None, "output_tokens": None, "total_tokens": 30, "cost": 0.0042},
            lambda estimated_input, estimated_output: (
                round(30 * estimated_input / (estimated_input + estimated_output)),
                30 - round(30 * estimated_input / (estimated_input + estimated_output)),
                30,
                0.0042,
            ),
        ),
        (
            {"input_tokens": 12, "output_tokens": None, "total_tokens": 5, "cost": 0.0042},
            lambda estimated_input, estimated_output: (12, estimated_output, 12 + estimated_output, 0.0042),
        ),
        (
            {
                "input_tokens": 12,
                "output_tokens": None,
                "output_tokens_details": {"reasoning_tokens": 500},
                "total_tokens": None,
                "cost": 0.0042,
            },
            lambda estimated_input, estimated_output: (12, estimated_output + 500, 512 + estimated_output, 0.0042),
        ),
        (
            {
                "input_tokens": 12,
                "input_tokens_details": {"cached_tokens": None},
                "output_tokens": 30,
                "total_tokens": 42,
                "cost": 0.0042,
            },
            lambda estimated_input, estimated_output: (12, 30, 42, 0.0042),
        ),
        (
            {"prompt_tokens": 12, "completion_tokens": 30, "total_tokens": 42, "cost": 0.0042},
            lambda estimated_input, estimated_output: (12, 30, 42, 0.0042),
        ),
    ],
    ids=[
        "null_output_and_total",
        "null_output_with_total",
        "null_input_and_total",
        "unparseable_output",
        "null_total_only",
        "null_counts_with_total",
        "total_below_the_reported_input",
        "null_output_with_reasoning_tokens",
        "null_cached_tokens",
        "chat_shaped",
    ],
)
async def test_stream_with_missing_usage_counts_serves_them_as_sent_and_bills_them_filled(
    usage: Mapping[str, object], billed: Callable[[int, int], tuple[object, ...]]
) -> None:
    expected: Final = billed(*_estimated_counts())
    unguarded_recorder: Final = _SuccessRecordingLogger()
    unguarded_terminal: Final = await _stream_terminal_event(
        usage, _openai_logging_obj(callbacks=(unguarded_recorder,))
    )

    assert getattr(getattr(unguarded_terminal, "response", None), "usage", None) == usage
    await _wait_until(lambda: len(unguarded_recorder.logged_payloads) == 1)
    assert _billed(unguarded_recorder.logged_payloads[0]) == pytest.approx(expected)

    recorder: Final = _SuccessRecordingLogger()
    allowed: Final = _openai_logging_obj(callbacks=(recorder,))
    allowed_terminal: Final = await _stream_terminal_event(usage, allowed, guarded=True)

    assert getattr(getattr(allowed_terminal, "response", None), "usage", None) == usage
    ProxyLogging.fire_deferred_stream_logging({"litellm_logging_obj": allowed})
    await _wait_until(lambda: len(recorder.logged_payloads) == 1)
    assert _billed(recorder.logged_payloads[0]) == pytest.approx(expected)

    blocked: Final = _openai_logging_obj()
    blocked_terminal: Final = await _stream_terminal_event(usage, blocked, guarded=True)

    assert getattr(getattr(blocked_terminal, "response", None), "usage", None) == usage
    assert ProxyLogging._discard_deferred_stream_logging_for_failure(
        {"litellm_logging_obj": blocked}, HTTPException(status_code=400, detail="blocked by guardrail")
    )
    failure_usage: Final = blocked.model_call_details["combined_usage_object"]
    assert (
        failure_usage.prompt_tokens,
        failure_usage.completion_tokens,
        failure_usage.total_tokens,
        blocked.model_call_details["response_cost"],
    ) == pytest.approx(expected)


_RELAYED_REASONING: Final = "First I weigh the user's question, then I check the edge cases before replying."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reported_details", "billed_reasoning"),
    [
        ({"output_tokens_details": {"reasoning_tokens": 500}}, lambda relayed: 500),
        ({}, lambda relayed: relayed),
    ],
    ids=["reported_reasoning_tokens", "unreported_reasoning_tokens"],
)
async def test_stream_with_null_output_bills_relayed_reasoning_once(
    reported_details: Mapping[str, object], billed_reasoning: Callable[[int], int]
) -> None:
    relayed_reasoning: Final = litellm.token_counter(
        model="gpt-4o-mini", text=_RELAYED_REASONING, count_response_tokens=True
    )
    visible_output: Final = _estimated_counts()[1]
    recorder: Final = _SuccessRecordingLogger()
    await _stream_terminal_event(
        {"input_tokens": 12, "output_tokens": None, "total_tokens": None, **reported_details},
        _openai_logging_obj(callbacks=(recorder,)),
        reasoning=_RELAYED_REASONING,
    )

    await _wait_until(lambda: len(recorder.logged_payloads) == 1)
    payload: Final = recorder.logged_payloads[0]
    assert isinstance(payload, dict)
    assert payload["completion_tokens"] == visible_output + billed_reasoning(relayed_reasoning)


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_type", ["response.completed", "response.incomplete"])
@pytest.mark.parametrize(
    ("output_tokens", "billed_output"),
    [(None, lambda estimated_output: estimated_output), (0, lambda estimated_output: 0)],
    ids=["null_output", "zero_output"],
)
async def test_completed_and_incomplete_streams_estimate_only_a_missing_output_count(
    terminal_type: Literal["response.completed", "response.incomplete"],
    output_tokens: int | None,
    billed_output: Callable[[int], int],
) -> None:
    estimated_output: Final = _estimated_counts()[1]
    recorder: Final = _SuccessRecordingLogger()
    await _stream_terminal_event(
        {"input_tokens": 15, "output_tokens": output_tokens, "total_tokens": None},
        _openai_logging_obj(callbacks=(recorder,)),
        terminal_type=terminal_type,
    )

    await _wait_until(lambda: len(recorder.logged_payloads) == 1)
    payload: Final = recorder.logged_payloads[0]
    assert isinstance(payload, dict)
    assert (payload["prompt_tokens"], payload["completion_tokens"], payload["total_tokens"]) == (
        15,
        billed_output(estimated_output),
        15 + billed_output(estimated_output),
    )


def _bridged_chat_logging_obj(callbacks: tuple[CustomLogger, ...]) -> LiteLLMLoggingObj:
    logging_obj: Final = _real_logging_obj(
        call_type=CallTypes.acompletion.value, litellm_params={"acompletion": True}, callbacks=callbacks
    )
    logging_obj.update_environment_variables(
        litellm_params={"acompletion": True}, optional_params={}, model="gpt-4o-mini", custom_llm_provider="openai"
    )
    logging_obj.record_bridged_chat_request({"stream": True}, {})
    return logging_obj


_MAX_OUTPUT_TOKENS: Final = {"incomplete_details": {"reason": "max_output_tokens"}}


async def _faked_stream_terminal_event(
    usage: Mapping[str, object],
    logging_obj: LiteLLMLoggingObj,
    *,
    terminal_type: Literal["response.completed", "response.incomplete"],
    response_fields: Mapping[str, object],
) -> object:
    faked_stream: Final = MockResponsesAPIStreamingIterator(
        response=httpx.Response(200, json=_guarded_response(usage, terminal_type, response_fields)),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"input": _GUARDED_PROMPT},
        custom_llm_provider="openai",
    )
    events: Final = [event async for event in faked_stream]
    return events[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("faked", [False, True], ids=["streamed", "faked_stream"])
@pytest.mark.parametrize("output_tokens", [None, 6], ids=["null_output", "reported_output"])
@pytest.mark.parametrize(
    ("terminal_type", "response_fields", "finish_reason"),
    [
        ("response.completed", {}, "stop"),
        ("response.incomplete", _MAX_OUTPUT_TOKENS, "length"),
        ("response.incomplete", {"incomplete_details": {"reason": "content_filter"}}, "content_filter"),
        ("response.incomplete", {**_MAX_OUTPUT_TOKENS, "truncation": "sometimes"}, "length"),
    ],
    ids=["completed", "max_output_tokens", "content_filter", "max_output_tokens_with_an_unknown_truncation"],
)
async def test_bridged_chat_stream_logs_its_billed_counts_and_finish_reason_with_or_without_an_output_count(
    output_tokens: int | None,
    terminal_type: Literal["response.completed", "response.incomplete"],
    response_fields: Mapping[str, object],
    finish_reason: str,
    faked: bool,
) -> None:
    billed_output: Final = _estimated_counts()[1] if output_tokens is None else output_tokens
    recorder: Final = _SuccessRecordingLogger()
    served: Final = await (_faked_stream_terminal_event if faked else _stream_terminal_event)(
        {
            "input_tokens": 15,
            "output_tokens": output_tokens,
            "total_tokens": None if output_tokens is None else 15 + output_tokens,
        },
        _bridged_chat_logging_obj((recorder,)),
        terminal_type=terminal_type,
        response_fields=response_fields,
    )

    await _wait_until(lambda: len(recorder.logged_payloads) == 1)
    payload: Final = recorder.logged_payloads[0]
    assert isinstance(payload, dict)
    assert (payload["prompt_tokens"], payload["completion_tokens"], payload["total_tokens"]) == (
        15,
        billed_output,
        15 + billed_output,
    )
    assert payload["response"]["choices"][0]["finish_reason"] == finish_reason
    served_response: Final = getattr(served, "response", None)
    assert isinstance(served_response, ResponsesAPIResponse)
    served_fields: Final = served_response.model_dump(mode="json")
    assert {key: served_fields[key] for key in response_fields} == response_fields


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_type", ["response.completed", "response.incomplete"])
@pytest.mark.parametrize("iterated", ["async", "sync"])
async def test_faked_stream_without_an_output_count_bills_what_a_real_stream_of_the_same_reply_bills(
    iterated: str, terminal_type: Literal["response.completed", "response.incomplete"]
) -> None:
    usage: Final = {"input_tokens": 15, "output_tokens": None, "total_tokens": None}
    response_fields: Final = _MAX_OUTPUT_TOKENS if terminal_type == "response.incomplete" else {}
    real: Final = _SuccessRecordingLogger()
    await _stream_terminal_event(
        usage, _openai_logging_obj(callbacks=(real,)), terminal_type=terminal_type, response_fields=response_fields
    )
    faked: Final = _SuccessRecordingLogger()
    faked_stream: Final = MockResponsesAPIStreamingIterator(
        response=httpx.Response(200, json=_guarded_response(usage, terminal_type, response_fields)),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(callbacks=(faked,)),
        request_data={"input": _GUARDED_PROMPT},
        custom_llm_provider="openai",
    )

    if iterated == "sync":
        tuple(faked_stream)
    else:
        [event async for event in faked_stream]

    await _wait_until(lambda: len(real.logged_payloads) == len(faked.logged_payloads) == 1)
    assert _billed(real.logged_payloads[0])[:3] == (15, _estimated_counts()[1], 15 + _estimated_counts()[1])
    assert _billed(faked.logged_payloads[0]) == _billed(real.logged_payloads[0])


@pytest.mark.asyncio
async def test_stream_whose_terminal_response_cannot_be_validated_still_bills_its_filled_counts() -> None:
    estimated_output: Final = _estimated_counts()[1]
    recorder: Final = _SuccessRecordingLogger()
    await _stream_terminal_event(
        {"input_tokens": 15, "output_tokens": None, "total_tokens": None},
        _openai_logging_obj(callbacks=(recorder,)),
        terminal_type="response.incomplete",
        response_fields={**_MAX_OUTPUT_TOKENS, "created_at": "yesterday"},
    )

    await _wait_until(lambda: len(recorder.logged_payloads) == 1)
    payload: Final = recorder.logged_payloads[0]
    assert isinstance(payload, dict)
    assert (payload["prompt_tokens"], payload["completion_tokens"], payload["total_tokens"]) == (
        15,
        estimated_output,
        15 + estimated_output,
    )


_PROVIDER_TOOLS_WITH_NULLS: Final = (
    {
        "type": "function",
        "name": "lookup",
        "description": None,
        "parameters": {"type": "object", "properties": {}},
        "strict": True,
        "output_schema": None,
    },
    {
        "type": "mcp",
        "server_label": "docs",
        "server_url": "https://mcp.example/mcp",
        "allowed_tools": None,
        "headers": None,
        "require_approval": "never",
        "server_description": None,
    },
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "billed"),
    [
        (
            {"input_tokens": 15, "output_tokens": None, "total_tokens": None},
            lambda estimated_input, estimated_output: (15, estimated_output, 15 + estimated_output),
        ),
        (
            {"input_tokens": None, "output_tokens": 6, "total_tokens": None},
            lambda estimated_input, estimated_output: (estimated_input, 6, estimated_input + 6),
        ),
    ],
    ids=["null_output", "null_input"],
)
async def test_stream_with_a_null_usage_count_serves_every_provider_field_and_bills_filled_counts(
    usage: Mapping[str, object], billed: Callable[[int, int], tuple[int, int, int]]
) -> None:
    recorder: Final = _SuccessRecordingLogger()
    served: Final = await _stream_terminal_event(
        usage,
        _openai_logging_obj(callbacks=(recorder,)),
        response_fields={"tools": list(_PROVIDER_TOOLS_WITH_NULLS)},
    )

    assert isinstance(served, BaseModel)
    served_response: Final = json.loads(served.model_dump_json(exclude_none=True, exclude_unset=True))["response"]
    assert (served_response["tools"], served_response["usage"]) == (list(_PROVIDER_TOOLS_WITH_NULLS), usage)
    await _wait_until(lambda: len(recorder.logged_payloads) == 1)
    assert _billed(recorder.logged_payloads[0])[:3] == billed(*_estimated_counts())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "details",
    [
        {"input_tokens_details": {"cached_tokens": 8, "cached_tokens_details": "x"}},
        {"input_tokens_details": {"cached_tokens": 8}, "output_tokens_details": "x"},
    ],
    ids=["malformed_cached_tokens_details", "malformed_output_tokens_details"],
)
async def test_stream_usage_with_one_malformed_detail_still_bills_its_reported_cost_and_cached_split(
    details: Mapping[str, object],
) -> None:
    recorder: Final = _SuccessRecordingLogger()
    await _stream_terminal_event(
        {"input_tokens": 12, "output_tokens": None, "total_tokens": None, "cost": 0.12345, **details},
        _openai_logging_obj(callbacks=(recorder,)),
    )

    await _wait_until(lambda: len(recorder.logged_payloads) == 1)
    payload: Final = recorder.logged_payloads[0]
    assert isinstance(payload, dict)
    assert payload["response_cost"] == pytest.approx(0.12345)
    assert payload["metadata"]["usage_object"]["prompt_tokens_details"]["cached_tokens"] == 8


class _RecordingEstimator:
    def __init__(self) -> None:
        self.threads: tuple[int, ...] = ()
        self.default_image_token_counts: tuple[bool, ...] = ()

    def __call__(
        self,
        model: str,
        request_input: object,
        responses_api_request: Mapping[str, object],
        generated_text: str,
        *,
        generated_reasoning: str,
        use_default_image_token_count: bool,
    ) -> ResponseAPIUsage:
        self.threads = (*self.threads, threading.get_ident())
        self.default_image_token_counts = (*self.default_image_token_counts, use_default_image_token_count)
        return ResponseAPIUsage(input_tokens=9, output_tokens=4, total_tokens=13)


def _openai_stream_of(*events: Mapping[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=b"".join(_sse_event(dict(event)) for event in events),
    )


def _terminal_frame(status: str, tokens: int) -> bytes:
    if status == "error":
        return _sse_event({"error": {"type": "invalid_request_error", "message": "bad input"}})
    return _sse_event(
        {
            "type": "response.created" if status == "in_progress" else f"response.{status}",
            "response": {
                "id": f"resp_{tokens}",
                "object": "response",
                "created_at": 1,
                "model": "test-model",
                "status": status,
                "output": [],
                "usage": {"input_tokens": 1, "output_tokens": tokens, "total_tokens": tokens + 1},
                "error": {"code": "server_error", "message": "failed"} if status == "failed" else None,
            },
        }
    )


_TEXT_DELTA_FRAME: Final = _sse_event(
    {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0, "delta": "hi"}
)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize(
    ("first", "following"),
    (
        ("completed", ()),
        ("incomplete", ("completed", "error")),
        ("completed", ("incomplete", "error")),
        ("completed", ("error",)),
        ("failed", ("completed", "error")),
        ("error", ("completed",)),
    ),
)
async def test_stream_stops_at_first_terminal_event(is_async: bool, first: str, following: tuple[str, ...]) -> None:
    frames: Final = (
        _terminal_frame("in_progress", 16),
        _TEXT_DELTA_FRAME,
        _terminal_frame(first, 16),
        *(_terminal_frame(status, 15) for status in following),
    )

    async def async_frames() -> AsyncIterator[bytes]:
        for chunk in frames:
            yield chunk

    response: Final = httpx.Response(200, content=async_frames() if is_async else iter(frames))
    iterator_type: Final = ResponsesAPIStreamingIterator if is_async else SyncResponsesAPIStreamingIterator
    stream: Final = iterator_type(
        response=response,
        model="test-model",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(),
        custom_llm_provider="openai",
    )

    async def read() -> ResponsesAPIStreamingResponse | None:
        return await anext(stream, None) if isinstance(stream, ResponsesAPIStreamingIterator) else next(stream, None)

    created: Final = await read()
    delta: Final = await read()
    assert isinstance(created, ResponseCreatedEvent)
    assert delta is not None and delta.type == "response.output_text.delta"
    if first in ("failed", "error"):
        with pytest.raises(MidStreamFallbackError if first == "failed" else litellm.BadRequestError):
            await read()
    else:
        terminal: Final = await read()
        assert isinstance(terminal, (ResponseCompletedEvent, ResponseIncompleteEvent))
        assert terminal.type == f"response.{first}"
        assert terminal.response.usage is not None and terminal.response.usage.output_tokens == 16
        assert terminal.response.id == created.response.id
    assert await read() is None
    assert await read() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_stream_past_its_max_duration_stops_reading_what_the_upstream_sends_after_the_terminal_event(
    is_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(streaming_module, "LITELLM_MAX_STREAMING_DURATION_SECONDS", 10.0)

    def frames() -> Iterator[bytes]:
        yield _terminal_frame("in_progress", 16)
        yield _terminal_frame("completed", 16)
        yield from (_TEXT_DELTA_FRAME for _ in range(100))
        pytest.fail("The stream kept reading the upstream past its max streaming duration")

    async def async_frames() -> AsyncIterator[bytes]:
        for chunk in frames():
            yield chunk

    response: Final = httpx.Response(200, content=async_frames() if is_async else frames())
    iterator_type: Final = ResponsesAPIStreamingIterator if is_async else SyncResponsesAPIStreamingIterator
    stream: Final = iterator_type(
        response=response,
        model="test-model",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(),
        custom_llm_provider="openai",
    )

    async def read() -> ResponsesAPIStreamingResponse | None:
        return await anext(stream, None) if isinstance(stream, ResponsesAPIStreamingIterator) else next(stream, None)

    assert isinstance(await read(), ResponseCreatedEvent)
    assert isinstance(await read(), ResponseCompletedEvent)
    stream._stream_created_time = time.time() - 20
    assert await read() is None
    assert response.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_stream_ends_at_a_done_marker_after_the_terminal_event_while_the_upstream_holds_the_body_open(
    is_async: bool,
) -> None:
    def frames() -> Iterator[bytes]:
        yield _terminal_frame("in_progress", 16)
        yield _terminal_frame("completed", 16)
        yield _DONE_MARKER
        pytest.fail("The stream kept reading the upstream after its [DONE] marker")

    async def async_frames() -> AsyncIterator[bytes]:
        for chunk in frames():
            yield chunk

    response: Final = httpx.Response(200, content=async_frames() if is_async else frames())
    iterator_type: Final = ResponsesAPIStreamingIterator if is_async else SyncResponsesAPIStreamingIterator
    stream: Final = iterator_type(
        response=response,
        model="test-model",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(),
        custom_llm_provider="openai",
    )

    async def read() -> ResponsesAPIStreamingResponse | None:
        return await anext(stream, None) if isinstance(stream, ResponsesAPIStreamingIterator) else next(stream, None)

    assert isinstance(await read(), ResponseCreatedEvent)
    assert isinstance(await read(), ResponseCompletedEvent)
    assert await read() is None


class _TerminalLoggingRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged_output_tokens: tuple[object, ...] = ()
        self.failures = 0

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        logged: Final = kwargs.get("standard_logging_object")
        self.logged_output_tokens = (
            *self.logged_output_tokens,
            logged.get("completion_tokens") if isinstance(logged, Mapping) else None,
        )

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.failures += 1


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_stream_logs_only_its_first_terminal_event_when_the_upstream_sends_more(
    is_async: bool, caplog: pytest.LogCaptureFixture
) -> None:
    frames: Final = (
        _terminal_frame("in_progress", 16),
        _TEXT_DELTA_FRAME,
        _terminal_frame("incomplete", 16),
        _terminal_frame("completed", 15),
        _terminal_frame("error", 0),
    )

    async def async_frames() -> AsyncIterator[bytes]:
        for chunk in frames:
            yield chunk

    recorder: Final = _TerminalLoggingRecorder()
    response: Final = httpx.Response(200, content=async_frames() if is_async else iter(frames))
    iterator_type: Final = ResponsesAPIStreamingIterator if is_async else SyncResponsesAPIStreamingIterator
    stream: Final = iterator_type(
        response=response,
        model="test-model",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(callbacks=(recorder,)),
        custom_llm_provider="openai",
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        events: Final = (
            [event async for event in stream] if isinstance(stream, ResponsesAPIStreamingIterator) else list(stream)
        )
    await _wait_until(lambda: recorder.logged_output_tokens != ())

    assert [event.type for event in events] == [
        "response.created",
        "response.output_text.delta",
        "response.incomplete",
    ]
    assert recorder.logged_output_tokens == (16,)
    assert recorder.failures == 0
    kept: Final = events[-1]
    assert isinstance(kept, ResponseIncompleteEvent)
    warnings: Final = tuple(record.getMessage() for record in caplog.records if record.levelno == logging.WARNING)
    assert any(
        all(part in message for part in ("openai", " 2 ", kept.response.id, "test-model", "incomplete"))
        for message in warnings
    ), caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_stream_closes_an_upstream_that_holds_the_body_open_past_the_drain_window(
    is_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(streaming_module, "RESPONSES_API_TERMINAL_EVENT_DRAIN_SECONDS", 0.0)

    def trickling_frames() -> Iterator[bytes]:
        yield _terminal_frame("in_progress", 16)
        yield _terminal_frame("completed", 16)
        yield from (_TEXT_DELTA_FRAME for _ in range(100))
        pytest.fail("The stream kept reading the upstream past its drain window")

    async def held_frames() -> AsyncIterator[bytes]:
        yield _terminal_frame("in_progress", 16)
        yield _terminal_frame("completed", 16)
        await asyncio.Event().wait()

    response: Final = httpx.Response(200, content=held_frames() if is_async else trickling_frames())
    iterator_type: Final = ResponsesAPIStreamingIterator if is_async else SyncResponsesAPIStreamingIterator
    stream: Final = iterator_type(
        response=response,
        model="test-model",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(),
        custom_llm_provider="openai",
    )

    async def read() -> ResponsesAPIStreamingResponse | None:
        return await anext(stream, None) if isinstance(stream, ResponsesAPIStreamingIterator) else next(stream, None)

    assert isinstance(await read(), ResponseCreatedEvent)
    assert isinstance(await read(), ResponseCompletedEvent)
    assert await asyncio.wait_for(read(), timeout=30) is None
    assert response.is_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
async def test_stream_stays_ended_without_reading_the_upstream_again(is_async: bool) -> None:
    def frames() -> Iterator[bytes]:
        yield _terminal_frame("in_progress", 16)
        yield _terminal_frame("completed", 16)
        yield _DONE_MARKER
        pytest.fail("The stream read the upstream again after it ended")

    async def async_frames() -> AsyncIterator[bytes]:
        for frame in frames():
            yield frame

    response: Final = httpx.Response(200, content=async_frames() if is_async else frames())
    iterator_type: Final = ResponsesAPIStreamingIterator if is_async else SyncResponsesAPIStreamingIterator
    stream: Final = iterator_type(
        response=response,
        model="test-model",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(),
        custom_llm_provider="openai",
    )

    async def read() -> ResponsesAPIStreamingResponse | None:
        return await anext(stream, None) if isinstance(stream, ResponsesAPIStreamingIterator) else next(stream, None)

    assert isinstance(await read(), ResponseCreatedEvent)
    assert isinstance(await read(), ResponseCompletedEvent)
    assert await read() is None
    assert await read() is None


class _KeepAliveSseUpstream:
    def __init__(self, body: bytes) -> None:
        self._body: Final = body
        self.connections = 0

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        with suppress(asyncio.IncompleteReadError, ConnectionError):
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                await reader.readexactly(_content_length(head))
                writer.write(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n"
                    + f"{len(self._body):x}\r\n".encode()
                    + self._body
                    + b"\r\n0\r\n\r\n"
                )
                await writer.drain()
        writer.close()


def _content_length(head: bytes) -> int:
    lengths: Final = tuple(
        int(line.split(b":", 1)[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length:")
    )
    return lengths[0] if lengths else 0


def _sync_stream_event_types(client: httpx.Client) -> tuple[str, ...]:
    stream: Final = SyncResponsesAPIStreamingIterator(
        response=client.send(client.build_request("POST", "http://upstream/v1/responses", json={}), stream=True),
        model="test-model",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(),
        custom_llm_provider="openai",
    )
    return tuple(event.type for event in stream)


def _sync_streams(socket_path: Path, rounds: int) -> tuple[tuple[str, ...], ...]:
    with httpx.Client(transport=httpx.HTTPTransport(uds=str(socket_path))) as client:
        return tuple(_sync_stream_event_types(client) for _ in range(rounds))


async def _async_stream_event_types(client: httpx.AsyncClient) -> tuple[str, ...]:
    stream: Final = ResponsesAPIStreamingIterator(
        response=await client.send(client.build_request("POST", "http://upstream/v1/responses", json={}), stream=True),
        model="test-model",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(),
        custom_llm_provider="openai",
    )
    return tuple([event.type async for event in stream])


async def _async_streams(socket_path: Path, rounds: int) -> tuple[tuple[str, ...], ...]:
    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=str(socket_path))) as client:
        return tuple([await _async_stream_event_types(client) for _ in range(rounds)])


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", (False, True))
@pytest.mark.parametrize("late_frames", ((), ("completed", "error")), ids=("ends_at_terminal", "sends_more_after_it"))
async def test_stream_reads_the_upstream_to_its_end_so_the_next_request_reuses_the_connection(
    is_async: bool, late_frames: tuple[str, ...], socket_path: Path
) -> None:
    upstream: Final = _KeepAliveSseUpstream(
        b"".join(
            (
                _terminal_frame("in_progress", 16),
                _TEXT_DELTA_FRAME,
                _terminal_frame("incomplete", 16),
                *(_terminal_frame(status, 15) for status in late_frames),
            )
        )
    )
    server: Final = await asyncio.start_unix_server(upstream.serve, path=str(socket_path))
    async with server:
        streams: Final = (
            await _async_streams(socket_path, rounds=3)
            if is_async
            else await asyncio.to_thread(_sync_streams, socket_path, 3)
        )

    assert streams == (("response.created", "response.output_text.delta", "response.incomplete"),) * 3
    assert upstream.connections == 1


def _off_loop_stream(terminal_type: str, usage: Mapping[str, object] | None) -> httpx.Response:
    return _openai_stream_of(
        {
            "type": "response.output_text.delta",
            "delta": _GUARDED_REPLY,
            "item_id": "msg_off_loop",
            "output_index": 0,
            "content_index": 0,
        },
        {
            "type": terminal_type,
            "response": {
                "id": "resp_off_loop",
                "object": "response",
                "created_at": 1,
                "status": terminal_type.removeprefix("response."),
                "model": "gpt-4o-mini",
                "output": [],
                "error": {"code": "server_error", "message": "boom"} if terminal_type == "response.failed" else None,
                "usage": usage,
            },
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("terminal_type", "usage", "estimates"),
    [
        ("response.completed", {"input_tokens": 12, "output_tokens": None, "total_tokens": None}, 1),
        ("response.incomplete", {"input_tokens": None, "output_tokens": None, "total_tokens": 30}, 1),
        ("response.failed", {"input_tokens": 12, "output_tokens": None, "total_tokens": None}, 1),
        ("response.completed", None, 1),
        ("response.failed", None, 0),
        ("response.completed", {"input_tokens": 12, "output_tokens": None, "total_tokens": 30}, 0),
        ("response.completed", {"input_tokens": 12, "output_tokens": 30, "total_tokens": 42}, 0),
    ],
    ids=[
        "completed_null_output",
        "incomplete_null_counts",
        "failed_null_output",
        "completed_without_usage",
        "failed_without_usage",
        "derivable_output",
        "every_count",
    ],
)
async def test_async_stream_estimates_missing_usage_counts_once_and_off_the_event_loop(
    terminal_type: str, usage: Mapping[str, object] | None, estimates: int
) -> None:
    estimator: Final = _RecordingEstimator()
    iterator: Final = ResponsesAPIStreamingIterator(
        response=_off_loop_stream(terminal_type, usage),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(),
        custom_llm_provider="openai",
        request_data={"input": _GUARDED_PROMPT},
        estimate_usage=estimator,
    )

    with suppress(MidStreamFallbackError):
        async for _event in iterator:
            pass
    bridged: Final = iterator.usage_with_missing_counts_filled(usage)

    assert len(estimator.threads) == estimates
    assert threading.get_ident() not in estimator.threads
    assert estimator.default_image_token_counts == (terminal_type == "response.failed",) * estimates
    assert bridged is None or bridged.total_tokens == bridged.input_tokens + bridged.output_tokens


@pytest.mark.asyncio
async def test_replayed_stream_fills_missing_usage_counts_without_estimating() -> None:
    estimator: Final = _RecordingEstimator()
    usage: Final = {"input_tokens": 12, "output_tokens": None, "total_tokens": None}
    iterator: Final = ResponsesAPIStreamingIterator(
        response=_off_loop_stream("response.completed", usage),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(),
        custom_llm_provider="openai",
        request_data={"input": _GUARDED_PROMPT},
        replays_stored_stream=True,
        estimate_usage=estimator,
    )

    async for _event in iterator:
        pass
    filled: Final = iterator.usage_with_missing_counts_filled(usage)

    assert estimator.threads == ()
    assert filled is not None
    assert (filled.input_tokens, filled.output_tokens, filled.total_tokens) == (12, 0, 12)


def test_sync_stream_estimates_missing_usage_counts_once_for_every_fill() -> None:
    estimator: Final = _RecordingEstimator()
    usage: Final = {"input_tokens": 12, "output_tokens": None, "total_tokens": None}
    iterator: Final = SyncResponsesAPIStreamingIterator(
        response=_off_loop_stream("response.completed", usage),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_openai_logging_obj(),
        custom_llm_provider="openai",
        request_data={"input": _GUARDED_PROMPT},
        estimate_usage=estimator,
    )

    for _event in iterator:
        pass
    fills: Final = (iterator.usage_with_missing_counts_filled(usage), iterator.usage_with_missing_counts_filled(usage))

    assert len(estimator.threads) == 1
    assert fills[0] is not None
    assert fills[0] == fills[1]
    assert (fills[0].input_tokens, fills[0].output_tokens) == (12, 4)


@pytest.mark.asyncio
async def test_completed_event_without_usage_counts_tool_call_arguments():
    """A function-call-only stream still bills output tokens: streamed
    function_call_arguments deltas feed the text estimate."""
    response = _responses_api_response_without_usage()
    iterator = _make_iterator(
        sse_events=[
            _sse_event(
                {
                    "type": "response.output_item.added",
                    "item": {"type": "function_call", "name": "get_weather", "call_id": "call_1"},
                }
            ),
            _sse_event(
                {
                    "type": "response.function_call_arguments.delta",
                    "delta": '{"location": "San Francisco", "unit": "celsius"}',
                }
            ),
            _sse_event({"type": "response.completed", "response": {}}),
        ],
        logging_obj=_logging_obj_stub(),
        config=_mock_config_with_completed_response(response),
        request_data={"input": "what is the weather in san francisco"},
    )

    async for _ in iterator:
        pass

    usage = iterator.completed_response.response.usage
    assert usage is not None
    assert usage.output_tokens > 0
    assert usage.total_tokens == usage.input_tokens + usage.output_tokens


@pytest.mark.asyncio
async def test_completed_event_without_usage_counts_multimodal_input_as_messages():
    """Multimodal request input is counted as chat messages, not as a JSON blob:
    a huge base64 image must not inflate the estimated input tokens."""
    image_input: Final = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "what is in this image"},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64," + "A" * 4000,
                },
            ],
        }
    ]
    json_count: Final = litellm.token_counter(model="gpt-4o-mini", text=json.dumps(image_input))
    response = _responses_api_response_without_usage()
    iterator = _make_iterator(
        sse_events=[
            _sse_event({"type": "response.output_text.delta", "delta": "it is a cat"}),
            _sse_event({"type": "response.completed", "response": {}}),
        ],
        logging_obj=_logging_obj_stub(),
        config=_mock_config_with_completed_response(response),
        request_data={"input": image_input},
    )

    async for _ in iterator:
        pass

    usage = iterator.completed_response.response.usage
    assert usage is not None
    assert usage.input_tokens < json_count / 2


@pytest.mark.asyncio
async def test_completed_event_survives_a_failing_usage_estimate():
    """A malformed request input that makes the message transformer raise must not
    break a stream that previously completed: the estimate is best-effort and
    falls back to usage None."""
    malformed_input: Final = [{"type": "message", "role": "user", "content": 42}]
    with pytest.raises(ValueError, match="Invalid content type"):
        _estimate_usage_from_text("gpt-4o-mini", malformed_input, {"input": malformed_input}, "hello world")

    response = _responses_api_response_without_usage()
    iterator = _make_iterator(
        sse_events=[
            _sse_event({"type": "response.output_text.delta", "delta": "hello world"}),
            _sse_event({"type": "response.completed", "response": {}}),
        ],
        logging_obj=_logging_obj_stub(),
        config=_mock_config_with_completed_response(response),
        request_data={"input": malformed_input},
    )

    yielded: list = []
    async for chunk in iterator:
        yielded.append(chunk)

    assert yielded
    assert iterator.completed_response.response.usage is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_delta_event_type",
    ["response.custom_tool_call_input.delta", "response.mcp_call_arguments.delta"],
)
async def test_completed_event_without_usage_counts_tool_input_deltas(tool_delta_event_type):
    """Custom-tool and MCP argument deltas feed the streamed usage fallback the
    same way function_call_arguments deltas do."""
    response = _responses_api_response_without_usage()
    iterator = _make_iterator(
        sse_events=[
            _sse_event({"type": tool_delta_event_type, "delta": '{"query": "weather in sf"}'}),
            _sse_event({"type": "response.completed", "response": {}}),
        ],
        logging_obj=_logging_obj_stub(),
        config=_mock_config_with_completed_response(response),
        request_data={"input": "what is the weather in san francisco"},
    )

    async for _ in iterator:
        pass

    usage = iterator.completed_response.response.usage
    assert usage is not None
    assert usage.output_tokens > 0
    assert usage.total_tokens == usage.input_tokens + usage.output_tokens


@pytest.mark.asyncio
async def test_completed_event_with_a_dict_response_is_typed_and_billed():
    """transform_streaming_response can model_construct a terminal event whose
    response stays a plain dict; the iterator must type it so the estimated
    usage reaches the cost stamping path."""
    dict_response: Final = {
        "id": "resp_dict",
        "model": "gpt-4o-mini",
        "object": "response",
        "output": [],
        "usage": None,
    }

    def _transform(model, parsed_chunk, logging_obj):
        if parsed_chunk.get("type") == "response.completed":
            return ResponseCompletedEvent.model_construct(type="response.completed", response=dict_response)
        stub: Final = Mock()
        stub.type = parsed_chunk.get("type")
        if "delta" in parsed_chunk:
            stub.delta = parsed_chunk.get("delta")
        return stub

    config: Final = Mock(spec=BaseResponsesAPIConfig)
    config.transform_streaming_response.side_effect = _transform
    logging_obj: Final = _logging_obj_stub()
    logging_obj.response_cost_calculator.return_value = 0.000704
    iterator: Final = _make_iterator(
        sse_events=[
            _sse_event({"type": "response.output_text.delta", "delta": "hello world"}),
            _sse_event({"type": "response.completed", "response": {}}),
        ],
        logging_obj=logging_obj,
        config=config,
        request_data={"input": "count these input tokens please"},
    )

    yielded: Final = [chunk async for chunk in iterator]

    terminal_event: Final = iterator.completed_response
    assert isinstance(yielded[-1].response, ResponsesAPIResponse)
    assert yielded[-1].response.id == terminal_event.response.id
    completed_response: Final = terminal_event.response
    assert isinstance(completed_response, ResponsesAPIResponse)
    usage: Final = completed_response.usage
    assert usage is not None
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0
    assert usage.cost == pytest.approx(0.000704)
    priced: Final = [
        call.kwargs["result"]
        for call in logging_obj.response_cost_calculator.call_args_list
        if isinstance(call.kwargs.get("result"), ResponsesAPIResponse)
    ]
    assert [(r.id, r.usage.prompt_tokens) for r in priced] == [(completed_response.id, usage.input_tokens)], (
        "priced once, in the chat usage shape the spend row uses"
    )


def test_billed_terminal_response_keeps_a_response_that_already_has_usage():
    from litellm.responses.streaming_iterator import _billed_terminal_response

    response: Final = _responses_api_response_with_usage()

    assert _billed_terminal_response(response, None) is response


def test_billed_terminal_response_copies_when_estimating_and_leaves_the_original_untouched():
    from litellm.responses.streaming_iterator import _billed_terminal_response

    response: Final = _responses_api_response_without_usage()
    estimated: Final = ResponseAPIUsage(input_tokens=3, output_tokens=4, total_tokens=7)

    billed: Final = _billed_terminal_response(response, lambda: estimated)

    assert billed is not response
    assert billed.usage is estimated
    assert response.usage is None


def test_persist_completed_response_to_cache_skips_a_response_without_output(monkeypatch):
    logging_obj: Final = _logging_obj_stub()
    caching_handler: Final = Mock()
    caching_handler.request_kwargs = {"stream": True}
    logging_obj.llm_caching_handler = caching_handler
    iterator: Final = _make_iterator(sse_events=[], logging_obj=logging_obj)
    iterator.completed_response = ResponseCompletedEvent.model_construct(
        type="response.completed",
        response=ResponsesAPIResponse.model_construct(id="resp_empty", output=[], usage=None),
    )
    cache: Final = Mock()
    monkeypatch.setattr(litellm, "cache", cache)

    iterator._persist_completed_response_to_cache(is_async=False)

    cache.add_cache.assert_not_called()
    caching_handler.should_store_result_in_cache.assert_not_called()


@pytest.mark.parametrize(
    "model, requested_type, answered_tools, stored",
    [
        pytest.param("bedrock-group", "web_search", [], False, id="search dropped"),
        pytest.param("bedrock-group", "web_search", [{"type": "web_search"}], True, id="search kept"),
        pytest.param("bedrock/global.openai.gpt-5.6-sol", "web_search", [], False, id="search the region dropped"),
        pytest.param(
            "bedrock/global.openai.gpt-5.6-sol", "web_search_preview", [], True, id="preview search never forwarded"
        ),
    ],
)
def test_stream_answered_without_the_web_search_drop_params_dropped_is_never_cached(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    requested_type: str,
    answered_tools: list[dict[str, object]],
    stored: bool,
):
    from litellm.caching.caching import Cache
    from litellm.caching.caching_handler import LLMCachingHandler

    request_kwargs: Final[dict[str, object]] = {
        "model": model,
        "input": "search question",
        "tools": [{"type": requested_type}],
        "drop_params": True,
        "stream": True,
    }
    logging_obj: Final = _logging_obj_stub()
    logging_obj.llm_caching_handler = LLMCachingHandler(
        original_function=litellm.responses, request_kwargs=request_kwargs, start_time=datetime(2026, 1, 1)
    )
    iterator: Final = _make_iterator(sse_events=[], logging_obj=logging_obj)
    iterator.completed_response = ResponseCompletedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
        response=ResponsesAPIResponse(
            id="resp_stream",
            created_at=0,
            status="completed",
            model="test-model",
            object="response",
            output=[
                {
                    "type": "message",
                    "id": "msg_stream",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                }
            ],
            tools=answered_tools,
        ),
    )
    cache: Final = Cache()
    monkeypatch.setattr(litellm, "cache", cache)

    iterator._persist_completed_response_to_cache(is_async=False)

    assert (cache.get_cache(**request_kwargs) is not None) is stored, (
        f"model={model} requested={requested_type} answered={answered_tools}"
    )


def test_persist_completed_response_to_cache_survives_an_unserializable_response(monkeypatch):
    bad_response: Final = ResponsesAPIResponse.model_construct(id="r", output=[object()], usage=None)
    with pytest.raises(PydanticSerializationError):
        bad_response.model_dump_json()

    logging_obj: Final = _logging_obj_stub()
    caching_handler: Final = Mock()
    caching_handler.request_kwargs = {"stream": True}
    logging_obj.llm_caching_handler = caching_handler
    iterator: Final = _make_iterator(sse_events=[], logging_obj=logging_obj)
    iterator.completed_response = ResponseCompletedEvent.model_construct(
        type="response.completed", response=bad_response
    )
    cache: Final = Mock()
    monkeypatch.setattr(litellm, "cache", cache)

    iterator._persist_completed_response_to_cache(is_async=False)

    cache.add_cache.assert_not_called()


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
def setup_and_teardown():
    """
    This fixture reloads litellm before every function. To speed up testing by removing callbacks being chained.
    """
    importlib.reload(litellm)
    loop = asyncio.get_event_loop_policy().new_event_loop()
    asyncio.set_event_loop(loop)
    yield
    loop.close()
    asyncio.set_event_loop(None)


class _FakeLoggingObj:
    def __init__(self):
        self.success_calls = 0
        self.async_success_calls = 0
        self.failure_calls = 0
        self.async_failure_calls = 0
        self.last_success_kwargs = None
        self.last_async_success_kwargs = None
        self.start_time = datetime.now()
        self.completion_start_time = None
        self.model_call_details = {"litellm_params": {}}
        self.success_logged = threading.Event()
        self.failure_logged = threading.Event()

    def post_call(self, *, original_response: str, additional_args: Mapping[str, object]) -> None:
        pass

    # Signature alignment with Logging handlers
    async def dispatch_success_handlers(self, *args, **kwargs):
        kwargs.pop("prefer_async_handlers", None)
        await self.async_success_handler(*args, **kwargs)
        self.success_handler(*args, **kwargs)

    def success_handler(self, *args, **kwargs):
        self.success_calls += 1
        self.last_success_kwargs = kwargs
        self.success_logged.set()

    async def async_success_handler(self, *args, **kwargs):
        self.async_success_calls += 1
        self.last_async_success_kwargs = kwargs

    def failure_handler(self, *args, **kwargs):
        self.failure_calls += 1
        self.failure_logged.set()

    async def async_failure_handler(self, *args, **kwargs):
        self.async_failure_calls += 1

    def update_completion_start_time(self, completion_start_time):
        self.completion_start_time = completion_start_time
        self.model_call_details["completion_start_time"] = completion_start_time


async def _await_tasks_spawned_since(existing: set["asyncio.Task[object]"]) -> None:
    spawned: Final = asyncio.all_tasks() - existing
    await asyncio.wait_for(asyncio.gather(*spawned, return_exceptions=True), timeout=5)


def _make_completed_response(response_id: str = "resp_test") -> ResponseCompletedEvent:
    return ResponseCompletedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
        response=ResponsesAPIResponse(
            id=response_id,
            created_at=int(datetime.now().timestamp()),
            status="completed",
            model="test-model",
            object="response",
            output=[
                {
                    "type": "message",
                    "id": f"msg_{response_id}",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "cached streamed response",
                            "annotations": [],
                        }
                    ],
                }
            ],
        ),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_log_background_task_failure_logs_task_exceptions(monkeypatch):
    error_logger = MagicMock()
    monkeypatch.setattr(streaming_module.verbose_logger, "error", error_logger)

    async def _boom():
        raise RuntimeError("boom")

    task = asyncio.create_task(_boom())
    with suppress(RuntimeError):
        await task

    streaming_module._log_background_task_failure(task, task_name="cache write")

    error_logger.assert_called_once()
    assert error_logger.call_args.args == (
        "%s failed: %s",
        "cache write",
        task.exception(),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_log_background_task_failure_ignores_cancelled_tasks(monkeypatch):
    error_logger = MagicMock()
    monkeypatch.setattr(streaming_module.verbose_logger, "error", error_logger)

    task = asyncio.create_task(asyncio.sleep(1))
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task

    streaming_module._log_background_task_failure(task, task_name="cache write")

    error_logger.assert_not_called()


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_content_part_done_event_supports_refusal_and_reasoning_text():
    refusal_event = streaming_module._build_content_part_done_event(
        item_id="msg_1",
        output_index=0,
        content_index=0,
        part_payload={"type": "refusal", "refusal": "no"},
    )
    reasoning_event = streaming_module._build_content_part_done_event(
        item_id="msg_1",
        output_index=0,
        content_index=1,
        part_payload={"type": "reasoning_text", "text": "because"},
    )
    unsupported_event = streaming_module._build_content_part_done_event(
        item_id="msg_1",
        output_index=0,
        content_index=2,
        part_payload={"type": "image"},
    )

    assert refusal_event.part.type == "refusal"
    assert refusal_event.part.refusal == "no"
    assert reasoning_event.part.type == "reasoning_text"
    assert reasoning_event.part.text == "because"
    assert unsupported_event is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_dump_response_object_handles_model_and_unknown_values():
    response = ResponsesAPIResponse(
        id="resp_dump",
        created_at=int(datetime.now().timestamp()),
        status="completed",
        model="gpt-4.1-mini",
        object="response",
        output=[],
    )

    assert streaming_module._dump_response_object(response)["id"] == "resp_dump"
    assert streaming_module._dump_response_object({"type": "message"}) == {"type": "message"}
    assert streaming_module._dump_response_object(object()) == {}


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_responses_streaming_triggers_hooks(monkeypatch):
    """
    Ensure streaming iterator fires success + post-call hooks for responses API.
    """
    hook_calls = {"post_call": 0, "metadata": 0}
    seen = {}

    async def fake_post_call(request_data, response, call_type):
        hook_calls["post_call"] += 1
        seen["request_data"] = request_data
        seen["call_type"] = call_type

    def fake_update_metadata(**kwargs):
        hook_calls["metadata"] += 1

    monkeypatch.setattr(
        streaming_module,
        "async_post_call_success_deployment_hook",
        fake_post_call,
    )
    monkeypatch.setattr(
        streaming_module,
        "update_response_metadata",
        fake_update_metadata,
    )

    logging_obj = _FakeLoggingObj()

    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=SimpleNamespace(),  # not used in this test
        logging_obj=logging_obj,
        request_data={"foo": "bar", "litellm_params": {}},
        call_type=CallTypes.responses.value,
    )

    # Simulate completed streaming event
    iterator.completed_response = SimpleNamespace(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED, response=SimpleNamespace()
    )

    existing_tasks = asyncio.all_tasks()
    iterator._handle_logging_completed_response()
    await _await_tasks_spawned_since(existing_tasks)

    assert logging_obj.success_calls == 1
    assert logging_obj.async_success_calls == 1
    assert hook_calls["post_call"] == 1
    assert hook_calls["metadata"] == 1
    assert seen["request_data"]["foo"] == "bar"
    assert seen["request_data"].get("litellm_params") is not None
    assert seen["call_type"] == CallTypes.responses


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_responses_streaming_calls_post_streaming_deployment_hook(monkeypatch):
    """
    Ensure per-chunk streaming deployment hook can modify chunks.
    """

    class _HookLogger(CustomLogger):
        async def async_post_call_streaming_deployment_hook(self, request_data, response_chunk, call_type):
            response_chunk.tagged = True
            return response_chunk

    # Set callbacks to our fake hook
    original_callbacks = litellm.callbacks
    litellm.callbacks = [_HookLogger()]

    logging_obj = _FakeLoggingObj()

    class _StubConfig:
        def transform_streaming_response(self, **kwargs):
            return SimpleNamespace(type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA, response=None)

    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=_StubConfig(),
        logging_obj=logging_obj,
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )

    # Call hook helper directly to verify chunk is modified/flagged
    chunk = SimpleNamespace(type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA, response=None)
    chunk = await streaming_module.call_post_streaming_hooks_for_testing(iterator, chunk)
    assert getattr(chunk, "_post_streaming_hooks_ran", False) is True
    assert getattr(chunk, "tagged", False) is True

    # reset callbacks
    litellm.callbacks = original_callbacks


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_responses_streaming_failure_triggers_failure_handlers():
    """
    If transform raises, failure handlers should be called.
    """

    class _FailConfig:
        def transform_streaming_response(self, **kwargs):
            raise ValueError("boom")

    logging_obj = _FakeLoggingObj()

    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=_FailConfig(),
        logging_obj=logging_obj,
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )

    with pytest.raises(ValueError, match="boom"):
        iterator._process_chunk('{"delta": "chunk"}')

    assert await asyncio.to_thread(logging_obj.failure_logged.wait, 5)
    assert logging_obj.failure_calls >= 1
    assert logging_obj.async_failure_calls >= 1


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_process_chunk_requires_provider_config():
    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=None,
        logging_obj=_FakeLoggingObj(),
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )

    with pytest.raises(ValueError, match="responses_api_provider_config is required"):
        iterator._process_chunk(json.dumps({"type": "response.completed"}))


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_process_chunk_wraps_encrypted_content_with_model_id():
    openai_types = streaming_module._get_openai_response_types()

    class _EncryptedConfig:
        def transform_streaming_response(self, **kwargs):
            return openai_types.OutputItemAddedEvent(
                type=openai_types.ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                output_index=0,
                item=openai_types.BaseLiteLLMOpenAIResponseObject(
                    id="rs_123",
                    type="reasoning",
                    encrypted_content="ciphertext",
                ),
            )

    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=_EncryptedConfig(),
        logging_obj=_FakeLoggingObj(),
        litellm_metadata={
            "encrypted_content_affinity_enabled": True,
            "model_info": {"id": "model-123"},
        },
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )

    event = iterator._process_chunk(json.dumps({"type": "response.output_item.added"}))

    assert event.item.encrypted_content.startswith("litellm_enc:")
    assert event.item.encrypted_content.endswith(";ciphertext")


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_process_chunk_completed_response_updates_id_and_usage_cost(monkeypatch):
    original_include_cost = litellm.include_cost_in_streaming_usage
    litellm.include_cost_in_streaming_usage = True
    openai_types = streaming_module._get_openai_response_types()

    class _CompletedConfig:
        def transform_streaming_response(self, **kwargs):
            return openai_types.ResponseCompletedEvent(
                type=openai_types.ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
                response=ResponsesAPIResponse(
                    id="resp_live",
                    created_at=int(datetime.now().timestamp()),
                    status="completed",
                    model="test-model",
                    object="response",
                    output=[],
                    usage=openai_types.ResponseAPIUsage(
                        input_tokens=1,
                        output_tokens=2,
                        total_tokens=3,
                    ),
                ),
            )

    logging_obj = _FakeLoggingObj()
    logging_obj.response_cost_calculator = MagicMock(return_value=1.23)
    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=_CompletedConfig(),
        logging_obj=logging_obj,
        litellm_metadata={"model_info": {"id": "model-123"}},
        custom_llm_provider="openai",
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )
    completion_handler = MagicMock()
    monkeypatch.setattr(iterator, "_handle_logging_completed_response", completion_handler)

    try:
        # Chunk must include a top-level "response" key so BaseResponsesAPIStreamingIterator
        # runs update_responses_api_response_id_with_model_id (see streaming_iterator.py).
        event = iterator._process_chunk(json.dumps({"type": "response.completed", "response": {"id": "resp_live"}}))
    finally:
        litellm.include_cost_in_streaming_usage = original_include_cost

    assert iterator.completed_response is event
    assert event.response.id != "resp_live"
    assert event.response.id.startswith("resp_")
    assert event.response.usage.cost == 1.23
    completion_handler.assert_called_once()


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_process_chunk_failed_response_triggers_failure_logging(monkeypatch):
    openai_types = streaming_module._get_openai_response_types()

    class _FailedConfig:
        def transform_streaming_response(self, **kwargs):
            return openai_types.ResponseFailedEvent(
                type=openai_types.ResponsesAPIStreamEvents.RESPONSE_FAILED,
                response=ResponsesAPIResponse(
                    id="resp_failed",
                    created_at=int(datetime.now().timestamp()),
                    status="failed",
                    model="test-model",
                    object="response",
                    output=[],
                    error={"message": "provider failed"},
                ),
            )

    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=_FailedConfig(),
        logging_obj=_FakeLoggingObj(),
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )
    failure_handler = MagicMock()
    monkeypatch.setattr(iterator, "_handle_logging_failed_response", failure_handler)

    event = iterator._process_chunk(json.dumps({"type": "response.failed"}))

    assert iterator.completed_response is event
    failure_handler.assert_called_once()


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_handle_logging_failed_response_uses_response_error_message():
    openai_types = streaming_module._get_openai_response_types()
    logging_obj = _FakeLoggingObj()
    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=SimpleNamespace(),
        logging_obj=logging_obj,
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )
    iterator.completed_response = openai_types.ResponseFailedEvent(
        type=openai_types.ResponsesAPIStreamEvents.RESPONSE_FAILED,
        response=ResponsesAPIResponse(
            id="resp_failed_real",
            created_at=int(datetime.now().timestamp()),
            status="failed",
            model="test-model",
            object="response",
            output=[],
            error={"message": "provider failed"},
        ),
    )

    iterator._handle_logging_failed_response()
    assert await asyncio.to_thread(logging_obj.failure_logged.wait, 5)

    assert logging_obj.failure_calls == 1
    assert logging_obj.async_failure_calls == 1


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_process_chunk_returns_none_for_invalid_json_and_non_dict_payload():
    class _NoopConfig:
        def transform_streaming_response(self, **kwargs):
            raise AssertionError("should not be called")

    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=_NoopConfig(),
        logging_obj=_FakeLoggingObj(),
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )

    assert iterator._process_chunk("not-json") is None
    assert iterator._process_chunk(json.dumps(["not", "a", "dict"])) is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_process_chunk_cost_annotation_failure_is_nonfatal(monkeypatch):
    original_include_cost = litellm.include_cost_in_streaming_usage
    litellm.include_cost_in_streaming_usage = True
    openai_types = streaming_module._get_openai_response_types()

    class _CompletedConfig:
        def transform_streaming_response(self, **kwargs):
            return openai_types.ResponseCompletedEvent(
                type=openai_types.ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
                response=ResponsesAPIResponse(
                    id="resp_cost_failure",
                    created_at=int(datetime.now().timestamp()),
                    status="completed",
                    model="test-model",
                    object="response",
                    output=[],
                    usage=openai_types.ResponseAPIUsage(
                        input_tokens=1,
                        output_tokens=2,
                        total_tokens=3,
                    ),
                ),
            )

    logging_obj = _FakeLoggingObj()
    logging_obj.response_cost_calculator = MagicMock(side_effect=RuntimeError("boom"))
    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=_CompletedConfig(),
        logging_obj=logging_obj,
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )
    completion_handler = MagicMock()
    monkeypatch.setattr(iterator, "_handle_logging_completed_response", completion_handler)

    try:
        event = iterator._process_chunk(json.dumps({"type": "response.completed"}))
    finally:
        litellm.include_cost_in_streaming_usage = original_include_cost

    assert iterator.completed_response is event
    assert event.response.usage.cost is None
    completion_handler.assert_called_once()


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_get_completed_response_object_accepts_direct_response():
    logging_obj = _FakeLoggingObj()
    iterator = SyncResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=SimpleNamespace(),
        logging_obj=logging_obj,
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )
    direct_response = _make_completed_response("resp_direct").response
    iterator.completed_response = direct_response

    assert iterator._get_completed_response_object() is direct_response


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_responses_streaming_completed_event_persists_async_cache():
    logging_obj = _FakeLoggingObj()
    original_cache = litellm.cache
    litellm.cache = SimpleNamespace(
        async_add_cache=AsyncMock(),
        add_cache=MagicMock(),
    )
    caching_handler = SimpleNamespace(
        request_kwargs={
            "model": "test-model",
            "input": "hello",
            "stream": True,
            "caching": True,
            "cache_key": "stale-request-cache-key",
            "metadata": None,
            "custom_llm_provider": "openai",
        },
        preset_cache_key="responses-stream-cache-key",
        original_function=litellm.aresponses,
        async_set_cache=AsyncMock(),
        _should_store_result_in_cache=lambda original_function, kwargs: True,
    )
    logging_obj.llm_caching_handler = caching_handler

    iterator = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=SimpleNamespace(),
        logging_obj=logging_obj,
        request_data=caching_handler.request_kwargs,
        call_type=CallTypes.aresponses.value,
    )
    iterator.completed_response = _make_completed_response()

    existing_tasks = asyncio.all_tasks()
    iterator._handle_logging_completed_response()
    await _await_tasks_spawned_since(existing_tasks)

    litellm.cache.async_add_cache.assert_called_once()
    assert litellm.cache.async_add_cache.call_args.kwargs["stream"] is True
    assert litellm.cache.async_add_cache.call_args.kwargs["cache_key"] == "responses-stream-cache-key"
    assert "metadata" not in litellm.cache.async_add_cache.call_args.kwargs
    assert "custom_llm_provider" not in litellm.cache.async_add_cache.call_args.kwargs
    assert json.loads(litellm.cache.async_add_cache.call_args.args[0])["id"] == iterator.completed_response.response.id
    litellm.cache = original_cache


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_responses_streaming_incomplete_event_from_the_provider_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logging_obj: Final = _FakeLoggingObj()
    cache: Final = SimpleNamespace(add_cache=MagicMock(), async_add_cache=AsyncMock())
    monkeypatch.setattr(litellm, "cache", cache)
    request_kwargs: Final = {"model": "test-model", "input": "hello", "stream": True}
    logging_obj.llm_caching_handler = SimpleNamespace(
        request_kwargs=request_kwargs,
        preset_cache_key="responses-stream-cache-key",
        original_function=litellm.aresponses,
        _should_store_result_in_cache=lambda original_function, kwargs: True,
    )
    iterator: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=SimpleNamespace(),
        logging_obj=logging_obj,
        request_data=request_kwargs,
        call_type=CallTypes.aresponses.value,
    )
    iterator.completed_response = ResponseIncompleteEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
        response=_make_completed_response().response.model_copy(update={"status": "incomplete"}),
    )

    existing_tasks: Final = asyncio.all_tasks()
    iterator._handle_logging_completed_response()
    await _await_tasks_spawned_since(existing_tasks)

    assert logging_obj.success_logged.wait(timeout=5)
    cache.async_add_cache.assert_not_called()
    cache.add_cache.assert_not_called()


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_responses_streaming_completed_event_persists_sync_cache():
    logging_obj = _FakeLoggingObj()
    original_cache = litellm.cache
    litellm.cache = SimpleNamespace(
        async_add_cache=AsyncMock(),
        add_cache=MagicMock(),
    )
    caching_handler = SimpleNamespace(
        request_kwargs={
            "model": "test-model",
            "input": "hello",
            "stream": True,
            "caching": True,
            "cache_key": "stale-request-cache-key",
            "metadata": None,
            "custom_llm_provider": "openai",
        },
        preset_cache_key="responses-stream-cache-key",
        original_function=litellm.responses,
        sync_set_cache=MagicMock(),
        _should_store_result_in_cache=lambda original_function, kwargs: True,
    )
    logging_obj.llm_caching_handler = caching_handler

    iterator = SyncResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=SimpleNamespace(),
        logging_obj=logging_obj,
        request_data=caching_handler.request_kwargs,
        call_type=CallTypes.responses.value,
    )
    iterator.completed_response = _make_completed_response("resp_sync")

    iterator._handle_logging_completed_response()

    litellm.cache.add_cache.assert_called_once()
    assert litellm.cache.add_cache.call_args.kwargs["stream"] is True
    assert litellm.cache.add_cache.call_args.kwargs["cache_key"] == "responses-stream-cache-key"
    assert "metadata" not in litellm.cache.add_cache.call_args.kwargs
    assert "custom_llm_provider" not in litellm.cache.add_cache.call_args.kwargs
    assert json.loads(litellm.cache.add_cache.call_args.args[0])["id"] == iterator.completed_response.response.id
    litellm.cache = original_cache


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_log_completed_response_sync_direct_path(monkeypatch):
    hook_calls = {"post_call": 0, "metadata": 0}

    async def fake_post_call(request_data, response, call_type):
        hook_calls["post_call"] += 1

    def fake_update_metadata(**kwargs):
        hook_calls["metadata"] += 1

    monkeypatch.setattr(
        streaming_module,
        "async_post_call_success_deployment_hook",
        fake_post_call,
    )
    monkeypatch.setattr(
        streaming_module,
        "update_response_metadata",
        fake_update_metadata,
    )

    logging_obj = _FakeLoggingObj()
    iterator = SyncResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=SimpleNamespace(),
        logging_obj=logging_obj,
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )
    iterator._persist_completed_response_before_logging = False
    iterator.completed_response = _make_completed_response("resp_log_sync")

    iterator._log_completed_response(is_async=False)
    assert logging_obj.success_logged.wait(timeout=5)

    assert logging_obj.success_calls == 1
    assert logging_obj.async_success_calls == 1
    assert hook_calls["post_call"] == 1
    assert hook_calls["metadata"] == 1


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_log_completed_response_falls_back_when_model_validate_fails(monkeypatch):
    class _BadSerializableResponse:
        @classmethod
        def model_validate(cls, value):
            raise RuntimeError("nope")

        def model_dump(self):
            return {"id": "bad"}

    logging_obj = _FakeLoggingObj()
    iterator = SyncResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=SimpleNamespace(),
        logging_obj=logging_obj,
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )
    iterator._persist_completed_response_before_logging = False
    iterator.completed_response = _BadSerializableResponse()
    monkeypatch.setattr(iterator, "_run_post_success_hooks", MagicMock())

    iterator._log_completed_response(is_async=False)
    assert logging_obj.success_logged.wait(timeout=5)

    assert logging_obj.success_calls == 1
    assert logging_obj.async_success_calls == 1


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize(
    "scenario",
    [
        "already_cached",
        "not_completed",
        "missing_caching_handler",
        "not_streaming",
        "store_disabled",
        "missing_cache_backend",
    ],
)
def test_persist_completed_response_to_cache_guard_branches(monkeypatch, scenario):
    logging_obj = _FakeLoggingObj()
    iterator = SyncResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=SimpleNamespace(),
        logging_obj=logging_obj,
        request_data={"foo": "bar"},
        call_type=CallTypes.responses.value,
    )
    openai_types = streaming_module._get_openai_response_types()
    completed_event = _make_completed_response("resp_guard")
    iterator.completed_response = completed_event

    if scenario == "already_cached":
        iterator._completed_response_cached = True
    elif scenario == "not_completed":
        iterator.completed_response = openai_types.ResponseIncompleteEvent(
            type=openai_types.ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
            response=completed_event.response,
        )
    elif scenario == "missing_caching_handler":
        logging_obj.llm_caching_handler = None
    else:
        logging_obj.llm_caching_handler = SimpleNamespace(
            request_kwargs={
                "model": "test-model",
                "input": "hello",
                "stream": scenario != "not_streaming",
                "cache_key": "request-cache-key",
                "metadata": None,
                "custom_llm_provider": "openai",
            },
            preset_cache_key=None,
            original_function=litellm.responses,
            dual_cache=None,
            _should_store_result_in_cache=lambda original_function, kwargs: scenario != "store_disabled",
        )
        if scenario == "missing_cache_backend":
            monkeypatch.setattr(streaming_module.litellm, "cache", None)
        else:
            monkeypatch.setattr(
                streaming_module.litellm,
                "cache",
                SimpleNamespace(add_cache=MagicMock(), async_add_cache=AsyncMock()),
            )

    iterator._persist_completed_response_to_cache(is_async=False)

    expected_cached_flag = scenario == "already_cached"
    assert iterator._completed_response_cached is expected_cached_flag


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_build_synthetic_response_events_covers_annotations_function_calls_and_refusals():
    original_include_cost = litellm.include_cost_in_streaming_usage
    litellm.include_cost_in_streaming_usage = True
    logging_obj = _FakeLoggingObj()
    logging_obj.response_cost_calculator = MagicMock(side_effect=RuntimeError("boom"))
    transformed = ResponsesAPIResponse(
        id="resp_events",
        created_at=int(datetime.now().timestamp()),
        status="completed",
        model="gpt-4.1-mini",
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_events",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "hello world",
                        "annotations": [{"type": "file_citation", "file_id": "file_1"}],
                    },
                    {
                        "type": "refusal",
                        "refusal": "no thanks",
                    },
                ],
            },
            {
                "type": "function_call",
                "id": "fc_events",
                "call_id": "call_123",
                "name": "lookup",
                "arguments": '{"id":1}',
            },
        ],
    )

    try:
        events = streaming_module.build_synthetic_response_events(
            transformed=transformed,
            logging_obj=logging_obj,
            chunk_size=5,
        )
    finally:
        litellm.include_cost_in_streaming_usage = original_include_cost

    event_types = [event.type.value if hasattr(event.type, "value") else str(event.type) for event in events]

    assert "response.output_text.annotation.added" in event_types
    assert "response.refusal.delta" in event_types
    assert "response.refusal.done" in event_types
    assert "response.function_call_arguments.delta" in event_types
    assert "response.function_call_arguments.done" in event_types
    assert event_types[-1] == "response.completed"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_mock_responses_streaming_iterator_async_iteration_logs_completion(
    monkeypatch,
):
    hook_calls = {"post_call": 0, "metadata": 0}

    async def fake_post_call(request_data, response, call_type):
        hook_calls["post_call"] += 1

    def fake_update_metadata(**kwargs):
        hook_calls["metadata"] += 1

    monkeypatch.setattr(
        streaming_module,
        "async_post_call_success_deployment_hook",
        fake_post_call,
    )
    monkeypatch.setattr(
        streaming_module,
        "update_response_metadata",
        fake_update_metadata,
    )

    class _MockTransformConfig:
        def transform_response_api_response(self, **kwargs):
            return _make_completed_response("resp_mock").response

    logging_obj = _FakeLoggingObj()

    iterator = MockResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=_MockTransformConfig(),
        logging_obj=logging_obj,
        request_data={"model": "test-model", "stream": True},
        call_type=CallTypes.responses.value,
    )

    existing_tasks = asyncio.all_tasks()
    streamed_events = [event async for event in iterator]
    await _await_tasks_spawned_since(existing_tasks)

    assert streamed_events[0].type == ResponsesAPIStreamEvents.RESPONSE_CREATED
    assert streamed_events[-1].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    assert logging_obj.success_calls == 1
    assert logging_obj.async_success_calls == 1
    assert hook_calls["post_call"] == 1
    assert hook_calls["metadata"] == 1


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_mock_responses_streaming_iterator_sync_iteration_logs_completion(monkeypatch):
    hook_calls = {"post_call": 0, "metadata": 0}

    async def fake_post_call(request_data, response, call_type):
        hook_calls["post_call"] += 1

    def fake_update_metadata(**kwargs):
        hook_calls["metadata"] += 1

    monkeypatch.setattr(
        streaming_module,
        "async_post_call_success_deployment_hook",
        fake_post_call,
    )
    monkeypatch.setattr(
        streaming_module,
        "update_response_metadata",
        fake_update_metadata,
    )

    class _MockTransformConfig:
        def transform_response_api_response(self, **kwargs):
            return _make_completed_response("resp_mock_sync").response

    logging_obj = _FakeLoggingObj()
    iterator = MockResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=_MockTransformConfig(),
        logging_obj=logging_obj,
        request_data={"model": "test-model", "stream": True},
        call_type=CallTypes.responses.value,
    )

    streamed_events = list(iterator)
    assert logging_obj.success_logged.wait(timeout=5)

    assert streamed_events[0].type == ResponsesAPIStreamEvents.RESPONSE_CREATED
    assert streamed_events[-1].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    assert logging_obj.success_calls == 1
    assert logging_obj.async_success_calls == 1
    assert hook_calls["post_call"] == 1
    assert hook_calls["metadata"] == 1


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_cached_responses_stream_async_hit_triggers_success_callbacks(
    monkeypatch,
):
    hook_calls = {"post_call": 0, "metadata": 0}

    async def fake_post_call(request_data, response, call_type):
        hook_calls["post_call"] += 1

    def fake_update_metadata(**kwargs):
        hook_calls["metadata"] += 1

    monkeypatch.setattr(
        streaming_module,
        "async_post_call_success_deployment_hook",
        fake_post_call,
    )
    monkeypatch.setattr(
        streaming_module,
        "update_response_metadata",
        fake_update_metadata,
    )

    logging_obj = _FakeLoggingObj()
    original_cache = litellm.cache
    litellm.cache = SimpleNamespace(
        async_add_cache=AsyncMock(),
        add_cache=MagicMock(),
    )
    logging_obj.llm_caching_handler = SimpleNamespace(
        request_kwargs={"model": "test-model", "input": "hello", "stream": True},
        preset_cache_key="responses-stream-cache-key",
        original_function=litellm.aresponses,
        _should_store_result_in_cache=lambda original_function, kwargs: True,
    )

    iterator = CachedResponsesAPIStreamingIterator(
        response=_make_completed_response("resp_cached_async").response,
        logging_obj=logging_obj,
        request_data={"model": "test-model", "input": "hello", "stream": True},
        call_type=CallTypes.aresponses.value,
    )

    existing_tasks = asyncio.all_tasks()
    streamed_events = [event async for event in iterator]
    await _await_tasks_spawned_since(existing_tasks)

    assert streamed_events[-1].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    assert logging_obj.success_calls == 1
    assert logging_obj.async_success_calls == 1
    assert logging_obj.last_success_kwargs["cache_hit"] is True
    assert logging_obj.last_async_success_kwargs["cache_hit"] is True
    assert hook_calls["post_call"] == 1
    assert hook_calls["metadata"] == 1
    litellm.cache.async_add_cache.assert_not_called()
    litellm.cache.add_cache.assert_not_called()
    litellm.cache = original_cache


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_cached_responses_stream_sync_hit_triggers_success_callbacks(monkeypatch):
    hook_calls = {"post_call": 0, "metadata": 0}

    async def fake_post_call(request_data, response, call_type):
        hook_calls["post_call"] += 1

    def fake_update_metadata(**kwargs):
        hook_calls["metadata"] += 1

    monkeypatch.setattr(
        streaming_module,
        "async_post_call_success_deployment_hook",
        fake_post_call,
    )
    monkeypatch.setattr(
        streaming_module,
        "update_response_metadata",
        fake_update_metadata,
    )

    logging_obj = _FakeLoggingObj()
    original_cache = litellm.cache
    litellm.cache = SimpleNamespace(
        async_add_cache=AsyncMock(),
        add_cache=MagicMock(),
    )
    logging_obj.llm_caching_handler = SimpleNamespace(
        request_kwargs={"model": "test-model", "input": "hello", "stream": True},
        preset_cache_key="responses-stream-cache-key",
        original_function=litellm.responses,
        _should_store_result_in_cache=lambda original_function, kwargs: True,
    )

    iterator = CachedResponsesAPIStreamingIterator(
        response=_make_completed_response("resp_cached_sync").response,
        logging_obj=logging_obj,
        request_data={"model": "test-model", "input": "hello", "stream": True},
        call_type=CallTypes.responses.value,
    )

    streamed_events = list(iterator)
    assert logging_obj.success_logged.wait(timeout=5)

    assert streamed_events[-1].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    assert logging_obj.success_calls == 1
    assert logging_obj.async_success_calls == 1
    assert logging_obj.last_success_kwargs["cache_hit"] is True
    assert logging_obj.last_async_success_kwargs["cache_hit"] is True
    assert hook_calls["post_call"] == 1
    assert hook_calls["metadata"] == 1
    litellm.cache.async_add_cache.assert_not_called()
    litellm.cache.add_cache.assert_not_called()
    litellm.cache = original_cache


def _answer_with_text_and_tool_call() -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_synthetic",
        created_at=0,
        status="completed",
        model="gpt-6-luna",
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_synthetic",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Checking the weather.", "annotations": []}],
            },
            {
                "type": "function_call",
                "id": "fc_synthetic",
                "call_id": "call_weather",
                "name": "get_weather",
                "arguments": '{"city":"Berlin"}',
                "status": "completed",
            },
        ],
        usage=ResponseAPIUsage(input_tokens=1, output_tokens=1, total_tokens=2),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("status", ("completed", "incomplete"))
@pytest.mark.parametrize("cached", (False, True))
@pytest.mark.parametrize("sync", (False, True))
@pytest.mark.parametrize("empty_output", (False, True))
async def test_synthetic_stream_preserves_terminal_status_and_success_callbacks(
    status: Literal["completed", "incomplete"],
    cached: bool,
    sync: bool,
    empty_output: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    original: Final = _answer_with_text_and_tool_call()
    transformed: Final = ResponsesAPIResponse.model_validate(
        {
            **original.model_dump(),
            "status": status,
            "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
            "output": [] if empty_output else original.output,
            "usage": {
                "input_tokens": 13,
                "input_tokens_details": {"cached_tokens": 3},
                "output_tokens": 32,
                "output_tokens_details": {"reasoning_tokens": 16},
                "total_tokens": 45,
            },
        }
    )
    logging_obj: Final = _FakeLoggingObj()
    cache: Final = SimpleNamespace(add_cache=MagicMock(), async_add_cache=AsyncMock())
    monkeypatch.setattr(litellm, "cache", cache)
    logging_obj.llm_caching_handler = SimpleNamespace(
        request_kwargs={"model": transformed.model, "input": "hello", "stream": True},
        preset_cache_key="synthetic-terminal-cache",
        original_function=litellm.aresponses,
        _should_store_result_in_cache=lambda original_function, kwargs: True,
    )
    iterator: Final = (
        CachedResponsesAPIStreamingIterator(response=transformed, logging_obj=logging_obj)
        if cached
        else MockResponsesAPIStreamingIterator(
            response=httpx.Response(200, json=transformed.model_dump()),
            model=transformed.model,
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=logging_obj,
        )
    )
    existing_tasks: Final = asyncio.all_tasks()
    events: Final = tuple(iterator) if sync else tuple([event async for event in iterator])
    await _await_tasks_spawned_since(existing_tasks)

    assert logging_obj.success_logged.wait(timeout=5)
    assert tuple(event.type for event in events if event.type in ("response.completed", "response.incomplete")) == (
        f"response.{status}",
    )
    expected: Final = (
        transformed
        if cached
        else ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
            responses_api_response=transformed.model_copy(), custom_llm_provider=None
        )
    ).model_dump()
    assert events[-1].response.model_dump() == expected
    downstream_response: Final = ProxyBaseLLMRequestProcessing.extract_completed_responses_response(iterator)
    assert isinstance(downstream_response, ResponsesAPIResponse)
    assert downstream_response.model_dump() == expected
    assert "".join(event.delta for event in events if event.type == "response.output_text.delta") == (
        "" if empty_output else "Checking the weather."
    )
    assert logging_obj.success_calls == logging_obj.async_success_calls == 1
    assert logging_obj.failure_calls == logging_obj.async_failure_calls == 0
    assert logging_obj.last_success_kwargs["cache_hit"] is (True if cached else None)
    assert logging_obj.last_async_success_kwargs["cache_hit"] is (True if cached else None)
    expected_cache_writes: Final = int(not cached and not empty_output)
    assert cache.add_cache.call_count == (expected_cache_writes if sync else 0)
    assert cache.async_add_cache.call_count == (0 if sync else expected_cache_writes)


def test_faked_stream_bridged_to_chat_sends_tool_arguments_once():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    events: Final = streaming_module.build_synthetic_response_events(
        transformed=_answer_with_text_and_tool_call(), logging_obj=None, chunk_size=5
    )
    chunks: Final = tuple(
        OpenAiResponsesToChatCompletionStreamIterator(streaming_response=iter(events), sync_stream=True)
    )
    tool_call_deltas: Final = tuple(
        tool_call
        for chunk in chunks
        for tool_call in (
            chunk.choices[0].delta.tool_calls or ()
        )  # comprehension-ok: flattening each chunk's tool calls
    )
    joined_arguments: Final = "".join(tool_call.function.arguments or "" for tool_call in tool_call_deltas)
    joined_text: Final = "".join(chunk.choices[0].delta.content or "" for chunk in chunks)

    assert {tool_call.index for tool_call in tool_call_deltas} == {0}
    assert json.loads(joined_arguments) == {"city": "Berlin"}
    assert joined_text == "Checking the weather."


def test_faked_stream_read_by_openai_sdk_accumulates_each_value_once():
    import openai

    events: Final = streaming_module.build_synthetic_response_events(
        transformed=_answer_with_text_and_tool_call(), logging_obj=None, chunk_size=5
    )
    sse_body: Final = b"".join(
        f"event: {event.type}\ndata: {event.model_dump_json(exclude_none=True)}\n\n".encode() for event in events
    )
    client: Final = openai.OpenAI(
        api_key="sk-test",
        base_url="http://synthetic.test/v1",
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body)
            )
        ),
    )

    with client.responses.stream(model="gpt-6-luna", input="Weather in Berlin?") as stream:
        streamed: Final = tuple(stream)

    text_snapshots: Final = tuple(event.snapshot for event in streamed if event.type == "response.output_text.delta")
    argument_snapshots: Final = tuple(
        event.snapshot for event in streamed if event.type == "response.function_call_arguments.delta"
    )
    assert text_snapshots[-1] == "Checking the weather."
    assert json.loads(argument_snapshots[-1]) == {"city": "Berlin"}


def test_faked_stream_opens_items_in_progress_and_empty_like_a_real_stream():
    events: Final = streaming_module.build_synthetic_response_events(
        transformed=_answer_with_text_and_tool_call(), logging_obj=None, chunk_size=5
    )
    added_items: Final = tuple(event.item for event in events if event.type == "response.output_item.added")
    added_parts: Final = tuple(event.part for event in events if event.type == "response.content_part.added")

    assert [(item.type, item.status) for item in added_items] == [
        ("message", "in_progress"),
        ("function_call", "in_progress"),
    ]
    assert added_items[0].content == []
    assert added_items[1].arguments == ""
    assert [part.text for part in added_parts] == [""]


def _answer_with_reasoning_refusal_and_custom_tool_call() -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_synthetic",
        created_at=0,
        status="completed",
        model="gpt-6-luna",
        object="response",
        output=[
            {
                "type": "reasoning",
                "id": "rs_synthetic",
                "summary": [
                    {"type": "summary_text", "text": "Weighing the cities."},
                    {"type": "summary_text", "text": "Berlin it is."},
                ],
            },
            {
                "type": "message",
                "id": "msg_synthetic",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Checking the weather.", "annotations": []},
                    {"type": "refusal", "refusal": "No forecasts for Mars."},
                ],
            },
            {
                "type": "custom_tool_call",
                "id": "ctc_synthetic",
                "call_id": "call_shell",
                "name": "shell",
                "input": "curl wttr.in/Berlin",
            },
        ],
        usage=ResponseAPIUsage(input_tokens=1, output_tokens=1, total_tokens=2),
    )


StreamedValueKey = tuple[int, str, int]


def _opening_values(output_index: int, item: Mapping[str, object]) -> Mapping[StreamedValueKey, str]:
    summaries: Final = {
        (output_index, "summary", index): part["text"] for index, part in enumerate(item.get("summary") or ())
    }
    parts: Final = {
        (output_index, "content", index): part.get("text") or part.get("refusal") or ""
        for index, part in enumerate(item.get("content") or ())
    }
    tool_input: Final = {(output_index, "input", 0): item["input"]} if "input" in item else {}
    return {**summaries, **parts, **tool_input}


def _read_event_like_a_snapshot_reader(
    built: Mapping[StreamedValueKey, str], event: ResponsesAPIStreamingResponse
) -> Mapping[StreamedValueKey, str]:
    payload: Final = event.model_dump()
    match payload["type"]:
        case "response.output_item.added":
            return {**built, **_opening_values(payload["output_index"], payload["item"])}
        case "response.content_part.added":
            part: Final = payload["part"]
            return {
                **built,
                (payload["output_index"], "content", payload["content_index"]): part.get("text")
                or part.get("refusal")
                or "",
            }
        case "response.reasoning_summary_part.added":
            return {**built, (payload["output_index"], "summary", payload["summary_index"]): payload["part"]["text"]}
        case "response.output_text.delta" | "response.refusal.delta":
            content_key: Final = (payload["output_index"], "content", payload["content_index"])
            return {**built, content_key: built[content_key] + payload["delta"]}
        case "response.reasoning_summary_text.delta":
            summary_key: Final = (payload["output_index"], "summary", payload["summary_index"])
            return {**built, summary_key: built[summary_key] + payload["delta"]}
        case "response.custom_tool_call_input.delta":
            input_key: Final = (payload["output_index"], "input", 0)
            return {**built, input_key: built[input_key] + payload["delta"]}
        case _:
            return built


def test_faked_stream_builds_each_refusal_summary_and_custom_tool_input_once_for_a_snapshot_reader():
    events: Final = streaming_module.build_synthetic_response_events(
        transformed=_answer_with_reasoning_refusal_and_custom_tool_call(), logging_obj=None, chunk_size=5
    )

    built: Final = functools.reduce(_read_event_like_a_snapshot_reader, events, {})

    assert built == {
        (0, "summary", 0): "Weighing the cities.",
        (0, "summary", 1): "Berlin it is.",
        (1, "content", 0): "Checking the weather.",
        (1, "content", 1): "No forecasts for Mars.",
        (2, "input", 0): "curl wttr.in/Berlin",
    }


_COMPACTION_SUMMARY: Final = "The user planned a Tokyo trip."
_NEXT_TURN: Final = {"type": "message", "role": "user", "content": "And Osaka?"}
_COMPACTED_INPUT: Final = [
    {"type": "message", "role": "user", "content": "Plan a Tokyo trip. " * 200},
    {"type": "message", "role": "assistant", "content": "Day one, Asakusa. " * 200},
    {
        "type": "compaction",
        "id": "cmp_1",
        "encrypted_content": json.dumps({"type": "compaction", "content": _COMPACTION_SUMMARY}),
    },
    _NEXT_TURN,
]
_SUMMARY_INPUT: Final = [{"type": "message", "role": "user", "content": _COMPACTION_SUMMARY}, _NEXT_TURN]


def test_usage_estimate_counts_a_compaction_item_as_its_summary():
    assert _estimate_usage_from_text("gpt-4o-mini", _COMPACTED_INPUT, {}, "Dotonbori.") == _estimate_usage_from_text(
        "gpt-4o-mini", _SUMMARY_INPUT, {}, "Dotonbori."
    )


@pytest.mark.asyncio
async def test_shutdown_drain_waits_for_a_pending_logging_task():
    release: Final = asyncio.Event()
    row: Final = streaming_module.spawn_logging_task(asyncio.get_running_loop(), release.wait(), task_name="row")

    drain_held: Final = await _drain_held_until_released(release)

    assert drain_held
    assert row.done()


@pytest.mark.asyncio
async def test_shutdown_drain_gives_up_on_a_stuck_logging_task_at_its_timeout():
    loop: Final = asyncio.get_running_loop()
    with patch.object(loop, "time", return_value=0.0):
        stuck: Final = streaming_module.spawn_logging_task(loop, asyncio.Event().wait(), task_name="stuck")

        try:
            await streaming_module.drain_logging_tasks(timeout=0)
            assert not stuck.done()
        finally:
            stuck.cancel()
            with suppress(asyncio.CancelledError):
                await stuck


async def _drain_held_until_released(release: asyncio.Event) -> bool:
    drain: Final = asyncio.create_task(streaming_module.drain_logging_tasks(timeout=5))
    await asyncio.sleep(0)
    held: Final = not drain.done()
    release.set()
    await drain
    return held


class _GatedLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.entered: Final = asyncio.Event()
        self.release: Final = asyncio.Event()
        self.logged = False

    async def _log(self) -> None:
        self.entered.set()
        await self.release.wait()
        self.logged = True

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        await self._log()

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        await self._log()


class _UnreferencedWaitLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.parked: Final = asyncio.Event()
        self.waiting_tasks: Final = weakref.WeakSet[asyncio.Task[object]]()

    async def _wait_forever(self) -> None:
        self.waiting_tasks.add(asyncio.current_task())
        self.parked.set()
        await asyncio.get_running_loop().create_future()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        await self._wait_forever()

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        await self._wait_forever()


async def _shutdown_drain_held_for(logger: _GatedLogger) -> bool:
    await asyncio.wait_for(logger.entered.wait(), timeout=5)
    return await _drain_held_until_released(logger.release)


async def _logging_tasks_left_after_garbage_collection(logger: _UnreferencedWaitLogger) -> int:
    await asyncio.wait_for(logger.parked.wait(), timeout=5)
    gc.collect()
    survivors: Final = tuple(logger.waiting_tasks)
    for task in survivors:
        task.cancel()
    await asyncio.gather(*survivors, return_exceptions=True)
    return len(survivors)


async def _stream_to_completion(logger: CustomLogger) -> None:
    iterator: Final = _make_iterator(
        sse_events=_COMPLETE_STREAM_EVENTS, logging_obj=_real_logging_obj(callbacks=(logger,))
    )
    async for _ in iterator:
        pass


_WS_TERMINAL_EVENTS: Final = [
    pytest.param({"type": "response.completed", "response": {}}, id="success"),
    pytest.param(
        {"type": "response.failed", "response": {"error": {"code": "server_error", "message": "boom"}}},
        id="failure",
    ),
]


async def _run_websocket_turn(logger: CustomLogger, terminal_event: dict[str, object]) -> None:
    backend_ws: Final = MagicMock()
    backend_ws.recv = AsyncMock(
        side_effect=[json.dumps(terminal_event), websockets.exceptions.ConnectionClosedOK(None, None)]
    )
    streaming: Final = streaming_module.ResponsesWebSocketStreaming(
        websocket=MagicMock(send_text=AsyncMock()),
        backend_ws=backend_ws,
        logging_obj=_real_logging_obj(
            call_type=CallTypes.aresponses_websocket.value,
            litellm_params={CallTypes.aresponses_websocket.value: True},
            callbacks=(logger,),
            stream=False,
        ),
    )
    await streaming.backend_to_client()


@pytest.mark.asyncio
async def test_shutdown_drain_waits_for_a_completed_streams_success_logging():
    logger: Final = _GatedLogger()
    await _stream_to_completion(logger)

    drain_held: Final = await _shutdown_drain_held_for(logger)

    assert drain_held
    assert logger.logged


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_event", _WS_TERMINAL_EVENTS)
async def test_shutdown_drain_waits_for_a_websocket_turns_logging(terminal_event: dict[str, object]):
    logger: Final = _GatedLogger()
    await _run_websocket_turn(logger, terminal_event)

    drain_held: Final = await _shutdown_drain_held_for(logger)

    assert drain_held
    assert logger.logged


@pytest.mark.asyncio
async def test_completed_streams_success_logging_survives_garbage_collection():
    logger: Final = _UnreferencedWaitLogger()
    await _stream_to_completion(logger)

    assert await _logging_tasks_left_after_garbage_collection(logger) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_event", _WS_TERMINAL_EVENTS)
async def test_websocket_turns_logging_survives_garbage_collection(terminal_event: dict[str, object]):
    logger: Final = _UnreferencedWaitLogger()
    await _run_websocket_turn(logger, terminal_event)

    assert await _logging_tasks_left_after_garbage_collection(logger) == 1


@pytest.mark.parametrize(
    "output",
    [
        [
            {
                "type": "message",
                "id": "msg_seq",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello world", "annotations": []}],
            }
        ],
        [
            {
                "type": "reasoning",
                "id": "rs_seq",
                "summary": [{"type": "summary_text", "text": "thinking about it"}],
            },
            {
                "type": "function_call",
                "id": "fc_seq",
                "call_id": "call_seq",
                "name": "lookup",
                "arguments": '{"id":1}',
            },
        ],
    ],
    ids=["message", "reasoning_and_tool"],
)
def test_synthetic_stream_serializes_every_event_position_from_zero(output: list[dict[str, object]]):
    transformed: Final = ResponsesAPIResponse.model_validate(
        {
            "id": "resp_seq",
            "created_at": 1741476542,
            "status": "completed",
            "model": "claude-sonnet-5-5",
            "object": "response",
            "output": output,
        }
    )

    events: Final = streaming_module.build_synthetic_response_events(
        transformed=transformed,
        logging_obj=None,
        chunk_size=5,
    )

    payloads: Final = tuple(json.loads(event.model_dump_json()) for event in events)
    assert [payload.get("sequence_number") for payload in payloads] == list(range(len(payloads)))


_TOOL_INPUT_EVENTS: Final = (
    ("response.function_call_arguments.delta", "delta"),
    ("response.function_call_arguments.done", "arguments"),
    ("response.mcp_call_arguments.delta", "delta"),
    ("response.mcp_call_arguments.done", "arguments"),
    ("response.mcp_call.arguments.delta", "delta"),
    ("response.mcp_call.arguments.done", "arguments"),
    ("response.custom_tool_call_input.delta", "delta"),
    ("response.custom_tool_call_input.done", "input"),
)
_PROVIDER_STREAM_READERS: Final = (
    pytest.param(OpenAIResponsesAPIConfig, id="openai_and_its_subclasses"),
    pytest.param(BigModelResponsesAPIConfig, id="bigmodel"),
    pytest.param(VolcEngineResponsesAPIConfig, id="volcengine"),
)


def _streamed_event_fields(
    provider_config: type[OpenAIResponsesAPIConfig], event: Mapping[str, object]
) -> Mapping[str, object]:
    iterator: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200),
        model="test-model",
        responses_api_provider_config=provider_config(),
        logging_obj=_FakeLoggingObj(),
        litellm_metadata={},
        request_data={},
        call_type=CallTypes.responses.value,
    )
    streamed: Final = iterator._process_chunk(
        json.dumps({"item_id": "call_1", "output_index": 0, "sequence_number": 1, **event})
    )
    assert streamed is not None
    return json.loads(streamed.model_dump_json(exclude_none=True))


@pytest.mark.parametrize("provider_config", _PROVIDER_STREAM_READERS)
@pytest.mark.parametrize(("event_type", "field"), _TOOL_INPUT_EVENTS)
@pytest.mark.parametrize("value", [42, {"q": "雪"}, [1, "a"], True])
def test_streamed_tool_input_that_is_not_a_string_reaches_the_client_as_its_json_text(
    provider_config: type[OpenAIResponsesAPIConfig], event_type: str, field: str, value: object
):
    fields: Final = _streamed_event_fields(provider_config, {"type": event_type, field: value})

    assert fields["type"] == event_type
    assert isinstance(fields[field], str)
    assert json.loads(fields[field]) == value
    assert "\\u" not in fields[field]


@pytest.mark.parametrize("provider_config", _PROVIDER_STREAM_READERS)
@pytest.mark.parametrize(("event_type", "field"), _TOOL_INPUT_EVENTS)
def test_streamed_tool_input_sent_as_null_reaches_the_client_as_an_empty_string(
    provider_config: type[OpenAIResponsesAPIConfig], event_type: str, field: str
):
    assert _streamed_event_fields(provider_config, {"type": event_type, field: None})[field] == ""


@pytest.mark.parametrize(("event_type", "field"), _TOOL_INPUT_EVENTS)
def test_streamed_tool_input_on_an_event_the_provider_reader_cannot_validate_still_reaches_the_client_as_a_string(
    event_type: str, field: str
):
    fields: Final = _streamed_event_fields(
        OpenAIResponsesAPIConfig, {"type": event_type, field: {"q": 1}, "output_index": "not-an-int"}
    )

    assert json.loads(fields[field]) == {"q": 1}


@pytest.mark.parametrize("provider_config", _PROVIDER_STREAM_READERS)
@pytest.mark.parametrize(("event_type", "field"), _TOOL_INPUT_EVENTS)
def test_streamed_tool_input_that_is_already_a_string_reaches_the_client_unchanged(
    provider_config: type[OpenAIResponsesAPIConfig], event_type: str, field: str
):
    assert _streamed_event_fields(provider_config, {"type": event_type, field: '{"ci'})[field] == '{"ci'


def test_streamed_delta_on_an_event_that_is_not_tool_input_is_left_as_sent():
    fields: Final = _streamed_event_fields(
        OpenAIResponsesAPIConfig, {"type": "response.some_provider_event", "delta": {"q": 1}}
    )

    assert fields["delta"] == {"q": 1}
