"""Regression tests for LIT-4185 — /v1/responses streaming must stamp
completion_start_time on the first chunk so downstream TTFT consumers
(Prometheus, OTEL, SpendLogs completionStartTime) do not fall back to
completion_start_time = end_time."""

import asyncio
import functools
import importlib
import json
import threading
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import suppress
from datetime import datetime
from types import SimpleNamespace
from typing import Final, Optional
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
from fastapi import HTTPException
from pydantic import BaseModel, TypeAdapter
from pydantic_core import PydanticSerializationError

import litellm
from litellm.caching.caching import DualCache
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing, cost_headers
from litellm.proxy.utils import ProxyLogging
from litellm.responses import streaming_iterator as streaming_module
from litellm.responses.streaming_iterator import (
    BaseResponsesAPIStreamingIterator,
    CachedResponsesAPIStreamingIterator,
    MockResponsesAPIStreamingIterator,
    ResponsesAPIStreamingIterator,
    SyncResponsesAPIStreamingIterator,
    UsageEstimator,
    _estimate_usage_from_text,
    _estimate_usage_safely,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import (
    ResponseAPIUsage,
    ResponseCompletedEvent,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
    ResponsesAPIStreamingResponse,
)
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import CallTypes
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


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
    usage_estimator: UsageEstimator | None = None,
) -> ResponsesAPIStreamingIterator:
    async def aiter_bytes():
        for evt in sse_events:
            yield evt
        if trailing_error is not None:
            raise trailing_error

    mock_response = Mock()
    mock_response.headers = {}
    mock_response.aiter_bytes = aiter_bytes

    return ResponsesAPIStreamingIterator(
        response=mock_response,
        model="gpt-4o-mini",
        responses_api_provider_config=config or _mock_config(),
        logging_obj=logging_obj,
        litellm_metadata={},
        custom_llm_provider="openai",
        request_data=request_data,
        usage_estimator=usage_estimator,
    )


def _make_sync_iterator(
    *,
    sse_events: list[bytes],
    logging_obj: LiteLLMLoggingObj,
    trailing_error: Optional[Exception] = None,
) -> SyncResponsesAPIStreamingIterator:
    def iter_bytes():
        for evt in sse_events:
            yield evt
        if trailing_error is not None:
            raise trailing_error

    mock_response = Mock()
    mock_response.headers = {}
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


@pytest.mark.asyncio
@pytest.mark.parametrize("trailing_error", _TRAILING_ERRORS, ids=type)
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


@pytest.mark.parametrize("trailing_error", _TRAILING_ERRORS, ids=type)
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


class _NativeStreamSpendRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.successes: tuple[object, ...] = ()
        self.failures: tuple[Mapping[str, object], ...] = ()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.successes = (*self.successes, kwargs["standard_logging_object"])

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.failures = (*self.failures, kwargs["standard_logging_object"])


@pytest.mark.asyncio
async def test_guardrail_rejected_native_stream_bills_one_failure_row(monkeypatch) -> None:
    recorder: Final = _NativeStreamSpendRecorder()
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    logging_obj: Final = _real_logging_obj()
    logging_obj.update_environment_variables(
        model="gpt-4o-mini",
        user="",
        optional_params={},
        litellm_params={"aresponses": True},
        custom_llm_provider="openai",
    )
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    user: Final = UserAPIKeyAuth(request_route="/v1/responses")
    data: Final = {"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj}
    iterator: Final = _make_iterator(sse_events=_COMPLETE_STREAM_EVENTS, logging_obj=logging_obj)
    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    processor._arm_deferred_stream_dispatch(iterator, "aresponses", user, logging_obj)
    error: Final = HTTPException(status_code=400, detail="blocked by end-of-stream guardrail")

    async def rejected_stream():
        async for event in iterator:
            yield event
        raise error

    with pytest.raises(HTTPException):
        async for _ in proxy_logging.async_post_call_streaming_iterator_hook(rejected_stream(), user, data):
            pass
    completed: Final = iterator.completed_response.response
    expected_cost: Final = logging_obj.response_cost_calculator(result=completed)
    await proxy_logging.post_call_failure_hook(data, error, user, route="aresponses")
    await asyncio.sleep(0)

    assert len(recorder.failures) == 1
    assert recorder.successes == ()
    row: Final = recorder.failures[0]
    assert row["status"] == "failure"
    assert row["prompt_tokens"] == completed.usage.input_tokens
    assert row["completion_tokens"] == completed.usage.output_tokens
    assert row["total_tokens"] == completed.usage.total_tokens
    assert expected_cost is not None and expected_cost > 0
    assert row["response_cost"] == pytest.approx(expected_cost)


_END_OF_STREAM_REJECTION: Final = HTTPException(status_code=400, detail="blocked by end-of-stream guardrail")
_EMPTY_INPUT_TOKENS: Final = litellm.token_counter(model="gpt-4o-mini", messages=[])


def _total_split_by_estimate(total: int, estimated_input: int, estimated_output: int) -> tuple[int, int, int]:
    input_tokens: Final = round(total * estimated_input / (estimated_input + estimated_output))
    return input_tokens, total - input_tokens, total


def _record_native_stream_spend(monkeypatch: pytest.MonkeyPatch) -> _NativeStreamSpendRecorder:
    recorder: Final = _NativeStreamSpendRecorder()
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_failure_callback", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    return recorder


def _native_response(
    usage: Mapping[str, object] | None,
    terminal: str = "response.completed",
    response_fields: Mapping[str, object] | None = None,
    reply: str = "hi",
) -> Mapping[str, object]:
    return {
        "id": "resp_guarded",
        "object": "response",
        "created_at": 1,
        "status": terminal.removeprefix("response."),
        "model": "gpt-4o-mini",
        "output": [
            {
                "id": "msg_guarded",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": reply, "annotations": []}],
            }
        ],
        "usage": usage,
        **(response_fields or {}),
    }


def _native_stream_ending_with_usage(
    usage: Mapping[str, object] | None,
    terminal: str = "response.completed",
    response_fields: Mapping[str, object] | None = None,
    reply: str = "hi",
) -> list[bytes]:
    return [
        _sse_event(
            {
                "type": "response.output_text.delta",
                "item_id": "msg_guarded",
                "output_index": 0,
                "content_index": 0,
                "delta": reply,
            }
        ),
        _sse_event({"type": terminal, "response": _native_response(usage, terminal, response_fields, reply)}),
    ]


async def _serve_behind_end_of_stream_guardrail(
    usage: Mapping[str, object],
    rejection: HTTPException | None,
    served_logging_obj: LiteLLMLoggingObj | None = None,
) -> tuple[tuple[ResponsesAPIStreamingResponse, ...], Exception | None]:
    logging_obj: Final = _responses_logging_obj() if served_logging_obj is None else served_logging_obj
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    user: Final = UserAPIKeyAuth(request_route="/v1/responses")
    data: Final = {"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj}
    iterator: Final = _make_iterator(
        sse_events=_native_stream_ending_with_usage(usage),
        logging_obj=logging_obj,
        config=OpenAIResponsesAPIConfig(),
    )
    ProxyBaseLLMRequestProcessing(data=data)._arm_deferred_stream_dispatch(iterator, "aresponses", user, logging_obj)

    async def guarded_stream() -> AsyncIterator[ResponsesAPIStreamingResponse]:
        async for event in iterator:
            yield event
        if rejection is not None:
            raise rejection

    async def events_then_error() -> AsyncIterator[ResponsesAPIStreamingResponse | Exception]:
        try:
            async for event in proxy_logging.async_post_call_streaming_iterator_hook(guarded_stream(), user, data):
                yield event
        except Exception as error:
            yield error

    outcomes: Final = tuple([outcome async for outcome in events_then_error()])
    served: Final = tuple(outcome for outcome in outcomes if not isinstance(outcome, Exception))
    error: Final = next((outcome for outcome in outcomes if isinstance(outcome, Exception)), None)
    if error is not None and error is rejection:
        await proxy_logging.post_call_failure_hook(data, error, user, route="aresponses")
    return served, error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage, billed_tokens",
    [
        pytest.param(
            {"input_tokens": 12, "output_tokens": None, "total_tokens": None},
            lambda estimated_output: (12, estimated_output, 12 + estimated_output),
            id="null_output_and_total",
        ),
        pytest.param(
            {"input_tokens": 12, "output_tokens": None, "total_tokens": 30},
            lambda estimated_output: (12, 18, 30),
            id="null_output_with_total",
        ),
        pytest.param(
            {"input_tokens": 12, "output_tokens": 6, "total_tokens": None},
            lambda estimated_output: (12, 6, 18),
            id="null_total",
        ),
        pytest.param(
            {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            lambda estimated_output: (12, 6, 18),
            id="chat_shaped",
        ),
        pytest.param(
            {"input_tokens": 12, "output_tokens": "many", "total_tokens": None},
            lambda estimated_output: (12, estimated_output, 12 + estimated_output),
            id="unparseable_output",
        ),
        pytest.param(
            {"input_tokens": 12, "output_tokens": 0, "total_tokens": None},
            lambda estimated_output: (12, 0, 12),
            id="zero_output",
        ),
        pytest.param(
            {"input_tokens": 12, "output_tokens": None, "total_tokens": 5},
            lambda estimated_output: (12, estimated_output, 12 + estimated_output),
            id="null_output_with_total_below_the_input",
        ),
        pytest.param(
            {"input_tokens": None, "output_tokens": None, "total_tokens": 30},
            lambda estimated_output: _total_split_by_estimate(30, _EMPTY_INPUT_TOKENS, estimated_output),
            id="null_counts_with_total",
        ),
        pytest.param(
            {
                "input_tokens": 12,
                "output_tokens": None,
                "total_tokens": None,
                "output_tokens_details": {"reasoning_tokens": 500},
            },
            lambda estimated_output: (12, estimated_output + 500, 12 + estimated_output + 500),
            id="null_output_with_reasoning_tokens",
        ),
    ],
)
async def test_guarded_native_stream_serves_its_usage_as_sent_and_bills_missing_counts_filled(
    monkeypatch: pytest.MonkeyPatch,
    usage: Mapping[str, object],
    billed_tokens: Callable[[int], tuple[int, int, int]],
) -> None:
    recorder: Final = _record_native_stream_spend(monkeypatch)
    expected: Final = billed_tokens(litellm.token_counter(model="gpt-4o-mini", text="hi", count_response_tokens=True))

    unguarded_logging_obj: Final = _real_logging_obj()
    unguarded_logging_obj.update_environment_variables(
        model="gpt-4o-mini",
        user="",
        optional_params={},
        litellm_params={"aresponses": True},
        custom_llm_provider="openai",
    )
    unguarded: Final = _make_iterator(
        sse_events=_native_stream_ending_with_usage(usage),
        logging_obj=unguarded_logging_obj,
        config=OpenAIResponsesAPIConfig(),
    )

    unguarded_served: Final = tuple([event async for event in unguarded])
    await _wait_until(lambda: len(recorder.successes) == 1)
    rejected_served, rejected_error = await _serve_behind_end_of_stream_guardrail(usage, _END_OF_STREAM_REJECTION)
    passed_served, passed_error = await _serve_behind_end_of_stream_guardrail(usage, None)
    await _wait_until(lambda: len(recorder.successes) == 2)

    assert tuple(event.type for event in rejected_served) == ("response.output_text.delta", "response.completed")
    assert all(
        getattr(getattr(served[-1], "response", None), "usage", None) == usage
        for served in (unguarded_served, rejected_served, passed_served)
    )
    assert rejected_error is _END_OF_STREAM_REJECTION
    assert passed_error is None
    assert len(recorder.failures) == 1
    assert len(recorder.successes) == 2
    failure_row: Final = recorder.failures[0]
    assert (failure_row["prompt_tokens"], failure_row["completion_tokens"], failure_row["total_tokens"]) == expected
    for success_row in recorder.successes:
        assert isinstance(success_row, Mapping)
        assert (success_row["prompt_tokens"], success_row["completion_tokens"], success_row["total_tokens"]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage",
    [
        pytest.param({"input_tokens": 12, "output_tokens": 6, "total_tokens": 18, "cost": 0.12345}, id="validated"),
        pytest.param({"input_tokens": 12, "output_tokens": 6, "total_tokens": None, "cost": 0.12345}, id="null_total"),
        pytest.param(
            {"input_tokens": 12, "output_tokens": None, "total_tokens": None, "cost": 0.12345},
            id="null_output_and_total",
        ),
    ],
)
async def test_guardrail_rejected_native_stream_bills_the_reported_cost_its_success_row_bills(
    monkeypatch: pytest.MonkeyPatch, usage: Mapping[str, object]
) -> None:
    recorder: Final = _record_native_stream_spend(monkeypatch)

    rejected: Final = await _serve_behind_end_of_stream_guardrail(usage, _END_OF_STREAM_REJECTION)
    passed: Final = await _serve_behind_end_of_stream_guardrail(usage, None)
    await _wait_until(lambda: len(recorder.successes) == 1)

    assert rejected[1] is _END_OF_STREAM_REJECTION
    assert passed[1] is None
    assert len(recorder.failures) == 1
    success_row: Final = recorder.successes[0]
    assert isinstance(success_row, Mapping)
    assert success_row["response_cost"] == pytest.approx(0.12345)
    assert recorder.failures[0]["response_cost"] == pytest.approx(0.12345)


@pytest.mark.asyncio
async def test_guardrail_rejected_native_stream_reports_the_cost_breakdown_its_passed_stream_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = _record_native_stream_spend(monkeypatch)
    usage: Final = {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18, "cost": 0.12345}
    rejected_logging_obj: Final = _responses_logging_obj()
    passed_logging_obj: Final = _responses_logging_obj()

    rejected: Final = await _serve_behind_end_of_stream_guardrail(usage, _END_OF_STREAM_REJECTION, rejected_logging_obj)
    passed: Final = await _serve_behind_end_of_stream_guardrail(usage, None, passed_logging_obj)

    assert (rejected[1], passed[1]) == (_END_OF_STREAM_REJECTION, None)
    rejected_headers: Final = cost_headers(None, rejected_logging_obj)
    assert float(rejected_headers["x-litellm-response-cost-original"] or 0) > 0
    assert rejected_headers == cost_headers(None, passed_logging_obj)


async def _unguarded_native_stream_row(
    recorder: _NativeStreamSpendRecorder, usage: Mapping[str, object]
) -> Mapping[str, object]:
    logged: Final = len(recorder.successes)
    _ = [
        event
        async for event in _make_iterator(
            sse_events=_native_stream_ending_with_usage(usage),
            logging_obj=_responses_logging_obj(),
            config=OpenAIResponsesAPIConfig(),
        )
    ]
    await _wait_until(lambda: len(recorder.successes) == logged + 1)
    row: Final = recorder.successes[-1]
    assert isinstance(row, Mapping)
    return row


async def _guarded_native_stream_row(
    recorder: _NativeStreamSpendRecorder, usage: Mapping[str, object]
) -> Mapping[str, object]:
    logged: Final = len(recorder.successes)
    _ = await _serve_behind_end_of_stream_guardrail(usage, None)
    await _wait_until(lambda: len(recorder.successes) == logged + 1)
    row: Final = recorder.successes[-1]
    assert isinstance(row, Mapping)
    return row


@pytest.mark.asyncio
@pytest.mark.parametrize("served", ["unguarded", "guarded"])
@pytest.mark.parametrize(
    "usage, billed_tokens",
    [
        pytest.param(
            {"input_tokens": 12, "output_tokens": None, "total_tokens": 18},
            lambda estimated_output: (12, 6),
            id="null_output_with_total",
        ),
        pytest.param(
            {"input_tokens": 12, "output_tokens": 6, "total_tokens": None},
            lambda estimated_output: (12, 6),
            id="null_total",
        ),
        pytest.param(
            {"input_tokens": 12, "output_tokens": None, "total_tokens": None},
            lambda estimated_output: (12, estimated_output),
            id="null_output_and_total",
        ),
    ],
)
async def test_native_stream_missing_a_count_bills_its_reported_cost_with_the_breakdown_of_the_counts_it_bills(
    monkeypatch: pytest.MonkeyPatch,
    served: str,
    usage: Mapping[str, object],
    billed_tokens: Callable[[int], tuple[int, int]],
) -> None:
    recorder: Final = _record_native_stream_spend(monkeypatch)
    input_tokens, output_tokens = billed_tokens(
        litellm.token_counter(model="gpt-4o-mini", text="hi", count_response_tokens=True)
    )
    reported_cost: Final = {"cost": 0.12345}
    counted: Final = await _unguarded_native_stream_row(
        recorder,
        {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            **reported_cost,
        },
    )
    row_of: Final = _unguarded_native_stream_row if served == "unguarded" else _guarded_native_stream_row

    row: Final = await row_of(recorder, {**usage, **reported_cost})

    assert counted["cost_breakdown"]["total_cost"] > 0
    assert (row["response_cost"], row["cost_breakdown"]) == (pytest.approx(0.12345), counted["cost_breakdown"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage",
    [
        pytest.param(
            {
                "input_tokens": 12,
                "output_tokens": 6,
                "total_tokens": 18,
                "cost": 0.12345,
                "input_tokens_details": {"cached_tokens": 8, "cached_tokens_details": "x"},
                "output_tokens_details": "x",
            },
            id="valid_counts",
        ),
        pytest.param(
            {
                "input_tokens": 12,
                "output_tokens": None,
                "total_tokens": None,
                "cost": 0.12345,
                "input_tokens_details": {"cached_tokens": 8, "cached_tokens_details": "x"},
            },
            id="null_output",
        ),
    ],
)
async def test_native_stream_with_a_malformed_usage_detail_bills_its_reported_cost_and_cached_split(
    monkeypatch: pytest.MonkeyPatch, usage: Mapping[str, object]
) -> None:
    recorder: Final = _record_native_stream_spend(monkeypatch)

    rejected: Final = await _serve_behind_end_of_stream_guardrail(usage, _END_OF_STREAM_REJECTION)
    passed: Final = await _serve_behind_end_of_stream_guardrail(usage, None)
    await _wait_until(lambda: len(recorder.successes) == 1)

    assert rejected[1] is _END_OF_STREAM_REJECTION
    assert passed[1] is None
    rows: Final = (*recorder.failures, *recorder.successes)
    assert len(rows) == 2
    for row in rows:
        assert isinstance(row, Mapping)
        assert row["response_cost"] == pytest.approx(0.12345)
        assert row["metadata"]["usage_object"]["prompt_tokens_details"]["cached_tokens"] == 8


class _ThreadRecordingEstimator:
    def __init__(self) -> None:
        self.threads: tuple[int, ...] = ()

    def __call__(
        self, model: str, request_input: object, request: Mapping[str, object], generated_text: str
    ) -> ResponseAPIUsage | None:
        self.threads = (*self.threads, threading.get_ident())
        return _estimate_usage_safely(model, request_input, request, generated_text)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal, usage, estimates, billed_tokens",
    [
        pytest.param(
            "response.completed",
            {"input_tokens": 12, "output_tokens": None, "total_tokens": None},
            1,
            lambda estimated_output: (12, estimated_output, 12 + estimated_output),
            id="null_output",
        ),
        pytest.param(
            "response.completed",
            None,
            1,
            lambda estimated_output: (_EMPTY_INPUT_TOKENS, estimated_output, _EMPTY_INPUT_TOKENS + estimated_output),
            id="no_usage",
        ),
        pytest.param(
            "response.incomplete",
            {"input_tokens": 12, "output_tokens": None, "total_tokens": None},
            1,
            lambda estimated_output: (12, estimated_output, 12 + estimated_output),
            id="incomplete_null_output",
        ),
        pytest.param(
            "response.incomplete",
            None,
            1,
            lambda estimated_output: (_EMPTY_INPUT_TOKENS, estimated_output, _EMPTY_INPUT_TOKENS + estimated_output),
            id="incomplete_no_usage",
        ),
        pytest.param(
            "response.completed",
            {"input_tokens": 12, "output_tokens": None, "total_tokens": 30},
            0,
            lambda estimated_output: (12, 18, 30),
            id="output_derived_from_total",
        ),
        pytest.param(
            "response.completed",
            {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18},
            0,
            lambda estimated_output: (12, 6, 18),
            id="every_count_reported",
        ),
    ],
)
async def test_native_stream_estimates_missing_usage_once_and_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    terminal: str,
    usage: Mapping[str, object] | None,
    estimates: int,
    billed_tokens: Callable[[int], tuple[int, int, int]],
) -> None:
    recorder: Final = _record_native_stream_spend(monkeypatch)
    estimator: Final = _ThreadRecordingEstimator()
    logging_obj: Final = _real_logging_obj()
    logging_obj.update_environment_variables(
        model="gpt-4o-mini",
        user="",
        optional_params={},
        litellm_params={"aresponses": True},
        custom_llm_provider="openai",
    )
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    user: Final = UserAPIKeyAuth(request_route="/v1/responses")
    data: Final = {"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj}
    iterator: Final = _make_iterator(
        sse_events=_native_stream_ending_with_usage(usage, terminal),
        logging_obj=logging_obj,
        config=OpenAIResponsesAPIConfig(),
        usage_estimator=estimator,
    )
    ProxyBaseLLMRequestProcessing(data=data)._arm_deferred_stream_dispatch(iterator, "aresponses", user, logging_obj)

    async def guarded_stream() -> AsyncIterator[ResponsesAPIStreamingResponse]:
        async for event in iterator:
            yield event

    _ = [event async for event in proxy_logging.async_post_call_streaming_iterator_hook(guarded_stream(), user, data)]
    await _wait_until(lambda: len(recorder.successes) == 1)

    assert len(estimator.threads) == estimates
    assert threading.get_ident() not in estimator.threads
    row: Final = recorder.successes[0]
    assert isinstance(row, Mapping)
    estimated_output: Final = litellm.token_counter(model="gpt-4o-mini", text="hi", count_response_tokens=True)
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == billed_tokens(estimated_output)


def _anthropic_messages_logging_obj() -> LiteLLMLoggingObj:
    logging_obj: Final = _real_logging_obj(
        call_type=CallTypes.anthropic_messages.value, litellm_params={"anthropic_messages": True}
    )
    logging_obj.update_environment_variables(
        model="gpt-4o-mini",
        user="",
        optional_params={},
        litellm_params={"anthropic_messages": True},
        custom_llm_provider="openai",
    )
    return logging_obj


_MAX_OUTPUT_TOKENS: Final = {"incomplete_details": {"reason": "max_output_tokens"}}


def _messages_bridge_stream(
    usage: Mapping[str, object], terminal: str, response_fields: Mapping[str, object], *, faked: bool
) -> BaseResponsesAPIStreamingIterator:
    if faked:
        return MockResponsesAPIStreamingIterator(
            response=httpx.Response(200, json=_native_response(usage, terminal, response_fields)),
            model="gpt-4o-mini",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=_anthropic_messages_logging_obj(),
            request_data={"input": "hi"},
            custom_llm_provider="openai",
        )
    return _make_iterator(
        sse_events=_native_stream_ending_with_usage(usage, terminal, response_fields),
        logging_obj=_anthropic_messages_logging_obj(),
        config=OpenAIResponsesAPIConfig(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("faked", [False, True], ids=["streamed", "faked_stream"])
@pytest.mark.parametrize("output_tokens", [None, 6], ids=["null_output", "reported_output"])
@pytest.mark.parametrize(
    ("terminal", "response_fields", "finish_reason"),
    [
        ("response.completed", {}, "stop"),
        ("response.incomplete", _MAX_OUTPUT_TOKENS, "length"),
        ("response.incomplete", {"incomplete_details": {"reason": "content_filter"}}, "content_filter"),
        ("response.incomplete", {**_MAX_OUTPUT_TOKENS, "truncation": "sometimes"}, "length"),
    ],
    ids=["completed", "max_output_tokens", "content_filter", "max_output_tokens_with_an_unknown_truncation"],
)
async def test_messages_bridge_stream_logs_its_reply_and_finish_reason_with_or_without_an_output_count(
    monkeypatch: pytest.MonkeyPatch,
    output_tokens: int | None,
    terminal: str,
    response_fields: Mapping[str, object],
    finish_reason: str,
    faked: bool,
) -> None:
    recorder: Final = _record_native_stream_spend(monkeypatch)
    iterator: Final = _messages_bridge_stream(
        {
            "input_tokens": 12,
            "output_tokens": output_tokens,
            "total_tokens": None if output_tokens is None else 12 + output_tokens,
        },
        terminal,
        response_fields,
        faked=faked,
    )

    served: Final = [event async for event in iterator]
    await _wait_until(lambda: len(recorder.successes) == 1)

    row: Final = recorder.successes[0]
    assert isinstance(row, Mapping)
    estimated_output: Final = litellm.token_counter(model="gpt-4o-mini", text="hi", count_response_tokens=True)
    billed_output: Final = estimated_output if output_tokens is None else output_tokens
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (
        12,
        billed_output,
        12 + billed_output,
    )
    assert [(choice["finish_reason"], choice["message"]["content"]) for choice in row["response"]["choices"]] == [
        (finish_reason, "hi")
    ]
    served_response: Final = getattr(served[-1], "response", None)
    assert isinstance(served_response, ResponsesAPIResponse)
    served_fields: Final = served_response.model_dump(mode="json")
    assert {key: served_fields[key] for key in response_fields} == response_fields


@pytest.mark.asyncio
async def test_stream_whose_terminal_response_cannot_be_validated_still_bills_its_filled_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder: Final = _record_native_stream_spend(monkeypatch)
    iterator: Final = _make_iterator(
        sse_events=_native_stream_ending_with_usage(
            {"input_tokens": 12, "output_tokens": None, "total_tokens": None},
            "response.incomplete",
            {**_MAX_OUTPUT_TOKENS, "created_at": "yesterday"},
        ),
        logging_obj=_anthropic_messages_logging_obj(),
        config=OpenAIResponsesAPIConfig(),
    )

    _ = [event async for event in iterator]
    await _wait_until(lambda: len(recorder.successes) == 1)

    row: Final = recorder.successes[0]
    assert isinstance(row, Mapping)
    estimated_output: Final = litellm.token_counter(model="gpt-4o-mini", text="hi", count_response_tokens=True)
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (
        12,
        estimated_output,
        12 + estimated_output,
    )


_TOOLS_SENT_WITH_NULL_FIELDS: Final = {
    "tools": [
        {
            "type": "function",
            "name": "lookup",
            "parameters": {"type": "object", "properties": {}},
            "strict": True,
            "description": None,
            "output_schema": None,
        },
        {
            "type": "mcp",
            "server_label": "docs",
            "server_url": "https://mcp.example.com/mcp",
            "require_approval": "never",
            "allowed_tools": None,
            "headers": None,
            "server_description": None,
        },
    ]
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage, billed_tokens",
    [
        pytest.param(
            {"input_tokens": None, "output_tokens": 6, "total_tokens": None},
            lambda estimated_output: (_EMPTY_INPUT_TOKENS, 6, _EMPTY_INPUT_TOKENS + 6),
            id="null_input",
        ),
        pytest.param(
            {"input_tokens": 12, "output_tokens": None, "total_tokens": None},
            lambda estimated_output: (12, estimated_output, 12 + estimated_output),
            id="null_output",
        ),
    ],
)
async def test_null_count_stream_serves_every_terminal_field_as_sent_and_bills_its_filled_counts(
    monkeypatch: pytest.MonkeyPatch,
    usage: Mapping[str, object],
    billed_tokens: Callable[[int], tuple[int, int, int]],
) -> None:
    recorder: Final = _record_native_stream_spend(monkeypatch)
    iterator: Final = _make_iterator(
        sse_events=_native_stream_ending_with_usage(usage, response_fields=_TOOLS_SENT_WITH_NULL_FIELDS),
        logging_obj=_responses_logging_obj(),
        config=OpenAIResponsesAPIConfig(),
    )

    served: Final = [event async for event in iterator]
    await _wait_until(lambda: len(recorder.successes) == 1)

    on_the_wire: Final = json.loads(served[-1].model_dump_json(exclude_none=True, exclude_unset=True))["response"]
    sent: Final = _native_response(usage, response_fields=_TOOLS_SENT_WITH_NULL_FIELDS)
    assert on_the_wire == {**sent, "id": on_the_wire["id"]}
    row: Final = recorder.successes[0]
    assert isinstance(row, Mapping)
    estimated_output: Final = litellm.token_counter(model="gpt-4o-mini", text="hi", count_response_tokens=True)
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == billed_tokens(estimated_output)


def _responses_logging_obj() -> LiteLLMLoggingObj:
    logging_obj: Final = _real_logging_obj()
    logging_obj.update_environment_variables(
        model="gpt-4o-mini",
        user="",
        optional_params={},
        litellm_params={"aresponses": True},
        custom_llm_provider="openai",
    )
    return logging_obj


@pytest.mark.asyncio
@pytest.mark.parametrize("iterated", ["async", "sync"])
async def test_faked_stream_without_an_output_count_bills_what_a_real_stream_of_the_same_reply_bills(
    monkeypatch: pytest.MonkeyPatch, iterated: str
) -> None:
    reply: Final = "The capital of France is Paris."
    usage: Final = {"input_tokens": 12, "output_tokens": None, "total_tokens": None}
    recorder: Final = _record_native_stream_spend(monkeypatch)
    _ = [
        event
        async for event in _make_iterator(
            sse_events=_native_stream_ending_with_usage(usage, reply=reply),
            logging_obj=_responses_logging_obj(),
            config=OpenAIResponsesAPIConfig(),
        )
    ]
    await _wait_until(lambda: len(recorder.successes) == 1)
    faked_stream: Final = MockResponsesAPIStreamingIterator(
        response=httpx.Response(200, json=_native_response(usage, reply=reply)),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_responses_logging_obj(),
        custom_llm_provider="openai",
    )

    if iterated == "sync":
        tuple(faked_stream)
    else:
        [event async for event in faked_stream]

    await _wait_until(lambda: len(recorder.successes) == 2)
    real_row, faked_row = recorder.successes
    assert isinstance(real_row, Mapping) and isinstance(faked_row, Mapping)
    estimated_output: Final = litellm.token_counter(model="gpt-4o-mini", text=reply, count_response_tokens=True)
    assert [
        (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"], row["response_cost"])
        for row in (real_row, faked_row)
    ] == [(12, estimated_output, 12 + estimated_output, real_row["response_cost"])] * 2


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
    *, call_type: str = "aresponses", litellm_params: dict[str, object] | None = None
) -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type=call_type,
        start_time=datetime.now(),
        litellm_call_id="lit-8678-test",
        function_id="lit-8678-test",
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
    logging_obj.model_call_details = {"litellm_params": {}, "llm_api_duration_ms": 200.0}
    logging_obj.caching_details = None

    class _CompletedEvent:
        def __init__(self) -> None:
            self._hidden_params: dict = {}

    iterator = _make_iterator(sse_events=[], logging_obj=logging_obj)
    iterator.completed_response = _CompletedEvent()
    iterator.start_time = datetime(2025, 1, 1, 0, 0, 0)

    iterator._run_post_success_hooks(datetime(2025, 1, 1, 0, 0, 10))

    assert iterator.completed_response._hidden_params["_response_ms"] == 10000.0
    assert "litellm_overhead_time_ms" not in iterator.completed_response._hidden_params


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


def test_stamp_responses_usage_cost_stamps_computed_cost():
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost

    response = _responses_api_response_with_usage()
    logging_obj = Mock(spec=LiteLLMLoggingObj)
    logging_obj.response_cost_calculator.return_value = 0.000704

    stamp_responses_usage_cost(response, logging_obj)

    assert getattr(response.usage, "cost", None) == pytest.approx(0.000704)
    logging_obj.response_cost_calculator.assert_called_once_with(result=response)


def test_stamp_responses_usage_cost_keeps_provider_reported_cost():
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost

    response = _responses_api_response_with_usage()
    setattr(response.usage, "cost", 0.5)
    logging_obj = Mock(spec=LiteLLMLoggingObj)

    stamp_responses_usage_cost(response, logging_obj)

    assert getattr(response.usage, "cost", None) == pytest.approx(0.5)
    logging_obj.response_cost_calculator.assert_not_called()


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

    stamp_responses_usage_cost(response, logging_obj)

    assert isinstance(response.usage, ResponseAPIUsage)
    assert response.usage.cost == pytest.approx(3e-05)
    assert response.usage.output_tokens_details.reasoning_tokens == 117
    logging_obj.response_cost_calculator.assert_not_called()


def test_a_real_round_on_the_logging_object_a_cached_round_used_is_priced_at_the_provider_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost

    model: Final = "responses-round-after-a-cached-round"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
    )
    logging_obj: Final = LiteLLMLoggingObj(
        model=model,
        messages=[],
        stream=True,
        call_type="responses",
        start_time=1.0,
        litellm_call_id="mcp-rounds",
        function_id="test",
    )
    logging_obj.optional_params = {}
    logging_obj.litellm_params = {}
    logging_obj.model_call_details["custom_llm_provider"] = "openai"
    cached_round: Final = _responses_api_response_with_usage().model_copy(update={"model": model})
    CachedResponsesAPIStreamingIterator(response=cached_round, logging_obj=logging_obj)
    real_round: Final = _responses_api_response_with_usage().model_copy(update={"model": model, "id": "resp_round_2"})

    stamp_responses_usage_cost(real_round, logging_obj)

    assert getattr(real_round.usage, "cost", None) == pytest.approx(20 * 1e-6 + 60 * 2e-6)


def test_stamp_responses_usage_cost_computes_cost_for_dict_usage_without_cost():
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost
    response = _unvalidated_response_with_dict_usage({"input_tokens": 29, "output_tokens": 120, "total_tokens": 149})
    logging_obj = Mock(spec=LiteLLMLoggingObj)
    logging_obj.response_cost_calculator.return_value = 0.000704

    stamp_responses_usage_cost(response, logging_obj)

    assert isinstance(response.usage, ResponseAPIUsage)
    assert response.usage.cost == pytest.approx(0.000704)
    logging_obj.response_cost_calculator.assert_called_once_with(result=response)


def test_stamp_responses_usage_cost_survives_calculator_failure():
    from litellm.responses.streaming_iterator import stamp_responses_usage_cost

    response = _responses_api_response_with_usage()
    logging_obj = Mock(spec=LiteLLMLoggingObj)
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


def _headers_config(*, transform_hidden_params: Optional[dict] = None) -> Mock:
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

    assert json.loads(events[-1].model_dump_json())["response"]["output"][0]["arguments"] == arguments


class _ResponseUsageRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.usages: tuple[object, ...] = ()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.usages = (*self.usages, getattr(response_obj, "usage", None))


@pytest.mark.asyncio
async def test_a_streamed_reply_without_output_reaches_callbacks_with_chat_shaped_usage(monkeypatch):
    recorder: Final = _ResponseUsageRecorder()
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [])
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
            logging_obj=_responses_logging_obj(),
            config=OpenAIResponsesAPIConfig(),
        )
    ]
    await _wait_until(lambda: len(recorder.usages) == 1)

    usage: Final = recorder.usages[0]
    assert isinstance(usage, Mapping)
    assert (usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("total_tokens")) == (11, 17, 28)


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
    completed_response: Final = terminal_event.response
    assert yielded[-1].response.usage == completed_response.usage
    assert isinstance(completed_response, ResponsesAPIResponse)
    usage: Final = completed_response.usage
    assert usage is not None
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0
    assert usage.cost == pytest.approx(0.000704)
    logging_obj.response_cost_calculator.assert_any_call(result=completed_response)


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
        part_payload={"type": "reasoning_text", "reasoning": "because"},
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
    assert reasoning_event.part.reasoning == "because"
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

_REASONING_ITEM_ID: Final = "rs_affinity"
_STREAMED_REASONING_ITEM: Final = {
    "id": _REASONING_ITEM_ID,
    "type": "reasoning",
    "summary": [{"type": "summary_text", "text": "thinking"}],
    "encrypted_content": "ciphertext",
}
_STREAMED_MESSAGE_ITEM: Final = {
    "id": "msg_affinity",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
}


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


_ITEM_RECORD: Final = TypeAdapter(dict[str, object])


def _item_record(item: object) -> dict[str, object]:
    return _ITEM_RECORD.validate_python(item.model_dump(exclude_none=True) if isinstance(item, BaseModel) else item)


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
        for tool_call in (chunk.choices[0].delta.tool_calls or ())  # comprehension-ok: flattening each chunk's tool calls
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
