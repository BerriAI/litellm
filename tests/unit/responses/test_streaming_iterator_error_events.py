"""
Regression: in-stream error events (type="error", type="response.failed") must
raise instead of being returned as benign chunks, mirroring chat streaming
semantics (_handle_stream_fallback_error). The event's code, type and status go
through litellm.exception_type, so each event raises the same typed exception
the non-streaming path raises for that provider error: non-retriable 4xx
(except 429) raise that typed exception directly, so a context-length event
surfaces as ContextWindowExceededError(400) with no MidStreamFallbackError
wrapping, while 429, 5xx and ContentPolicyViolationError are wrapped in
MidStreamFallbackError so the Router's mid-stream fallback machinery fires and
its content_policy_fallbacks dispatch sees the trigger it matches on.

Status mapping must consider both the OpenAI error `type` (e.g.
"invalid_request_error") and `code` (e.g. "invalid_prompt",
"rate_limit_exceeded") fields — previously only `code` was read, so
type-classified client errors fell through to 500.

Also covers: ErrorEventError.param must accept dict payloads without raising a
Pydantic ValidationError (previously typed as Optional[str]).
"""

import asyncio
import json
import threading
from collections.abc import Mapping
from datetime import datetime
from importlib import import_module
from typing import Final, cast
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest

import litellm
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import _get_provider_request_id
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.proxy.common_utils.openai_error_payload import openai_error_param, relayed_provider_specific_fields
from litellm.responses.streaming_iterator import (
    _ERROR_CODE_HTTP_STATUS,
    BaseResponsesAPIStreamingIterator,
    ResponsesAPIStreamingIterator,
    SyncResponsesAPIStreamingIterator,
    _estimate_usage_safely,
    _status_code_for_error_fields,
)
from litellm.types.utils import StandardLoggingPayload
from litellm.utils import ProviderConfigManager
from litellm.types.llms.openai import (
    ErrorEvent,
    ErrorEventError,
    ResponseAPIUsage,
    ResponsesAPIStreamEvents,
)
from litellm.types.utils import StandardLoggingPayload


def _make_iterator() -> BaseResponsesAPIStreamingIterator:
    mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
    mock_logging_obj.model_call_details = {"litellm_params": {}}
    mock_config = Mock(spec=BaseResponsesAPIConfig)
    mock_response = Mock()
    mock_response.headers = {}
    return BaseResponsesAPIStreamingIterator(
        response=mock_response,
        model="gpt-5",
        responses_api_provider_config=mock_config,
        logging_obj=mock_logging_obj,
        custom_llm_provider="openai",
    )


def _make_error_chunk(error_type: str, code: str, message: str = "err") -> ErrorEvent:
    error_obj = ErrorEventError(type=error_type, code=code, message=message)
    return ErrorEvent(type=ResponsesAPIStreamEvents.ERROR, sequence_number=0, error=error_obj)


@pytest.mark.parametrize("provider", ("openai", "azure", "bedrock"))
@pytest.mark.parametrize("header", ("x-amzn-RequestId", "x-request-id", None))
@pytest.mark.parametrize(
    "code,status", (("server_error", 500), ("rate_limit_exceeded", 429), ("invalid_request_error", 400))
)
def test_stream_error_preserves_provider_request_id(provider: str, header: str | None, code: str, status: int) -> None:
    stream_headers: Final = {"retry-after": "7", "content-type": "text/event-stream"}
    response: Final = httpx.Response(
        200, headers={**stream_headers, header: "provider-request-id"} if header else stream_headers
    )
    logging: Final = LiteLLMLoggingObj(
        model="test-model",
        messages=[],
        stream=True,
        call_type="responses",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="test-call",
        function_id="test-function",
    )
    iterator: Final = BaseResponsesAPIStreamingIterator(
        response=response,
        model="test-model",
        responses_api_provider_config=None,
        logging_obj=logging,
        custom_llm_provider=provider,
    )
    expected_id: Final = "provider-request-id" if header else None
    expected_headers: Final = {header.lower(): "provider-request-id"} if header else {}
    mapped: Final = iterator._map_error_event_exception({"type": code, "code": code, "message": "failure"})
    assert _get_provider_request_id(mapped) == expected_id
    assert dict(getattr(mapped, "litellm_response_headers", None) or {}) == expected_headers
    expected_status: Final = 503 if provider == "bedrock" and status == 500 else status
    with pytest.raises((litellm.BadRequestError, MidStreamFallbackError)) as raised:
        iterator._maybe_raise_for_error_event(_make_error_chunk(code, code, "failure"))
    assert raised.value.status_code == expected_status
    assert _get_provider_request_id(raised.value) == expected_id
    assert response.status_code == 200
    if status in (429, 500):
        assert isinstance(raised.value, MidStreamFallbackError)
        assert dict(raised.value.response.headers) == expected_headers
        assert raised.value.response.status_code == expected_status
        assert str(raised.value.response.request.url) == f"https://{provider}.com/v1/"
        assert raised.value.generated_content == ""
        assert raised.value.is_pre_first_chunk is True


@pytest.mark.parametrize(
    ("chunk", "relayed"),
    [
        (
            ErrorEvent(
                type=ResponsesAPIStreamEvents.ERROR,
                sequence_number=1,
                code="upstream_boom",
                message="upstream broke",
                param="temperature",
            ),
            {"code": "upstream_boom"},
        ),
        (
            ErrorEvent(
                type=ResponsesAPIStreamEvents.ERROR,
                sequence_number=1,
                error=ErrorEventError(
                    type="server_error",
                    code="upstream_boom",
                    message="upstream broke",
                    param="temperature",
                    trace_ref="trace_mid",
                ),
            ),
            {"code": "upstream_boom", "trace_ref": "trace_mid"},
        ),
        (
            SimpleNamespace(
                type="response.failed",
                response=SimpleNamespace(
                    error={
                        "type": "server_error",
                        "code": "upstream_boom",
                        "message": "upstream broke",
                        "param": "temperature",
                        "trace_ref": "trace_mid",
                    }
                ),
            ),
            {"code": "upstream_boom", "trace_ref": "trace_mid"},
        ),
    ],
)
def test_error_event_relays_the_provider_param_and_extra_fields(chunk: object, relayed: dict[str, str]) -> None:
    with pytest.raises(MidStreamFallbackError) as caught:
        _make_iterator()._maybe_raise_for_error_event(chunk)

    mapped: Final = caught.value.original_exception
    assert openai_error_param(mapped) == "temperature"
    assert dict(relayed_provider_specific_fields(mapped) or {}) == relayed


def test_maybe_raise_for_error_event_wraps_unknown_error_in_mid_stream_fallback():
    iterator = _make_iterator()
    chunk = _make_error_chunk("server_error", "internal_error", "something went wrong")
    with pytest.raises(MidStreamFallbackError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == 500
    assert isinstance(exc_info.value.original_exception, litellm.InternalServerError)
    assert exc_info.value.original_exception.status_code == 500


def test_maybe_raise_for_error_event_maps_rate_limit_code_to_429_mid_stream_fallback():
    """429 is retriable: it must be wrapped so the Router can fall back, carrying the mapped RateLimitError."""
    iterator = _make_iterator()
    chunk = _make_error_chunk("tokens", "rate_limit_exceeded", "Too many requests")
    with pytest.raises(MidStreamFallbackError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == 429
    assert exc_info.value.generated_content == ""
    assert exc_info.value.is_pre_first_chunk is True
    assert isinstance(exc_info.value.original_exception, litellm.RateLimitError)
    assert exc_info.value.original_exception.status_code == 429


def test_maybe_raise_for_error_event_maps_invalid_request_type_to_400():
    """Client errors classified via the `type` field must raise BadRequestError directly (no fallback)."""
    iterator = _make_iterator()
    chunk = _make_error_chunk("invalid_request_error", "invalid_prompt", "bad request")
    with pytest.raises(litellm.BadRequestError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == 400
    assert not isinstance(exc_info.value, MidStreamFallbackError)


def test_maybe_raise_for_error_event_maps_context_length_code_to_400():
    """Client errors classified via the `code` field alone must still map to 400."""
    iterator = _make_iterator()
    chunk = Mock()
    chunk.type = "error"
    chunk.error = {"code": "context_length_exceeded", "message": "too long"}
    with pytest.raises(litellm.BadRequestError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == 400
    assert not isinstance(exc_info.value, MidStreamFallbackError)


def test_maybe_raise_for_error_event_raises_context_window_exceeded_directly():
    """A context-length error event maps to ContextWindowExceededError exactly like the non-streaming
    path and, being a non-retriable client error, is raised directly rather than wrapped for mid-stream
    fallback, preserving the direct-SDK 400 contract from issue #15785."""
    iterator = _make_iterator()
    chunk = _make_error_chunk(
        "invalid_request_error",
        "context_length_exceeded",
        "This model's maximum context length is 128000 tokens. However, your messages resulted in 130000 tokens.",
    )
    with pytest.raises(litellm.ContextWindowExceededError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == 400
    assert not isinstance(exc_info.value, MidStreamFallbackError)
    assert "maximum context length" in str(exc_info.value)


CONTENT_POLICY_MESSAGE = "This content was flagged for possible cybersecurity risk. The response was halted mid-stream."


@pytest.mark.parametrize("custom_llm_provider", ["openai", "azure"])
def test_maybe_raise_for_error_event_wraps_content_policy_violation_for_content_policy_fallbacks(
    custom_llm_provider: str,
):
    """Regression: a content_policy_violation error event used to raise a bare APIError, so the Router's
    content_policy_fallbacks never fired. It must map to ContentPolicyViolationError (the same exception the
    non-streaming path raises) and be wrapped so the Router's mid-stream fallback catches it."""
    iterator = _make_iterator()
    iterator.custom_llm_provider = custom_llm_provider
    chunk = _make_error_chunk("invalid_request_error", "content_policy_violation", CONTENT_POLICY_MESSAGE)
    with pytest.raises(MidStreamFallbackError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert isinstance(exc_info.value.original_exception, litellm.ContentPolicyViolationError)
    assert exc_info.value.original_exception.status_code == 400
    assert exc_info.value.status_code == 400
    assert exc_info.value.is_pre_first_chunk is True
    assert CONTENT_POLICY_MESSAGE in str(exc_info.value.original_exception)


def test_maybe_raise_for_response_failed_event_wraps_content_policy_violation():
    iterator = _make_iterator()
    chunk = _make_failed_chunk(
        {"type": "invalid_request_error", "code": "content_policy_violation", "message": CONTENT_POLICY_MESSAGE}
    )
    with pytest.raises(MidStreamFallbackError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert isinstance(exc_info.value.original_exception, litellm.ContentPolicyViolationError)


@pytest.mark.parametrize(
    "error_type,error_code,expected_exception",
    [
        ("invalid_request_error", "content_policy_violation", litellm.ContentPolicyViolationError),
        ("invalid_request_error", "cyber_policy", litellm.ContentPolicyViolationError),
        ("tokens", "rate_limit_exceeded", litellm.RateLimitError),
        ("invalid_request_error", "insufficient_quota", litellm.RateLimitError),
        ("server_error", "internal_error", litellm.InternalServerError),
        ("invalid_request_error", "invalid_prompt", litellm.BadRequestError),
        ("invalid_request_error", "model_not_found", litellm.NotFoundError),
        ("server_error", "vector_store_timeout", litellm.Timeout),
    ],
)
def test_error_event_raises_the_same_typed_exception_as_the_non_streaming_path(
    error_type: str, error_code: str, expected_exception: type[Exception]
):
    iterator = _make_iterator()
    chunk = _make_error_chunk(error_type, error_code, "provider message")
    with pytest.raises((MidStreamFallbackError, expected_exception)) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    raised = exc_info.value
    typed_exception = raised.original_exception if isinstance(raised, MidStreamFallbackError) else raised
    assert type(typed_exception) is expected_exception
    assert "provider message" in str(typed_exception)


def test_maybe_raise_for_error_event_maps_insufficient_quota_to_429():
    """OpenAI returns HTTP 429 for insufficient_quota; it must not map to 400 even though its type
    is invalid_request_error-adjacent, and it must be wrapped for fallback."""
    iterator = _make_iterator()
    chunk = _make_error_chunk("invalid_request_error", "insufficient_quota", "You exceeded your current quota")
    with pytest.raises(MidStreamFallbackError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == 429
    assert isinstance(exc_info.value.original_exception, litellm.RateLimitError)


def test_maybe_raise_for_error_event_passes_through_normal_chunk():
    iterator = _make_iterator()
    chunk = Mock()
    chunk.type = ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA
    iterator._maybe_raise_for_error_event(chunk)  # must not raise


def test_error_event_error_param_accepts_dict():
    error_obj = ErrorEventError(
        type="invalid_request_error",
        code="context_length_exceeded",
        message="too long",
        param={"field": "messages", "index": 0},
    )
    assert isinstance(error_obj.param, dict)


def _make_async_iterator_with_events(events: list) -> ResponsesAPIStreamingIterator:
    sse_payload = b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events)

    async def mock_aiter_bytes():
        yield sse_payload

    mock_response = Mock()
    mock_response.headers = {}
    mock_response.aiter_bytes = mock_aiter_bytes
    mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
    mock_logging_obj.model_call_details = {"litellm_params": {}}
    mock_logging_obj.completion_start_time = None
    mock_config = Mock(spec=BaseResponsesAPIConfig)

    def transform(model, parsed_chunk, logging_obj):
        if parsed_chunk.get("type") == "error":
            return ErrorEvent(
                type=ResponsesAPIStreamEvents.ERROR,
                sequence_number=0,
                error=ErrorEventError(**parsed_chunk["error"]),
            )
        delta_event = Mock()
        delta_event.type = ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA
        delta_event.delta = parsed_chunk.get("delta", "")
        return delta_event

    mock_config.transform_streaming_response.side_effect = transform

    return ResponsesAPIStreamingIterator(
        response=mock_response,
        model="gpt-5",
        responses_api_provider_config=mock_config,
        logging_obj=mock_logging_obj,
        custom_llm_provider="openai",
    )


@pytest.mark.asyncio
async def test_async_iterator_raises_mid_stream_fallback_on_rate_limit_error_event():
    iterator = _make_async_iterator_with_events(
        [
            {
                "type": "error",
                "error": {"type": "tokens", "code": "rate_limit_exceeded", "message": "rate limited"},
            }
        ]
    )

    with pytest.raises(MidStreamFallbackError) as exc_info:
        async for _ in iterator:
            pass
    assert exc_info.value.status_code == 429
    assert exc_info.value.is_pre_first_chunk is True
    assert exc_info.value.generated_content == ""
    assert isinstance(exc_info.value.original_exception, litellm.RateLimitError)
    assert exc_info.value.original_exception.status_code == 429


@pytest.mark.asyncio
async def test_async_iterator_content_policy_violation_after_first_chunk_carries_generated_content():
    """The customer's case: text streams, then the provider halts the stream with a
    content_policy_violation error event. The iterator must surface ContentPolicyViolationError
    inside MidStreamFallbackError, together with the text already streamed."""
    iterator = _make_async_iterator_with_events(
        [
            {"type": "response.output_text.delta", "delta": "partial "},
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": "content_policy_violation",
                    "message": CONTENT_POLICY_MESSAGE,
                },
            },
        ]
    )

    stream = aiter(iterator)
    first_chunk = await anext(stream)
    assert first_chunk is not None

    with pytest.raises(MidStreamFallbackError) as exc_info:
        await anext(stream)
    assert isinstance(exc_info.value.original_exception, litellm.ContentPolicyViolationError)
    assert exc_info.value.is_pre_first_chunk is False
    assert exc_info.value.generated_content == "partial "


@pytest.mark.asyncio
async def test_async_iterator_error_after_first_chunk_carries_generated_content():
    """An error after streamed output must expose the accumulated text so the router's
    fallback can build a continuation input instead of restarting from scratch."""
    iterator = _make_async_iterator_with_events(
        [
            {"type": "response.output_text.delta", "delta": "hello "},
            {"type": "response.output_text.delta", "delta": "world"},
            {
                "type": "error",
                "error": {"type": "server_error", "code": "internal_error", "message": "boom"},
            },
        ]
    )

    stream = aiter(iterator)
    first_chunk = await anext(stream)
    second_chunk = await anext(stream)
    assert first_chunk is not None and second_chunk is not None

    with pytest.raises(MidStreamFallbackError) as exc_info:
        await anext(stream)
    assert exc_info.value.status_code == 500
    assert exc_info.value.is_pre_first_chunk is False
    assert exc_info.value.generated_content == "hello world"


def test_maybe_raise_for_response_failed_event_with_dict_error():
    """response.failed chunks carry a dict error on .response.error; covers dict branch."""
    iterator = _make_iterator()
    mock_response_obj = Mock()
    mock_response_obj.error = {"type": "tokens", "code": "rate_limit_exceeded", "message": "throttled"}
    chunk = Mock()
    chunk.type = "response.failed"
    chunk.response = mock_response_obj
    with pytest.raises(MidStreamFallbackError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == 429


@pytest.mark.parametrize("code", [429, "429"])
def test_response_failed_numeric_code_maps_to_its_http_status(code: int | str):
    iterator = _make_iterator()
    mock_response_obj = Mock()
    mock_response_obj.error = {"code": code, "message": "throttled"}
    chunk = Mock()
    chunk.type = "response.failed"
    chunk.response = mock_response_obj
    with pytest.raises(MidStreamFallbackError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == 429
    assert isinstance(exc_info.value.original_exception, litellm.RateLimitError)


@pytest.mark.parametrize("code", ["cyber_policy", "unrecognized_failure"])
def test_response_failed_keeps_upstream_code_and_uses_content_policy_fallback_for_cyber_policy(code: str):
    iterator = _make_iterator()
    upstream_message = "This content was flagged for possible cybersecurity risk."
    mock_response_obj = Mock()
    mock_response_obj.error = {"code": code, "message": upstream_message}
    chunk = Mock()
    chunk.type = "response.failed"
    chunk.response = mock_response_obj
    with pytest.raises(MidStreamFallbackError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    mapped = exc_info.value.original_exception
    expected = litellm.ContentPolicyViolationError if code == "cyber_policy" else litellm.InternalServerError
    assert isinstance(mapped, expected)
    assert mapped.code == code
    assert mapped.body == {"message": upstream_message, "type": None, "code": code}


def test_maybe_raise_for_error_event_null_error_obj():
    """error chunk with no error field: message and code default; wrapped as 500."""
    iterator = _make_iterator()
    chunk = Mock()
    chunk.type = "error"
    chunk.error = None
    with pytest.raises(MidStreamFallbackError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == 500
    assert "Response API in-stream error" in str(exc_info.value)


def _make_failed_chunk(error: dict, usage: ResponseAPIUsage | dict[str, object] | None = None) -> Mock:
    mock_response_obj = Mock()
    mock_response_obj.error = error
    mock_response_obj.usage = usage
    chunk = Mock()
    chunk.type = "response.failed"
    chunk.response = mock_response_obj
    return chunk


def test_handle_logging_failed_response_maps_rate_limit_to_429():
    """The exception logged to failure handlers must carry the mapped status, not a hardcoded 500."""
    iterator = _make_iterator()
    iterator.completed_response = _make_failed_chunk(
        {"type": "tokens", "code": "rate_limit_exceeded", "message": "throttled"}
    )
    with (
        patch.object(import_module("litellm.responses.streaming_iterator"), "run_async_function") as mock_run_async,
        patch.object(import_module("litellm.responses.streaming_iterator"), "executor"),
    ):
        iterator._handle_logging_failed_response()
    logged_exception = mock_run_async.call_args.kwargs["exception"]
    assert isinstance(logged_exception, litellm.RateLimitError)
    assert logged_exception.status_code == 429
    assert "throttled" in str(logged_exception)


def test_handle_logging_failed_response_maps_type_field_to_400():
    """Status derivation for failed-response logging must also read the error `type` field."""
    iterator = _make_iterator()
    iterator.completed_response = _make_failed_chunk(
        {"type": "invalid_request_error", "code": "invalid_prompt", "message": "bad prompt"}
    )
    with (
        patch.object(import_module("litellm.responses.streaming_iterator"), "run_async_function") as mock_run_async,
        patch.object(import_module("litellm.responses.streaming_iterator"), "executor"),
    ):
        iterator._handle_logging_failed_response()
    logged_exception = mock_run_async.call_args.kwargs["exception"]
    assert isinstance(logged_exception, litellm.BadRequestError)
    assert logged_exception.status_code == 400


def test_handle_logging_failed_response_logs_content_policy_violation():
    """Failure logging must record the same typed exception the stream raises, so logging
    integrations see a content policy violation instead of a generic APIError."""
    iterator = _make_iterator()
    iterator.completed_response = _make_failed_chunk(
        {"type": "invalid_request_error", "code": "content_policy_violation", "message": CONTENT_POLICY_MESSAGE}
    )
    with (
        patch.object(import_module("litellm.responses.streaming_iterator"), "run_async_function") as mock_run_async,
        patch.object(import_module("litellm.responses.streaming_iterator"), "executor"),
    ):
        iterator._handle_logging_failed_response()
    logged_exception = mock_run_async.call_args.kwargs["exception"]
    assert isinstance(logged_exception, litellm.ContentPolicyViolationError)
    assert logged_exception.status_code == 400
    assert CONTENT_POLICY_MESSAGE in str(logged_exception)


def test_handle_logging_failed_response_records_usage_and_cost():
    """Usage on a response.failed event must reach failure spend accounting."""
    iterator = _make_iterator()
    usage = ResponseAPIUsage(input_tokens=10, output_tokens=5, total_tokens=15)
    chunk = _make_failed_chunk(
        {"type": "server_error", "code": "server_error", "message": "boom"},
        usage=usage,
    )
    iterator.completed_response = chunk
    iterator.logging_obj.response_cost_calculator.return_value = 0.0042
    with (
        patch.object(import_module("litellm.responses.streaming_iterator"), "run_async_function"),
        patch.object(import_module("litellm.responses.streaming_iterator"), "executor"),
    ):
        iterator._handle_logging_failed_response()
    (combined_usage, response_cost), _ = iterator.logging_obj.record_partial_usage_for_failure.call_args
    assert isinstance(combined_usage, litellm.Usage)
    assert combined_usage.prompt_tokens == 10
    assert combined_usage.completion_tokens == 5
    assert combined_usage.total_tokens == 15
    assert response_cost == 0.0042
    iterator.logging_obj.response_cost_calculator.assert_called_once_with(result=chunk.response)


class _FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failed: tuple[StandardLoggingPayload, ...] = ()

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.failed = (*self.failed, cast(StandardLoggingPayload, kwargs["standard_logging_object"]))


class _CountingEstimator:
    def __init__(self) -> None:
        self.threads: tuple[int, ...] = ()

    @property
    def calls(self) -> int:
        return len(self.threads)

    def __call__(
        self, model: str, request_input: object, request: Mapping[str, object], generated_text: str
    ) -> ResponseAPIUsage | None:
        self.threads = (*self.threads, threading.get_ident())
        return _estimate_usage_safely(model, request_input, request, generated_text)


async def _first_failure_row(recorder: _FailureRecorder) -> StandardLoggingPayload:
    for _ in range(200):
        if recorder.failed:
            return recorder.failed[0]
        await asyncio.sleep(0.01)
    pytest.fail("the failed stream logged no failure row")


_FAILED_STREAM_TEXT: Final = "The answer was cut off before"


async def _failed_stream_row(
    usage: Mapping[str, object], estimator: _CountingEstimator, *, bridged_to_chat: bool
) -> StandardLoggingPayload:
    recorder: Final = _FailureRecorder()
    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-5.6",
        messages=[],
        stream=True,
        call_type="aresponses",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="responses-failed-null-output",
        function_id="responses-failed-null-output",
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6", optional_params={}, litellm_params=get_litellm_params(custom_llm_provider="openai")
    )
    if bridged_to_chat:
        logging_obj.record_responses_stream_bridged_to_chat()
    delta: Final = {
        "type": "response.output_text.delta",
        "sequence_number": 1,
        "item_id": "msg_failed_null_output",
        "output_index": 0,
        "content_index": 0,
        "delta": _FAILED_STREAM_TEXT,
    }
    failed: Final = {
        "type": "response.failed",
        "sequence_number": 2,
        "response": {
            "id": "resp_failed_null_output",
            "object": "response",
            "created_at": 1790000000,
            "status": "failed",
            "model": "gpt-5.6",
            "output": [],
            "error": {"code": "server_error", "message": "boom"},
            "usage": usage,
        },
    }
    iterator: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(f"data: {json.dumps(event)}\n\n" for event in (delta, failed)).encode(),
        ),
        model="gpt-5.6",
        responses_api_provider_config=ProviderConfigManager.get_provider_responses_api_config(
            provider="openai", model="gpt-5.6"
        ),
        logging_obj=logging_obj,
        custom_llm_provider="openai",
        usage_estimator=estimator,
    )

    with pytest.raises(MidStreamFallbackError):
        async for _event in iterator:
            pass

    return await _first_failure_row(recorder)


def _assert_row_bills(row: StandardLoggingPayload, billed_tokens: tuple[int, int, int]) -> None:
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == billed_tokens
    prompt_cost, completion_cost = litellm.cost_per_token(
        model="gpt-5.6",
        prompt_tokens=billed_tokens[0],
        completion_tokens=billed_tokens[1],
        custom_llm_provider="openai",
    )
    assert row["response_cost"] == pytest.approx(prompt_cost + completion_cost)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage, billed_tokens",
    [
        pytest.param({"input_tokens": 15, "output_tokens": None, "total_tokens": None}, (15, 0, 15), id="null_output"),
        pytest.param(
            {"input_tokens": 15, "output_tokens": None, "total_tokens": 20}, (15, 5, 20), id="null_output_with_total"
        ),
        pytest.param({"input_tokens": 15, "output_tokens": 0, "total_tokens": None}, (15, 0, 15), id="zero_output"),
        pytest.param(
            {"input_tokens": 15, "output_tokens": 0, "total_tokens": 15}, (15, 0, 15), id="zero_output_with_total"
        ),
    ],
)
async def test_failed_stream_bills_its_reported_counts_and_never_estimates_a_missing_one(
    usage: Mapping[str, object], billed_tokens: tuple[int, int, int]
) -> None:
    estimator: Final = _CountingEstimator()

    row: Final = await _failed_stream_row(usage, estimator, bridged_to_chat=False)

    assert estimator.calls == 0
    _assert_row_bills(row, billed_tokens)


@pytest.mark.asyncio
async def test_failed_stream_bridged_to_chat_fills_a_missing_count_from_its_streamed_output_off_the_event_loop() -> (
    None
):
    streamed_output: Final = litellm.token_counter(model="gpt-5.6", text=_FAILED_STREAM_TEXT, count_response_tokens=True)
    estimator: Final = _CountingEstimator()

    row: Final = await _failed_stream_row(
        {"input_tokens": 15, "output_tokens": None, "total_tokens": None}, estimator, bridged_to_chat=True
    )

    assert streamed_output > 0
    _assert_row_bills(row, (15, streamed_output, 15 + streamed_output))
    assert estimator.calls == 1
    assert threading.get_ident() not in estimator.threads


@pytest.mark.asyncio
async def test_failed_stream_bridged_to_chat_still_fills_a_missing_count_from_the_reported_total_first() -> None:
    estimator: Final = _CountingEstimator()

    row: Final = await _failed_stream_row(
        {"input_tokens": 15, "output_tokens": None, "total_tokens": 20}, estimator, bridged_to_chat=True
    )

    assert estimator.calls == 0
    _assert_row_bills(row, (15, 5, 20))


class _FailureRowCapture(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.rows: tuple[StandardLoggingPayload, ...] = ()

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        row: Final = kwargs.get("standard_logging_object")
        assert isinstance(row, dict)
        self.rows = (*self.rows, cast(StandardLoggingPayload, row))


def test_a_failed_response_without_usage_logs_a_failure_row_that_bills_nothing():
    capture: Final = _FailureRowCapture()
    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-5",
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
        call_type="aresponses",
        start_time=datetime.now(),
        litellm_call_id="failed-without-usage",
        function_id="failed-without-usage",
        dynamic_async_failure_callbacks=[capture],
    )
    logging_obj.update_environment_variables(
        model="gpt-5", user="", optional_params={}, litellm_params={"metadata": {}}, custom_llm_provider="openai"
    )
    iterator: Final = BaseResponsesAPIStreamingIterator(
        response=Mock(headers={}),
        model="gpt-5",
        responses_api_provider_config=Mock(spec=BaseResponsesAPIConfig),
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )
    iterator.completed_response = _make_failed_chunk(
        {"type": "server_error", "code": "server_error", "message": "boom"}
    )
    with patch.object(import_module("litellm.responses.streaming_iterator"), "executor"):
        iterator._handle_logging_failed_response()

    (row,) = capture.rows
    assert row["status"] == "failure"
    assert (row["prompt_tokens"], row["completion_tokens"], row["response_cost"]) == (0, 0, 0)
    assert "boom" in (row["error_str"] or "")


def test_sync_iterator_raises_mid_stream_fallback_on_rate_limit_error_event():
    """SyncResponsesAPIStreamingIterator must wrap retriable error events for fallback."""
    error_payload = {
        "type": "error",
        "error": {"type": "tokens", "code": "rate_limit_exceeded", "message": "throttled"},
    }
    sse_bytes = f"data: {json.dumps(error_payload)}\n\n".encode()

    mock_response = Mock()
    mock_response.headers = {}
    mock_response.iter_bytes.return_value = iter([sse_bytes])
    mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
    mock_logging_obj.model_call_details = {"litellm_params": {}}
    mock_logging_obj.completion_start_time = None
    mock_config = Mock(spec=BaseResponsesAPIConfig)

    error_obj = ErrorEventError(type="tokens", code="rate_limit_exceeded", message="throttled")
    mock_config.transform_streaming_response.return_value = ErrorEvent(
        type=ResponsesAPIStreamEvents.ERROR, sequence_number=0, error=error_obj
    )

    iterator = SyncResponsesAPIStreamingIterator(
        response=mock_response,
        model="gpt-5",
        responses_api_provider_config=mock_config,
        logging_obj=mock_logging_obj,
        custom_llm_provider="openai",
    )

    with pytest.raises(MidStreamFallbackError) as exc_info:
        for _ in iterator:
            pass
    assert exc_info.value.status_code == 429
    assert isinstance(exc_info.value.original_exception, litellm.RateLimitError)


def test_every_openai_sdk_response_error_code_has_explicit_status_mapping():
    from typing import get_args

    from openai.types.responses.response_error import ResponseError

    sdk_codes = set(get_args(ResponseError.model_fields["code"].annotation))
    unmapped = sdk_codes - set(_ERROR_CODE_HTTP_STATUS)
    assert unmapped == set(), (
        f"OpenAI SDK ResponseError codes missing from _ERROR_CODE_HTTP_STATUS: {sorted(unmapped)}; "
        "classify each new code with an explicit HTTP status instead of letting it default to 500"
    )


@pytest.mark.parametrize(
    "code,expected_status",
    [
        ("server_error", 500),
        ("rate_limit_exceeded", 429),
        ("insufficient_quota", 429),
        ("vector_store_timeout", 504),
        ("invalid_prompt", 400),
        ("invalid_image", 400),
        ("invalid_image_format", 400),
        ("invalid_base64_image", 400),
        ("invalid_image_url", 400),
        ("image_too_large", 400),
        ("image_too_small", 400),
        ("image_parse_error", 400),
        ("image_content_policy_violation", 400),
        ("invalid_image_mode", 400),
        ("image_file_too_large", 400),
        ("unsupported_image_media_type", 400),
        ("empty_image_file", 400),
        ("failed_to_download_image", 400),
        ("image_file_not_found", 400),
        ("totally_unknown_future_code", 500),
        ("429", 429),
        ("503", 503),
        ("200", 500),
    ],
)
def test_status_code_for_documented_response_error_codes(code: str, expected_status: int):
    assert _status_code_for_error_fields(None, code) == expected_status


def test_specific_error_code_wins_over_generic_error_type():
    assert _status_code_for_error_fields("server_error", "invalid_image") == 400


def test_maybe_raise_for_response_failed_event_maps_image_code_to_400():
    iterator = _make_iterator()
    mock_response_obj = Mock()
    mock_response_obj.error = {"code": "image_content_policy_violation", "message": "image rejected"}
    chunk = Mock()
    chunk.type = "response.failed"
    chunk.response = mock_response_obj
    with pytest.raises(litellm.BadRequestError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == 400
    assert not isinstance(exc_info.value, MidStreamFallbackError)


def test_maybe_raise_for_error_event_maps_vector_store_timeout_to_retriable_504():
    iterator = _make_iterator()
    chunk = _make_error_chunk("server_error", "vector_store_timeout", "vector store timed out")
    with pytest.raises(MidStreamFallbackError) as exc_info:
        iterator._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == 504


@pytest.mark.parametrize(
    ("code", "status_code", "exception_type"),
    [
        ("rate_limit_exceeded", 429, litellm.RateLimitError),
        ("server_error", 500, litellm.InternalServerError),
        (429, 429, litellm.RateLimitError),
    ],
)
def test_openai_top_level_error_event_keeps_the_provider_code_and_message(
    code: str | int, status_code: int, exception_type: type[Exception]
):
    chunk = ErrorEvent(
        type=ResponsesAPIStreamEvents.ERROR, sequence_number=3, code=code, message=f"upstream said {code}"
    )
    with pytest.raises(MidStreamFallbackError) as exc_info:
        _make_iterator()._maybe_raise_for_error_event(chunk)
    assert exc_info.value.status_code == status_code
    assert type(exc_info.value.original_exception) is exception_type
    assert f"upstream said {code}" in str(exc_info.value.original_exception)
