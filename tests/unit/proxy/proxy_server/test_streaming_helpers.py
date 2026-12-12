"""Behavior pins for the proxy_server streaming helpers.

Pins covered:
- ``data_generator``
- ``async_assistants_data_generator``
- ``_get_client_requested_model_for_streaming``
- ``_restamp_streaming_chunk_model``
- ``_serialize_streaming_chunk``
- ``_apply_streaming_chunk_hooks``
- ``_format_streaming_sse_chunk``
- ``async_data_generator``
- ``select_data_generator``
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import logging
import threading
import weakref
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from openai import APIError as OpenAIAPIError
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from prometheus_client import REGISTRY
from prometheus_client.registry import Collector
from pydantic import BaseModel, TypeAdapter, model_serializer

import litellm
import litellm.proxy.proxy_server as ps
from litellm import Router
from litellm.caching.caching import Cache, DualCache
from litellm.constants import (
    LITELLM_LOGGING_PROXY_REFUSED_STREAM,
    LITELLM_MODEL_PREFIX_HIDDEN_PARAM,
    RETURN_RAW_MODEL_NAME_METADATA_KEY,
)
from litellm.exceptions import BlockedPiiEntityError, ModifyResponseException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.otel import OpenTelemetryV2Config, Server
from litellm.integrations.otel.logger import OpenTelemetryV2
from litellm.integrations.otel.model.metadata import LLMCallEvent
from litellm.integrations.otel.plumbing import providers
from litellm.integrations.prometheus import PrometheusLogger
from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.proxy._types import (
    Litellm_EntityType,
    ProxyException,
    SpendLogsPayload,
    StreamingCallbackError,
    UserAPIKeyAuth,
)
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing, create_response
from litellm.proxy.common_utils.responses_stream_errors import ResponsesStreamErrorState
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.proxy_server import (
    _apply_streaming_chunk_hooks,
    _format_fallback_metadata_sse_event,
    _format_responses_sse_chunk,
    _format_streaming_sse_chunk,
    _get_client_requested_model_for_streaming,
    _get_streaming_fallback_metadata,
    _is_positive_int_like,
    _restamp_streaming_chunk_model,
    _serialize_streaming_chunk,
    async_assistants_data_generator,
    async_data_generator,
    data_generator,
    select_data_generator,
)
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.router_strategy.least_busy import LeastBusyLoggingHandler
from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks
from litellm.types.integrations.slack_alerting import AlertType, SlackAlertingCacheKeys
from litellm.types.llms.openai import (
    ErrorEvent,
    OutputTextDeltaEvent,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
)
from litellm.types.proxy.litellm_pre_call_utils import RedactedDict
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    Delta,
    Function,
    ModelResponse,
    ModelResponseStream,
    StandardLoggingPayload,
    StreamingChoices,
    TextChoices,
    TextCompletionResponse,
    Usage,
)
from tests._support.clock_loops import AutojumpClockLoop

from .conftest import normalize, route_entry_points_to_stubs


def _user_auth() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-test-key", user_id="u")


def _simple_chunk(model: str = "gpt-4", content: str = "hi") -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-test",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content=content, role="assistant"),
            )
        ],
        created=0,
        model=model,
        object="chat.completion.chunk",
    )


def _sse_text(frame: str | bytes) -> str:
    return frame.decode() if isinstance(frame, bytes) else frame


async def _async_iter(items):
    for it in items:
        yield it


async def _async_iter_raises(exc: Exception):
    # yield once then raise — exercises the mid-stream failure branch
    yield _simple_chunk(content="partial")
    raise exc


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_type", ["response.completed", "response.failed", "response.incomplete", "error"])
async def test_responses_stream_dispatches_named_events_without_a_chat_done_sentinel(terminal_type: str) -> None:
    response: Final = ResponsesAPIResponse(id="resp_framing", created_at=1, model="local-model", output=[])
    created: Final = ResponseCreatedEvent.model_validate(
        {"type": "response.created", "sequence_number": 0, "response": response}
    )
    delta: Final = OutputTextDeltaEvent.model_validate(
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_framing",
            "output_index": 0,
            "content_index": 0,
            "delta": "hello",
        }
    )
    terminal_models: Final = {
        "response.completed": ResponseCompletedEvent,
        "response.failed": ResponseFailedEvent,
        "response.incomplete": ResponseIncompleteEvent,
        "error": ErrorEvent,
    }
    terminal: Final = terminal_models[terminal_type].model_validate(
        {"type": terminal_type, "sequence_number": 2, "response": response}
    )

    async def upstream() -> AsyncIterator[BaseModel]:
        for event in (created, delta, terminal):
            yield event

    frames: Final = tuple(
        [
            frame.decode() if isinstance(frame, bytes) else frame
            async for frame in select_data_generator(
                response=upstream(), user_api_key_dict=_user_auth(), request_data={}, responses_stream_errors=True
            )
        ]
    )
    assert len(frames) == 3
    for frame, event_type in zip(
        frames, ("response.created", "response.output_text.delta", terminal_type), strict=True
    ):
        assert frame.startswith(f"event: {event_type}\n")
        payload: Final = json.loads(
            next(line.removeprefix("data: ") for line in frame.splitlines() if line.startswith("data: "))
        )
        assert payload["type"] == event_type
    assert json.loads(frames[1].split("data: ", 1)[1])["delta"] == "hello"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "as_chunk",
    [lambda event: event, lambda event: event.model_dump()],
    ids=["model", "dict"],
)
async def test_responses_stream_sends_no_failure_event_after_an_upstream_error_event(
    as_chunk: Callable[[ErrorEvent], BaseModel | Mapping[str, object]],
) -> None:
    response: Final = ResponsesAPIResponse(id="resp_error_then_raise", created_at=1, model="local-model", output=[])
    created: Final = ResponseCreatedEvent.model_validate(
        {"type": "response.created", "sequence_number": 0, "response": response}
    )
    error_event: Final = ErrorEvent.model_validate(
        {"type": "error", "sequence_number": 1, "code": "server_error", "message": "upstream failed", "param": None}
    )

    async def upstream() -> AsyncIterator[BaseModel | Mapping[str, object]]:
        yield created
        yield as_chunk(error_event)
        raise litellm.APIError(status_code=500, message="Stream close failed", llm_provider="openai", model="local-model")

    frames: Final = tuple(
        [
            frame.decode() if isinstance(frame, bytes) else frame
            async for frame in select_data_generator(
                response=upstream(), user_api_key_dict=_user_auth(), request_data={}, responses_stream_errors=True
            )
        ]
    )

    assert tuple(frame.split("\n", 1)[0] for frame in frames) == ("event: response.created", "event: error")
    assert json.loads(frames[-1].split("data: ", 1)[1])["message"] == "upstream failed"


async def _responses_frames(chunks: Iterable[object]) -> tuple[str, ...]:
    async def upstream() -> AsyncIterator[object]:
        for chunk in chunks:
            yield chunk

    return tuple(
        [
            frame.decode() if isinstance(frame, bytes) else frame
            async for frame in select_data_generator(
                response=upstream(), user_api_key_dict=_user_auth(), request_data={}, responses_stream_errors=True
            )
        ]
    )


_DUMPED_DELTA: Final = OutputTextDeltaEvent(
    type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
    item_id="msg_1",
    output_index=0,
    content_index=0,
    delta="hi",
    sequence_number=3,
)


@pytest.mark.asyncio
async def test_responses_stream_sends_a_hook_chunk_dumped_from_an_event_as_that_named_event() -> None:
    frames: Final = await _responses_frames((_DUMPED_DELTA.model_dump(),))

    assert len(frames) == 1
    event_line, data_line = frames[0].strip().split("\n")
    assert event_line == "event: response.output_text.delta"
    assert json.loads(data_line.removeprefix("data: ")) == json.loads(_DUMPED_DELTA.model_dump_json())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunk",
    [{"type": 5}, {"type": "response.completed", "response": "hook-text"}],
    ids=["non_string_type", "string_response"],
)
async def test_responses_stream_sends_a_hook_chunk_its_event_model_cannot_read_as_a_data_frame(
    chunk: Mapping[str, object],
) -> None:
    frames: Final = await _responses_frames((chunk,))

    assert frames == (f"data: {json.dumps(chunk)}\n\n",)


class _TypeDroppedOnTheWire(BaseModel, frozen=True):
    type: str = "response.completed"
    sequence_number: int = 3

    @model_serializer
    def _without_type(self) -> Mapping[str, int]:
        return {"sequence_number": self.sequence_number}


@pytest.mark.asyncio
async def test_responses_stream_names_a_model_chunk_from_the_json_it_sends() -> None:
    frames: Final = await _responses_frames((_TypeDroppedOnTheWire(),))

    assert len(frames) == 1
    assert frames[0].startswith("data: ")
    assert json.loads(frames[0].removeprefix("data: ")) == {"sequence_number": 3}


class _MaskedReprString(str):
    def __repr__(self) -> str:
        return "'***'"


class _MaskedReprModel(BaseModel, frozen=True):
    token: str

    def __repr__(self) -> str:
        return "_MaskedReprModel(token=[secure])"


class _MaskedCount(int):
    def __repr__(self) -> str:
        return "_MaskedCount([secure])"


class _RigColor(Enum):
    RED = "red"


def _self_referencing_chunk() -> Mapping[str, object]:
    chunk: Final[dict[str, object]] = {"type": "response.output_text.delta"}
    chunk["self"] = chunk  # mutable-ok: a self-reference needs the dict to exist before it can hold itself
    return chunk


def _chunk_holding_itself_twice() -> Mapping[str, object]:
    chunk: Final[dict[str, object]] = {"type": "response.output_text.delta"}
    chunk.update(left=chunk, right=chunk)  # mutable-ok: a self-reference needs the dict to exist before it can hold itself
    return chunk


_REDACTED_HEADERS: Final = RedactedDict({"authorization": "Bearer hook-canary"})


@pytest.mark.parametrize(
    "chunk",
    [
        {"type": _MaskedReprString("hook-canary"), "delta": "hi"},
        {"type": "response.output_text.delta", "headers": _REDACTED_HEADERS},
        RedactedDict({"type": "response.output_text.delta", "authorization": "Bearer hook-canary"}),
        MappingProxyType({"type": "response.output_text.delta"}),
        {"type": "response.output_text.delta", "item": _MaskedReprModel(token="hook-canary")},
        {"type": "response.output_text.delta", "count": _MaskedCount(7)},
        {"type": "response.output_text.delta", "color": _RigColor.RED},
        {"type": "response.output_text.delta", ("a", "b"): 1},
        {"type": "response.output_text.delta", "score": float("nan")},
        _self_referencing_chunk(),
        _chunk_holding_itself_twice(),
    ],
    ids=[
        "masked_string",
        "redacted_dict_value",
        "redacted_dict_chunk",
        "mapping_proxy_chunk",
        "model_with_own_repr",
        "int_subclass_with_own_repr",
        "enum_without_a_json_value",
        "tuple_key",
        "nan",
        "holds_itself",
        "holds_itself_twice",
    ],
)
def test_responses_sse_chunk_that_json_cannot_show_as_printed_keeps_the_base_frame(chunk: Mapping[object, object]) -> None:
    assert _format_responses_sse_chunk(chunk=chunk) == _format_streaming_sse_chunk(chunk=chunk)


def test_responses_sse_chunk_without_a_type_keeps_the_base_frame() -> None:
    chunk: Final = {"note": "hook output without a type"}

    assert _format_responses_sse_chunk(chunk=chunk) == _format_streaming_sse_chunk(chunk=chunk)


def test_responses_error_event_encodes_its_detail_the_way_the_chat_error_frame_does() -> None:
    error: Final = {
        "message": "blocked",
        "provider_specific_fields": {"guardrail": "rig-guard", "at": datetime(2026, 10, 30, tzinfo=timezone.utc)},
    }

    frame: Final = ResponsesStreamErrorState().format_error(error)

    assert json.loads(frame.split("data: ", 1)[1])["error"] == json.loads(json.dumps(error, default=str))


@pytest.mark.parametrize("status_code", ["abc", 1.5, True, None], ids=["string", "float", "bool", "null"])
def test_responses_hook_error_frame_keeps_its_message_whatever_status_code_it_carries(status_code: object) -> None:
    hook_frame: Final = json.dumps(
        {"error": {"message": "rig status", "type": "guardrail_scan_error", "status_code": status_code}}
    )

    frame: Final = ResponsesStreamErrorState().format_error_message(f"data: {hook_frame}\n\n")

    assert frame.startswith("event: error\n")
    assert json.loads(frame.split("data: ", 1)[1])["message"] == "rig status"


class _StatusCarryingError(Exception):
    def __init__(self, status_code: object) -> None:
        super().__init__("rig status")
        self.status_code: Final = status_code


@pytest.mark.parametrize(
    ("status_code", "code"),
    [
        (429, "rate_limit_exceeded"),
        ("429", "rate_limit_exceeded"),
        (429.0, "rate_limit_exceeded"),
        ("abc", "server_error"),
        (429.5, "server_error"),
    ],
    ids=["int", "decimal_string", "integral_float", "word", "fractional_float"],
)
def test_responses_failure_event_reads_a_numeric_status_code_the_way_base_did(status_code: object, code: str) -> None:
    frame: Final = ResponsesStreamErrorState().format_failure(_StatusCarryingError(status_code))

    assert frame is not None
    failure: Final = ResponseFailedEvent.model_validate_json(frame.split("data: ", 1)[1])
    assert failure.response.error is not None
    assert failure.response.error["code"] == code


def test_responses_failure_event_keeps_the_routers_fallback_outcome_over_the_upstream_message() -> None:
    error: Final = litellm.InternalServerError(
        message="FLASH-ERROR",
        llm_provider="hosted_vllm",
        model="qwen-flash",
        body={"message": "FLASH-ERROR", "code": "500"},
    )
    error.message += "\n\nLiteLLM: model group 'p' failed with the error above. Fallback to q also failed: Q-ERROR"

    frame: Final = ResponsesStreamErrorState().format_failure(error)

    assert frame is not None
    failure: Final = ResponseFailedEvent.model_validate_json(frame.split("data: ", 1)[1])
    assert failure.response.error is not None
    message: Final = failure.response.error["message"]
    assert "FLASH-ERROR" in message
    assert message.endswith("Fallback to q also failed: Q-ERROR")


def test_responses_failure_event_keeps_the_upstream_message_when_no_fallback_was_attempted() -> None:
    error: Final = litellm.InternalServerError(
        message="litellm wrapped FLASH-ERROR",
        llm_provider="hosted_vllm",
        model="qwen-flash",
        body={"message": "FLASH-ERROR", "code": "500"},
    )
    error.message += "\n\nLiteLLM: model group 'p' failed with the error above. No fallback was attempted."

    frame: Final = ResponsesStreamErrorState().format_failure(error)

    assert frame is not None
    failure: Final = ResponseFailedEvent.model_validate_json(frame.split("data: ", 1)[1])
    assert failure.response.error is not None
    assert failure.response.error["message"] == "FLASH-ERROR"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guardrail_error", "error_object"),
    [
        (
            {"message": "response withheld", "type": "guardrail_scan_error", "code": 500},
            {"message": "response withheld", "type": "guardrail_scan_error", "code": 500},
        ),
        ("response withheld", {"message": "response withheld"}),
    ],
)
async def test_a_guardrail_error_string_mid_responses_stream_ends_it_as_a_named_error_event(
    guardrail_error: Mapping[str, object] | str, error_object: Mapping[str, object]
) -> None:
    response: Final = ResponsesAPIResponse(id="resp_hook_error", created_at=1, model="local-model", output=[])
    created: Final = ResponseCreatedEvent.model_validate(
        {"type": "response.created", "sequence_number": 0, "response": response}
    )

    async def upstream() -> AsyncIterator[object]:
        yield created
        yield f"data: {json.dumps({'error': guardrail_error})}\n\n"

    frames: Final = tuple(
        [
            frame.decode() if isinstance(frame, bytes) else frame
            async for frame in select_data_generator(
                response=upstream(), user_api_key_dict=_user_auth(), request_data={}, responses_stream_errors=True
            )
        ]
    )
    event_line, data_line = frames[-1].strip().split("\n")

    assert "data: [DONE]" not in "".join(frames)
    assert event_line == "event: error"
    assert json.loads(data_line.removeprefix("data: ")) == {
        "type": "error",
        "code": "server_error",
        "message": "response withheld",
        "param": None,
        "sequence_number": 1,
        "error": error_object,
    }


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize(
    ("event_type", "event_line"),
    [
        (None, ""),
        ("", ""),
        ("response.delta\ninjected", ""),
        ("response.delta\rinjected", ""),
        ("response.delta\r\ninjected", ""),
        ("response.vendor_delta", "event: response.vendor_delta\n"),
    ],
)
def test_responses_event_names_preserve_payload_without_injecting_sse_lines(
    event_type: str | None, event_line: str, binary: bool
) -> None:
    payload: Final = {"type": event_type, "sequence_number": 0}
    data_line: Final = f"data: {json.dumps(payload)}\n\n"
    frame: Final = data_line.encode("utf-8") if binary else data_line
    expected: Final = (event_line + data_line).encode("utf-8") if binary else event_line + data_line
    state: Final = ResponsesStreamErrorState()
    state.observe_chunk(payload)

    assert state.mark_emitted(frame) == expected


class _FakeStream:
    def __init__(self, chunks, hidden_params=None):
        self._chunks = chunks
        self._hidden_params = hidden_params or {}

    def __aiter__(self):
        return _async_iter(self._chunks)


# ---------------------------------------------------------------------------
# data_generator
# ---------------------------------------------------------------------------


def test_data_generator_yields_sse_lines_for_dict_chunks():
    class DictChunk:
        def __init__(self, payload):
            self._payload = payload

        def dict(self):
            return self._payload

    chunks = [
        DictChunk({"id": "1", "object": "chat.completion.chunk", "model": "gpt-4"}),
        DictChunk({"id": "2", "object": "chat.completion.chunk", "model": "gpt-4"}),
    ]
    out = list(data_generator(chunks))

    assert len(out) == 2
    payloads = [json.loads(line.removeprefix("data: ").rstrip("\n\n")) for line in out]
    assert normalize(payloads[0]) == {
        "id": "<VOLATILE>",
        "object": "chat.completion.chunk",
        "model": "gpt-4",
    }
    assert payloads[1]["model"] == "gpt-4"


def test_data_generator_fallback_when_dict_raises_exception():
    class BadChunk:
        def dict(self):
            raise RuntimeError("cannot serialize")

    # When .dict() raises, the inner json.dumps(chunk) on a non-JSON-serializable
    # instance also raises — the generator does not catch the second failure.
    with pytest.raises((TypeError, RuntimeError)):
        list(data_generator([BadChunk()]))


# ---------------------------------------------------------------------------
# async_assistants_data_generator
# ---------------------------------------------------------------------------


class _FakeAssistantsStream:
    """Mimic the async-context-manager + async-iterable shape of the
    assistants streaming object (e.g. AssistantEventHandler)."""

    def __init__(self, chunks):
        self._chunks = chunks

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def __aiter__(self):
        async def _gen():
            for c in self._chunks:
                yield c

        return _gen()


@pytest.mark.asyncio
async def test_async_assistants_data_generator_yields_sse_and_done(monkeypatch):
    chunk = _simple_chunk(content="hello")

    async def _passthrough_hook(*, user_api_key_dict, response, data, **kwargs):
        return response

    monkeypatch.setattr(
        ps.proxy_logging_obj,
        "async_post_call_streaming_hook",
        _passthrough_hook,
    )

    stream = _FakeAssistantsStream([chunk])
    out = []
    async for line in async_assistants_data_generator(
        response=stream,
        user_api_key_dict=_user_auth(),
        request_data={},
    ):
        out.append(line)

    assert out[-1] == "data: [DONE]\n\n"
    body = json.loads(out[0].removeprefix("data: ").rstrip("\n\n"))
    assert normalize(body) == {
        "id": "<VOLATILE>",
        "created": "<VOLATILE>",
        "model": "gpt-4",
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {"content": "hello", "role": "assistant"},
            }
        ],
    }


@pytest.mark.asyncio
async def test_async_assistants_data_generator_hook_failure_yields_error_chunk(
    monkeypatch,
):
    async def _boom_hook(*args, **kwargs):
        raise RuntimeError("hook exploded")

    async def _noop_failure(*args, **kwargs):
        return None

    monkeypatch.setattr(ps.proxy_logging_obj, "async_post_call_streaming_hook", _boom_hook)
    monkeypatch.setattr(ps.proxy_logging_obj, "post_call_failure_hook", _noop_failure)

    stream = _FakeAssistantsStream([_simple_chunk()])
    out = []
    async for line in async_assistants_data_generator(
        response=stream,
        user_api_key_dict=_user_auth(),
        request_data={},
    ):
        out.append(line)

    assert any("error" in line for line in out)
    assert out[-1].startswith('data: {"error":')


# ---------------------------------------------------------------------------
# _get_client_requested_model_for_streaming
# ---------------------------------------------------------------------------


def test_get_client_requested_model_for_streaming_prefers_client_requested():
    request_data = {
        "_litellm_client_requested_model": "gpt-4",
        "model": "openai/internal-gpt-4",
        "litellm_call_id": "abc",
    }
    result = _get_client_requested_model_for_streaming(request_data)
    assert result == "gpt-4"

    snapshot = {
        "result": result,
        "client_field_preserved": request_data["_litellm_client_requested_model"],
        "model_field_preserved": request_data["model"],
    }
    assert normalize(snapshot) == {
        "result": "gpt-4",
        "client_field_preserved": "gpt-4",
        "model_field_preserved": "openai/internal-gpt-4",
    }


def test_get_client_requested_model_for_streaming_falls_back_to_model_field():
    result = _get_client_requested_model_for_streaming({"model": "claude-sonnet"})
    assert result == "claude-sonnet"


def test_get_client_requested_model_for_streaming_missing_returns_empty_invalid():
    """When neither key is set or values are non-strings, the helper returns ""
    rather than raising — callers depend on this to skip restamping."""
    assert _get_client_requested_model_for_streaming({}) == ""
    assert _get_client_requested_model_for_streaming({"model": 123}) == ""


# ---------------------------------------------------------------------------
# _restamp_streaming_chunk_model
# ---------------------------------------------------------------------------


def test_restamp_streaming_chunk_model_overrides_model_on_basemodel():
    chunk = _simple_chunk(model="openai/internal-x")
    new_chunk, logged = _restamp_streaming_chunk_model(
        chunk=chunk,
        requested_model_from_client="gpt-4",
        request_data={"litellm_call_id": "id-1"},
        model_mismatch_logged=False,
    )
    snapshot = {
        "model": new_chunk.model,
        "logged": logged,
        "same_object": new_chunk is chunk,
        "original_model": chunk.model,
    }
    assert snapshot == {"model": "gpt-4", "logged": True, "same_object": False, "original_model": "openai/internal-x"}


@pytest.mark.parametrize("return_raw_model_name", [False, True])
def test_restamp_streaming_chunk_model_respects_raw_model_name_toggle(return_raw_model_name):
    chunk = _simple_chunk(model="gpt-4o-mini")
    new_chunk, logged = _restamp_streaming_chunk_model(
        chunk=chunk,
        requested_model_from_client="auto_router/complexity_router",
        request_data={"metadata": {RETURN_RAW_MODEL_NAME_METADATA_KEY: return_raw_model_name}},
        model_mismatch_logged=False,
    )

    expected_model = "gpt-4o-mini" if return_raw_model_name else "auto_router/complexity_router"
    assert new_chunk.model == expected_model
    assert logged is (not return_raw_model_name)


@pytest.mark.parametrize("global_opt_out", [False, True])
def test_restamp_streaming_chunk_model_respects_global_raw_model_name(global_opt_out: bool) -> None:
    chunk: Final = _simple_chunk(model="provider-model")
    new_chunk, logged = _restamp_streaming_chunk_model(
        chunk=chunk,
        requested_model_from_client="public-alias",
        request_data={},
        model_mismatch_logged=False,
        response_model_settings={"return_raw_model_name": global_opt_out},
    )
    assert new_chunk.model == ("provider-model" if global_opt_out else "public-alias")
    assert logged is (not global_opt_out)


def test_restamp_streaming_chunk_model_overrides_model_on_dict():
    chunk = {"model": "internal", "choices": []}
    new_chunk, logged = _restamp_streaming_chunk_model(
        chunk=chunk,
        requested_model_from_client="gpt-4",
        request_data={},
        model_mismatch_logged=True,
    )
    assert (new_chunk["model"], chunk["model"], logged) == ("gpt-4", "internal", True)


def test_restamp_streaming_chunk_model_uses_fallback_model_from_metadata():
    chunk = _simple_chunk(model="openai/internal-fallback")
    new_chunk, logged = _restamp_streaming_chunk_model(
        chunk=chunk,
        requested_model_from_client="primary-model",
        request_data={"litellm_call_id": "id-1"},
        model_mismatch_logged=False,
        fallback_was_attempted=True,
        fallback_model_from_metadata="fallback-model",
    )
    assert new_chunk.model == "fallback-model"
    assert logged is True


def test_restamp_streaming_chunk_model_preserves_fallback_model_without_group():
    chunk = _simple_chunk(model="openai/internal-fallback")
    new_chunk, logged = _restamp_streaming_chunk_model(
        chunk=chunk,
        requested_model_from_client="primary-model",
        request_data={},
        model_mismatch_logged=False,
        fallback_was_attempted=True,
        fallback_model_from_metadata=None,
    )
    assert new_chunk.model == "openai/internal-fallback"
    assert logged is False


def test_restamp_streaming_chunk_model_invalid_chunk_type_unchanged():
    """For a non-BaseModel, non-dict chunk the helper returns it as-is
    along with the original ``model_mismatch_logged`` flag."""
    chunk = "raw string chunk"
    new_chunk, logged = _restamp_streaming_chunk_model(
        chunk=chunk,
        requested_model_from_client="gpt-4",
        request_data={},
        model_mismatch_logged=False,
    )
    assert new_chunk == "raw string chunk"
    assert logged is False


def test_is_positive_int_like_invalid_and_edge_values():
    assert _is_positive_int_like(None) is False
    assert _is_positive_int_like("not-a-number") is False
    assert _is_positive_int_like(0) is False
    assert _is_positive_int_like(-1) is False
    assert _is_positive_int_like("1") is True
    assert _is_positive_int_like(2) is True


def test_get_streaming_fallback_metadata_reads_headers():
    fallback_errors = [
        {
            "message": "litellm.RateLimitError: upstream limited request",
            "type": "RateLimitError",
            "param": None,
            "code": "429",
        }
    ]
    stream = _FakeStream(
        [],
        hidden_params={
            "additional_headers": {
                "x-litellm-attempted-fallbacks": "1",
                "x-litellm-model-group": "fallback-model",
                "x-litellm-fallback-errors": json.dumps(fallback_errors),
            }
        },
    )
    assert _get_streaming_fallback_metadata(stream) == (
        True,
        "fallback-model",
        fallback_errors,
    )


def test_get_streaming_fallback_metadata_no_additional_headers():
    stream = _FakeStream([], hidden_params={})
    assert _get_streaming_fallback_metadata(stream) == (False, None, [])


def test_get_streaming_fallback_metadata_zero_fallback_count():
    stream = _FakeStream(
        [],
        hidden_params={"additional_headers": {"x-litellm-attempted-fallbacks": 0}},
    )
    assert _get_streaming_fallback_metadata(stream) == (False, None, [])


def test_get_streaming_fallback_metadata_no_model_group_returns_none_model():
    stream = _FakeStream(
        [],
        hidden_params={
            "additional_headers": {
                "x-litellm-attempted-fallbacks": 1,
            }
        },
    )
    was_attempted, fallback_model, errors = _get_streaming_fallback_metadata(stream)
    assert was_attempted is True
    assert fallback_model is None
    assert errors == []


def test_restamp_streaming_chunk_model_azure_router_preserves_model():
    chunk = _simple_chunk(model="azure_ai/internal-deployment")
    new_chunk, logged = _restamp_streaming_chunk_model(
        chunk=chunk,
        requested_model_from_client="azure_ai/model-router",
        request_data={},
        model_mismatch_logged=False,
    )
    assert new_chunk.model == "azure_ai/internal-deployment"
    assert logged is False


def test_restamp_streaming_chunk_model_fastest_response_preserves_model():
    chunk = _simple_chunk(model="winning-model")
    new_chunk, logged = _restamp_streaming_chunk_model(
        chunk=chunk,
        requested_model_from_client="gpt-4,claude-3",
        request_data={"fastest_response": True},
        model_mismatch_logged=False,
    )
    assert new_chunk.model == "winning-model"
    assert logged is False


def test_restamp_streaming_chunk_model_restamps_a_frozen_chunk_through_a_copy():
    from pydantic import ConfigDict

    class FrozenChunk(_simple_chunk().__class__):
        model_config = ConfigDict(frozen=True)

    chunk = FrozenChunk(
        id="chatcmpl-test",
        choices=[],
        created=0,
        model="openai/internal-x",
        object="chat.completion.chunk",
    )
    new_chunk, logged = _restamp_streaming_chunk_model(
        chunk=chunk,
        requested_model_from_client="gpt-4",
        request_data={"litellm_call_id": "test-id"},
        model_mismatch_logged=False,
    )
    assert (new_chunk.model, chunk.model, logged) == ("gpt-4", "openai/internal-x", True)


def test_restamp_streaming_chunk_model_records_the_client_model_on_the_logging_object():
    import time

    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj = Logging(
        model="openai/internal-x",
        messages=[],
        stream=True,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="test-id",
        function_id="test-id",
    )
    _restamp_streaming_chunk_model(
        chunk=_simple_chunk(model="openai/internal-x"),
        requested_model_from_client="gpt-4",
        request_data={"litellm_call_id": "test-id", "litellm_logging_obj": logging_obj},
        model_mismatch_logged=False,
    )
    assert logging_obj.client_facing_stream_model == "gpt-4"


@pytest.mark.parametrize(
    "upstream_model, served_model",
    [("databricks/meta-llama-served", "meta-llama-served"), ("databricks/", "databricks/")],
)
def test_global_raw_stream_logs_the_model_the_client_received(upstream_model: str, served_model: str) -> None:
    import time

    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj: Final = Logging(
        model=upstream_model,
        messages=[],
        stream=True,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="test-id",
        function_id="test-id",
    )
    chunk: Final = _simple_chunk(model=upstream_model)
    set_hidden_param(chunk, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, "databricks/")

    sent_chunk, _ = _restamp_streaming_chunk_model(
        chunk=chunk,
        requested_model_from_client="public-alias",
        request_data={"litellm_logging_obj": logging_obj},
        model_mismatch_logged=False,
        response_model_settings={"return_raw_model_name": True},
    )
    logged_response: Final = logging_obj._with_client_facing_stream_model(ModelResponse(model=upstream_model))

    assert (sent_chunk.model, logged_response.model) == (served_model, served_model)


def test_format_fallback_metadata_sse_event():
    fallback_errors = [
        {
            "message": "litellm.RateLimitError: upstream limited request",
            "type": "RateLimitError",
            "param": None,
            "code": "429",
        }
    ]

    event = _format_fallback_metadata_sse_event(
        fallback_model="fallback-model",
        fallback_errors=fallback_errors,
        responses_stream=False,
        return_raw_model_name=False,
    )

    assert isinstance(event, str)
    assert event.startswith("data: ")
    payload = json.loads(event.removeprefix("data: ").removesuffix("\n\n"))
    assert payload["choices"] == []
    assert payload["litellm_fallback"] == {
        "fallback_model": "fallback-model",
        "errors": fallback_errors,
    }
    assert payload["id"] == "litellm-fallback-metadata"
    assert payload["object"] == "chat.completion.chunk"
    assert payload["model"] == "fallback-model"
    assert isinstance(payload["created"], int)


# ---------------------------------------------------------------------------
# _serialize_streaming_chunk
# ---------------------------------------------------------------------------


def test_serialize_streaming_chunk_simple_payload():
    payload = json.loads(_serialize_streaming_chunk(_simple_chunk()))
    assert normalize(payload) == {
        "id": "<VOLATILE>",
        "object": "chat.completion.chunk",
        "created": "<VOLATILE>",
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "hi"},
                "finish_reason": None,
            }
        ],
    }


def _stream_chunk(delta: Delta, finish_reason: str | None = None, usage: Usage | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-test",
        choices=[StreamingChoices(finish_reason=finish_reason, index=0, delta=delta)],
        created=0,
        model="gpt-4",
        object="chat.completion.chunk",
        usage=usage,
    )


@pytest.mark.parametrize(
    "delta",
    [
        pytest.param(Delta(content="hi", role="assistant"), id="text"),
        pytest.param(
            Delta(
                tool_calls=[
                    {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": ""}, "index": 0}
                ]
            ),
            id="tool-call",
        ),
        pytest.param(Delta(reasoning_content="plan"), id="reasoning"),
    ],
)
def test_serialize_streaming_chunk_sends_a_null_finish_reason_on_an_in_progress_chunk(delta: Delta) -> None:
    chunk: Final = _stream_chunk(delta)
    canonical: Final = json.loads(chunk.model_dump_json(exclude_none=True, exclude_unset=True))

    assert json.loads(_serialize_streaming_chunk(chunk)) == {
        **canonical,
        "choices": [{**canonical["choices"][0], "finish_reason": None}],
    }


@pytest.mark.parametrize(
    "usage",
    [
        pytest.param(None, id="text"),
        pytest.param(Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5), id="with-usage"),
    ],
)
def test_serialize_streaming_chunk_keeps_the_finish_reason_of_the_final_chunk(usage: Usage | None) -> None:
    chunk: Final = _stream_chunk(Delta(), finish_reason="stop", usage=usage)

    assert _serialize_streaming_chunk(chunk) == chunk.model_dump_json(exclude_none=True, exclude_unset=True).encode()
    assert json.loads(_serialize_streaming_chunk(chunk))["choices"][0]["finish_reason"] == "stop"


def test_serialize_streaming_chunk_sends_a_null_finish_reason_on_every_choice() -> None:
    chunk: Final = ModelResponseStream(
        id="chatcmpl-n",
        choices=[
            StreamingChoices(index=0, delta=Delta(content="a")),
            StreamingChoices(index=1, delta=Delta(), finish_reason="stop"),
        ],
        created=0,
        model="gpt-4",
        object="chat.completion.chunk",
    )

    assert [choice["finish_reason"] for choice in json.loads(_serialize_streaming_chunk(chunk))["choices"]] == [
        None,
        "stop",
    ]


def _reject_json_constant(constant: str) -> None:
    raise AssertionError(f"chunk is not strict JSON, it holds {constant}")


@pytest.mark.parametrize("content", [pytest.param("hi", id="utf8"), pytest.param("\ud800", id="lone-surrogate")])
@pytest.mark.parametrize("logprob", [float("-inf"), float("inf"), float("nan")], ids=["-inf", "inf", "nan"])
def test_serialize_streaming_chunk_sends_a_non_finite_number_as_null(content: str, logprob: float) -> None:
    chunk: Final = ModelResponseStream(
        id="chatcmpl-logprobs",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(content=content),
                logprobs={"content": [{"token": "hi", "logprob": logprob, "bytes": None, "top_logprobs": []}]},
            )
        ],
        created=0,
        model="gpt-4",
        object="chat.completion.chunk",
    )

    choice: Final = json.loads(_serialize_streaming_chunk(chunk), parse_constant=_reject_json_constant)["choices"][0]

    assert (choice["logprobs"]["content"][0]["logprob"], choice["finish_reason"]) == (None, None)


def test_serialize_streaming_chunk_sends_no_finish_reason_on_a_choiceless_usage_chunk() -> None:
    chunk: Final = ModelResponseStream(
        id="chatcmpl-usage",
        choices=[],
        created=0,
        model="gpt-4",
        object="chat.completion.chunk",
        usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )

    assert _serialize_streaming_chunk(chunk) == chunk.model_dump_json(exclude_none=True, exclude_unset=True).encode()


@pytest.mark.parametrize(
    ("choice_extras", "serialized_extras"),
    [
        ({"stop_reason": ",5", "token_ids": [20]}, {"stop_reason": ",5", "token_ids": [20], "finish_reason": None}),
        ({"finish_reason": "stop", "stop_reason": None}, {"finish_reason": "stop", "stop_reason": None}),
    ],
    ids=["vllm-fields", "natural-stop"],
)
def test_serialize_streaming_chunk_keeps_the_vllm_choice_fields(
    choice_extras: dict[str, object], serialized_extras: dict[str, object]
):
    chunk: Final = ModelResponseStream(
        id="chatcmpl-test",
        choices=[StreamingChoices(index=0, delta=Delta(content="1,2,3,4", role="assistant"), **choice_extras)],
        created=0,
        model="gpt-4",
        object="chat.completion.chunk",
    )

    assert json.loads(_serialize_streaming_chunk(chunk))["choices"] == [
        {"index": 0, "delta": {"role": "assistant", "content": "1,2,3,4"}, **serialized_extras}
    ]


def _text_completion_chunk(choice_extras: Mapping[str, object]) -> TextCompletionResponse:
    return TextCompletionResponse(
        id="cmpl-1",
        choices=[TextChoices(finish_reason="length", index=0, text="", **choice_extras)],
        created=1,
        model="Qwen/Qwen3-0.6B",
    )


def _chat_chunk_with_fingerprint(choice_extras: Mapping[str, object]) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-1",
        choices=[StreamingChoices(finish_reason="length", index=0, delta=Delta(content=None), **choice_extras)],
        created=1,
        model="Qwen/Qwen3-0.6B",
        object="chat.completion.chunk",
        system_fingerprint="fp_1",
    )


_VLLM_SHAPED_CHUNKS: Final = pytest.mark.parametrize(
    "build_chunk", [_text_completion_chunk, _chat_chunk_with_fingerprint], ids=["text-completion", "chat-fingerprint"]
)


@_VLLM_SHAPED_CHUNKS
@pytest.mark.parametrize(
    "vllm_choice_fields",
    [{"stop_reason": None}, {"stop_reason": None, "token_ids": [21]}, {"stop_reason": None, "token_ids": None}],
    ids=["null-stop-reason", "null-stop-reason-with-token-ids", "null-stop-reason-and-token-ids"],
)
def test_serialize_streaming_chunk_keeps_null_vllm_choice_fields(
    build_chunk: Callable[[Mapping[str, object]], TextCompletionResponse | ModelResponseStream],
    vllm_choice_fields: dict[str, object],
) -> None:
    chunk: Final = build_chunk(vllm_choice_fields)
    plain_chunk: Final = json.loads(build_chunk({}).model_dump_json(exclude_none=True, exclude_unset=True))

    assert json.loads(_serialize_streaming_chunk(chunk)) == {
        **plain_chunk,
        "choices": [{**plain_chunk["choices"][0], **vllm_choice_fields}],
    }


@_VLLM_SHAPED_CHUNKS
@pytest.mark.parametrize("choice_extras", [{}, {"stop_reason": ",5", "token_ids": [20]}], ids=["no-vllm", "set-vllm"])
def test_serialize_streaming_chunk_without_null_vllm_fields_matches_model_dump_json(
    build_chunk: Callable[[Mapping[str, object]], TextCompletionResponse | ModelResponseStream],
    choice_extras: dict[str, object],
) -> None:
    chunk: Final = build_chunk(choice_extras)

    assert _serialize_streaming_chunk(chunk) == chunk.model_dump_json(exclude_none=True, exclude_unset=True).encode()


def test_serialize_streaming_chunk_keeps_streaming_a_null_stop_reason_chunk_with_a_value_json_cannot_encode() -> None:
    chunk: Final = ModelResponseStream(
        id="chatcmpl-vllm",
        choices=[StreamingChoices(index=0, delta=Delta(content="a"), stop_reason=None, token_ids=[21])],
        created=0,
        model="Qwen/Qwen3-0.6B",
        object="chat.completion.chunk",
    )
    setattr(chunk, "trace_chunk", hashlib.sha256(b"trace").digest())

    payload: Final = json.loads(_serialize_streaming_chunk(chunk))

    assert payload["choices"][0] == {
        "index": 0,
        "delta": {"content": "a"},
        "finish_reason": None,
        "stop_reason": None,
        "token_ids": [21],
    }
    assert "trace_chunk" not in payload


def test_serialize_streaming_chunk_invalid_input_raises_attribute_error():
    """The helper is typed as ``BaseModel`` — handing it a plain dict trips
    the attribute-access path (no ``model_dump_json``)."""
    with pytest.raises(AttributeError):
        _serialize_streaming_chunk({"not": "a model"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _apply_streaming_chunk_hooks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_apply_streaming_chunk_hooks_appends_to_str_so_far(monkeypatch):
    chunk = _simple_chunk(content="abc")

    async def _passthrough(*, user_api_key_dict, response, data, str_so_far=None):
        return response

    monkeypatch.setattr(ps.proxy_logging_obj, "async_post_call_streaming_hook", _passthrough)

    new_chunk, new_str = await _apply_streaming_chunk_hooks(
        chunk=chunk,
        user_api_key_dict=_user_auth(),
        request_data={},
        str_so_far="prior:",
        stream=None,
    )

    observed = {
        "chunk_is_basemodel": isinstance(new_chunk, ModelResponseStream),
        "str_so_far": new_str,
        "grew": len(new_str) > len("prior:"),
    }
    assert observed == {
        "chunk_is_basemodel": True,
        "str_so_far": "prior:abc",
        "grew": True,
    }


@pytest.mark.asyncio
async def test_apply_streaming_chunk_hooks_hook_raises_exception(monkeypatch):
    async def _boom(*args, **kwargs):
        raise RuntimeError("hook failed")

    monkeypatch.setattr(ps.proxy_logging_obj, "async_post_call_streaming_hook", _boom)

    with pytest.raises(RuntimeError):
        await _apply_streaming_chunk_hooks(
            chunk=_simple_chunk(),
            user_api_key_dict=_user_auth(),
            request_data={},
            str_so_far="",
            stream=None,
        )


@pytest.mark.asyncio
async def test_apply_streaming_chunk_hooks_block_bills_what_the_provider_already_streamed(monkeypatch):
    stream: Final = await litellm.acompletion(
        model="gpt-6-luna",
        messages=[{"role": "user", "content": "Tell me about the lighthouse keeper"}],
        stream=True,
        mock_response="The lighthouse keeper lights the lamp at dusk.",
    )
    assert isinstance(stream, CustomStreamWrapper)
    success_dispatches: Final[list[object]] = []

    async def _dispatch_success(*args: object) -> None:
        success_dispatches.append(args)

    stream.logging_obj._on_deferred_stream_complete = _dispatch_success
    first_chunk: Final = await anext(stream)

    async def _block(*, user_api_key_dict, response, data, str_so_far=None):
        raise HTTPException(status_code=400, detail="blocked")

    monkeypatch.setattr(ps.proxy_logging_obj, "async_post_call_streaming_hook", _block)

    with pytest.raises(HTTPException):
        await _apply_streaming_chunk_hooks(
            chunk=first_chunk,
            user_api_key_dict=_user_auth(),
            request_data={"litellm_logging_obj": stream.logging_obj},
            str_so_far="",
            stream=stream,
        )

    usage: Final = stream.logging_obj.model_call_details["combined_usage_object"]
    assert (usage.prompt_tokens > 0, usage.completion_tokens > 0, success_dispatches) == (True, True, [])
    assert stream.logging_obj.model_call_details["response_cost"] > 0


_FULL_REPLY: Final = "amber birch cedar dune"
_VIRTUAL_KEY: Final = "-".join(("sk", "test", "key"))


class _HoldsTheWholeStream(CustomLogger):
    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncIterator[object]:
        held: Final = [chunk async for chunk in response]
        for chunk in held:
            yield chunk


class _CrashesOnCedar(CustomGuardrail):
    def __init__(self, error: Exception) -> None:
        super().__init__(guardrail_name="crashes-on-cedar", event_hook=GuardrailEventHooks.post_call, default_on=True)
        self.error: Final = error

    async def async_post_call_streaming_hook(self, user_api_key_dict: UserAPIKeyAuth, response: str) -> None:
        if "ced" in response:
            raise self.error


class _LoggedEvents(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.successes: tuple[StandardLoggingPayload, ...] = ()
        self.failures: tuple[StandardLoggingPayload, ...] = ()
        self.failures_traced_as_provider_calls: tuple[bool, ...] = ()
        self.provider_calls_started = 0

    def log_pre_api_call(self, model: str, messages: object, kwargs: Mapping[str, object]) -> None:
        self.provider_calls_started += 1

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.successes = (*self.successes, kwargs["standard_logging_object"])

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.failures = (*self.failures, kwargs["standard_logging_object"])
        self.failures_traced_as_provider_calls = (
            *self.failures_traced_as_provider_calls,
            LLMCallEvent.from_dict(kwargs).reached_a_provider,
        )


_CHAT_DEPLOYMENT: Final = MappingProxyType(
    {"model": "openai/gpt-6-luna", "mock_response": _FULL_REPLY, "api_key": "<API_KEY>"}
)
_TEXT_COMPLETION_DEPLOYMENT: Final = MappingProxyType(
    {
        "model": "text-completion-openai/gpt-3.5-turbo-instruct",
        "api_key": "<API_KEY>",
        "api_base": "https://text-completion.example.com/v1",
    }
)


def _serve_the_full_reply_as_text_completion_events(respx_mock: respx.MockRouter) -> None:
    events: Final = tuple(
        json.dumps(
            {
                "id": "cmpl-four-trees",
                "object": "text_completion",
                "created": 1,
                "model": "gpt-3.5-turbo-instruct",
                "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": None}],
            }
        )
        for text in ("amber ", "birch ", "cedar ", "dune")
    )
    respx_mock.post("https://text-completion.example.com/v1/completions").mock(
        return_value=httpx.Response(
            200,
            text="".join(f"data: {event}\n\n" for event in events) + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )
    )


_BRIDGED_DEPLOYMENT: Final = MappingProxyType(
    {"model": "openai/responses/gpt-6-luna", "api_key": "<API_KEY>", "api_base": "https://responses.example.com/v1"}
)


_AZURE_BRIDGED_DEPLOYMENT: Final = MappingProxyType(
    {
        "model": "azure/responses/luna",
        "api_key": "<API_KEY>",
        "api_base": "https://azure-luna.example.com",
        "api_version": "2025-04-01-preview",
    }
)


_FOUR_TREES_RESPONSES_USAGE: Final = MappingProxyType({"input_tokens": 12, "output_tokens": 4, "total_tokens": 16})


def _logged_in_chatgpt_deployment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mapping[str, object]:
    auth_file: Final = tmp_path / "chatgpt-auth.json"
    auth_file.write_text(
        json.dumps({"access_token": "<ACCESS_TOKEN>", "account_id": "acct-luna", "expires_at": 4102444800})
    )
    monkeypatch.setenv("CHATGPT_API_BASE", str(_BRIDGED_DEPLOYMENT["api_base"]))
    return MappingProxyType(
        {
            "model": "chatgpt/gpt-6-luna",
            "chatgpt_auth_file": str(auth_file),
            "input_cost_per_token": 0.000001,
            "output_cost_per_token": 0.000004,
        }
    )


def _serve_the_full_reply_as_responses_events(
    respx_mock: respx.MockRouter,
    url: str = "https://responses.example.com/v1/responses",
    usage: Mapping[str, int] = _FOUR_TREES_RESPONSES_USAGE,
) -> None:
    completed: Final = {
        "id": "resp_four_trees",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-6-luna",
        "output": [
            {
                "type": "message",
                "id": "msg_four_trees",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": _FULL_REPLY, "annotations": []}],
            }
        ],
        "usage": dict(usage),
    }
    events: Final = (
        {"type": "response.created", "response": {**completed, "status": "in_progress", "output": [], "usage": None}},
        *(
            {
                "type": "response.output_text.delta",
                "item_id": "msg_four_trees",
                "output_index": 0,
                "content_index": 0,
                "delta": text,
            }
            for text in ("amber ", "birch ", "cedar ", "dune")
        ),
        {"type": "response.completed", "response": completed},
    )
    respx_mock.post(url).mock(
        return_value=httpx.Response(
            200,
            text="".join(
                f"event: {event['type']}\ndata: {json.dumps({**event, 'sequence_number': index})}\n\n"
                for index, event in enumerate(events)
            ),
            headers={"content-type": "text/event-stream"},
        )
    )


_FOUR_TREES_STREAM: Final = MappingProxyType(
    {"model": "luna", "messages": [{"role": "user", "content": "name four trees"}], "stream": True}
)

_FOUR_TREES_AS_A_RESPONSES_STREAM: Final = MappingProxyType(
    {
        "model": "luna",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "name four trees"}]}],
        "stream": True,
    }
)

_FOUR_TREES_AS_A_TEXT_COMPLETION_STREAM: Final = MappingProxyType(
    {"model": "luna", "prompt": "name four trees", "stream": True}
)

_USE_THE_CACHE: Final = MappingProxyType({"cache": {"use-cache": True}})

_ROUTE_PATHS: Final = MappingProxyType(
    {
        "acompletion": "/v1/chat/completions",
        "atext_completion": "/v1/completions",
        "aresponses": "/v1/responses",
        "anthropic_messages": "/v1/messages",
    }
)


def _luna_router(deployment: Mapping[str, object], **router_settings: bool) -> Router:
    return Router(model_list=[{"model_name": "luna", "litellm_params": dict(deployment)}], **router_settings)


async def _stream_through_the_proxy(
    monkeypatch: pytest.MonkeyPatch,
    router: Router,
    callbacks: list[object],
    body: Mapping[str, object] = _FOUR_TREES_STREAM,
    route_type: Literal["acompletion", "atext_completion", "aresponses", "anthropic_messages"] = "acompletion",
) -> tuple[tuple[dict[str, object], ...], tuple[SpendLogsPayload, ...]]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    monkeypatch.setattr(database, "spend_log_transactions", [])
    monkeypatch.setattr(litellm, "callbacks", callbacks)
    for name, value in (
        ("proxy_logging_obj", proxy_logging),
        ("llm_router", router),
        ("prisma_client", database),
        ("general_settings", {}),
    ):
        monkeypatch.setattr(ps, name, value)
    response: Final = await ProxyBaseLLMRequestProcessing(data=dict(body)).base_process_llm_request(
        request=Request({"type": "http", "method": "POST", "path": _ROUTE_PATHS[route_type], "headers": []}),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(
            api_key=_VIRTUAL_KEY,
            token="hashed-key",
            user_id="u",
            team_id="team-luna",
            request_route=_ROUTE_PATHS[route_type],
        ),
        route_type=route_type,
        proxy_logging_obj=proxy_logging,
        general_settings={},
        proxy_config=ps.ProxyConfig(),
        select_data_generator=select_data_generator,
        llm_router=router,
    )
    assert isinstance(response, StreamingResponse)
    events: Final = tuple(
        json.loads(line.removeprefix("data: "))
        for part in [_sse_text(part) async for part in response.body_iterator]
        for line in part.splitlines()
        if line.startswith("data: {")
    )
    await drain_logging_tasks()
    await drain_logging_tasks()
    await GLOBAL_LOGGING_WORKER.flush()
    rows: Final[tuple[SpendLogsPayload, ...]] = tuple(database.spend_log_transactions)
    return events, rows


async def _stream_past_a_chunk_hook_crash(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    logged: _LoggedEvents,
    deployment: Mapping[str, object] = _CHAT_DEPLOYMENT,
) -> tuple[str, str, tuple[SpendLogsPayload, ...]]:
    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        _luna_router(deployment),
        [_HoldsTheWholeStream(), _CrashesOnCedar(error), ProxyDBLogger(), logged],
    )
    served_text: Final = "".join(event["choices"][0]["delta"].get("content") or "" for event in events[:-1])
    return served_text, events[-1]["error"]["message"], rows


_LOGGED_AS_FAILURE: Final = ModifyResponseException(
    message="cedar is not allowed", model="luna", request_data={}, log_as_failure=True
)


@pytest.mark.parametrize(
    ("error", "client_error", "deployment"),
    [
        (ValueError("chunk hook crashed"), "chunk hook crashed", _CHAT_DEPLOYMENT),
        (_LOGGED_AS_FAILURE, "cedar is not allowed", _CHAT_DEPLOYMENT),
        (_LOGGED_AS_FAILURE, "cedar is not allowed", _TEXT_COMPLETION_DEPLOYMENT),
    ],
    ids=["crash", "logged-as-failure", "logged-as-failure-on-a-text-completion-model"],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_chunk_hook_error_after_a_guardrail_held_the_whole_stream_bills_it_on_one_failure_row(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    error: Exception,
    client_error: str,
    deployment: Mapping[str, object],
) -> None:
    _serve_the_full_reply_as_text_completion_events(respx_mock)
    logged: Final = _LoggedEvents()

    served_text, sent_error, rows = await _stream_past_a_chunk_hook_crash(monkeypatch, error, logged, deployment)

    assert (served_text, sent_error) == ("amber birch ", client_error)
    assert ([row["status"] for row in rows], logged.successes, len(logged.failures)) == (["failure"], (), 1)
    failure: Final = logged.failures[0]
    assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"], rows[0]["spend"]) == (
        failure["prompt_tokens"],
        failure["completion_tokens"],
        failure["response_cost"],
    )
    assert failure["completion_tokens"] > 0
    assert failure["response_cost"] > 0


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_chunk_hook_crash_after_the_stream_ended_logs_the_provider_call_it_made_once_on_its_deployment(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _serve_the_full_reply_as_text_completion_events(respx_mock)
    logged: Final = _LoggedEvents()

    *_, rows = await _stream_past_a_chunk_hook_crash(
        monkeypatch, ValueError("chunk hook crashed"), logged, _TEXT_COMPLETION_DEPLOYMENT
    )

    assert (logged.provider_calls_started, len(logged.failures), len(rows)) == (1, 1, 1)
    failure: Final = logged.failures[0]
    assert (failure["api_base"], failure["model"]) == (
        _TEXT_COMPLETION_DEPLOYMENT["api_base"],
        _TEXT_COMPLETION_DEPLOYMENT["model"],
    )
    assert (rows[0]["api_key"], rows[0]["team_id"], rows[0]["user"]) == (
        hashlib.sha256(_VIRTUAL_KEY.encode()).hexdigest(),
        "team-luna",
        "u",
    )


_FOUR_TREES_AS_ANTHROPIC_MESSAGE_EVENTS: Final = "".join(
    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
    for event in (
        {
            "type": "message_start",
            "message": {
                "id": "msg_four_trees",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        *(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}
            for text in ("amber ", "birch ", "cedar ", "dune")
        ),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 4},
        },
        {"type": "message_stop"},
    )
)


def _anthropic_api_streaming_the_full_reply() -> web.Application:
    async def messages(request: web.Request) -> web.Response:
        return web.Response(text=_FOUR_TREES_AS_ANTHROPIC_MESSAGE_EVENTS, content_type="text/event-stream")

    app: Final = web.Application()
    app.router.add_post("/v1/messages", messages)
    return app


def _anthropic_api_dropping_the_connection_before(cut_at: str) -> web.Application:
    async def messages(request: web.Request) -> web.StreamResponse:
        response: Final = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await response.prepare(request)
        await response.write(
            _FOUR_TREES_AS_ANTHROPIC_MESSAGE_EVENTS.partition(cut_at)[0].rpartition("event:")[0].encode()
        )
        transport: Final = request.transport
        assert transport is not None
        transport.close()
        return response

    app: Final = web.Application()
    app.router.add_post("/v1/messages", messages)
    return app


class _BlocksPiiWhenTheStreamBreaks(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(
            guardrail_name="blocks-pii-when-the-stream-breaks", event_hook=GuardrailEventHooks.post_call, default_on=True
        )

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncIterator[object]:
        try:
            async for chunk in response:
                yield chunk
        except Exception as error:
            raise BlockedPiiEntityError(entity_type="EMAIL_ADDRESS", guardrail_name=self.guardrail_name) from error


def _cedar_filter() -> ContentFilterGuardrail:
    return ContentFilterGuardrail(
        guardrail_name="cedar-filter",
        blocked_words=[BlockedWord(keyword="cedar", action=ContentFilterAction.BLOCK)],
        event_hook=GuardrailEventHooks.post_call,
        default_on=True,
    )


@pytest.mark.asyncio
async def test_a_content_filter_block_on_a_messages_stream_logs_the_provider_call_it_made_once_on_its_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged: Final = _LoggedEvents()

    async with TestServer(_anthropic_api_streaming_the_full_reply()) as anthropic_api:
        api_base: Final = str(anthropic_api.make_url("")).rstrip("/")
        events, rows = await _stream_through_the_proxy(
            monkeypatch,
            _luna_router({"model": "anthropic/claude-haiku-5-5", "api_key": "<API_KEY>", "api_base": api_base}),
            [_cedar_filter(), ProxyDBLogger(), logged],
            {**_FOUR_TREES_STREAM, "max_tokens": 64},
            "anthropic_messages",
        )

    assert events[-1]["error"]["message"] == "Content blocked: keyword 'cedar' detected"
    assert (logged.provider_calls_started, len(logged.successes), len(logged.failures)) == (1, 0, 1)
    assert [(row["status"], row["api_base"]) for row in rows] == [("failure", f"{api_base}/v1/messages")]
    assert logged.failures[0]["api_base"] == f"{api_base}/v1/messages"
    assert rows[0]["completion_tokens"] > 0


class _BlocksTheStreamAtItsEnd(CustomGuardrail):
    def __init__(self, error: Exception) -> None:
        super().__init__(
            guardrail_name="blocks-the-stream-at-its-end", event_hook=GuardrailEventHooks.post_call, default_on=True
        )
        self.error: Final = error

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncIterator[object]:
        async for chunk in response:
            yield chunk
        raise self.error


@pytest.mark.parametrize(
    "guardrail",
    [
        _BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")),
        _BlocksPiiWhenTheStreamBreaks(),
    ],
    ids=["guardrail-passes-the-cut-through", "guardrail-turns-the-cut-into-a-pii-block"],
)
@pytest.mark.asyncio
async def test_a_provider_that_drops_a_messages_stream_logs_its_failure_once(
    monkeypatch: pytest.MonkeyPatch, guardrail: CustomGuardrail
) -> None:
    logged: Final = _LoggedEvents()

    async with TestServer(_anthropic_api_dropping_the_connection_before("cedar")) as anthropic_api:
        api_base: Final = str(anthropic_api.make_url("")).rstrip("/")
        events, rows = await _stream_through_the_proxy(
            monkeypatch,
            _luna_router({"model": "anthropic/claude-haiku-5-5", "api_key": "<API_KEY>", "api_base": api_base}),
            [guardrail, ProxyDBLogger(), logged],
            {**_FOUR_TREES_STREAM, "max_tokens": 64},
            "anthropic_messages",
        )

    await GLOBAL_LOGGING_WORKER.flush()
    assert "error" in events[-1]
    assert (logged.provider_calls_started, len(logged.successes), len(logged.failures)) == (1, 0, 1)
    assert [row["status"] for row in rows] == ["failure"]


def _claude_at(server: TestServer) -> dict[str, object]:
    return {
        "model": "anthropic/claude-haiku-5-5",
        "api_key": "<API_KEY>",
        "api_base": str(server.make_url("")).rstrip("/"),
    }


@pytest.mark.asyncio
async def test_a_guardrail_block_after_a_messages_stream_fell_back_bills_the_fallback_on_its_failure_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged: Final = _LoggedEvents()

    async with (
        TestServer(_anthropic_api_dropping_the_connection_before("content_block_start")) as cut_api,
        TestServer(_anthropic_api_streaming_the_full_reply()) as anthropic_api,
    ):
        fallback: Final = _claude_at(anthropic_api)
        events, rows = await _stream_through_the_proxy(
            monkeypatch,
            Router(
                model_list=[
                    {"model_name": "luna-primary", "litellm_params": _claude_at(cut_api)},
                    {"model_name": "luna", "litellm_params": fallback},
                ],
                fallbacks=[{"luna-primary": ["luna"]}],
                num_retries=0,
            ),
            [
                _BlocksTheStreamAtItsEnd(BlockedPiiEntityError(entity_type="EMAIL_ADDRESS", guardrail_name="trees")),
                ProxyDBLogger(),
                logged,
            ],
            {**_FOUR_TREES_STREAM, "max_tokens": 64, "model": "luna-primary"},
            "anthropic_messages",
        )

    await GLOBAL_LOGGING_WORKER.flush()
    assert events[-1]["error"]["message"].startswith("Blocked entity detected: EMAIL_ADDRESS")
    assert (logged.provider_calls_started, len(logged.successes), len(logged.failures)) == (2, 0, 2)
    assert [(row["status"], row["api_base"]) for row in rows] == [("failure", f"{fallback['api_base']}/v1/messages")]
    assert rows[0]["completion_tokens"] > 0


@pytest.mark.asyncio
async def test_a_guardrail_block_at_the_end_of_a_responses_stream_logs_the_provider_call_it_made_once_on_its_deployment(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _serve_the_full_reply_as_responses_events(respx_mock)
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        _luna_router(_BRIDGED_DEPLOYMENT),
        [
            _BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")),
            ProxyDBLogger(),
            logged,
        ],
        _FOUR_TREES_AS_A_RESPONSES_STREAM,
        "aresponses",
    )

    assert events[-1]["error"]["message"] == "cedar is not allowed"
    assert (logged.provider_calls_started, len(logged.successes), len(logged.failures)) == (1, 0, 1)
    assert [(row["status"], row["api_base"]) for row in rows] == [
        ("failure", "https://responses.example.com/v1/responses")
    ]
    assert logged.failures[0]["api_base"] == "https://responses.example.com/v1/responses"
    assert rows[0]["completion_tokens"] > 0


@pytest.mark.asyncio
async def test_a_guardrail_block_at_the_end_of_a_responses_stream_a_chat_only_deployment_forces_bills_its_failure_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged: Final = _LoggedEvents()

    async with TestServer(_anthropic_api_streaming_the_full_reply()) as anthropic_api:
        events, rows = await _stream_through_the_proxy(
            monkeypatch,
            _luna_router({**_claude_at(anthropic_api), "stream": True}),
            [
                _BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")),
                ProxyDBLogger(),
                logged,
            ],
            {key: value for key, value in _FOUR_TREES_AS_A_RESPONSES_STREAM.items() if key != "stream"},
            "aresponses",
        )

    assert events[-1]["error"]["message"] == "cedar is not allowed"
    assert (logged.provider_calls_started, len(logged.successes), len(logged.failures)) == (1, 0, 1)
    assert [row["status"] for row in rows] == ["failure"]
    assert rows[0]["completion_tokens"] > 0
    assert rows[0]["spend"] > 0


@pytest.mark.asyncio
async def test_a_guardrail_block_at_the_end_of_a_cached_responses_stream_logs_a_cache_hit_that_never_called_the_provider(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _serve_the_full_reply_as_responses_events(respx_mock)
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    router: Final = _luna_router(_BRIDGED_DEPLOYMENT, cache_responses=True)
    cached_stream: Final = MappingProxyType({**_FOUR_TREES_AS_A_RESPONSES_STREAM, **_USE_THE_CACHE})
    _, primed = await _stream_through_the_proxy(monkeypatch, router, [ProxyDBLogger()], cached_stream, "aresponses")
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        router,
        [
            _BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")),
            ProxyDBLogger(),
            logged,
        ],
        cached_stream,
        "aresponses",
    )

    assert primed[0]["spend"] > 0
    assert events[-1]["error"]["message"] == "cedar is not allowed"
    assert [(row["status"], row["cache_hit"], row["spend"]) for row in rows] == [("failure", "True", 0.0)]
    assert (
        logged.provider_calls_started,
        [failure["cache_hit"] for failure in logged.failures],
        logged.failures_traced_as_provider_calls,
    ) == (0, [True], (False,))


@pytest.mark.parametrize(
    ("primed_by", "prime"),
    [
        ("atext_completion", _FOUR_TREES_AS_A_TEXT_COMPLETION_STREAM),
        ("aresponses", _FOUR_TREES_AS_A_RESPONSES_STREAM),
    ],
    ids=["cached-by-a-completions-call", "cached-by-a-responses-call"],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_guardrail_block_at_the_end_of_a_cached_completions_stream_logs_a_cache_hit_at_no_cost(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    primed_by: Literal["atext_completion", "aresponses"],
    prime: Mapping[str, object],
) -> None:
    _serve_the_full_reply_as_responses_events(
        respx_mock, "https://azure-luna.example.com/openai/responses?api-version=2025-04-01-preview"
    )
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    router: Final = _luna_router(_AZURE_BRIDGED_DEPLOYMENT, cache_responses=True)
    _, primed = await _stream_through_the_proxy(
        monkeypatch, router, [ProxyDBLogger()], {**prime, **_USE_THE_CACHE}, primed_by
    )
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        router,
        [
            _BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")),
            ProxyDBLogger(),
            logged,
        ],
        {**_FOUR_TREES_AS_A_TEXT_COMPLETION_STREAM, **_USE_THE_CACHE},
        "atext_completion",
    )

    assert primed[0]["spend"] > 0
    assert events[-1]["error"]["message"] == "cedar is not allowed"
    assert [(row["status"], row["cache_hit"], row["spend"]) for row in rows] == [("failure", "True", 0.0)]
    assert rows[0]["completion_tokens"] > 0
    assert (logged.provider_calls_started, [failure["cache_hit"] for failure in logged.failures]) == (0, [True])


@pytest.mark.asyncio
async def test_a_cached_responses_stream_tells_the_client_and_the_logs_what_the_cache_saved(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _serve_the_full_reply_as_responses_events(respx_mock)
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    router: Final = _luna_router(_BRIDGED_DEPLOYMENT, cache_responses=True)
    cached_stream: Final = MappingProxyType({**_FOUR_TREES_AS_A_RESPONSES_STREAM, **_USE_THE_CACHE})
    primed_events, primed = await _stream_through_the_proxy(
        monkeypatch, router, [ProxyDBLogger()], cached_stream, "aresponses"
    )
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch, router, [ProxyDBLogger(), logged], cached_stream, "aresponses"
    )
    await GLOBAL_LOGGING_WORKER.flush()

    provider_cost: Final = primed_events[-1]["response"]["usage"]["cost"]
    assert provider_cost == pytest.approx(primed[0]["spend"])
    assert provider_cost > 0
    assert events[-1]["response"]["usage"]["cost"] == pytest.approx(provider_cost)
    assert [(row["status"], row["cache_hit"], row["spend"]) for row in rows] == [("success", "True", 0.0)]
    assert [(success["cache_hit"], success["saved_cache_cost"]) for success in logged.successes] == [
        (True, pytest.approx(provider_cost))
    ]
    assert logged.provider_calls_started == 0


class _BlocksTheFinishFrame(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(
            guardrail_name="blocks-the-finish-frame", event_hook=GuardrailEventHooks.post_call, default_on=True
        )

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterator[ModelResponseStream],
        request_data: dict[str, object],
    ) -> AsyncIterator[ModelResponseStream]:
        async for chunk in response:
            if chunk.choices and chunk.choices[0].finish_reason is not None:
                raise HTTPException(status_code=400, detail="the reply is not allowed")
            yield chunk


@pytest.mark.asyncio
async def test_a_block_on_the_finish_frame_of_a_bridged_chat_stream_bills_the_responses_call_it_made_once(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _serve_the_full_reply_as_responses_events(respx_mock)
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch, _luna_router(_BRIDGED_DEPLOYMENT), [_BlocksTheFinishFrame(), ProxyDBLogger(), logged]
    )

    assert events[-1]["error"]["message"] == "the reply is not allowed"
    assert (logged.provider_calls_started, len(logged.successes), len(logged.failures)) == (1, 0, 1)
    assert [(row["status"], row["api_base"], row["prompt_tokens"], row["completion_tokens"]) for row in rows] == [
        ("failure", "https://responses.example.com/v1/responses", 12, 4)
    ]
    assert rows[0]["spend"] > 0
    assert logged.failures[0]["api_base"] == "https://responses.example.com/v1/responses"


_CHAT_API_DEPLOYMENT: Final = MappingProxyType(
    {"model": "openai/gpt-6-luna", "api_key": "<API_KEY>", "api_base": "https://chat.example.com/v1"}
)


def _serve_the_full_reply_as_chat_events(respx_mock: respx.MockRouter) -> None:
    events: Final = tuple(
        json.dumps(
            {
                "id": "chatcmpl-four-trees",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gpt-6-luna",
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
            }
        )
        for text in ("amber ", "birch ", "cedar ", "dune")
    )
    respx_mock.post("https://chat.example.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            text="".join(f"data: {event}\n\n" for event in events) + "data: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )
    )


@pytest.mark.parametrize(
    ("deployment", "provider_api_base", "route_type", "body"),
    [
        (_CHAT_API_DEPLOYMENT, "https://chat.example.com/v1", "acompletion", _FOUR_TREES_STREAM),
        (_TEXT_COMPLETION_DEPLOYMENT, "https://text-completion.example.com/v1", "acompletion", _FOUR_TREES_STREAM),
        (_BRIDGED_DEPLOYMENT, "https://responses.example.com/v1/responses", "acompletion", _FOUR_TREES_STREAM),
        (
            _TEXT_COMPLETION_DEPLOYMENT,
            "https://text-completion.example.com/v1",
            "atext_completion",
            _FOUR_TREES_AS_A_TEXT_COMPLETION_STREAM,
        ),
    ],
    ids=["chat", "text-completion-model", "bridged", "completions-route"],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_content_filter_block_mid_stream_logs_the_provider_call_it_made_once_on_its_deployment(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment: Mapping[str, object],
    provider_api_base: str,
    route_type: Literal["acompletion", "atext_completion"],
    body: Mapping[str, object],
) -> None:
    _serve_the_full_reply_as_chat_events(respx_mock)
    _serve_the_full_reply_as_text_completion_events(respx_mock)
    _serve_the_full_reply_as_responses_events(respx_mock)
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch, _luna_router(deployment), [_cedar_filter(), ProxyDBLogger(), logged], body, route_type
    )

    assert events[-1]["error"]["message"] == "Content blocked: keyword 'cedar' detected"
    assert (
        logged.provider_calls_started,
        len(logged.successes),
        logged.failures_traced_as_provider_calls,
    ) == (1, 0, (True,))
    assert [(row["status"], row["api_base"]) for row in rows] == [("failure", provider_api_base)]
    assert logged.failures[0]["api_base"] == provider_api_base
    assert rows[0]["completion_tokens"] > 0
    assert rows[0]["spend"] > 0


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_content_filter_block_mid_stream_bills_a_chatgpt_stream_on_one_failure_row(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    _serve_the_full_reply_as_responses_events(respx_mock)
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        _luna_router(_logged_in_chatgpt_deployment(monkeypatch, tmp_path)),
        [_cedar_filter(), ProxyDBLogger(), logged],
    )

    assert events[-1]["error"]["message"] == "Content blocked: keyword 'cedar' detected"
    assert (len(logged.successes), len(logged.failures)) == (0, 1)
    assert [row["status"] for row in rows] == ["failure"]
    assert rows[0]["completion_tokens"] == logged.failures[0]["completion_tokens"] > 0
    assert rows[0]["spend"] == pytest.approx(logged.failures[0]["response_cost"])
    assert rows[0]["spend"] > 0


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_content_filter_block_mid_stream_frees_its_least_busy_slot_and_traces_the_provider_it_called(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _serve_the_full_reply_as_chat_events(respx_mock)
    router: Final = Router(
        model_list=[
            {"model_name": "luna", "litellm_params": dict(_CHAT_API_DEPLOYMENT), "model_info": {"id": "luna-chat"}}
        ],
        routing_strategy="least-busy",
    )
    least_busy: Final = next(
        callback for callback in litellm.callbacks if isinstance(callback, LeastBusyLoggingHandler)
    )
    in_flight_key: Final = "luna_request_count:luna-chat"
    router.health().store.set_cache(key=in_flight_key, value=2)
    otel_config: Final = OpenTelemetryV2Config(exporter="in_memory")
    spans: Final = InMemorySpanExporter()
    otel: Final = OpenTelemetryV2(
        config=otel_config, tracer_provider=providers.build_tracer_provider(otel_config, exporter=spans)
    )

    events, rows = await _stream_through_the_proxy(
        monkeypatch, router, [_cedar_filter(), ProxyDBLogger(), least_busy, otel]
    )

    assert events[-1]["error"]["message"] == "Content blocked: keyword 'cedar' detected"
    assert [row["status"] for row in rows] == ["failure"]
    assert router.health().store.get_cache(key=in_flight_key) == 2
    assert [
        (span.status.status_code, (span.attributes or {}).get(Server.ADDRESS))
        for span in spans.get_finished_spans()
        if span.kind is SpanKind.CLIENT
    ] == [(StatusCode.ERROR, "chat.example.com")]


def _assert_billed_on_one_failure_row(
    events: tuple[dict[str, object], ...], rows: tuple[SpendLogsPayload, ...], logged: _LoggedEvents
) -> None:
    assert events[-1]["error"]["message"] == "cedar is not allowed"
    assert ([row["status"] for row in rows], logged.successes, len(logged.failures)) == (["failure"], (), 1)
    failure: Final = logged.failures[0]
    assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"], rows[0]["spend"]) == (
        failure["prompt_tokens"],
        failure["completion_tokens"],
        failure["response_cost"],
    )
    assert failure["completion_tokens"] > 0
    assert failure["response_cost"] > 0


async def _assert_logged_as_one_success(
    events: tuple[dict[str, object], ...], rows: tuple[SpendLogsPayload, ...], logged: _LoggedEvents, message: str
) -> None:
    await GLOBAL_LOGGING_WORKER.flush()
    billed: Final = [row for row in rows if row["spend"] > 0]
    assert events[-1]["error"]["message"] == message
    assert (len(logged.successes), len(logged.failures), len(billed)) == (1, 0, 1)
    assert billed[0]["completion_tokens"] > 0


_ERRORS_THAT_ARE_NOT_A_REFUSAL: Final = pytest.mark.parametrize(
    "error",
    [StreamingCallbackError("cedar is not allowed"), RuntimeError("the hook crashed")],
    ids=["streaming-callback-error", "runtime-error"],
)


@_ERRORS_THAT_ARE_NOT_A_REFUSAL
@pytest.mark.parametrize(
    ("deployment", "body", "route_type"),
    [
        (_CHAT_DEPLOYMENT, _FOUR_TREES_STREAM, "acompletion"),
        (_TEXT_COMPLETION_DEPLOYMENT, _FOUR_TREES_STREAM, "acompletion"),
        (_BRIDGED_DEPLOYMENT, _FOUR_TREES_STREAM, "acompletion"),
        (_BRIDGED_DEPLOYMENT, _FOUR_TREES_AS_A_RESPONSES_STREAM, "aresponses"),
    ],
    ids=["chat", "text-completion-model", "bridged", "responses-route"],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_an_iterator_hook_error_that_is_not_a_refusal_at_the_end_of_a_stream_keeps_its_success_row(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment: Mapping[str, object],
    body: Mapping[str, object],
    route_type: Literal["acompletion", "aresponses"],
    error: Exception,
) -> None:
    _serve_the_full_reply_as_text_completion_events(respx_mock)
    _serve_the_full_reply_as_responses_events(respx_mock)
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        _luna_router(deployment),
        [_BlocksTheStreamAtItsEnd(error), ProxyDBLogger(), logged],
        body,
        route_type,
    )

    await _assert_logged_as_one_success(events, rows, logged, str(error))


@_ERRORS_THAT_ARE_NOT_A_REFUSAL
@pytest.mark.asyncio
async def test_an_iterator_hook_error_that_is_not_a_refusal_at_the_end_of_a_messages_stream_keeps_its_success_row(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    logged: Final = _LoggedEvents()

    async with TestServer(_anthropic_api_streaming_the_full_reply()) as anthropic_api:
        api_base: Final = str(anthropic_api.make_url("")).rstrip("/")
        events, rows = await _stream_through_the_proxy(
            monkeypatch,
            _luna_router({"model": "anthropic/claude-haiku-5-5", "api_key": "<API_KEY>", "api_base": api_base}),
            [_BlocksTheStreamAtItsEnd(error), ProxyDBLogger(), logged],
            {**_FOUR_TREES_STREAM, "max_tokens": 64},
            "anthropic_messages",
        )

    await _assert_logged_as_one_success(events, rows, logged, str(error))


@pytest.fixture
def _a_fresh_prometheus_registry() -> Iterator[None]:
    def _unregister_every_collector() -> None:
        for collector in tuple(REGISTRY._collector_to_names):
            REGISTRY.unregister(collector)

    _unregister_every_collector()
    yield
    _unregister_every_collector()


def _counted(metric: Collector) -> tuple[tuple[Mapping[str, str], float], ...]:
    return tuple(
        (sample.labels, sample.value)
        for sample in metric.collect()[0].samples
        if not sample.name.endswith("_created")
    )


def _deployment_health_series(prometheus: PrometheusLogger) -> tuple[tuple[Mapping[str, str], float], ...]:
    return (
        *_counted(prometheus.litellm_deployment_state),
        *_counted(prometheus.litellm_deployment_failure_responses),
        *_counted(prometheus.litellm_deployment_total_requests),
    )


def _a_daily_report() -> SlackAlerting:
    return SlackAlerting(internal_usage_cache=DualCache(), alert_types=[AlertType.daily_reports])


def _daily_report_failed_requests(report: SlackAlerting, router: Router) -> object:
    return report.internal_usage_cache.get_cache(
        key=f"{router.get_model_ids()[0]}:{SlackAlertingCacheKeys.failed_requests_key.value}"
    )


class _CutsTheStreamAfterTwoEvents(httpx.AsyncByteStream):
    def __init__(self, frames: tuple[bytes, ...]) -> None:
        self.frames: Final = frames

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for frame in self.frames:
            yield frame
        raise httpx.ReadError("the provider dropped the connection")


def _serve_two_text_completion_events_then_drop_the_connection(respx_mock: respx.MockRouter) -> None:
    frames: Final = tuple(
        f"data: {json.dumps({'id': 'cmpl-cut', 'object': 'text_completion', 'created': 1, 'model': 'gpt-3.5-turbo-instruct', 'choices': [{'text': text, 'index': 0, 'logprobs': None, 'finish_reason': None}]})}\n\n".encode()
        for text in ("amber ", "birch ")
    )
    respx_mock.post("https://text-completion.example.com/v1/completions").mock(
        return_value=httpx.Response(
            200, stream=_CutsTheStreamAfterTwoEvents(frames), headers={"content-type": "text/event-stream"}
        )
    )


@pytest.mark.parametrize(
    ("deployment", "refused_by", "primes_the_cache"),
    [
        (_TEXT_COMPLETION_DEPLOYMENT, "a-chunk-hook-crash", False),
        (_CHAT_DEPLOYMENT, "a-chunk-hook-crash", True),
        (_CHAT_DEPLOYMENT, "a-guardrail-block", False),
        (_BRIDGED_DEPLOYMENT, "a-guardrail-block", False),
    ],
    ids=["chunk-hook-crash", "crashed-cache-hit", "guardrail-block", "bridged-guardrail-block"],
)
@pytest.mark.usefixtures("_a_fresh_prometheus_registry")
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_stream_the_proxy_refused_after_the_provider_answered_marks_no_deployment_unhealthy(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment: Mapping[str, object],
    refused_by: Literal["a-chunk-hook-crash", "a-guardrail-block"],
    primes_the_cache: bool,
) -> None:
    _serve_the_full_reply_as_text_completion_events(respx_mock)
    _serve_the_full_reply_as_responses_events(respx_mock)
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    router: Final = _luna_router(deployment, cache_responses=True)
    body: Final = {**_FOUR_TREES_STREAM, **_USE_THE_CACHE} if primes_the_cache else _FOUR_TREES_STREAM
    if primes_the_cache:
        await _stream_through_the_proxy(monkeypatch, router, [], body)
    prometheus: Final = PrometheusLogger()
    daily_report: Final = _a_daily_report()
    refusal: Final[list[object]] = (
        [_HoldsTheWholeStream(), _CrashesOnCedar(ValueError("chunk hook crashed"))]
        if refused_by == "a-chunk-hook-crash"
        else [_BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed"))]
    )

    events, _ = await _stream_through_the_proxy(monkeypatch, router, [*refusal, prometheus, daily_report], body)

    assert "error" in events[-1]
    assert _deployment_health_series(prometheus) == ()
    assert [
        (labels["model"], value) for labels, value in _counted(prometheus.litellm_llm_api_failed_requests_metric)
    ] == [("luna", 1.0)]
    assert _daily_report_failed_requests(daily_report, router) is None


@pytest.mark.usefixtures("_a_fresh_prometheus_registry")
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_provider_that_drops_the_connection_mid_stream_still_marks_its_deployment_unhealthy(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _serve_two_text_completion_events_then_drop_the_connection(respx_mock)
    prometheus: Final = PrometheusLogger()
    daily_report: Final = _a_daily_report()
    router: Final = _luna_router(_TEXT_COMPLETION_DEPLOYMENT)

    events, _ = await _stream_through_the_proxy(
        monkeypatch,
        router,
        [
            _BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")),
            prometheus,
            daily_report,
        ],
    )

    assert "error" in events[-1]
    assert [value for _, value in _counted(prometheus.litellm_deployment_state)] == [1.0]
    assert [value for _, value in _counted(prometheus.litellm_deployment_failure_responses)] == [1.0]
    assert _daily_report_failed_requests(daily_report, router) == 1


@pytest.mark.usefixtures("_a_fresh_prometheus_registry")
@pytest.mark.asyncio
async def test_deployment_health_reads_the_refused_stream_mark_from_logging_state_not_request_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prometheus: Final = PrometheusLogger()
    daily_report: Final = _a_daily_report()

    async with TestServer(_anthropic_api_dropping_the_connection_before("cedar")) as anthropic_api:
        api_base: Final = str(anthropic_api.make_url("")).rstrip("/")
        router: Final = _luna_router(
            {"model": "anthropic/claude-haiku-5-5", "api_key": "<API_KEY>", "api_base": api_base}
        )
        events, _ = await _stream_through_the_proxy(
            monkeypatch,
            router,
            [prometheus, daily_report],
            {**_FOUR_TREES_STREAM, "max_tokens": 64, LITELLM_LOGGING_PROXY_REFUSED_STREAM: True},
        )

    assert "error" in events[-1]
    assert [value for _, value in _counted(prometheus.litellm_deployment_state)] == [1.0]
    assert [value for _, value in _counted(prometheus.litellm_deployment_failure_responses)] == [1.0]
    assert _daily_report_failed_requests(daily_report, router) == 1


@pytest.mark.parametrize(
    ("deployment", "primed_by", "prime"),
    [
        (_CHAT_DEPLOYMENT, "acompletion", _FOUR_TREES_STREAM),
        (_TEXT_COMPLETION_DEPLOYMENT, "acompletion", _FOUR_TREES_STREAM),
        (_BRIDGED_DEPLOYMENT, "acompletion", {**_FOUR_TREES_STREAM, "stream_options": {"include_usage": True}}),
        (_BRIDGED_DEPLOYMENT, "aresponses", _FOUR_TREES_AS_A_RESPONSES_STREAM),
    ],
    ids=["chat", "text-completion-model", "bridged-cached-by-a-chat-call", "bridged-cached-by-a-responses-call"],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_chunk_hook_crash_on_a_cache_hit_logs_a_cache_hit_that_never_called_the_provider(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment: Mapping[str, object],
    primed_by: Literal["acompletion", "aresponses"],
    prime: Mapping[str, object],
) -> None:
    _serve_the_full_reply_as_text_completion_events(respx_mock)
    _serve_the_full_reply_as_responses_events(respx_mock)
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    router: Final = _luna_router(deployment, cache_responses=True)
    _, primed = await _stream_through_the_proxy(
        monkeypatch, router, [ProxyDBLogger()], {**prime, **_USE_THE_CACHE}, primed_by
    )
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        router,
        [_HoldsTheWholeStream(), _CrashesOnCedar(ValueError("chunk hook crashed")), ProxyDBLogger(), logged],
        {**_FOUR_TREES_STREAM, **_USE_THE_CACHE},
    )

    assert primed[0]["spend"] > 0
    assert events[-1]["error"]["message"] == "chunk hook crashed"
    assert [(row["status"], row["cache_hit"], row["spend"]) for row in rows] == [("failure", "True", 0.0)]
    assert rows[0]["completion_tokens"] > 0
    assert (
        logged.provider_calls_started,
        [failure["cache_hit"] for failure in logged.failures],
        logged.failures_traced_as_provider_calls,
    ) == (0, [True], (False,))


class _BlocksTheStreamAfterItsFirstChunk(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(
            guardrail_name="blocks-the-stream-after-its-first-chunk",
            event_hook=GuardrailEventHooks.post_call,
            default_on=True,
        )

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncIterator[object]:
        async for chunk in response:
            yield chunk
            raise HTTPException(status_code=400, detail="cedar is not allowed")


@pytest.mark.parametrize(
    ("primed_by", "prime"),
    [
        ("acompletion", {**_FOUR_TREES_STREAM, "stream_options": {"include_usage": True}}),
        ("aresponses", _FOUR_TREES_AS_A_RESPONSES_STREAM),
    ],
    ids=["cached-by-a-chat-call", "cached-by-a-responses-call"],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_guardrail_cutting_a_cached_bridged_stream_mid_stream_logs_a_cache_hit_at_no_cost(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    primed_by: Literal["acompletion", "aresponses"],
    prime: Mapping[str, object],
) -> None:
    _serve_the_full_reply_as_responses_events(respx_mock)
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    router: Final = _luna_router(_BRIDGED_DEPLOYMENT, cache_responses=True)
    _, primed = await _stream_through_the_proxy(
        monkeypatch, router, [ProxyDBLogger()], {**prime, **_USE_THE_CACHE}, primed_by
    )
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        router,
        [_BlocksTheStreamAfterItsFirstChunk(), ProxyDBLogger(), logged],
        {**_FOUR_TREES_STREAM, **_USE_THE_CACHE},
    )

    assert primed[0]["spend"] > 0
    assert "error" in events[-1]
    assert [(row["status"], row["cache_hit"], row["spend"]) for row in rows] == [("failure", "True", 0.0)]
    assert rows[0]["completion_tokens"] > 0
    assert (logged.provider_calls_started, [failure["cache_hit"] for failure in logged.failures]) == (0, [True])


_CUT_LUNA_API_BASE: Final = "https://cut.example.com/v1"


def _cut_the_chat_stream_before_its_first_word(respx_mock: respx.MockRouter) -> None:
    opening: Final = json.dumps(
        {
            "id": "chatcmpl-cut",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-6-luna",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        }
    )
    cut: Final = json.dumps({"error": {"message": "the first deployment is overloaded", "type": "server_error"}})
    respx_mock.post(f"{_CUT_LUNA_API_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200, text=f"data: {opening}\n\ndata: {cut}\n\n", headers={"content-type": "text/event-stream"}
        )
    )


def _cut_luna_falling_back_to_bridged_luna(fallback: Mapping[str, object] = _BRIDGED_DEPLOYMENT) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "luna-primary",
                "litellm_params": {**_CHAT_API_DEPLOYMENT, "api_base": _CUT_LUNA_API_BASE, "max_retries": 0},
            },
            {"model_name": "luna", "litellm_params": dict(fallback)},
        ],
        fallbacks=[{"luna-primary": ["luna"]}],
        num_retries=0,
        cache_responses=True,
    )


class _BlocksTheStreamAfterItsFirstWord(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(
            guardrail_name="blocks-the-stream-after-its-first-word",
            event_hook=GuardrailEventHooks.post_call,
            default_on=True,
        )

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterator[ModelResponseStream],
        request_data: dict[str, object],
    ) -> AsyncIterator[ModelResponseStream]:
        async for chunk in response:
            yield chunk
            if chunk.choices and chunk.choices[0].delta.content:
                raise HTTPException(status_code=400, detail="cedar is not allowed")


@pytest.mark.parametrize("onto_chatgpt", [False, True], ids=["onto-a-bridged-model", "onto-chatgpt"])
@pytest.mark.parametrize("served_from_the_cache", [True, False], ids=["cached-fallback", "live-fallback"])
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_guardrail_cutting_a_stream_after_a_mid_stream_fallback_bills_what_the_fallback_streamed(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    tmp_path: Path,
    served_from_the_cache: bool,
    onto_chatgpt: bool,
) -> None:
    _serve_the_full_reply_as_responses_events(respx_mock)
    _cut_the_chat_stream_before_its_first_word(respx_mock)
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    router: Final = _cut_luna_falling_back_to_bridged_luna(
        _logged_in_chatgpt_deployment(monkeypatch, tmp_path) if onto_chatgpt else _BRIDGED_DEPLOYMENT
    )
    cache: Final = _USE_THE_CACHE if served_from_the_cache else {}
    if served_from_the_cache:
        _ = await _stream_through_the_proxy(
            monkeypatch, router, [ProxyDBLogger()], {**_FOUR_TREES_AS_A_RESPONSES_STREAM, **cache}, "aresponses"
        )
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        router,
        [_BlocksTheStreamAfterItsFirstWord(), ProxyDBLogger(), logged],
        {**_FOUR_TREES_STREAM, **cache, "model": "luna-primary"},
    )

    fallback: Final = [failure for failure in logged.failures if failure["api_base"] != _CUT_LUNA_API_BASE]
    assert events[-1]["error"]["message"] == "cedar is not allowed"
    assert [(failure["cache_hit"], failure["response_cost"] > 0) for failure in fallback] == [
        (False, not served_from_the_cache)
    ]
    assert str(fallback[0]["api_base"]).startswith(_BRIDGED_DEPLOYMENT["api_base"])
    assert [(row["status"], row["api_base"]) for row in rows] == [("failure", fallback[0]["api_base"])]
    assert rows[0]["completion_tokens"] > 0
    assert rows[0]["spend"] == pytest.approx(sum(failure["response_cost"] for failure in logged.failures))


_USAGE_COUNTING_HIDDEN_INSTRUCTIONS: Final = MappingProxyType(
    {"input_tokens": 1668, "output_tokens": 18, "total_tokens": 1686}
)


async def _row_of_a_cached_chatgpt_reply_blocked_at_its_finish_frame(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment: Mapping[str, object],
    stored_usage: Mapping[str, int],
) -> SpendLogsPayload:
    _serve_the_full_reply_as_responses_events(respx_mock, usage=stored_usage)
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    router: Final = _luna_router(deployment, cache_responses=True)
    _ = await _stream_through_the_proxy(
        monkeypatch, router, [ProxyDBLogger()], {**_FOUR_TREES_AS_A_RESPONSES_STREAM, **_USE_THE_CACHE}, "aresponses"
    )
    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        router,
        [_BlocksTheFinishFrame(), ProxyDBLogger()],
        {**_FOUR_TREES_STREAM, **_USE_THE_CACHE, "stream_options": {"include_usage": True}},
    )
    assert events[-1]["error"]["message"] == "the reply is not allowed"
    (row,) = rows
    return row


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_cached_chatgpt_reply_blocked_at_its_finish_frame_counts_what_it_streamed_and_not_the_stored_usage(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    deployment: Final = _logged_in_chatgpt_deployment(monkeypatch, tmp_path)

    stored_as_counted: Final = await _row_of_a_cached_chatgpt_reply_blocked_at_its_finish_frame(
        monkeypatch, respx_mock, deployment, _FOUR_TREES_RESPONSES_USAGE
    )
    stored_with_hidden_instructions: Final = await _row_of_a_cached_chatgpt_reply_blocked_at_its_finish_frame(
        monkeypatch, respx_mock, deployment, _USAGE_COUNTING_HIDDEN_INSTRUCTIONS
    )

    assert [
        (row["status"], row["cache_hit"], row["spend"]) for row in (stored_as_counted, stored_with_hidden_instructions)
    ] == [("failure", "True", 0.0)] * 2
    assert (stored_with_hidden_instructions["prompt_tokens"], stored_with_hidden_instructions["completion_tokens"]) == (
        stored_as_counted["prompt_tokens"],
        stored_as_counted["completion_tokens"],
    )
    assert stored_as_counted["completion_tokens"] > 0


class _WatchesTheReply(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="watches-the-reply", event_hook=GuardrailEventHooks.post_call, default_on=True)


class _CrashesOnCedarAsALogger(CustomLogger):
    async def async_post_call_streaming_hook(self, user_api_key_dict: UserAPIKeyAuth, response: str) -> None:
        if "ced" in response:
            raise ValueError("chunk hook crashed")


_REFUSALS_AFTER_A_CACHED_FALLBACK: Final[Mapping[str, Callable[[], tuple[CustomLogger, ...]]]] = MappingProxyType(
    {
        "guardrail-cut-mid-stream": lambda: (_BlocksTheStreamAfterItsFirstWord(),),
        "guardrail-block-at-the-end": lambda: (
            _BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")),
        ),
        "logger-chunk-hook-crash-mid-stream": lambda: (_WatchesTheReply(), _CrashesOnCedarAsALogger()),
        "logger-chunk-hook-crash-at-the-end": lambda: (
            _WatchesTheReply(),
            _HoldsTheWholeStream(),
            _CrashesOnCedarAsALogger(),
        ),
    }
)


@pytest.mark.parametrize("refused_by", tuple(_REFUSALS_AFTER_A_CACHED_FALLBACK))
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_stream_refused_after_a_mid_stream_fallback_to_a_cached_reply_is_no_cache_hit_and_bills_the_primary(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, refused_by: str
) -> None:
    _serve_the_full_reply_as_responses_events(respx_mock)
    _cut_the_chat_stream_before_its_first_word(respx_mock)
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    router: Final = _cut_luna_falling_back_to_bridged_luna()
    _, primed = await _stream_through_the_proxy(
        monkeypatch, router, [ProxyDBLogger()], {**_FOUR_TREES_AS_A_RESPONSES_STREAM, **_USE_THE_CACHE}, "aresponses"
    )
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        router,
        [*_REFUSALS_AFTER_A_CACHED_FALLBACK[refused_by](), ProxyDBLogger(), logged],
        {**_FOUR_TREES_STREAM, **_USE_THE_CACHE, "model": "luna-primary"},
    )

    primary: Final = [failure for failure in logged.failures if failure["api_base"] == _CUT_LUNA_API_BASE]
    fallback: Final = [failure for failure in logged.failures if failure["api_base"] != _CUT_LUNA_API_BASE]
    assert primed[0]["spend"] > 0
    assert "error" in events[-1]
    assert [call.request.url.host for call in respx_mock.calls] == ["responses.example.com", "cut.example.com"]
    assert [(failure["cache_hit"], failure["response_cost"] > 0) for failure in primary] == [(False, True)]
    assert [(failure["cache_hit"], failure["response_cost"]) for failure in fallback] == [(False, 0.0)]
    assert [(row["status"], row["cache_hit"], row["spend"]) for row in rows] == [
        ("failure", "False", pytest.approx(primary[0]["response_cost"]))
    ]
    assert rows[0]["completion_tokens"] > 0


@pytest.mark.parametrize(
    "model, called_a_provider",
    [("luna-primary", True), ("luna", False)],
    ids=["after-a-mid-stream-fallback-to-a-cached-reply", "cached-reply-alone"],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_logger_chunk_hook_crash_after_a_cached_stream_ended_labels_a_cache_hit_only_without_a_provider_call(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, model: str, called_a_provider: bool
) -> None:
    _serve_the_full_reply_as_responses_events(respx_mock)
    _cut_the_chat_stream_before_its_first_word(respx_mock)
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    router: Final = _cut_luna_falling_back_to_bridged_luna()
    _ = await _stream_through_the_proxy(
        monkeypatch, router, [ProxyDBLogger()], {**_FOUR_TREES_AS_A_RESPONSES_STREAM, **_USE_THE_CACHE}, "aresponses"
    )
    logged: Final = _LoggedEvents()

    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        router,
        [_HoldsTheWholeStream(), _CrashesOnCedarAsALogger(), ProxyDBLogger(), logged],
        {**_FOUR_TREES_STREAM, **_USE_THE_CACHE, "model": model},
    )

    provider_costs: Final = [failure["response_cost"] for failure in logged.failures]
    assert "error" in events[-1]
    assert ("cut.example.com" in [call.request.url.host for call in respx_mock.calls]) is called_a_provider
    assert [(row["cache_hit"], row["spend"]) for row in rows if row["status"] == "failure"] == [
        ("False", pytest.approx(provider_costs[0])) if called_a_provider else ("True", 0.0)
    ]


@pytest.mark.parametrize("served_from_the_cache", [True, False], ids=["cache-hit", "provider-call"])
@pytest.mark.asyncio
async def test_a_chunk_hook_crash_after_the_stream_ended_bills_a_cache_hit_at_no_cost(
    monkeypatch: pytest.MonkeyPatch, served_from_the_cache: bool
) -> None:
    error: Final = ValueError("chunk hook crashed")
    logged: Final = _LoggedEvents()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    monkeypatch.setattr(litellm, "callbacks", [_CrashesOnCedar(error), logged])
    monkeypatch.setattr(ps, "proxy_logging_obj", proxy_logging)
    stream: Final = await litellm.acompletion(
        model="openai/gpt-6-luna",
        messages=[{"role": "user", "content": "name four trees"}],
        stream=True,
        mock_response=_FULL_REPLY,
    )
    assert isinstance(stream, CustomStreamWrapper)
    if served_from_the_cache:
        stream.custom_llm_provider = "cached_response"

    async def _dispatch_success(*_args: object) -> None:
        return None

    stream.logging_obj._on_deferred_stream_complete = _dispatch_success
    assert [chunk async for chunk in stream]
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=_VIRTUAL_KEY, user_id="u", request_route="/v1/chat/completions")
    request_data: Final[dict[str, object]] = {"litellm_logging_obj": stream.logging_obj, "model": "openai/gpt-6-luna"}

    with pytest.raises(ValueError, match="chunk hook crashed"):
        await _apply_streaming_chunk_hooks(
            chunk=_simple_chunk(content="cedar "),
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
            str_so_far="amber birch ",
            stream=stream,
        )
    await proxy_logging.post_call_failure_hook(
        request_data=request_data, original_exception=error, user_api_key_dict=user_api_key_dict
    )
    await drain_logging_tasks()

    assert (len(logged.successes), len(logged.failures)) == (0, 1)
    failure: Final = logged.failures[0]
    assert failure["completion_tokens"] > 0
    assert (failure["response_cost"] == 0) is served_from_the_cache


@pytest.mark.parametrize(
    "error",
    [ValueError("chunk hook crashed"), HTTPException(status_code=400, detail="cedar is not allowed")],
    ids=["crash", "proxy-error"],
)
@pytest.mark.asyncio
async def test_a_chunk_hook_error_after_a_native_stream_ended_still_runs_its_parked_success_log(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_CrashesOnCedar(error)])
    monkeypatch.setattr(ps, "proxy_logging_obj", ProxyLogging(user_api_key_cache=UserApiKeyCache()))
    stream: Final = await litellm.acompletion(
        model="gpt-6-luna",
        messages=[{"role": "user", "content": "name four trees"}],
        stream=True,
        mock_response=_FULL_REPLY,
    )
    assert isinstance(stream, CustomStreamWrapper)
    success_logged: Final = asyncio.Event()

    async def _native_stream_success_log() -> None:
        success_logged.set()

    async def _release_parked_success_log(parked: Coroutine[object, object, None]) -> None:
        await parked

    async def _native_byte_stream() -> AsyncIterator[bytes]:
        yield b"event: message_stop\n\n"

    stream.logging_obj._on_deferred_stream_complete = _release_parked_success_log
    stream.logging_obj._deferred_stream_complete_args = (_native_stream_success_log(),)

    with pytest.raises(type(error)) as raised:
        await _apply_streaming_chunk_hooks(
            chunk=_simple_chunk(content="cedar "),
            user_api_key_dict=UserAPIKeyAuth(api_key=_VIRTUAL_KEY, user_id="u", request_route="/v1/messages"),
            request_data={"litellm_logging_obj": stream.logging_obj},
            str_so_far="amber birch ",
            stream=_native_byte_stream(),
        )

    assert raised.value is error
    await asyncio.wait_for(success_logged.wait(), timeout=5)


@pytest.mark.asyncio
async def test_a_chunk_hook_error_mid_stream_bills_what_was_sent_once_when_the_client_hangs_up_while_it_is_billed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from litellm.constants import TOKEN_COUNTER_MAX_CONCURRENT_COUNTS
    from litellm.litellm_core_utils.token_counter import offload_token_count

    crashed: Final = asyncio.Event()

    class _SignalsItsCrash(_CrashesOnCedar):
        async def async_post_call_streaming_hook(self, user_api_key_dict: UserAPIKeyAuth, response: str) -> None:
            crashed.set()
            await super().async_post_call_streaming_hook(user_api_key_dict, response)

    logged: Final = _LoggedEvents()
    error: Final = HTTPException(status_code=400, detail="cedar is not allowed")
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    monkeypatch.setattr(database, "spend_log_transactions", [])
    monkeypatch.setattr(litellm, "callbacks", [_SignalsItsCrash(error), ProxyDBLogger(), logged])
    monkeypatch.setattr(ps, "proxy_logging_obj", proxy_logging)
    monkeypatch.setattr(ps, "prisma_client", database)
    stream: Final = await litellm.acompletion(
        model="openai/gpt-6-luna",
        messages=[{"role": "user", "content": "name four trees"}],
        stream=True,
        mock_response=_FULL_REPLY,
    )
    assert isinstance(stream, CustomStreamWrapper)
    assert await anext(stream)
    counting_released: Final = threading.Event()
    counts_in_flight: Final = [
        asyncio.ensure_future(offload_token_count(counting_released.wait)())
        for _ in range(TOKEN_COUNTER_MAX_CONCURRENT_COUNTS)
    ]
    try:
        hooks: Final = asyncio.ensure_future(
            _apply_streaming_chunk_hooks(
                chunk=_simple_chunk(content="cedar "),
                user_api_key_dict=UserAPIKeyAuth(
                    api_key=_VIRTUAL_KEY, user_id="u", request_route="/v1/chat/completions"
                ),
                request_data={"litellm_logging_obj": stream.logging_obj, "model": "openai/gpt-6-luna"},
                str_so_far="amber birch ",
                stream=stream,
            )
        )
        await asyncio.wait_for(crashed.wait(), timeout=10)
        await asyncio.sleep(0.1)
        hooks.cancel()
        with pytest.raises(asyncio.CancelledError):
            await hooks
    finally:
        counting_released.set()
        await asyncio.gather(*counts_in_flight)
    await GLOBAL_LOGGING_WORKER.flush()
    await drain_logging_tasks()

    rows: Final = tuple(database.spend_log_transactions)
    assert (len(logged.successes), len(logged.failures)) == (0, 1)
    assert logged.failures[0]["completion_tokens"] > 0
    assert logged.failures[0]["response_cost"] > 0
    assert [(row["status"], row["completion_tokens"], row["spend"]) for row in rows] == [
        ("failure", logged.failures[0]["completion_tokens"], pytest.approx(logged.failures[0]["response_cost"]))
    ]


class _HoldsTheFailureLog(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(
            guardrail_name="holds-the-failure-log", event_hook=GuardrailEventHooks.logging_only, default_on=True
        )
        self.holding: Final = asyncio.Event()
        self.released: Final = asyncio.Event()

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        self.holding.set()
        await self.released.wait()
        return kwargs, result


@pytest.mark.parametrize(
    "error",
    [ValueError("chunk hook crashed"), HTTPException(status_code=400, detail="cedar is not allowed")],
    ids=["crash", "proxy-error"],
)
@pytest.mark.asyncio
async def test_a_chunk_hook_error_after_the_stream_ended_bills_one_failure_without_a_499_when_the_client_hangs_up(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    hold: Final = _HoldsTheFailureLog()
    logged: Final = _LoggedEvents()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    monkeypatch.setattr(database, "spend_log_transactions", [])
    monkeypatch.setattr(litellm, "callbacks", [_HoldsTheWholeStream(), _CrashesOnCedar(error), ProxyDBLogger(), logged])
    monkeypatch.setattr(ps, "proxy_logging_obj", proxy_logging)
    monkeypatch.setattr(ps, "prisma_client", database)
    stream: Final = await litellm.acompletion(
        model="openai/gpt-6-luna",
        messages=[{"role": "user", "content": "name four trees"}],
        stream=True,
        mock_response=_FULL_REPLY,
    )
    assert isinstance(stream, CustomStreamWrapper)
    monkeypatch.setattr(litellm, "_async_failure_callback", [hold, *litellm._async_failure_callback])
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=_VIRTUAL_KEY, user_id="u", request_route="/v1/chat/completions")
    request_data: Final[dict[str, object]] = {"litellm_logging_obj": stream.logging_obj, "model": "openai/gpt-6-luna"}
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        stream, "acompletion", user_api_key_dict, stream.logging_obj
    )
    hung_up: Final = asyncio.Event()

    async def _receive() -> dict[str, object]:
        return {"type": "http.disconnect"} if hung_up.is_set() else {"type": "http.request", "body": b""}

    request: Final = Request(
        {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}, receive=_receive
    )

    async def _client() -> None:
        async for _ in async_data_generator(
            response=stream, user_api_key_dict=user_api_key_dict, request_data=request_data, request=request
        ):
            pass

    client: Final = asyncio.ensure_future(_client())
    try:
        await asyncio.wait_for(hold.holding.wait(), timeout=10)
        hung_up.set()
        client.cancel()
        _ = await asyncio.wait((client,), timeout=30)
        assert client.cancelled()
    finally:
        hold.released.set()
    await GLOBAL_LOGGING_WORKER.flush()
    await drain_logging_tasks()

    rows: Final = tuple(database.spend_log_transactions)
    assert (logged.successes, [failure["error_information"].get("error_class") for failure in logged.failures]) == (
        (),
        [type(error).__name__],
    )
    assert logged.failures[0]["completion_tokens"] > 0
    assert [(row["status"], row["completion_tokens"], row["spend"]) for row in rows] == [
        ("failure", logged.failures[0]["completion_tokens"], pytest.approx(logged.failures[0]["response_cost"]))
    ]
    assert rows[0]["spend"] > 0


@pytest.mark.asyncio
async def test_a_provider_failure_counted_in_a_worker_thread_is_billed_when_a_keepalive_stream_closes_mid_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logged: Final = _LoggedEvents()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    monkeypatch.setattr(database, "spend_log_transactions", [])
    monkeypatch.setattr(litellm, "callbacks", [ProxyDBLogger(), logged])
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)
    monkeypatch.setattr(ps, "proxy_logging_obj", proxy_logging)
    monkeypatch.setattr(ps, "prisma_client", database)
    monkeypatch.setattr(ps, "llm_router", None)
    opened: Final = await litellm.acompletion(
        model="openai/gpt-6-luna",
        messages=[{"role": "user", "content": "name four trees"}],
        stream=True,
        mock_response=_FULL_REPLY,
    )
    assert isinstance(opened, CustomStreamWrapper)
    counting: Final = threading.Event()
    counted: Final = threading.Event()

    def count_prompt_tokens() -> int:
        counting.set()
        counted.wait(timeout=10)
        return 7

    async def provider() -> AsyncIterator[ModelResponseStream]:
        yield _simple_chunk(model="gpt-6-luna", content="amber ")
        yield _simple_chunk(model="gpt-6-luna", content="birch ")
        raise litellm.InternalServerError(message="provider dropped", llm_provider="openai", model="gpt-6-luna")

    stream: Final = CustomStreamWrapper(
        completion_stream=provider(),
        model="gpt-6-luna",
        custom_llm_provider="openai",
        logging_obj=opened.logging_obj,
        count_prompt_tokens=count_prompt_tokens,
    )
    client: Final = async_data_generator(
        response=stream,
        user_api_key_dict=UserAPIKeyAuth(api_key=_VIRTUAL_KEY, user_id="u", request_route="/v1/chat/completions"),
        request_data={"litellm_logging_obj": stream.logging_obj, "model": "openai/gpt-6-luna"},
    )
    frames: Final[list[str]] = []
    try:
        async for frame in client:
            frames.append(frame)
            if frame == ": ping\n\n" and counting.is_set():
                break
    finally:
        counted.set()
        await client.aclose()
    await GLOBAL_LOGGING_WORKER.flush()
    await drain_logging_tasks()

    rows: Final = tuple(database.spend_log_transactions)
    assert frames[-1] == ": ping\n\n"
    assert len(logged.failures) == 1
    assert [(row["status"], row["spend"]) for row in rows] == [
        ("failure", pytest.approx(logged.failures[0]["response_cost"]))
    ]
    assert rows[0]["spend"] > 0


_RESPONSE_IN_PROGRESS: Final = MappingProxyType(
    {
        "id": "resp_refused",
        "object": "response",
        "created_at": 1700000000.0,
        "model": "gpt-5.4-nano",
        "status": "in_progress",
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
)
_PROVIDER_USAGE_AFTER_THE_HANG_UP: Final = MappingProxyType(
    {"input_tokens": 1200, "output_tokens": 900, "total_tokens": 2100}
)


def _responses_frame(event: Mapping[str, object]) -> bytes:
    return f"data: {json.dumps(event, default=dict)}\n\n".encode()


class _ProviderStillGenerating:
    def __init__(self) -> None:
        self.headers: Final[Mapping[str, str]] = MappingProxyType({})
        self.finish: Final = asyncio.Event()

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        yield _responses_frame({"type": "response.created", "sequence_number": 0, "response": _RESPONSE_IN_PROGRESS})
        yield _responses_frame(
            {
                "type": "response.output_text.delta",
                "sequence_number": 1,
                "item_id": "msg_refused",
                "output_index": 0,
                "content_index": 0,
                "delta": "amber birch ",
            }
        )
        await self.finish.wait()
        yield _responses_frame(
            {
                "type": "response.completed",
                "sequence_number": 2,
                "response": {
                    **_RESPONSE_IN_PROGRESS,
                    "status": "completed",
                    "usage": _PROVIDER_USAGE_AFTER_THE_HANG_UP,
                },
            }
        )

    async def aclose(self) -> None:
        return None


class _RefusesServedText(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="refuses-served-text", event_hook=GuardrailEventHooks.post_call, default_on=True)
        self.refused: Final = asyncio.Event()

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncIterator[object]:
        async for event in response:
            yield event
            if getattr(event, "type", None) == ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA:
                self.refused.set()
                raise HTTPException(status_code=400, detail="birch is not allowed")


class _FailureHooksSeen(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.errors: tuple[str, ...] = ()
        self.answered: tuple[tuple[str, object], ...] = ()

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.errors = (*self.errors, type(original_exception).__name__)
        self.answered = (
            *self.answered,
            (type(original_exception).__name__, getattr(original_exception, "status_code", None)),
        )


class _SpendRow(BaseModel, frozen=True):
    status: str
    completion_tokens: int
    spend: float


class _QueuedSpend(BaseModel, frozen=True):
    entity_type: Litellm_EntityType
    response_cost: float | None = None


@dataclass(frozen=True, slots=True)
class _RefusedStreamOutcome:
    successes: tuple[StandardLoggingPayload, ...]
    failures: tuple[StandardLoggingPayload, ...]
    failure_hooks: tuple[str, ...]
    rows: tuple[_SpendRow, ...]
    key_charges: tuple[float, ...]
    failure_hooks_answered: tuple[tuple[str, object], ...] = ()
    budget_counters: Mapping[str, float] = MappingProxyType({})


async def _hang_up_on_a_refused_responses_stream(
    monkeypatch: pytest.MonkeyPatch, drains_to_provider_usage: bool
) -> _RefusedStreamOutcome:
    import threading

    from litellm.constants import TOKEN_COUNTER_MAX_CONCURRENT_COUNTS
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.token_counter import offload_token_count
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.proxy.utils import hash_token
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

    guardrail: Final = _RefusesServedText()
    logged: Final = _LoggedEvents()
    failure_hooks: Final = _FailureHooksSeen()
    db_logger: Final = ProxyDBLogger()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    written_rows: Final[list[object]] = []
    monkeypatch.setattr(database, "spend_log_transactions", written_rows)
    monkeypatch.setattr(litellm, "callbacks", [guardrail, failure_hooks, db_logger])
    monkeypatch.setattr(litellm, "_async_success_callback", [logged, db_logger])
    monkeypatch.setattr(litellm, "_async_failure_callback", [logged])
    monkeypatch.setattr(ps, "proxy_logging_obj", proxy_logging)
    monkeypatch.setattr(ps, "prisma_client", database)
    monkeypatch.setitem(ps.general_settings, "use_spend_logs_ledger", False)
    logging_obj: Final = Logging(
        model="gpt-5.4-nano",
        messages=[{"role": "user", "content": "name four trees"}],
        stream=True,
        call_type="aresponses",
        start_time=datetime.now(timezone.utc),
        litellm_call_id="refused-responses-hang-up",
        function_id="refused-responses-hang-up",
    )
    logging_obj.update_environment_variables(
        model="gpt-5.4-nano",
        optional_params={"stream": True},
        litellm_params={
            "custom_llm_provider": "openai",
            "aresponses": True,
            "metadata": {"user_api_key": hash_token(_VIRTUAL_KEY), "user_api_key_user_id": "u"},
        },
    )
    provider: Final = _ProviderStillGenerating()
    stream: Final = ResponsesAPIStreamingIterator(
        response=provider,  # pyright: ignore[reportArgumentType]  # the iterator reads only headers, aiter_bytes and aclose
        model="gpt-5.4-nano",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"model": "gpt-5.4-nano", "input": "name four trees"},
        custom_llm_provider="openai",
    )
    if drains_to_provider_usage:
        stream.outlive_consumer_until_settled()
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=_VIRTUAL_KEY, user_id="u", request_route="/v1/responses")
    request_data: Final[dict[str, object]] = {"litellm_logging_obj": logging_obj, "model": "gpt-5.4-nano"}
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        stream, "aresponses", user_api_key_dict, logging_obj
    )

    async def _client() -> None:
        async for _ in async_data_generator(
            response=stream,
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
            responses_stream_errors=True,
        ):
            pass

    counting_released: Final = threading.Event()
    counts_in_flight: Final = [
        asyncio.ensure_future(offload_token_count(counting_released.wait)())
        for _ in range(TOKEN_COUNTER_MAX_CONCURRENT_COUNTS)
    ]
    client: Final = asyncio.ensure_future(_client())
    try:
        await asyncio.wait_for(guardrail.refused.wait(), timeout=10)
        await asyncio.sleep(0.1)
        client.cancel()
        counting_released.set()
        provider.finish.set()
        _ = await asyncio.wait((client,), timeout=30)
        assert client.cancelled()
    finally:
        counting_released.set()
        provider.finish.set()
        await asyncio.gather(*counts_in_flight)
    await GLOBAL_LOGGING_WORKER.flush()
    await drain_logging_tasks()
    await drain_logging_tasks()
    spend_queue: Final = proxy_logging.db_spend_update_writer.spend_update_queue
    flushed: Final[list[object]] = await spend_queue.flush_all_updates_from_in_memory_queue()
    queued: Final = TypeAdapter(tuple[_QueuedSpend, ...]).validate_python(flushed)
    return _RefusedStreamOutcome(
        successes=logged.successes,
        failures=logged.failures,
        failure_hooks=failure_hooks.errors,
        rows=TypeAdapter(tuple[_SpendRow, ...]).validate_python(written_rows),
        key_charges=tuple(item.response_cost or 0.0 for item in queued if item.entity_type == Litellm_EntityType.KEY),
    )


@pytest.mark.parametrize(
    "drains_to_provider_usage", [True, False], ids=["drained-to-provider-usage", "billed-on-what-was-sent"]
)
@pytest.mark.asyncio
async def test_a_refused_responses_stream_the_client_hangs_up_on_logs_one_499_success_and_no_failure(
    monkeypatch: pytest.MonkeyPatch, drains_to_provider_usage: bool
) -> None:
    hang_up: Final = await _hang_up_on_a_refused_responses_stream(monkeypatch, drains_to_provider_usage)

    assert (hang_up.failures, hang_up.failure_hooks) == ((), ())
    (success,) = hang_up.successes
    assert success["error_information"].get("error_class") == "ClientDisconnected"
    assert success["response_cost"] > 0
    if drains_to_provider_usage:
        assert (success["prompt_tokens"], success["completion_tokens"]) == (1200, 900)
    else:
        assert success["completion_tokens"] > 0
    assert [(row.status, row.completion_tokens) for row in hang_up.rows] == [("success", success["completion_tokens"])]


@pytest.mark.parametrize(
    "drains_to_provider_usage", [True, False], ids=["drained-to-provider-usage", "billed-on-what-was-sent"]
)
@pytest.mark.asyncio
async def test_a_refused_responses_stream_the_client_hangs_up_on_charges_the_key_what_its_one_spend_row_bills(
    monkeypatch: pytest.MonkeyPatch, drains_to_provider_usage: bool
) -> None:
    hang_up: Final = await _hang_up_on_a_refused_responses_stream(monkeypatch, drains_to_provider_usage)

    assert sum(hang_up.key_charges) > 0
    assert [row.spend for row in hang_up.rows] == [sum(hang_up.key_charges)]


_LUNA_API_BASE: Final = "https://luna.example.com/v1"


def _chat_event(text: str, finish_reason: str | None = None) -> bytes:
    event: Final = {
        "id": "chatcmpl-refused",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-6-luna",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(event)}\n\n".encode()


class _ServesTwoChatEvents(httpx.AsyncByteStream):
    def __init__(self, then_drops: bool) -> None:
        self.then_drops: Final = then_drops

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _chat_event("amber ")
        yield _chat_event("birch ")
        if self.then_drops:
            raise httpx.ReadError("the provider dropped the connection")
        yield _chat_event("", finish_reason="stop")
        yield b"data: [DONE]\n\n"


def _serve_two_chat_events(respx_mock: respx.MockRouter, then_drops: bool) -> None:
    respx_mock.post(f"{_LUNA_API_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200, stream=_ServesTwoChatEvents(then_drops), headers={"content-type": "text/event-stream"}
        )
    )


class _RefusesOnceTheProviderDrops(CustomGuardrail):
    def __init__(self, hung_up: asyncio.Event, waits_for_the_hang_up: bool) -> None:
        super().__init__(
            guardrail_name="refuses-once-the-provider-drops", event_hook=GuardrailEventHooks.post_call, default_on=True
        )
        self.hung_up: Final = hung_up
        self.waits_for_the_hang_up: Final = waits_for_the_hang_up

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncIterator[object]:
        try:
            async for chunk in response:
                yield chunk
        except Exception:
            self.hung_up.set()
            if self.waits_for_the_hang_up:
                await self._wait_for_the_hang_up()
            raise HTTPException(status_code=400, detail="cedar is not allowed")

    @staticmethod
    async def _wait_for_the_hang_up() -> None:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            current: Final = asyncio.current_task()
            if current is not None:
                current.uncancel()


class _RefusesOnceTheStreamEnds(CustomLogger):
    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncIterator[object]:
        async for chunk in response:
            yield chunk
        raise HTTPException(status_code=400, detail="cedar is not allowed")


async def _receive_until_the_client_hangs_up(hung_up: asyncio.Event) -> dict[str, object]:
    await hung_up.wait()
    return {"type": "http.disconnect"}


async def _serve_until_the_client_hangs_up(response: StreamingResponse, hung_up: asyncio.Event) -> None:
    async def send(message: Mapping[str, object]) -> None:
        return None

    await response(
        {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "headers": []},
        partial(_receive_until_the_client_hangs_up, hung_up),
        send,
    )


async def _open_luna_stream(routed: bool, metadata: Mapping[str, object]) -> CustomStreamWrapper:
    messages: Final = [{"role": "user", "content": "name four trees"}]
    if not routed:
        direct: Final = await litellm.acompletion(
            model="openai/gpt-6-luna",
            api_base=_LUNA_API_BASE,
            api_key="<API_KEY>",
            messages=messages,
            stream=True,
            metadata=dict(metadata),
        )
        assert isinstance(direct, CustomStreamWrapper)
        return direct
    router: Final = Router(
        model_list=[
            {
                "model_name": "luna",
                "litellm_params": {"model": "openai/gpt-6-luna", "api_key": "<API_KEY>", "api_base": _LUNA_API_BASE},
            }
        ]
    )
    routed_stream: Final = await router.acompletion(
        model="luna", messages=messages, stream=True, metadata=dict(metadata)
    )
    assert isinstance(routed_stream, CustomStreamWrapper)
    return routed_stream


async def _serve_a_refused_chat_stream(
    monkeypatch: pytest.MonkeyPatch,
    refusing_hook: CustomLogger,
    hung_up: asyncio.Event,
    routed: bool = False,
    hooks_after_the_spend_writer: tuple[CustomLogger, ...] = (),
) -> _RefusedStreamOutcome:
    from litellm.proxy.utils import hash_token

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    logged: Final = _LoggedEvents()
    failure_hooks: Final = _FailureHooksSeen()
    db_logger: Final = ProxyDBLogger()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    written_rows: Final[list[object]] = []
    monkeypatch.setattr(database, "spend_log_transactions", written_rows)
    monkeypatch.setattr(
        litellm, "callbacks", [refusing_hook, failure_hooks, db_logger, *hooks_after_the_spend_writer, logged]
    )
    monkeypatch.setattr(ps, "proxy_logging_obj", proxy_logging)
    monkeypatch.setattr(ps, "prisma_client", database)
    monkeypatch.setitem(ps.general_settings, "use_spend_logs_ledger", False)
    stream: Final = await _open_luna_stream(
        routed, {"user_api_key": hash_token(_VIRTUAL_KEY), "user_api_key_user_id": "u"}
    )
    served: Final = await create_response(
        async_data_generator(
            response=stream,
            user_api_key_dict=UserAPIKeyAuth(api_key=_VIRTUAL_KEY, user_id="u", request_route="/v1/chat/completions"),
            request_data={"litellm_logging_obj": stream.logging_obj, "model": "openai/gpt-6-luna", "metadata": {}},
            request=Request(
                {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []},
                receive=partial(_receive_until_the_client_hangs_up, hung_up),
            ),
        ),
        "text/event-stream",
        {},
    )
    assert isinstance(served, StreamingResponse)
    await asyncio.wait_for(_serve_until_the_client_hangs_up(served, hung_up), timeout=30)
    await GLOBAL_LOGGING_WORKER.flush()
    await drain_logging_tasks()
    await drain_logging_tasks()
    spend_queue: Final = proxy_logging.db_spend_update_writer.spend_update_queue
    flushed: Final[list[object]] = await spend_queue.flush_all_updates_from_in_memory_queue()
    queued: Final = TypeAdapter(tuple[_QueuedSpend, ...]).validate_python(flushed)
    return _RefusedStreamOutcome(
        successes=logged.successes,
        failures=logged.failures,
        failure_hooks=failure_hooks.errors,
        rows=TypeAdapter(tuple[_SpendRow, ...]).validate_python(written_rows),
        key_charges=tuple(item.response_cost or 0.0 for item in queued if item.entity_type == Litellm_EntityType.KEY),
    )


@pytest.mark.parametrize("routed", [False, True], ids=["direct", "routed"])
@pytest.mark.parametrize("waits_for_the_hang_up", [False, True], ids=["hangs-up-as-it-refuses", "refuses-after"])
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_chat_stream_the_provider_cut_and_a_guardrail_refused_bills_its_failure_row_alone_on_a_hang_up(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, waits_for_the_hang_up: bool, routed: bool
) -> None:
    _serve_two_chat_events(respx_mock, then_drops=True)
    hung_up: Final = asyncio.Event()

    outcome: Final = await _serve_a_refused_chat_stream(
        monkeypatch, _RefusesOnceTheProviderDrops(hung_up, waits_for_the_hang_up), hung_up, routed
    )

    refusal: Final = outcome.failures[-1]
    assert outcome.successes == ()
    assert outcome.failure_hooks == ("HTTPException",)
    assert refusal["error_information"].get("error_class") == "HTTPException"
    assert refusal["completion_tokens"] > 0
    assert [(row.status, row.completion_tokens) for row in outcome.rows] == [("failure", refusal["completion_tokens"])]
    assert sum(outcome.key_charges) == pytest.approx(refusal["response_cost"])


class _HangsUpWhileTheProviderCutIsReported(CustomLogger):
    def __init__(self, hung_up: asyncio.Event) -> None:
        super().__init__()
        self.hung_up: Final = hung_up

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.hung_up.set()
        await asyncio.sleep(0.5)


@pytest.mark.parametrize(
    "hangs_up_before_its_row_is_written", [True, False], ids=["before-the-failure-row", "after-the-failure-row"]
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_chat_stream_the_provider_cut_bills_one_failure_row_when_the_client_hangs_up_as_the_cut_is_reported(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, hangs_up_before_its_row_is_written: bool
) -> None:
    _serve_two_chat_events(respx_mock, then_drops=True)
    hung_up: Final = asyncio.Event()
    hangs_up: Final = _HangsUpWhileTheProviderCutIsReported(hung_up)

    outcome: Final = await (
        _serve_a_refused_chat_stream(monkeypatch, hangs_up, hung_up)
        if hangs_up_before_its_row_is_written
        else _serve_a_refused_chat_stream(
            monkeypatch, CustomLogger(), hung_up, hooks_after_the_spend_writer=(hangs_up,)
        )
    )

    (cut,) = outcome.failures
    assert outcome.successes == ()
    assert len(outcome.failure_hooks) == 1
    assert cut["completion_tokens"] > 0
    assert [(row.status, row.completion_tokens) for row in outcome.rows] == [("failure", cut["completion_tokens"])]
    assert sum(outcome.key_charges) == pytest.approx(cut["response_cost"])


class _DropsAsTheClientHangsUp(httpx.AsyncByteStream):
    def __init__(self, hung_up: asyncio.Event) -> None:
        self.hung_up: Final = hung_up

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _chat_event("amber ")
        yield _chat_event("birch ")
        self.hung_up.set()
        raise httpx.ReadError("the provider dropped the connection")


class _ReportsAfterTheHangUpIsCleanedUp(CustomLogger):
    def __init__(self, cleaned_up: asyncio.Event) -> None:
        super().__init__()
        self.cleaned_up: Final = cleaned_up

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        await self.cleaned_up.wait()


async def _key_with_a_budget_reservation(
    monkeypatch: pytest.MonkeyPatch,
    key_cache: UserApiKeyCache,
    proxy_logging: ProxyLogging,
    router: Router,
    route: str,
) -> UserAPIKeyAuth:
    from litellm.proxy.spend_tracking.budget_reservation import reserve_budget_for_request
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.redis.stores.connection import connect
    from litellm.redis.stores.spend_counters import SpendCounterStore
    from tests.unit.proxy.spend_tracking.native_budgets_replica import install_native_owner

    store: Final = SpendCounterStore(connect(None).spend_counters())
    monkeypatch.setattr(ps, "spend_counter_store", store)
    monkeypatch.setattr(ps, "user_api_key_cache", key_cache)
    install_native_owner(store)
    key: Final = UserAPIKeyAuth(
        api_key=_VIRTUAL_KEY,
        token="hashed-key",
        user_id="u",
        request_route=route,
        max_budget=1.0,
        spend=0.0,
    )
    await key_cache.async_set_cache(key=AuthObject.virtual_key("hashed-key"), value=key)
    reservation: Final = await reserve_budget_for_request(
        request_body={**_FOUR_TREES_STREAM, "max_tokens": 64},
        route=route,
        llm_router=router,
        valid_token=key,
        team_object=None,
        user_object=None,
        prisma_client=None,
        user_api_key_cache=key_cache,
        proxy_logging_obj=proxy_logging,
    )
    assert reservation is not None
    return key.model_copy(update={"budget_reservation": reservation})


async def _hang_up_while_the_cut_is_counted(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    route_type: Literal["acompletion", "anthropic_messages"],
    *,
    client_hangs_up: bool = True,
    failure_hook_waits_for_the_hang_up_cleanup: bool = False,
    held_by_a_guardrail: bool = False,
) -> _RefusedStreamOutcome:
    import threading

    from litellm.constants import TOKEN_COUNTER_MAX_CONCURRENT_COUNTS
    from litellm.litellm_core_utils.token_counter import offload_token_count

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    dropped: Final = asyncio.Event()
    hung_up: Final = dropped if client_hangs_up else asyncio.Event()
    cleaned_up: Final = asyncio.Event()
    respx_mock.post(f"{_LUNA_API_BASE}/chat/completions", name="luna-drops").mock(
        return_value=httpx.Response(
            200, stream=_DropsAsTheClientHangsUp(dropped), headers={"content-type": "text/event-stream"}
        )
    )
    logged: Final = _LoggedEvents()
    failure_hooks: Final = _FailureHooksSeen()
    key_cache: Final = UserApiKeyCache()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=key_cache)
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    written_rows: Final[list[object]] = []
    monkeypatch.setattr(database, "spend_log_transactions", written_rows)
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            *((_HoldsTheWholeStream(),) if held_by_a_guardrail else ()),
            failure_hooks,
            *((_ReportsAfterTheHangUpIsCleanedUp(cleaned_up),) if failure_hook_waits_for_the_hang_up_cleanup else ()),
            ProxyDBLogger(),
            logged,
        ],
    )
    router: Final = _luna_router({"model": "openai/gpt-6-luna", "api_key": "<API_KEY>", "api_base": _LUNA_API_BASE})
    for name, value in (
        ("proxy_logging_obj", proxy_logging),
        ("llm_router", router),
        ("prisma_client", database),
        ("general_settings", {"use_spend_logs_ledger": False}),
    ):
        monkeypatch.setattr(ps, name, value)
    key: Final = await _key_with_a_budget_reservation(
        monkeypatch, key_cache, proxy_logging, router, _ROUTE_PATHS[route_type]
    )
    served: Final = await ProxyBaseLLMRequestProcessing(
        data={**_FOUR_TREES_STREAM, "max_tokens": 64}
    ).base_process_llm_request(
        request=Request(
            {"type": "http", "method": "POST", "path": _ROUTE_PATHS[route_type], "headers": []},
            receive=partial(_receive_until_the_client_hangs_up, hung_up),
        ),
        fastapi_response=Response(),
        user_api_key_dict=key,
        route_type=route_type,
        proxy_logging_obj=proxy_logging,
        general_settings={},
        proxy_config=ps.ProxyConfig(),
        select_data_generator=select_data_generator,
        llm_router=router,
    )
    assert isinstance(served, StreamingResponse) or (isinstance(served, Response) and served.status_code == 499)
    counting_released: Final = threading.Event()
    counts_in_flight: Final = [
        asyncio.ensure_future(offload_token_count(counting_released.wait)())
        for _ in range(TOKEN_COUNTER_MAX_CONCURRENT_COUNTS)
    ]
    serving: Final = asyncio.ensure_future(
        _serve_until_the_client_hangs_up(served, hung_up) if isinstance(served, StreamingResponse) else asyncio.sleep(0)
    )
    try:
        await asyncio.wait_for(dropped.wait(), timeout=10)
        await asyncio.sleep(0.1)
    finally:
        counting_released.set()
        await asyncio.gather(*counts_in_flight)
    await asyncio.wait_for(serving, timeout=30)
    cleaned_up.set()
    hung_up.set()
    return await _hang_up_outcome(proxy_logging, logged, failure_hooks, written_rows)


async def _hang_up_outcome(
    proxy_logging: ProxyLogging,
    logged: _LoggedEvents,
    failure_hooks: _FailureHooksSeen,
    written_rows: Sequence[object],
) -> _RefusedStreamOutcome:
    await GLOBAL_LOGGING_WORKER.flush()
    await drain_logging_tasks()
    await drain_logging_tasks()
    spend_queue: Final = proxy_logging.db_spend_update_writer.spend_update_queue
    flushed: Final[list[object]] = await spend_queue.flush_all_updates_from_in_memory_queue()
    queued: Final = TypeAdapter(tuple[_QueuedSpend, ...]).validate_python(flushed)
    return _RefusedStreamOutcome(
        successes=logged.successes,
        failures=logged.failures,
        failure_hooks=failure_hooks.errors,
        rows=TypeAdapter(tuple[_SpendRow, ...]).validate_python(written_rows),
        key_charges=tuple(item.response_cost or 0.0 for item in queued if item.entity_type == Litellm_EntityType.KEY),
        failure_hooks_answered=failure_hooks.answered,
        budget_counters=MappingProxyType(
            {counter.split(":")[1]: spend for counter, spend in ps.spend_counter_store.snapshot().items()}
        ),
    )


def _anthropic_api_overloaded_before_content() -> web.Application:
    async def messages(request: web.Request) -> web.Response:
        return web.Response(
            text=_FOUR_TREES_AS_ANTHROPIC_MESSAGE_EVENTS.partition("event: content_block_start")[0]
            + "event: error\n"
            + f"data: {json.dumps({'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'Overloaded'}})}\n\n",
            content_type="text/event-stream",
        )

    app: Final = web.Application()
    app.router.add_post("/v1/messages", messages)
    return app


async def _until_a_failure_is_logged(logged: _LoggedEvents) -> None:
    while not logged.failures:
        await asyncio.sleep(0.01)


class _FailuresSeenWeakly(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: tuple[weakref.ref[Exception], ...] = ()

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        failure: Final = kwargs["exception"]
        assert isinstance(failure, Exception)
        self.failures = (*self.failures, weakref.ref(failure))


@pytest.mark.usefixtures("native_budgets_on")
@pytest.mark.asyncio
async def test_a_hang_up_while_a_messages_stream_waits_to_retry_an_overloaded_attempt_bills_its_failure_row_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    hung_up: Final = asyncio.Event()
    logged: Final = _LoggedEvents()
    failure_hooks: Final = _FailureHooksSeen()
    dispatched: Final = _FailuresSeenWeakly()
    key_cache: Final = UserApiKeyCache()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=key_cache)
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    written_rows: Final[list[object]] = []
    monkeypatch.setattr(database, "spend_log_transactions", written_rows)
    monkeypatch.setattr(litellm, "callbacks", [failure_hooks, ProxyDBLogger(), logged, dispatched])
    async with TestServer(_anthropic_api_overloaded_before_content()) as anthropic_api:
        router: Final = Router(
            model_list=[{"model_name": "luna", "litellm_params": _claude_at(anthropic_api)}],
            num_retries=1,
            retry_after=60,
        )
        for name, value in (
            ("proxy_logging_obj", proxy_logging),
            ("llm_router", router),
            ("prisma_client", database),
            ("general_settings", {"use_spend_logs_ledger": False}),
        ):
            monkeypatch.setattr(ps, name, value)
        key: Final = await _key_with_a_budget_reservation(
            monkeypatch, key_cache, proxy_logging, router, _ROUTE_PATHS["anthropic_messages"]
        )
        served: Final = await ProxyBaseLLMRequestProcessing(
            data={**_FOUR_TREES_STREAM, "max_tokens": 64}
        ).base_process_llm_request(
            request=Request(
                {"type": "http", "method": "POST", "path": _ROUTE_PATHS["anthropic_messages"], "headers": []},
                receive=partial(_receive_until_the_client_hangs_up, hung_up),
            ),
            fastapi_response=Response(),
            user_api_key_dict=key,
            route_type="anthropic_messages",
            proxy_logging_obj=proxy_logging,
            general_settings={},
            proxy_config=ps.ProxyConfig(),
            select_data_generator=select_data_generator,
            llm_router=router,
        )
        assert isinstance(served, StreamingResponse)
        serving: Final = asyncio.ensure_future(_serve_until_the_client_hangs_up(served, hung_up))
        await asyncio.wait_for(_until_a_failure_is_logged(logged), timeout=10)
        await GLOBAL_LOGGING_WORKER.flush()
        _ = gc.collect()
        gc.disable()
        try:
            hung_up.set()
            await asyncio.wait_for(serving, timeout=30)
            outcome: Final = await _hang_up_outcome(proxy_logging, logged, failure_hooks, written_rows)
            assert [failure() for failure in dispatched.failures] == [None]
        finally:
            gc.enable()

    (overloaded,) = outcome.failures
    assert overloaded["response_cost"] > 0
    assert outcome.failure_hooks == ("InternalServerError",)
    assert [(row.status, row.spend) for row in outcome.rows] == [
        ("failure", pytest.approx(overloaded["response_cost"]))
    ]
    assert sum(outcome.key_charges) == pytest.approx(overloaded["response_cost"])
    assert {name: round(spend / overloaded["response_cost"], 9) for name, spend in outcome.budget_counters.items()} == {
        "key": 1.0,
        "user": 1.0,
    }


@pytest.mark.parametrize("route_type", ["acompletion", "anthropic_messages"])
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_stream_the_provider_cut_keeps_its_failure_row_and_hook_when_the_client_hangs_up_mid_count(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    route_type: Literal["acompletion", "anthropic_messages"],
) -> None:
    outcome: Final = await _hang_up_while_the_cut_is_counted(monkeypatch, respx_mock, route_type)

    (cut,) = outcome.failures
    assert outcome.successes == ()
    assert len(outcome.failure_hooks) == 1
    assert cut["completion_tokens"] > 0
    assert [(row.status, row.completion_tokens) for row in outcome.rows] == [("failure", cut["completion_tokens"])]
    assert sum(outcome.key_charges) == pytest.approx(cut["response_cost"])


@pytest.mark.parametrize("held_by_a_guardrail", [False, True])
@pytest.mark.parametrize("failure_hook_waits_for_the_hang_up_cleanup", [False, True])
@pytest.mark.parametrize("route_type", ["acompletion", "anthropic_messages"])
@pytest.mark.usefixtures("native_budgets_on")
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_hang_up_after_a_provider_cut_moves_the_key_budget_once_at_the_failure_row_cost(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    route_type: Literal["acompletion", "anthropic_messages"],
    failure_hook_waits_for_the_hang_up_cleanup: bool,
    held_by_a_guardrail: bool,
) -> None:
    outcome: Final = await _hang_up_while_the_cut_is_counted(
        monkeypatch,
        respx_mock,
        route_type,
        failure_hook_waits_for_the_hang_up_cleanup=failure_hook_waits_for_the_hang_up_cleanup,
        held_by_a_guardrail=held_by_a_guardrail,
    )

    (cut,) = outcome.failures
    assert cut["response_cost"] > 0
    assert {name: round(spend / cut["response_cost"], 9) for name, spend in outcome.budget_counters.items()} == {
        "key": 1.0,
        "user": 1.0,
    }


@pytest.mark.parametrize("route_type", ["acompletion", "anthropic_messages"])
@pytest.mark.usefixtures("native_budgets_on")
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_hang_up_after_a_provider_cut_gives_the_failure_hook_the_error_a_connected_client_gets(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    route_type: Literal["acompletion", "anthropic_messages"],
) -> None:
    connected: Final = await _hang_up_while_the_cut_is_counted(
        monkeypatch, respx_mock, route_type, client_hangs_up=False
    )
    left: Final = await _hang_up_while_the_cut_is_counted(monkeypatch, respx_mock, route_type)

    assert len(connected.failure_hooks_answered) == 1
    assert left.failure_hooks_answered == connected.failure_hooks_answered


async def _a_messages_stream_the_provider_overloads(
    monkeypatch: pytest.MonkeyPatch, client_hangs_up: bool
) -> tuple[tuple[str, object], ...]:
    import time

    from litellm.litellm_core_utils.litellm_logging import Logging

    failure_hooks: Final = _FailureHooksSeen()
    monkeypatch.setattr(litellm, "callbacks", [failure_hooks])
    logging_obj: Final = Logging(
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "name four trees"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=time.time(),
        litellm_call_id="overloaded",
        function_id="overloaded",
    )
    overloaded: Final = litellm.InternalServerError(
        message="Overloaded", llm_provider="anthropic", model="claude-haiku-4-5", provider_status_code=529
    )
    reported: Final = asyncio.Event()
    relayed: Final = asyncio.Event()
    if not client_hangs_up:
        relayed.set()

    async def upstream() -> AsyncIterator[bytes]:
        yield b'event: message_start\ndata: {"type":"message_start"}\n\n'
        await logging_obj.dispatch_attempt_failure_handlers(overloaded, "")
        reported.set()
        await relayed.wait()
        raise overloaded

    async def drain() -> None:
        async for _ in ProxyBaseLLMRequestProcessing.async_sse_data_generator(
            response=upstream(),
            user_api_key_dict=UserAPIKeyAuth(api_key=_VIRTUAL_KEY),
            request_data={"model": "claude-haiku-4-5", "litellm_logging_obj": logging_obj},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        ):
            pass

    draining: Final = asyncio.ensure_future(drain())
    await asyncio.wait_for(reported.wait(), timeout=10)
    if client_hangs_up:
        draining.cancel()
    await asyncio.gather(draining, return_exceptions=True)
    await GLOBAL_LOGGING_WORKER.flush()
    await drain_logging_tasks()
    return failure_hooks.answered


@pytest.mark.asyncio
async def test_a_messages_stream_the_provider_overloads_gives_the_failure_hook_its_answered_status_after_a_hang_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connected: Final = await _a_messages_stream_the_provider_overloads(monkeypatch, client_hangs_up=False)
    left: Final = await _a_messages_stream_the_provider_overloads(monkeypatch, client_hangs_up=True)

    assert connected == (("InternalServerError", 529),)
    assert left == connected


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_chat_stream_refused_after_its_success_was_logged_charges_the_key_only_for_that_success(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _serve_two_chat_events(respx_mock, then_drops=False)

    outcome: Final = await _serve_a_refused_chat_stream(monkeypatch, _RefusesOnceTheStreamEnds(), asyncio.Event())

    (success,) = outcome.successes
    assert success["completion_tokens"] > 0
    assert outcome.failure_hooks == ("HTTPException",)
    assert [(row.status, row.spend) for row in outcome.rows] == [("success", success["response_cost"]), ("failure", 0)]
    assert sum(outcome.key_charges) == pytest.approx(success["response_cost"])


_LUNA_DEPLOYMENT_KEY: Final = "-".join(("sk", "luna", "deployment", "key"))


class _FailureCallbackInputs(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.inputs: tuple[Mapping[str, object], ...] = ()

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.inputs = (*self.inputs, dict(kwargs))


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_refused_chat_stream_logs_its_provider_call_without_the_deployment_credentials(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _serve_two_chat_events(respx_mock, then_drops=False)
    failure_inputs: Final = _FailureCallbackInputs()
    deployment: Final = {
        "model": "openai/gpt-6-luna",
        "api_key": _LUNA_DEPLOYMENT_KEY,
        "api_base": _LUNA_API_BASE,
        "extra_headers": {"x-gateway-auth": f"Bearer {_LUNA_DEPLOYMENT_KEY}"},
    }

    await _stream_through_the_proxy(
        monkeypatch,
        _luna_router(deployment),
        [_BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")), failure_inputs],
    )

    (refusal,) = failure_inputs.inputs
    logged_call: Final = {key: refusal.get(key) for key in ("api_key", "additional_args")}
    assert _LUNA_DEPLOYMENT_KEY not in json.dumps(logged_call, default=str)
    assert refusal["standard_logging_object"]["api_base"] == _LUNA_API_BASE
    assert LLMCallEvent.from_dict(refusal).reached_a_provider


_CUSTOM_AUTH_VALUE: Final = "-".join(("orchard", "gate", "pass", "7731"))


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_refused_chat_stream_keeps_its_raw_provider_request_out_of_the_failure_callbacks(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "log_raw_request_response", True)
    _serve_two_chat_events(respx_mock, then_drops=False)
    failure_inputs: Final = _FailureCallbackInputs()
    deployment: Final = {
        "model": "openai/gpt-6-luna",
        "api_key": _LUNA_DEPLOYMENT_KEY,
        "api_base": _LUNA_API_BASE,
        "extra_headers": {"x-custom-auth": _CUSTOM_AUTH_VALUE},
    }

    await _stream_through_the_proxy(
        monkeypatch,
        _luna_router(deployment),
        [_BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")), failure_inputs],
    )

    (refusal,) = failure_inputs.inputs
    logged_metadata: Final = cast(Mapping[str, object], refusal["litellm_params"])["metadata"]
    raw_request_snapshots: Final = (refusal.get("raw_request_typed_dict"), logged_metadata)
    assert respx_mock.calls.last.request.headers["x-custom-auth"] == _CUSTOM_AUTH_VALUE
    assert _CUSTOM_AUTH_VALUE not in json.dumps(raw_request_snapshots, default=str)


class _TurnsRawRequestLoggingOffMidStream(CustomLogger):
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__()
        self.monkeypatch: Final = monkeypatch

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncGenerator[object, None]:
        self.monkeypatch.setattr(litellm, "log_raw_request_response", False)
        async for chunk in response:
            yield chunk


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_refused_chat_stream_logs_no_raw_request_once_raw_request_logging_is_turned_off_mid_stream(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "log_raw_request_response", True)
    _serve_two_chat_events(respx_mock, then_drops=False)
    failure_inputs: Final = _FailureCallbackInputs()
    deployment: Final = {
        "model": "openai/gpt-6-luna",
        "api_key": _LUNA_DEPLOYMENT_KEY,
        "api_base": _LUNA_API_BASE,
        "extra_headers": {"x-custom-auth": _CUSTOM_AUTH_VALUE},
    }

    await _stream_through_the_proxy(
        monkeypatch,
        _luna_router(deployment),
        [
            _TurnsRawRequestLoggingOffMidStream(monkeypatch),
            _BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")),
            failure_inputs,
        ],
    )

    (refusal,) = failure_inputs.inputs
    logged_metadata: Final = cast(Mapping[str, object], refusal["litellm_params"])["metadata"]
    assert respx_mock.calls.last.request.headers["x-custom-auth"] == _CUSTOM_AUTH_VALUE
    assert "raw_request_typed_dict" not in refusal
    assert "raw_request" not in cast(Mapping[str, object], logged_metadata)


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_refused_chat_stream_logs_the_raw_request_of_no_provider_call_to_its_failure_callbacks(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging

    monkeypatch.setattr(litellm, "log_raw_request_response", True)
    _serve_two_chat_events(respx_mock, then_drops=False)
    failure_inputs: Final = _FailureCallbackInputs()
    no_provider_call: Final = Logging(
        model="gpt-6-luna",
        messages=[],
        stream=True,
        call_type="acompletion",
        start_time=None,
        litellm_call_id="no-provider-call",
        function_id="no-provider-call",
    )
    no_provider_call.update_environment_variables(
        litellm_params={"metadata": {"user_api_key_alias": "no-provider-call"}}, optional_params={}
    )
    no_provider_call.pre_call(input="", api_key="")

    await _stream_through_the_proxy(
        monkeypatch,
        _luna_router({**_CHAT_API_DEPLOYMENT, "api_base": _LUNA_API_BASE}),
        [_BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")), failure_inputs],
    )

    (refusal,) = failure_inputs.inputs
    logged_metadata: Final = cast(Mapping[str, object], refusal["litellm_params"])["metadata"]
    expected_metadata: Final = cast(Mapping[str, object], no_provider_call.model_call_details["litellm_params"])[
        "metadata"
    ]
    assert (refusal["raw_request_typed_dict"], cast(Mapping[str, object], logged_metadata)["raw_request"]) == (
        no_provider_call.model_call_details["raw_request_typed_dict"],
        cast(Mapping[str, object], expected_metadata)["raw_request"],
    )


class _RefusedStreamMarks(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.marks: tuple[tuple[str, Mapping[str, object]], ...] = ()

    def _record(self, event: str, kwargs: Mapping[str, object]) -> None:
        mark: Final = {key: value for key, value in kwargs.items() if key == LITELLM_LOGGING_PROXY_REFUSED_STREAM}
        self.marks = (*self.marks, (event, mark))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record("success", kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._record("failure", kwargs)


@pytest.mark.parametrize(
    ("refused", "marks"),
    [(False, {}), (True, {LITELLM_LOGGING_PROXY_REFUSED_STREAM: True})],
    ids=["provider-drops-the-stream", "guardrail-refuses-the-stream"],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_only_a_refused_stream_marks_its_failure_callbacks_as_refused(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, refused: bool, marks: Mapping[str, object]
) -> None:
    _serve_two_chat_events(respx_mock, then_drops=not refused)
    seen: Final = _RefusedStreamMarks()
    refusal: Final = (_BlocksTheStreamAtItsEnd(HTTPException(status_code=400, detail="cedar is not allowed")),)

    await _stream_through_the_proxy(
        monkeypatch,
        _luna_router({**_CHAT_API_DEPLOYMENT, "api_base": _LUNA_API_BASE}),
        [*(refusal if refused else ()), seen],
    )

    assert seen.marks
    assert seen.marks == tuple(("failure", marks) for _ in seen.marks)


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_success_after_a_failed_attempt_carries_no_refused_stream_mark(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _cut_the_chat_stream_before_its_first_word(respx_mock)
    _serve_the_full_reply_as_responses_events(respx_mock)
    seen: Final = _RefusedStreamMarks()

    await _stream_through_the_proxy(
        monkeypatch,
        _cut_luna_falling_back_to_bridged_luna(),
        [seen],
        {**_FOUR_TREES_STREAM, "model": "luna-primary"},
    )

    assert sorted(seen.marks, key=lambda seen_mark: seen_mark[0]) == [("failure", {}), ("success", {})]


# ---------------------------------------------------------------------------
# _format_streaming_sse_chunk
# ---------------------------------------------------------------------------


def test_format_streaming_sse_chunk_handles_bytes_and_str_shapes():
    bytes_out = _format_streaming_sse_chunk(b'{"a":1}')
    str_out = _format_streaming_sse_chunk('{"a":1}')

    snapshot = {
        "bytes_out": bytes_out,
        "str_out": str_out,
        "bytes_starts_with_data": bytes_out.startswith(b"data: "),
    }
    assert snapshot == {
        "bytes_out": b'data: {"a":1}\n\n',
        "str_out": 'data: {"a":1}\n\n',
        "bytes_starts_with_data": True,
    }


def test_format_streaming_sse_chunk_invalid_empty_string_still_wraps():
    """Edge case: empty string still gets the ``data: \\n\\n`` wrapping
    — clients expect SSE shape even on empty payloads."""
    result = _format_streaming_sse_chunk("")
    assert result == "data: \n\n"


# ---------------------------------------------------------------------------
# async_data_generator
# ---------------------------------------------------------------------------


def _patch_logging_flags(monkeypatch, needs_wrap=False, needs_per_chunk=False):
    monkeypatch.setattr(
        ps.proxy_logging_obj,
        "needs_iterator_wrap",
        lambda: needs_wrap,
    )
    monkeypatch.setattr(
        ps.proxy_logging_obj,
        "needs_per_chunk_streaming_hook",
        lambda: needs_per_chunk,
    )
    # ``_fire_deferred_stream_logging`` is a classmethod — patch the
    # underlying function so the no-wrap branch is a no-op rather than
    # touching real logging globals.
    monkeypatch.setattr(
        ps.ProxyLogging,
        "fire_deferred_stream_logging",
        staticmethod(lambda request_data: None),
    )


@pytest.mark.asyncio
async def test_async_data_generator_yields_sse_chunks_and_done(monkeypatch):
    _patch_logging_flags(monkeypatch)

    response = _async_iter([_simple_chunk(content="hello")])
    out = []
    async for line in async_data_generator(
        response=response,
        user_api_key_dict=_user_auth(),
        request_data={"model": "gpt-4"},
    ):
        out.append(line)

    assert out[-1] == "data: [DONE]\n\n"
    payload = json.loads(_sse_text(out[0]).removeprefix("data: ").removesuffix("\n\n"))
    assert normalize(payload) == {
        "id": "<VOLATILE>",
        "object": "chat.completion.chunk",
        "created": "<VOLATILE>",
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "hello"},
                "finish_reason": None,
            }
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_chunks", [0, 1], ids=["before_output", "after_output"])
async def test_async_data_generator_refunds_the_reservation_when_the_client_leaves_and_nothing_bills_the_stream(
    monkeypatch: pytest.MonkeyPatch, provider_chunks: int
) -> None:
    _patch_logging_flags(monkeypatch)
    waiting_on_provider: Final = asyncio.Event()

    async def provider() -> AsyncIterator[ModelResponseStream]:
        for _ in range(provider_chunks):
            yield _simple_chunk(content="partial")
        waiting_on_provider.set()
        await asyncio.Event().wait()
        yield _simple_chunk(content="never sent")

    auth: Final = UserAPIKeyAuth(
        api_key="sk-test-key", budget_reservation={"reserved_cost": 0.01, "input_cost": 0.0, "entries": []}
    )
    generator: Final = async_data_generator(response=provider(), user_api_key_dict=auth, request_data={"model": "gpt-4"})
    for _ in range(provider_chunks):
        await generator.__anext__()
    next_frame: Final = asyncio.ensure_future(generator.__anext__())
    await waiting_on_provider.wait()
    next_frame.cancel()
    with pytest.raises(asyncio.CancelledError):
        await next_frame

    assert auth.budget_reservation is not None
    assert auth.budget_reservation.get("finalized") is True


class _PartialBillingRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.billed_texts: Final[list[str]] = []  # mutable-ok: collects the billing events the stream dispatches
        self.billed: Final = asyncio.Event()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.billed_texts.append(litellm.get_response_string(response_obj))
        self.billed.set()


@pytest.mark.asyncio
async def test_a_stream_a_guardrail_buffered_leaves_its_reservation_to_the_partial_billing_when_the_client_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_logging_flags(monkeypatch, needs_wrap=True)
    recorder: Final = _PartialBillingRecorder()
    provider_stream: Final = await litellm.acompletion(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "count"}],
        mock_response="one two three four five six seven eight",
        stream=True,
        api_key="test-key",
    )
    provider_stream.logging_obj.dynamic_async_success_callbacks = [recorder]
    guardrail_holding_chunks: Final = asyncio.Event()

    async def buffering_guardrail(user_api_key_dict, response, request_data) -> AsyncIterator[object]:
        held: Final = [await response.__anext__() for _ in range(3)]
        guardrail_holding_chunks.set()
        await asyncio.Event().wait()
        for chunk in held:
            yield chunk

    monkeypatch.setattr(ps.proxy_logging_obj, "async_post_call_streaming_iterator_hook", buffering_guardrail)
    auth: Final = UserAPIKeyAuth(
        api_key="sk-test-key", budget_reservation={"reserved_cost": 0.01, "input_cost": 0.004, "entries": []}
    )
    generator: Final = async_data_generator(
        response=provider_stream,
        user_api_key_dict=auth,
        request_data={"model": "gpt-4o-mini", "litellm_logging_obj": provider_stream.logging_obj},
    )
    first_frame: Final = asyncio.ensure_future(generator.__anext__())
    await guardrail_holding_chunks.wait()
    first_frame.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_frame
    await asyncio.wait_for(recorder.billed.wait(), timeout=5)

    assert recorder.billed_texts == ["".join(chunk.choices[0].delta.content or "" for chunk in provider_stream.chunks)]
    assert recorder.billed_texts[0]
    assert auth.budget_reservation is not None
    assert auth.budget_reservation.get("finalized") is not True


_AZURE_CONTENT_FILTER_RESULTS: Final = {
    "hate": {"filtered": False, "severity": "safe"},
    "protected_material_text": {"detected": False, "filtered": False},
}


def _azure_chunk(choice_fields: dict[str, object], chunk_fields: dict[str, object]) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-azure",
        choices=[StreamingChoices(index=0, delta=Delta(content="Red"), **choice_fields)],
        created=0,
        model="gpt-4",
        object="chat.completion.chunk",
        **chunk_fields,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunk", "read_field", "sent"),
    [
        pytest.param(
            _azure_chunk({"content_filter_results": _AZURE_CONTENT_FILTER_RESULTS}, {}),
            lambda payload: payload["choices"][0]["content_filter_results"],
            _AZURE_CONTENT_FILTER_RESULTS,
            id="choice-content-filter-results",
        ),
        pytest.param(
            _azure_chunk({}, {"obfuscation": "Ab3"}),
            lambda payload: payload["obfuscation"],
            "Ab3",
            id="chunk-obfuscation",
        ),
        pytest.param(
            ModelResponseStream(
                id="chatcmpl-or",
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(content="Red", reasoning_details=[{"type": "reasoning.text", "text": "colors"}]),
                    )
                ],
                created=0,
                model="gpt-4",
                object="chat.completion.chunk",
            ),
            lambda payload: payload["choices"][0]["delta"]["reasoning_details"],
            [{"type": "reasoning.text", "text": "colors"}],
            id="delta-reasoning-details",
        ),
        pytest.param(
            ModelResponseStream(
                id="chatcmpl-resp",
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(content="Red", reasoning_items=[{"type": "reasoning", "id": "rs_1", "summary": []}]),
                    )
                ],
                created=0,
                model="gpt-4",
                object="chat.completion.chunk",
            ),
            lambda payload: payload["choices"][0]["delta"]["reasoning_items"],
            [{"type": "reasoning", "id": "rs_1", "summary": []}],
            id="delta-reasoning-items",
        ),
    ],
)
async def test_async_data_generator_sse_frame_keeps_provider_fields_on_a_text_chunk(
    monkeypatch, chunk: ModelResponseStream, read_field: Callable[[dict[str, object]], object], sent: object
):
    _patch_logging_flags(monkeypatch)

    out = [
        line
        async for line in async_data_generator(
            response=_async_iter([chunk]),
            user_api_key_dict=_user_auth(),
            request_data={"model": "gpt-4"},
        )
    ]

    assert read_field(json.loads(_sse_text(out[0]).removeprefix("data: ").removesuffix("\n\n"))) == sent


def _circular_dict() -> dict[str, object]:
    looped: Final[dict[str, object]] = {"keep": 1}  # mutable-ok: a circular dict has to be inserted into itself
    looped["self"] = looped
    return looped


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unencodable",
    [
        pytest.param(object(), id="unknown-type"),
        pytest.param(hashlib.sha256(b"trace").digest(), id="invalid-utf8-bytes"),
    ],
)
async def test_async_data_generator_streams_a_text_chunk_a_hook_tagged_with_a_value_json_cannot_encode(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, unencodable: object
) -> None:
    _patch_logging_flags(monkeypatch)
    chunk: Final = _azure_chunk({"content_filter_results": _AZURE_CONTENT_FILTER_RESULTS}, {"obfuscation": "Ab3"})
    setattr(chunk, "trace_chunk", unencodable)
    setattr(chunk.choices[0], "trace_choice", unencodable)
    setattr(chunk.choices[0].delta, "trace_delta", unencodable)

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        out: Final = [
            line
            async for line in async_data_generator(
                response=_async_iter([chunk]),
                user_api_key_dict=_user_auth(),
                request_data={"model": "gpt-4"},
            )
        ]

    payload: Final = json.loads(_sse_text(out[0]).removeprefix("data: ").removesuffix("\n\n"))
    assert payload["obfuscation"] == "Ab3"
    assert payload["choices"][0]["content_filter_results"] == _AZURE_CONTENT_FILTER_RESULTS
    assert payload["choices"][0]["delta"] == {"content": "Red"}
    assert "trace_chunk" not in payload
    assert "trace_choice" not in payload["choices"][0]
    assert all(name in caplog.text for name in ("trace_chunk", "trace_choice", "trace_delta"))


def test_serialize_streaming_chunk_keeps_lone_surrogates_a_provider_split_across_frames(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tool_call: Final = ChatCompletionDeltaToolCall(
        id="call_1", index=0, type="function", function=Function(name="get_weather", arguments='{"city": "Par\udc00is"}')
    )
    chunk: Final = ModelResponseStream(
        id="chatcmpl-split",
        choices=[StreamingChoices(index=0, delta=Delta(content="Hi \ud83d", tool_calls=[tool_call]))],
        created=0,
        model="gpt-4",
        object="chat.completion.chunk",
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        delta: Final = json.loads(_serialize_streaming_chunk(chunk))["choices"][0]["delta"]

    assert caplog.text == ""
    assert json.loads(_serialize_streaming_chunk(chunk))["choices"][0]["finish_reason"] is None
    assert delta["content"] == "Hi \ud83d"
    assert delta["tool_calls"][0]["id"] == "call_1"
    assert delta["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": '{"city": "Par\udc00is"}'}


def test_serialize_streaming_chunk_drops_only_the_nested_value_json_cannot_encode() -> None:
    digest: Final = hashlib.sha256(b"trace").digest()
    chunk: Final = ModelResponseStream(
        id="chatcmpl-nested",
        choices=[
            StreamingChoices(index=0, delta=Delta(content="a")),
            StreamingChoices(
                index=1, delta=Delta(content="b", provider_specific_fields={"citations": ["ok"], "raw": digest})
            ),
        ],
        created=0,
        model="gpt-4",
        object="chat.completion.chunk",
        usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )
    setattr(chunk.usage, "raw", digest)
    setattr(chunk, "trace_chunk", _circular_dict())

    payload: Final = json.loads(_serialize_streaming_chunk(chunk))

    assert payload["choices"][0] == {"index": 0, "delta": {"content": "a"}, "finish_reason": None}
    assert payload["choices"][1] == {
        "index": 1,
        "delta": {"content": "b", "provider_specific_fields": {"citations": ["ok"]}},
        "finish_reason": None,
    }
    assert payload["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    assert payload["trace_chunk"] == {"keep": 1}


def test_serialize_streaming_chunk_keeps_streaming_when_unencodable_values_sit_under_non_string_keys() -> None:
    chunk: Final = ModelResponseStream(
        id="chatcmpl-keys",
        choices=[StreamingChoices(index=0, delta=Delta(content="still streaming"))],
        created=0,
        model="gpt-4",
        object="chat.completion.chunk",
    )
    setattr(chunk, "by_index", {0: "kept", 1: object()})
    setattr(chunk, "mixed_keys", {"name": "x", 2: object()})
    setattr(chunk, "bytes_keys", {b"raw": object()})
    setattr(chunk, "read_only_view", MappingProxyType({"name": object()}))

    payload: Final = json.loads(_serialize_streaming_chunk(chunk))

    assert payload["choices"][0]["delta"] == {"content": "still streaming"}
    assert payload["by_index"] == {"0": "kept"}
    assert "mixed_keys" not in payload
    assert "bytes_keys" not in payload
    assert "read_only_view" not in payload


@pytest.mark.asyncio
async def test_async_data_generator_uses_response_fallback_metadata(monkeypatch):
    _patch_logging_flags(monkeypatch)

    response = _FakeStream(
        [_simple_chunk(model="openai/internal-fallback", content="hello")],
        hidden_params={
            "additional_headers": {
                "x-litellm-attempted-fallbacks": 1,
                "x-litellm-model-group": "fallback-model",
            }
        },
    )
    out = []
    async for line in async_data_generator(
        response=response,
        user_api_key_dict=_user_auth(),
        request_data={"model": "primary-model", "include_fallback_errors": True},
    ):
        out.append(line)

    payload = json.loads(_sse_text(out[0]).removeprefix("data: ").removesuffix("\n\n"))
    assert payload["model"] == "fallback-model"


@pytest.mark.asyncio
async def test_async_data_generator_uses_chunk_fallback_metadata(monkeypatch):
    _patch_logging_flags(monkeypatch)

    chunk = _simple_chunk(model="openai/internal-fallback", content="hello")
    chunk._hidden_params = {
        "additional_headers": {
            "x-litellm-attempted-fallbacks": 1,
            "x-litellm-model-group": "fallback-model",
        }
    }
    out = []
    async for line in async_data_generator(
        response=_async_iter([chunk]),
        user_api_key_dict=_user_auth(),
        request_data={"model": "primary-model"},
    ):
        out.append(line)

    payload = json.loads(_sse_text(out[0]).removeprefix("data: ").removesuffix("\n\n"))
    assert payload["model"] == "fallback-model"


@pytest.mark.asyncio
async def test_async_data_generator_switches_model_mid_stream_on_fallback(monkeypatch):
    """Pre-fallback chunks keep the client-requested model; once a chunk carries
    fallback metadata the model latches to the fallback group for the rest of the
    stream. This pins the client-visible mid-stream model change."""
    _patch_logging_flags(monkeypatch)

    primary_chunk = _simple_chunk(model="openai/internal-primary", content="hi")
    fallback_chunk = _simple_chunk(model="openai/internal-fallback", content="there")
    fallback_chunk._hidden_params = {
        "additional_headers": {
            "x-litellm-attempted-fallbacks": 1,
            "x-litellm-model-group": "fallback-model",
        }
    }
    out = []
    async for line in async_data_generator(
        response=_async_iter([primary_chunk, fallback_chunk]),
        user_api_key_dict=_user_auth(),
        request_data={"model": "primary-model"},
    ):
        out.append(line)

    first_payload = json.loads(_sse_text(out[0]).removeprefix("data: ").removesuffix("\n\n"))
    second_payload = json.loads(_sse_text(out[1]).removeprefix("data: ").removesuffix("\n\n"))
    assert first_payload["model"] == "primary-model"
    assert second_payload["model"] == "fallback-model"


@pytest.mark.asyncio
async def test_async_data_generator_emits_fallback_error_metadata_event(monkeypatch):
    _patch_logging_flags(monkeypatch)
    monkeypatch.setitem(ps.general_settings, "expose_fallback_errors_to_caller", True)

    fallback_errors = [
        {
            "message": "litellm.RateLimitError: upstream limited request",
            "type": "RateLimitError",
            "param": None,
            "code": "429",
        }
    ]
    response = _FakeStream(
        [_simple_chunk(model="openai/internal-fallback", content="hello")],
        hidden_params={
            "additional_headers": {
                "x-litellm-attempted-fallbacks": 1,
                "x-litellm-model-group": "fallback-model",
                "x-litellm-fallback-errors": json.dumps(fallback_errors),
            }
        },
    )
    out = []
    async for line in async_data_generator(
        response=response,
        user_api_key_dict=_user_auth(),
        request_data={"model": "primary-model", "include_fallback_errors": True},
    ):
        out.append(line)

    chunk_payload = json.loads(_sse_text(out[0]).removeprefix("data: ").removesuffix("\n\n"))
    assert chunk_payload["model"] == "fallback-model"
    assert isinstance(out[1], str)
    assert out[1].startswith("data: ")
    metadata_payload = json.loads(out[1].removeprefix("data: ").removesuffix("\n\n"))
    assert metadata_payload["choices"] == []
    assert metadata_payload["litellm_fallback"] == {
        "fallback_model": "fallback-model",
        "errors": fallback_errors,
    }
    assert metadata_payload["id"] == "litellm-fallback-metadata"
    assert metadata_payload["object"] == "chat.completion.chunk"
    assert metadata_payload["model"] == "fallback-model"
    assert isinstance(metadata_payload["created"], int)


@pytest.mark.asyncio
@pytest.mark.parametrize("return_raw_model_name", [False, True])
async def test_responses_stream_keeps_the_upstream_model_on_every_event_when_the_global_opt_out_is_on(
    monkeypatch: pytest.MonkeyPatch,
    return_raw_model_name: bool,
) -> None:
    _patch_logging_flags(monkeypatch)
    monkeypatch.setitem(ps.general_settings, "expose_fallback_errors_to_caller", True)
    monkeypatch.setitem(ps.general_settings, "return_raw_model_name", return_raw_model_name)
    fallback_errors: Final = [
        {"message": "litellm.RateLimitError: upstream limited request", "type": "RateLimitError", "code": "429"}
    ]
    response: Final = ResponsesAPIResponse(
        id="resp_fallback", created_at=1, model="openai/internal-fallback", output=[]
    )
    upstream: Final = _FakeStream(
        [
            ResponseCreatedEvent.model_validate(
                {"type": "response.created", "sequence_number": 0, "response": response}
            ),
            ResponseCompletedEvent.model_validate(
                {"type": "response.completed", "sequence_number": 1, "response": response}
            ),
        ],
        hidden_params={
            "additional_headers": {
                "x-litellm-attempted-fallbacks": 1,
                "x-litellm-model-group": "fallback-model",
                "x-litellm-fallback-errors": json.dumps(fallback_errors),
            }
        },
    )

    frames: Final = tuple(
        [
            frame.decode() if isinstance(frame, bytes) else frame
            async for frame in async_data_generator(
                response=upstream,
                user_api_key_dict=_user_auth(),
                request_data={"model": "primary-model", "include_fallback_errors": True},
                responses_stream_errors=True,
            )
        ]
    )
    payloads: Final = tuple(
        json.loads(next(line.removeprefix("data: ") for line in frame.splitlines() if line.startswith("data: ")))
        for frame in frames
        if frame != "data: [DONE]\n\n"
    )
    nested_models: Final = tuple(payload["response"]["model"] for payload in payloads if "response" in payload)

    assert tuple(payload.get("type") for payload in payloads) == (
        "response.created",
        "litellm.fallback_metadata",
        "response.completed",
    )
    assert {payload.get("model") for payload in payloads} == {None if return_raw_model_name else "fallback-model"}
    assert nested_models == (
        ("openai/internal-fallback",) * 2 if return_raw_model_name else ("fallback-model",) * 2
    )


@pytest.mark.asyncio
async def test_chat_stream_sends_fallback_metadata_in_place_of_a_stripped_usage_artifact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_logging_flags(monkeypatch)
    monkeypatch.setitem(ps.general_settings, "expose_fallback_errors_to_caller", True)
    fallback_errors: Final = [
        {"message": "litellm.RateLimitError: upstream limited request", "type": "RateLimitError", "code": "429"}
    ]
    usage_artifact: Final = ModelResponseStream(
        id="chatcmpl-test", choices=[], created=0, model="openai/internal-fallback", object="chat.completion.chunk"
    )
    upstream: Final = _FakeStream(
        [usage_artifact, _simple_chunk(model="openai/internal-fallback", content="hello")],
        hidden_params={
            "additional_headers": {
                "x-litellm-attempted-fallbacks": 1,
                "x-litellm-model-group": "fallback-model",
                "x-litellm-fallback-errors": json.dumps(fallback_errors),
            }
        },
    )

    frames: Final = tuple(
        [
            frame.decode() if isinstance(frame, bytes) else frame
            async for frame in async_data_generator(
                response=upstream,
                user_api_key_dict=_user_auth(),
                request_data={
                    "model": "primary-model",
                    "include_fallback_errors": True,
                    "_litellm_strip_stream_usage": True,
                },
            )
        ]
    )
    payloads: Final = tuple(json.loads(frame.removeprefix("data: ")) for frame in frames[:-1])

    assert frames[-1] == "data: [DONE]\n\n"
    assert len(payloads) == 2
    assert payloads[0]["object"] == "chat.completion.chunk"
    assert payloads[0]["choices"] == []
    assert payloads[0]["litellm_fallback"] == {"fallback_model": "fallback-model", "errors": fallback_errors}
    assert payloads[1]["choices"][0]["delta"]["content"] == "hello"


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_model", ["fallback-model", None])
@pytest.mark.parametrize("return_raw_model_name", [False, True])
async def test_responses_stream_sends_fallback_metadata_as_a_typed_event_without_an_event_line(
    monkeypatch: pytest.MonkeyPatch,
    fallback_model: str | None,
    return_raw_model_name: bool,
) -> None:
    _patch_logging_flags(monkeypatch)
    monkeypatch.setitem(ps.general_settings, "expose_fallback_errors_to_caller", True)
    fallback_errors: Final = [
        {
            "message": "litellm.AuthenticationError: Incorrect API key provided",
            "type": "AuthenticationError",
            "param": None,
            "code": "401",
        }
    ]
    response: Final = ResponsesAPIResponse(id="resp_fallback", created_at=1, model="fallback-model", output=[])
    upstream: Final = _FakeStream(
        [
            ResponseCreatedEvent.model_validate(
                {"type": "response.created", "sequence_number": 0, "response": response}
            ),
            ResponseCompletedEvent.model_validate(
                {"type": "response.completed", "sequence_number": 1, "response": response}
            ),
        ],
        hidden_params={
            "additional_headers": {
                "x-litellm-attempted-fallbacks": 1,
                **({"x-litellm-model-group": fallback_model} if fallback_model else {}),
                "x-litellm-fallback-errors": json.dumps(fallback_errors),
            }
        },
    )

    frames: Final = tuple(
        [
            frame.decode() if isinstance(frame, bytes) else frame
            async for frame in async_data_generator(
                response=upstream,
                user_api_key_dict=_user_auth(),
                request_data={
                    "model": "primary-model",
                    "include_fallback_errors": True,
                    "metadata": {RETURN_RAW_MODEL_NAME_METADATA_KEY: return_raw_model_name},
                },
                responses_stream_errors=True,
            )
        ]
    )
    event_frames: Final = tuple(frame for frame in frames if frame != "data: [DONE]\n\n")
    payloads: Final = tuple(
        json.loads(next(line.removeprefix("data: ") for line in frame.splitlines() if line.startswith("data: ")))
        for frame in event_frames
    )

    assert tuple(payload.get("type") for payload in payloads) == (
        "response.created",
        "litellm.fallback_metadata",
        "response.completed",
    )
    stamped_model: Final = None if return_raw_model_name else fallback_model
    assert payloads[1] == {
        "type": "litellm.fallback_metadata",
        "id": "litellm-fallback-metadata",
        **({"model": stamped_model} if stamped_model else {}),
        "litellm_fallback": {"fallback_model": fallback_model, "errors": fallback_errors},
    }
    assert {payload.get("model") for payload in payloads} == {stamped_model}
    assert event_frames[1] == f"data: {json.dumps(payloads[1])}\n\n"


@pytest.mark.asyncio
async def test_async_data_generator_skips_fallback_error_event_without_opt_in(
    monkeypatch,
):
    _patch_logging_flags(monkeypatch)

    fallback_errors = [
        {
            "message": "litellm.RateLimitError: upstream limited request",
            "type": "RateLimitError",
            "param": None,
            "code": "429",
        }
    ]
    response = _FakeStream(
        [_simple_chunk(model="openai/internal-fallback", content="hello")],
        hidden_params={
            "additional_headers": {
                "x-litellm-attempted-fallbacks": 1,
                "x-litellm-model-group": "fallback-model",
                "x-litellm-fallback-errors": json.dumps(fallback_errors),
            }
        },
    )
    out = []
    async for line in async_data_generator(
        response=response,
        user_api_key_dict=_user_auth(),
        request_data={"model": "primary-model"},
    ):
        out.append(line)

    payload = json.loads(_sse_text(out[0]).removeprefix("data: ").removesuffix("\n\n"))
    assert payload["model"] == "fallback-model"


@pytest.mark.asyncio
async def test_async_data_generator_mid_stream_exception_yields_error_payload(
    monkeypatch,
):
    _patch_logging_flags(monkeypatch)

    async def _noop_failure(*args, **kwargs):
        return None

    monkeypatch.setattr(ps.proxy_logging_obj, "post_call_failure_hook", _noop_failure)

    response = _async_iter_raises(RuntimeError("upstream blew up"))
    out = []
    async for line in async_data_generator(
        response=response,
        user_api_key_dict=_user_auth(),
        request_data={},
    ):
        out.append(line)

    # First entry is the successful "partial" chunk (bytes), last is the error.
    assert any(isinstance(item, str) and item.startswith('data: {"error":') for item in out)


@pytest.mark.asyncio
async def test_async_data_generator_mid_stream_error_frame_redacts_a_key_from_the_provider_message(monkeypatch):
    _patch_logging_flags(monkeypatch)
    monkeypatch.setattr(ps.proxy_logging_obj, "post_call_failure_hook", AsyncMock(return_value=None))
    secret: Final = "sk-9876543210abcdef9876543210"
    failure: Final = litellm.BadRequestError(
        message=f"upstream rejected key {secret}", model="qwen", llm_provider="hosted_vllm"
    )

    frames: Final = [
        line
        async for line in async_data_generator(
            response=_async_iter_raises(failure), user_api_key_dict=_user_auth(), request_data={}
        )
    ]

    error_frame: Final = next(item for item in frames if isinstance(item, str) and item.startswith('data: {"error":'))
    error: Final = json.loads(error_frame.removeprefix("data: "))["error"]
    assert secret not in error_frame
    assert "upstream rejected key" in error["message"]
    assert error["type"] == "invalid_request_error"


_BLOCK_MESSAGE: Final = "Content blocked: keyword 'keeper' detected"
_BLOCK_ERROR: Final = {
    "message": _BLOCK_MESSAGE,
    "type": "invalid_request_error",
    "param": None,
    "code": "400",
    "provider_specific_fields": {"error": _BLOCK_MESSAGE},
}
_UNSERIALIZABLE_SPAN: Final = object()


async def _blocked_after(chunks: int, detail: dict[str, object]) -> AsyncIterator[ModelResponseStream]:
    for _ in range(chunks):
        yield _simple_chunk(content="partial")
    raise HTTPException(status_code=400, detail=detail)


async def _served(
    upstream: AsyncIterator[ModelResponseStream], request_data: dict[str, object] | None = None
) -> tuple[int, str | None, tuple[str, ...]]:
    response: Final = await create_response(
        generator=async_data_generator(
            response=upstream, user_api_key_dict=_user_auth(), request_data=dict(request_data or {})
        ),
        media_type="text/event-stream",
        headers={},
    )
    assert isinstance(response, StreamingResponse)
    body: Final = "".join(
        [part if isinstance(part, str) else bytes(part).decode() async for part in response.body_iterator]
    )
    return response.status_code, response.media_type, tuple(frame for frame in body.split("\n\n") if frame)


def _error_of(frame: str) -> dict[str, object]:
    return json.loads(frame.removeprefix("data: "))["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raised, expected_error",
    [
        pytest.param(
            ProxyException(message="Budget has been exceeded", type="budget_exceeded", param=None, code=429),
            {"message": "Budget has been exceeded", "type": "budget_exceeded", "param": None, "code": "429"},
            id="proxy_exception_keeps_its_status",
        ),
        pytest.param(
            RuntimeError("upstream blew up"),
            {"message": "upstream blew up", "type": "internal_server_error", "param": None, "code": "500"},
            id="unexpected_failure",
        ),
    ],
)
async def test_a_mid_stream_failure_frame_carries_the_status_the_error_was_raised_with(
    monkeypatch, raised: Exception, expected_error: dict[str, object]
):
    _patch_logging_flags(monkeypatch)
    monkeypatch.setattr(ps.proxy_logging_obj, "post_call_failure_hook", AsyncMock(return_value=None))

    frames: Final = [
        frame
        async for frame in async_data_generator(
            response=_async_iter_raises(raised), user_api_key_dict=_user_auth(), request_data={}
        )
    ]

    error_frames: Final = [frame for frame in frames if isinstance(frame, str) and frame.startswith('data: {"error":')]
    assert [_error_of(frame.removesuffix("\n\n")) for frame in error_frames] == [expected_error]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "detail,expected_message,expected_fields",
    [
        pytest.param(
            {"error": _BLOCK_MESSAGE, "guardrail": "block-keeper-word"},
            _BLOCK_MESSAGE,
            {"error": _BLOCK_MESSAGE, "guardrail": "block-keeper-word"},
            id="json_detail",
        ),
        pytest.param(
            {"error": _BLOCK_MESSAGE, "matched_span": _UNSERIALIZABLE_SPAN},
            _BLOCK_MESSAGE,
            {"error": _BLOCK_MESSAGE, "matched_span": str(_UNSERIALIZABLE_SPAN)},
            id="non_json_detail",
        ),
        pytest.param(
            {"matched_span": _UNSERIALIZABLE_SPAN},
            json.dumps({"matched_span": str(_UNSERIALIZABLE_SPAN)}),
            {"matched_span": str(_UNSERIALIZABLE_SPAN)},
            id="non_json_detail_without_message",
        ),
    ],
)
async def test_guardrail_block_after_the_first_chunk_ends_the_stream_with_an_error_event(
    detail: dict[str, object], expected_message: str, expected_fields: dict[str, str]
) -> None:
    status_code, _, frames = await _served(_blocked_after(1, detail))

    assert status_code == 200
    assert len(frames) == 3
    assert json.loads(frames[0].removeprefix("data: "))["choices"][0]["delta"]["content"] == "partial"
    assert _error_of(frames[1]) == {
        "message": expected_message,
        "type": "invalid_request_error",
        "param": None,
        "code": "400",
        "provider_specific_fields": expected_fields,
    }
    assert frames[2] == "data: [DONE]"


@pytest.mark.asyncio
async def test_guardrail_block_mid_stream_on_a_gemini_stream_sends_no_openai_error_event() -> None:
    response: Final = await create_response(
        generator=async_data_generator(
            response=_blocked_after(1, {"error": _BLOCK_MESSAGE}),
            user_api_key_dict=_user_auth(),
            request_data={"_litellm_skip_openai_stream_done": True},
        ),
        media_type="text/event-stream",
        headers={},
    )
    assert isinstance(response, StreamingResponse)
    parts: Final = aiter(response.body_iterator)
    first: Final = await anext(parts)

    with pytest.raises(HTTPException):
        await anext(parts)
    assert '"error"' not in (first if isinstance(first, str) else bytes(first).decode())


async def _upstream_fails_after(chunks: int) -> AsyncIterator[ModelResponseStream]:
    for _ in range(chunks):
        yield _simple_chunk(content="partial")
    raise RuntimeError("upstream reset")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_data,closing_frames",
    [
        pytest.param({}, ("data: [DONE]",), id="openai_stream"),
        pytest.param({"_litellm_skip_openai_stream_done": True}, (), id="gemini_stream"),
    ],
)
async def test_upstream_failure_mid_stream_ends_with_an_error_event(
    request_data: dict[str, object], closing_frames: tuple[str, ...]
) -> None:
    status_code, _, frames = await _served(_upstream_fails_after(1), request_data)

    assert status_code == 200
    assert _error_of(frames[1])["message"] == "upstream reset"
    assert frames[2:] == closing_frames


class _ReplacesClientErrors(CustomLogger):
    async def async_post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException:
        return HTTPException(status_code=403, detail="Request blocked by policy")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream,original_message,expected_status",
    [
        pytest.param(
            lambda: _blocked_after(0, {"error": _BLOCK_MESSAGE}), _BLOCK_MESSAGE, 403, id="block_before_the_first_chunk"
        ),
        pytest.param(lambda: _blocked_after(1, {"error": _BLOCK_MESSAGE}), _BLOCK_MESSAGE, 200, id="block_mid_stream"),
        pytest.param(lambda: _upstream_fails_after(1), "upstream reset", 200, id="failure_mid_stream"),
    ],
)
async def test_stream_error_sends_the_failure_hook_replacement(
    monkeypatch: pytest.MonkeyPatch,
    upstream: Callable[[], AsyncIterator[ModelResponseStream]],
    original_message: str,
    expected_status: int,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ReplacesClientErrors()])

    status_code, _, frames = await _served(upstream())

    assert status_code == expected_status
    assert original_message not in "".join(frames)
    assert _error_of(frames[-2]) == {
        "message": "Request blocked by policy",
        "type": "permission_error",
        "param": None,
        "code": "403",
    }
    assert frames[-1] == "data: [DONE]"


@pytest.mark.asyncio
async def test_failure_before_the_first_chunk_answers_the_failure_hook_replacement_as_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ReplacesClientErrors()])

    response: Final = await create_response(
        generator=async_data_generator(
            response=_upstream_fails_after(0), user_api_key_dict=_user_auth(), request_data={}
        ),
        media_type="text/event-stream",
        headers={},
    )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 403
    assert json.loads(bytes(response.body))["error"]["message"] == "Request blocked by policy"
    assert b"upstream reset" not in bytes(response.body)


@pytest.mark.asyncio
async def test_failure_before_the_first_chunk_on_a_bare_stream_still_ends_with_the_replacement_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ReplacesClientErrors()])

    frames: Final = tuple(
        [
            frame
            async for frame in async_data_generator(
                response=_upstream_fails_after(0), user_api_key_dict=_user_auth(), request_data={}
            )
        ]
    )

    assert _error_of(frames[0].strip())["message"] == "Request blocked by policy"
    assert frames[1:] == ("data: [DONE]\n\n",)


@pytest.mark.asyncio
async def test_responses_stream_failure_sends_the_failure_hook_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ReplacesClientErrors()])
    response: Final = ResponsesAPIResponse(id="resp_visible", created_at=1, model="gpt-6-astra", output=[])

    async def upstream() -> AsyncIterator[BaseModel]:
        yield ResponseCreatedEvent.model_validate({"type": "response.created", "sequence_number": 0, "response": response})
        raise HTTPException(status_code=400, detail={"error": _BLOCK_MESSAGE})

    frames: Final = tuple(
        [
            frame.decode() if isinstance(frame, bytes) else frame
            async for frame in select_data_generator(
                response=upstream(), user_api_key_dict=_user_auth(), request_data={}, responses_stream_errors=True
            )
        ]
    )
    failure: Final = ResponseFailedEvent.model_validate_json(
        next(line.removeprefix("data: ") for line in frames[-1].splitlines() if line.startswith("data: "))
    )

    assert _BLOCK_MESSAGE not in "".join(frames)
    assert failure.response.error is not None
    assert failure.response.error["code"] == "permission_error"
    assert "Request blocked by policy" in failure.response.error["message"]
    assert frames[-1].startswith("event: response.failed\n")
    assert "data: [DONE]\n\n" not in frames


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "detail,expected_fields",
    [
        pytest.param({"error": _BLOCK_MESSAGE}, {"error": _BLOCK_MESSAGE}, id="json_detail"),
        pytest.param(
            {"error": _BLOCK_MESSAGE, "matched_span": _UNSERIALIZABLE_SPAN},
            {"error": _BLOCK_MESSAGE, "matched_span": str(_UNSERIALIZABLE_SPAN)},
            id="non_json_detail",
        ),
    ],
)
async def test_guardrail_block_before_the_first_chunk_keeps_its_http_status(
    detail: dict[str, object], expected_fields: dict[str, str]
) -> None:
    status_code, media_type, frames = await _served(_blocked_after(0, detail))

    assert (status_code, media_type) == (400, "text/event-stream")
    assert len(frames) == 2
    assert _error_of(frames[0]) == {**_BLOCK_ERROR, "provider_specific_fields": expected_fields}
    assert frames[1] == "data: [DONE]"


async def _blocked_after_a_stall() -> AsyncIterator[ModelResponseStream]:
    await asyncio.sleep(1.5)
    async for chunk in _blocked_after(0, {"error": _BLOCK_MESSAGE}):
        yield chunk


def test_guardrail_block_after_a_keepalive_ping_ends_the_stream_with_an_error_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 1)
    loop: Final = AutojumpClockLoop()

    try:
        status_code, _, frames = loop.run_until_complete(_served(_blocked_after_a_stall()))
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()

    assert status_code == 200
    assert frames[0] == ": ping"
    assert _error_of(frames[-2]) == _BLOCK_ERROR
    assert frames[-1] == "data: [DONE]"

class _BlocksKeeperPerChunk(CustomLogger):
    async def async_post_call_streaming_hook(self, user_api_key_dict: UserAPIKeyAuth, response: str) -> None:
        if "keeper" in response:
            raise HTTPException(status_code=400, detail={"error": _BLOCK_MESSAGE})


async def _chunks(*contents: str) -> AsyncIterator[ModelResponseStream]:
    for content in contents:
        yield _simple_chunk(content=content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contents,expected_status,expected_frames",
    [
        pytest.param(("the keeper",), 400, 2, id="first_chunk"),
        pytest.param(("partial", "the keeper"), 200, 3, id="second_chunk"),
    ],
)
async def test_per_chunk_guardrail_block_keeps_early_blocks_on_their_status_and_ends_later_ones_in_band(
    monkeypatch: pytest.MonkeyPatch, contents: tuple[str, ...], expected_status: int, expected_frames: int
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_BlocksKeeperPerChunk()])

    status_code, media_type, frames = await _served(_chunks(*contents))

    assert (status_code, media_type) == (expected_status, "text/event-stream")
    assert len(frames) == expected_frames
    assert _error_of(frames[-2]) == _BLOCK_ERROR
    assert frames[-1] == "data: [DONE]"


_UPSTREAM_BODY: Final = {
    "code": "cyber_policy",
    "message": "Upstream rejected request: flagged for possible cybersecurity risk",
    "type": None,
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal,upstream_error,expected_code",
    [
        ("completed", None, None),
        ("serialization_failure", None, "server_error"),
        ("failure_after_completed", None, None),
        pytest.param(
            "upstream_failure",
            litellm.AuthenticationError(
                message="Upstream rejected request", llm_provider="openai", model="gpt-6-astra"
            ),
            "authentication_error", id="authentication_error",
        ),
        pytest.param(
            "upstream_failure",
            OpenAIAPIError(
                message="Upstream rejected request",
                request=httpx.Request("POST", "https://streaming.example/v1/responses"),
                body={"code": {"reason": "overloaded"}, "type": {"unexpected": "object"}},
            ),
            "server_error", id="structured_provider_error_fields",
        ),
        pytest.param(
            "upstream_failure",
            litellm.InternalServerError(
                message="Upstream rejected request", llm_provider="openai", model="gpt-6-astra", body=_UPSTREAM_BODY
            ),
            "cyber_policy", id="upstream_body_code_and_message",
        ),
        pytest.param(
            "upstream_failure", RuntimeError("Upstream rejected request"), "server_error", id="builtin_exception"
        ),
        *(
            pytest.param(
                "upstream_failure", HTTPException(status_code=status, detail="Upstream rejected request"),
                code, id=f"http_{status}",
            )
            for status, code in (
                (400, "invalid_request_error"), (403, "permission_error"), (404, "not_found_error"),
                (408, "request_timeout"), (422, "invalid_request_error"), (500, "server_error"), (503, "server_error"),
            )
        ),
    ],
)
async def test_responses_stream_keeps_tool_deltas_and_only_emits_a_valid_terminal(
    terminal: Literal["completed", "serialization_failure", "failure_after_completed", "upstream_failure"],
    upstream_error: Exception | None,
    expected_code: str | None,
) -> None:
    class ToolDelta(BaseModel):
        type: Literal["response.function_call_arguments.delta"]
        sequence_number: int
        item_id: str
        output_index: int
        delta: str

    class UnserializableTerminal(BaseModel):
        type: Literal["response.completed"]
        sequence_number: int
        response: ResponsesAPIResponse
        invalid: object

    response: Final = ResponsesAPIResponse(id="resp_visible", created_at=1, model="gpt-6-astra", output=[])
    created: Final = ResponseCreatedEvent.model_validate(
        {"type": "response.created", "sequence_number": 0, "response": response}
    )
    completed: Final = ResponseCompletedEvent.model_validate(
        {"type": "response.completed", "sequence_number": 2, "response": response}
    )
    tool_delta: Final = ToolDelta(
        type="response.function_call_arguments.delta", sequence_number=1, item_id="fc_stream_error",
        output_index=0, delta='{"path":"partial',
    )
    original_status: Final = (
        upstream_error.status_code if isinstance(upstream_error, (HTTPException, litellm.AuthenticationError)) else None
    )

    async def upstream() -> AsyncIterator[BaseModel]:
        yield created
        yield tool_delta
        if upstream_error is not None:
            raise upstream_error
        yield (
            UnserializableTerminal(type="response.completed", sequence_number=2, response=response, invalid=object())
            if terminal == "serialization_failure" else completed
        )
        if terminal == "failure_after_completed":
            raise litellm.APIError(
                status_code=500, message="Stream close failed", llm_provider="openai", model="gpt-6-astra"
            )

    frames: Final = [
        frame
        async for frame in select_data_generator(
            response=upstream(),
            user_api_key_dict=_user_auth(),
            request_data={},
            responses_stream_errors=True,
        )
    ]
    decoded: Final = tuple(frame.decode() if isinstance(frame, bytes) else frame for frame in frames)
    event_frames: Final = tuple(frame for frame in decoded if frame != "data: [DONE]\n\n")
    payloads: Final = tuple(
        json.loads(next(line[6:] for line in frame.splitlines() if line.startswith("data: ")))
        for frame in event_frames
    )

    assert len(decoded) == len(event_frames)
    assert "data: [DONE]\n\n" not in decoded
    assert payloads[0]["response"]["id"] == "resp_visible"
    assert payloads[1] == tool_delta.model_dump()
    assert len(payloads) == 3
    if terminal in ("serialization_failure", "upstream_failure"):
        failure: Final = ResponseFailedEvent.model_validate(payloads[-1])
        assert event_frames[-1].startswith("event: response.failed\n")
        assert failure.response.id == "resp_visible"
        assert failure.response.status == "failed"
        assert failure.response.error is not None
        assert failure.response.error["code"] == expected_code
        if upstream_error is None:
            assert "serialize" in failure.response.error["message"].lower()
        else:
            assert "Upstream rejected request" in failure.response.error["message"]
            if isinstance(upstream_error, litellm.InternalServerError):
                assert failure.response.error["message"] == _UPSTREAM_BODY["message"]
            if isinstance(upstream_error, (HTTPException, litellm.AuthenticationError)):
                assert upstream_error.status_code == original_status
        assert payloads[-1]["sequence_number"] > payloads[1]["sequence_number"]
    else:
        assert payloads[-1]["type"] == "response.completed"
        assert payloads[-1]["sequence_number"] == 2
        assert "error" not in payloads[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_sse_stream", [False, True])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    "event_name,data,terminal",
    [
        (
            "response.output_text.delta",
            {"type": "response.output_text.delta", "sequence_number": 4, "delta": "hi"},
            False,
        ),
        (
            "response.completed",
            {"type": "response.completed", "sequence_number": 4, "response": {"id": "resp_raw", "model": "gpt-6"}},
            True,
        ),
        ("error", {"error": {"message": "denied", "code": "529"}}, True),
        ("response.completed", {"sequence_number": 4, "note": "typeless"}, False),
        ("error", {"sequence_number": 4, "note": "no error object"}, False),
        ("error", {"sequence_number": 4, "error": "denied"}, False),
        ("error", {"sequence_number": 4, "error": ["denied"]}, False),
    ],
)
async def test_a_responses_stream_failing_after_a_pre_framed_event_adds_a_failure_only_without_a_terminal(
    raw_sse_stream: bool, newline: str, event_name: str, data: Mapping[str, object], terminal: bool
) -> None:
    pre_framed: Final = f"event: {event_name}{newline}data: {json.dumps(data)}{newline}{newline}"

    async def upstream() -> AsyncIterator[bytes]:
        yield pre_framed.encode()
        raise litellm.APIError(status_code=500, message="Stream closed", llm_provider="openai", model="gpt-6")

    frames: Final = [
        frame.decode() if isinstance(frame, bytes) else frame
        async for frame in select_data_generator(
            response=upstream(),
            user_api_key_dict=_user_auth(),
            request_data={"_litellm_raw_sse_stream": True} if raw_sse_stream else {},
            responses_stream_errors=True,
        )
    ]

    assert frames[0] == pre_framed
    assert len(frames) == (1 if terminal else 2)
    if not terminal:
        failure: Final = ResponseFailedEvent.model_validate_json(frames[1].split("data: ", 1)[1])
        assert frames[1].startswith("event: response.failed\n")
        assert failure.sequence_number == 5


@pytest.mark.parametrize(
    "sequence_number",
    ["9" * 4300, "-7", str(2**63), str(2**63 - 1)],
    ids=["4300_digits", "negative", "past_int64", "int64_max"],
)
def test_responses_error_event_after_an_out_of_range_pre_framed_sequence_number_stays_parseable(
    sequence_number: str,
) -> None:
    state: Final = ResponsesStreamErrorState()
    state.observe_frames(
        'data: {"type": "response.output_text.delta", "sequence_number": 4}\n\n'
        f'data: {{"type": "response.output_text.delta", "sequence_number": {sequence_number}}}\n\n'
    )

    error_frame: Final = state.format_error_message('data: {"error": {"message": "scan failed"}}\n\n')
    failure_frame: Final = state.format_failure(RuntimeError("stream closed"))

    error_event: Final = json.loads(error_frame.split("data: ", 1)[1])
    assert failure_frame is not None
    assert error_event["message"] == "scan failed"
    assert error_event["sequence_number"] == 5
    assert json.loads(failure_frame.split("data: ", 1)[1])["sequence_number"] == 5


class _UnreadableErrorModel(BaseModel, frozen=True):
    type: str = "response.output_text.delta"
    sequence_number: int = 4

    @property
    def error(self) -> object:
        raise RuntimeError("error is not readable")


class _UnreadableErrorMapping(Mapping[str, object]):
    def __init__(self, data: Mapping[str, object]) -> None:
        self.data: Final = data

    def __getitem__(self, key: str) -> object:
        if key == "error":
            raise RuntimeError("error is not readable")
        return self.data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)


@pytest.mark.parametrize(
    "chunk,next_sequence_number",
    [
        (_UnreadableErrorModel(), 5),
        (_UnreadableErrorMapping({"type": "response.output_text.delta", "sequence_number": 4}), 5),
        ({"type": "response.output_text.delta", "sequence_number": 2**63}, 2**63 + 1),
    ],
    ids=["unreadable_error_property", "unreadable_error_item", "past_int64"],
)
def test_responses_failure_after_a_hook_chunk_continues_its_sequence_number_like_base(
    chunk: object, next_sequence_number: int
) -> None:
    state: Final = ResponsesStreamErrorState()
    state.observe_chunk(chunk)
    state.mark_emitted(_format_responses_sse_chunk(chunk=chunk))

    failure_frame: Final = state.format_failure(RuntimeError("stream closed"))

    assert failure_frame is not None
    assert json.loads(failure_frame.split("data: ", 1)[1])["sequence_number"] == next_sequence_number


# ---------------------------------------------------------------------------
# select_data_generator
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_select_data_generator_returns_async_generator(monkeypatch):
    _patch_logging_flags(monkeypatch)

    response = _async_iter([_simple_chunk()])
    gen = select_data_generator(
        response=response,
        user_api_key_dict=_user_auth(),
        request_data={"model": "gpt-4"},
    )

    # Drain to confirm it really is an async iterator emitting SSE shape.
    collected = []
    async for line in gen:
        collected.append(line)

    snapshot = {
        "is_async_iterable": hasattr(gen, "__aiter__"),
        "yielded_at_least_one": len(collected) >= 1,
        "ends_with_done": collected[-1] == "data: [DONE]\n\n",
    }
    assert snapshot == {
        "is_async_iterable": True,
        "yielded_at_least_one": True,
        "ends_with_done": True,
    }


def test_select_data_generator_missing_required_kwarg_raises_type_error():
    """``select_data_generator`` requires all three keyword args — calling
    without ``request_data`` raises TypeError at the wrapper, before any
    streaming starts."""
    with pytest.raises(TypeError):
        select_data_generator(response=_async_iter([]), user_api_key_dict=_user_auth())  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# SSE keepalive helpers
# ---------------------------------------------------------------------------


from litellm.proxy.proxy_server import (  # noqa: E402
    _iter_with_keepalive,
    _keepalive_from_deployment_config,
    _make_keepalive_resolver,
    _resolve_keepalive_seconds,
)
from litellm.proxy.proxy_server import _KEEPALIVE_MAX_SECONDS, _KEEPALIVE_MIN_SECONDS  # noqa: E402


@pytest.mark.asyncio
async def test_iter_with_keepalive_hot_path_no_task_wrapping():
    """When keepalive_seconds <= 0, the generator is a transparent pass-through."""
    chunks = [_simple_chunk(content="a"), _simple_chunk(content="b")]
    out = []
    async for item in _iter_with_keepalive(_async_iter(chunks), lambda _: 0, keepalive_seconds=0):
        out.append(item)

    assert out == chunks
    assert ps._STREAM_KEEPALIVE not in out


@pytest.mark.asyncio
async def test_iter_with_keepalive_emits_sentinel_when_stream_stalls():
    """With a short keepalive interval and a stalled upstream, _STREAM_KEEPALIVE
    sentinels appear before the delayed chunk arrives. The resolver returns a
    constant interval, since this test pins the timing mechanics, not
    re-resolution."""
    import asyncio

    async def _slow_stream():
        yield _simple_chunk(content="first")
        await asyncio.sleep(0.3)
        yield _simple_chunk(content="second")

    items = []
    async for item in _iter_with_keepalive(_slow_stream(), lambda _: 0.05, keepalive_seconds=0.05):
        items.append(item)

    sentinels = [i for i in items if i is ps._STREAM_KEEPALIVE]
    real_chunks = [i for i in items if i is not ps._STREAM_KEEPALIVE]

    assert len(sentinels) >= 2, f"expected >= 2 sentinels during 0.3s stall; got {len(sentinels)}"
    assert len(real_chunks) == 2
    assert real_chunks[0].choices[0].delta.content == "first"
    assert real_chunks[1].choices[0].delta.content == "second"


@pytest.mark.asyncio
async def test_iter_with_keepalive_cancel_on_early_close():
    """Closing the generator early cancels the in-flight task without raising."""
    import asyncio

    async def _infinite_stream():
        while True:
            await asyncio.sleep(10)
            yield _simple_chunk()

    gen = _iter_with_keepalive(_infinite_stream(), lambda _: 0.05, keepalive_seconds=0.05)
    # Advance once to get the sentinel; then close before the real chunk.
    first = await gen.__anext__()
    assert first is ps._STREAM_KEEPALIVE
    # aclose must not raise, and must drain the cancelled task cleanly.
    await gen.aclose()


@pytest.mark.asyncio
async def test_iter_with_keepalive_disables_after_fallback_lowers_interval():
    """Greptile P1: a mid-stream router fallback can hand off to a deployment
    with a different (or disabled) keepalive policy partway through the same
    stream. The interval must be re-resolved against each chunk's own identity,
    not the one picked before iteration started, or heartbeats keep using the
    pre-fallback deployment's policy for the rest of the stream."""
    import asyncio

    async def _slow_stream():
        yield _simple_chunk(content="first")
        await asyncio.sleep(0.3)
        yield _simple_chunk(content="second")

    def _resolver(item):
        # First chunk resolves under the enabled interval used to start the
        # wrapper; every chunk after that resolves as if a fallback disabled it.
        return 0.0 if item.choices[0].delta.content == "first" else 999.0

    items = []
    async for item in _iter_with_keepalive(_slow_stream(), _resolver, keepalive_seconds=0.05):
        items.append(item)

    sentinels = [i for i in items if i is ps._STREAM_KEEPALIVE]
    real_chunks = [i for i in items if i is not ps._STREAM_KEEPALIVE]

    assert sentinels == [], f"expected no sentinels once the resolver disables keepalive; got {len(sentinels)}"
    assert len(real_chunks) == 2
    assert real_chunks[0].choices[0].delta.content == "first"
    assert real_chunks[1].choices[0].delta.content == "second"


@pytest.mark.asyncio
async def test_iter_with_keepalive_enables_after_fallback_raises_interval():
    """Symmetric case: a mid-stream fallback to a deployment with a *shorter*
    keepalive interval must take effect immediately, not stay pinned to the
    longer interval the stream started with. The interval used to wait for a
    chunk is resolved from the *previous* chunk (the only one seen so far when
    that wait begins), so the stall has to follow the fallback chunk rather
    than precede it: waiting for "third" is where the shorter interval bites."""
    import asyncio

    async def _slow_stream():
        yield _simple_chunk(content="first")
        yield _simple_chunk(content="second")
        await asyncio.sleep(0.3)
        yield _simple_chunk(content="third")

    def _resolver(item):
        # "first" resolves under an interval too long to fire before "second"
        # arrives; "second" (the fallback chunk) resolves as if the fallback
        # deployment enabled a much shorter interval for everything after it.
        return 999.0 if item.choices[0].delta.content == "first" else 0.05

    items = []
    async for item in _iter_with_keepalive(_slow_stream(), _resolver, keepalive_seconds=999.0):
        items.append(item)

    sentinels = [i for i in items if i is ps._STREAM_KEEPALIVE]
    real_chunks = [i for i in items if i is not ps._STREAM_KEEPALIVE]

    assert len(sentinels) >= 2, (
        f"expected >= 2 sentinels once the resolver enables a short interval; got {len(sentinels)}"
    )
    assert len(real_chunks) == 3


@pytest.mark.asyncio
async def test_iter_with_keepalive_activates_from_a_fully_disabled_start():
    """Greptile P1: a stream can start on a deployment with keepalive off
    (keepalive_seconds passed in as 0, not merely a long interval) and fall back
    mid-stream to one that enables it. The 0-second start must not be treated as
    a one-time decision to skip heartbeats for the rest of the stream: no task
    is created while inactive, but every chunk still re-resolves so the fallback
    chunk can switch the stream into task-wrapped mode."""
    import asyncio

    async def _slow_stream():
        yield _simple_chunk(content="first")
        yield _simple_chunk(content="second")
        await asyncio.sleep(0.3)
        yield _simple_chunk(content="third")

    def _resolver(item):
        # "first" resolves to stay off; "second" (the fallback chunk) resolves
        # as if the fallback deployment newly enabled a short interval.
        return 0.0 if item.choices[0].delta.content == "first" else 0.05

    items = []
    async for item in _iter_with_keepalive(_slow_stream(), _resolver, keepalive_seconds=0):
        items.append(item)

    sentinels = [i for i in items if i is ps._STREAM_KEEPALIVE]
    real_chunks = [i for i in items if i is not ps._STREAM_KEEPALIVE]

    assert len(sentinels) >= 2, (
        f"expected >= 2 sentinels once the resolver activates from a disabled start; got {len(sentinels)}"
    )
    assert len(real_chunks) == 3


def test_resolve_keepalive_seconds_client_value_ignored_without_override_permission(monkeypatch):
    """keepalive_seconds is operator-only by default: a deployment that hasn't set
    allow_client_keepalive_override must not let a client's request-level value
    change its behavior at all, since that would let any authenticated client
    unilaterally enable heartbeats (and the LB-idle-timeout evasion that comes
    with them) for a deployment that never opted in."""
    from unittest.mock import MagicMock

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = 15.0
    deployment.litellm_params.allow_client_keepalive_override = False

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {"model_id": "deploy-locked"}

    result = _resolve_keepalive_seconds({"model": "my-model", "keepalive_seconds": 1}, response=response)
    assert result == 15.0


def test_resolve_keepalive_seconds_request_value_wins_when_override_allowed(monkeypatch):
    from unittest.mock import MagicMock

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = None
    deployment.litellm_params.allow_client_keepalive_override = True

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {"model_id": "deploy-opt-in"}

    result = _resolve_keepalive_seconds({"model": "my-model", "keepalive_seconds": 30}, response=response)
    assert result == 30.0


def test_resolve_keepalive_seconds_explicit_zero_disables_when_override_allowed(monkeypatch):
    from unittest.mock import MagicMock

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = 20.0
    deployment.litellm_params.allow_client_keepalive_override = True

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {"model_id": "deploy-opt-in"}

    result = _resolve_keepalive_seconds({"model": "my-model", "keepalive_seconds": 0}, response=response)
    assert result == 0.0


def test_resolve_keepalive_seconds_clamps_below_minimum(monkeypatch):
    from unittest.mock import MagicMock

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = None
    deployment.litellm_params.allow_client_keepalive_override = True

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {"model_id": "deploy-opt-in"}

    result = _resolve_keepalive_seconds({"model": "my-model", "keepalive_seconds": 0.001}, response=response)
    assert result == _KEEPALIVE_MIN_SECONDS


def test_resolve_keepalive_seconds_clamps_above_maximum(monkeypatch):
    from unittest.mock import MagicMock

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = None
    deployment.litellm_params.allow_client_keepalive_override = True

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {"model_id": "deploy-opt-in"}

    result = _resolve_keepalive_seconds({"model": "my-model", "keepalive_seconds": 9999}, response=response)
    assert result == _KEEPALIVE_MAX_SECONDS


def test_resolve_keepalive_seconds_non_numeric_returns_zero(monkeypatch):
    from unittest.mock import MagicMock

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = None
    deployment.litellm_params.allow_client_keepalive_override = True

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {"model_id": "deploy-opt-in"}

    result = _resolve_keepalive_seconds({"model": "my-model", "keepalive_seconds": "not-a-number"}, response=response)
    assert result == 0.0


def test_resolve_keepalive_seconds_absent_returns_zero(monkeypatch):
    monkeypatch.setattr(ps, "llm_router", None)
    result = _resolve_keepalive_seconds({}, response=None)
    assert result == 0.0


def test_resolve_keepalive_seconds_deployment_disable_cannot_be_overridden_by_request(monkeypatch):
    """A deployment that explicitly sets keepalive_seconds: 0 is a hard operator
    disable: an authenticated client must not be able to re-enable heartbeats for
    that deployment by passing a positive value in the request body, since that
    would let a client evade the deployment's idle-timeout behavior at will. This
    holds even if the deployment also grants override permission, since an
    explicit disable is a stronger, unconditional signal than an override grant."""
    from unittest.mock import MagicMock

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = 0
    deployment.litellm_params.allow_client_keepalive_override = True

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {"model_id": "deploy-disabled"}

    result = _resolve_keepalive_seconds({"model": "my-model", "keepalive_seconds": 250}, response=response)
    assert result == 0.0


def test_resolve_keepalive_seconds_global_default_applies_when_unconfigured(monkeypatch):
    """litellm_settings.sse_keepalive_ping_interval_seconds is the operator's
    global default: it applies when neither the serving deployment nor the
    request supplies keepalive_seconds, including proxies with no router at
    all."""
    import litellm

    monkeypatch.setattr(ps, "llm_router", None)
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 15.0)

    result = _resolve_keepalive_seconds({}, response=None)
    assert result == 15.0


def test_resolve_keepalive_seconds_global_default_is_clamped(monkeypatch):
    import litellm

    monkeypatch.setattr(ps, "llm_router", None)
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 900.0)

    result = _resolve_keepalive_seconds({}, response=None)
    assert result == _KEEPALIVE_MAX_SECONDS


def test_resolve_keepalive_seconds_deployment_zero_beats_global_default(monkeypatch):
    """A deployment's explicit keepalive_seconds: 0 is a hard operator disable
    that must also win over the global default interval, or the global setting
    would silently re-enable heartbeats (and the LB-idle-timeout evasion that
    comes with them) for a deployment the operator opted out of."""
    from unittest.mock import MagicMock

    import litellm

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = 0
    deployment.litellm_params.allow_client_keepalive_override = False

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment

    monkeypatch.setattr(ps, "llm_router", router)
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 15.0)

    response = MagicMock()
    response._hidden_params = {"model_id": "deploy-disabled"}

    result = _resolve_keepalive_seconds({"model": "my-model"}, response=response)
    assert result == 0.0


def test_resolve_keepalive_seconds_deployment_value_beats_global_default(monkeypatch):
    from unittest.mock import MagicMock

    import litellm

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = 30.0
    deployment.litellm_params.allow_client_keepalive_override = False

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment

    monkeypatch.setattr(ps, "llm_router", router)
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 15.0)

    response = MagicMock()
    response._hidden_params = {"model_id": "deploy-tuned"}

    result = _resolve_keepalive_seconds({"model": "my-model"}, response=response)
    assert result == 30.0


def test_keepalive_from_deployment_config_reads_by_model_id(monkeypatch):
    from unittest.mock import MagicMock

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = 45.0
    deployment.litellm_params.allow_client_keepalive_override = True

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {"model_id": "deploy-abc"}

    result = _keepalive_from_deployment_config({"model": "my-model"}, response)
    assert result == ps._DeploymentKeepaliveConfig(keepalive_seconds=45.0, allow_client_override=True)
    router.get_deployment.assert_called_once_with(model_id="deploy-abc")


def test_keepalive_from_deployment_config_stale_model_id_does_not_fall_through(monkeypatch):
    """A populated model_id names the specific deployment that served the stream.
    If that ID no longer resolves (e.g. removed by a config reload mid-stream),
    that's a stale identity, not an absent one: it must not fall through to the
    model_name fallback, since a currently-live sibling deployment's config was
    never what actually served this stream, even if that sibling's config is
    unambiguous on its own."""
    from unittest.mock import MagicMock

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = None
    router.get_model_list.return_value = [
        {"litellm_params": {"keepalive_seconds": 20.0}},
    ]

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {"model_id": "stale-deploy-id"}

    result = _keepalive_from_deployment_config({"model": "slow-model"}, response)
    assert result is None
    router.get_model_list.assert_not_called()


def test_keepalive_from_deployment_config_fallback_by_name(monkeypatch):
    from unittest.mock import MagicMock

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = None
    router.get_model_list.return_value = [
        {"litellm_params": {"keepalive_seconds": 20.0}},
    ]

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {}

    result = _keepalive_from_deployment_config({"model": "slow-model"}, response)
    assert result == ps._DeploymentKeepaliveConfig(keepalive_seconds=20.0, allow_client_override=False)
    router.registry.return_value.deployments.assert_called_once_with(model_name="slow-model")


def test_keepalive_from_deployment_config_fallback_by_name_agreeing_deployments(monkeypatch):
    """Multiple deployments under the same model_name with the same keepalive_seconds
    is unambiguous, so the shared value is used even without a model_id."""
    from unittest.mock import MagicMock

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = None
    router.get_model_list.return_value = [
        {"litellm_params": {"keepalive_seconds": 20.0, "allow_client_keepalive_override": True}},
        {"litellm_params": {"keepalive_seconds": 20.0, "allow_client_keepalive_override": True}},
    ]

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {}

    result = _keepalive_from_deployment_config({"model": "slow-model"}, response)
    assert result == ps._DeploymentKeepaliveConfig(keepalive_seconds=20.0, allow_client_override=True)


def test_keepalive_from_deployment_config_fallback_by_name_conflicting_deployments(monkeypatch):
    """Without a model_id, if deployments under the same model_name disagree on
    keepalive_seconds, we can't tell which one served the stream: don't guess and
    apply the wrong deployment's interval (or override an explicit disable)."""
    from unittest.mock import MagicMock

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = None
    router.get_model_list.return_value = [
        {"litellm_params": {"keepalive_seconds": 20.0}},
        {"litellm_params": {"keepalive_seconds": 0}},
    ]

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {}

    result = _keepalive_from_deployment_config({"model": "slow-model"}, response)
    assert result is None


def test_keepalive_from_deployment_config_fallback_by_name_configured_plus_unset(monkeypatch):
    """A deployment that leaves keepalive_seconds unset entirely (not explicitly 0)
    must not inherit a sibling deployment's configured interval: without a model_id
    we can't tell which deployment served the stream, so mixing a configured
    deployment with an unconfigured one is just as ambiguous as two conflicting
    configured values."""
    from unittest.mock import MagicMock

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = None
    router.get_model_list.return_value = [
        {"litellm_params": {"keepalive_seconds": 20.0}},
        {"litellm_params": {}},
    ]

    monkeypatch.setattr(ps, "llm_router", router)

    response = MagicMock()
    response._hidden_params = {}

    result = _keepalive_from_deployment_config({"model": "slow-model"}, response)
    assert result is None


def test_keepalive_from_deployment_config_no_router_returns_none(monkeypatch):
    monkeypatch.setattr(ps, "llm_router", None)
    result = _keepalive_from_deployment_config({"model": "gpt-4"}, None)
    assert result is None


def test_make_keepalive_resolver_caches_by_model_id(monkeypatch):
    """The steady-state case (no fallback): every chunk shares the same
    model_id, so the deployment lookup must happen once, not once per chunk."""
    from unittest.mock import MagicMock

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = 5.0
    deployment.litellm_params.allow_client_keepalive_override = False

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment
    monkeypatch.setattr(ps, "llm_router", router)

    resolve = _make_keepalive_resolver({"model": "my-model"})

    first = _simple_chunk(content="a")
    first._hidden_params = {"model_id": "deploy-steady"}
    second = _simple_chunk(content="b")
    second._hidden_params = {"model_id": "deploy-steady"}

    assert resolve(first) == 5.0
    assert resolve(second) == 5.0
    router.get_deployment.assert_called_once_with(model_id="deploy-steady")


def test_make_keepalive_resolver_reresolves_on_model_id_change(monkeypatch):
    """A mid-stream fallback changes model_id: the cache must miss and
    re-resolve against the new deployment, not keep serving the stale value."""
    from unittest.mock import MagicMock

    before = MagicMock()
    before.litellm_params.keepalive_seconds = 5.0
    before.litellm_params.allow_client_keepalive_override = False

    after = MagicMock()
    after.litellm_params.keepalive_seconds = 30.0
    after.litellm_params.allow_client_keepalive_override = False

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.side_effect = lambda model_id: {"deploy-a": before, "deploy-b": after}[model_id]
    monkeypatch.setattr(ps, "llm_router", router)

    resolve = _make_keepalive_resolver({"model": "my-model"})

    chunk_a = _simple_chunk(content="a")
    chunk_a._hidden_params = {"model_id": "deploy-a"}
    chunk_b = _simple_chunk(content="b")
    chunk_b._hidden_params = {"model_id": "deploy-b"}

    assert resolve(chunk_a) == 5.0
    assert resolve(chunk_b) == 30.0
    assert router.get_deployment.call_count == 2


def test_make_keepalive_resolver_missing_model_id_never_cached(monkeypatch):
    """Without a model_id there's no reliable cache key (see the model_name
    fallback in _keepalive_from_deployment_config), so every chunk must
    re-resolve fresh rather than reuse a stale guess."""
    from unittest.mock import MagicMock

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = None
    router.get_model_list.return_value = [{"litellm_params": {"keepalive_seconds": 12.0}}]
    monkeypatch.setattr(ps, "llm_router", router)

    resolve = _make_keepalive_resolver({"model": "slow-model"})

    chunk_a = _simple_chunk(content="a")
    chunk_a._hidden_params = {}
    chunk_b = _simple_chunk(content="b")
    chunk_b._hidden_params = {}

    assert resolve(chunk_a) == 12.0
    assert resolve(chunk_b) == 12.0
    assert router.get_model_list.call_count == 2


def test_make_keepalive_resolver_expires_cache_after_ttl(monkeypatch):
    """An operator's live config change (revoking override, disabling
    keepalive, removing the deployment) must be observed within
    _KEEPALIVE_CACHE_TTL_SECONDS, not frozen for the rest of an
    already-in-flight stream just because the model_id hasn't changed."""
    from unittest.mock import MagicMock

    before = MagicMock()
    before.litellm_params.keepalive_seconds = 20.0
    before.litellm_params.allow_client_keepalive_override = False

    after = MagicMock()
    after.litellm_params.keepalive_seconds = 0
    after.litellm_params.allow_client_keepalive_override = False

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = before
    monkeypatch.setattr(ps, "llm_router", router)

    clock = {"t": 0.0}
    monkeypatch.setattr(ps.time, "monotonic", lambda: clock["t"])

    resolve = _make_keepalive_resolver({"model": "my-model"})

    chunk = _simple_chunk(content="a")
    chunk._hidden_params = {"model_id": "deploy-live"}

    assert resolve(chunk) == 20.0
    assert router.get_deployment.call_count == 1

    # Still within the TTL: same model_id, cached value reused even though
    # the router's live config has since changed underneath it.
    router.get_deployment.return_value = after
    clock["t"] = ps._KEEPALIVE_CACHE_TTL_SECONDS - 0.01
    assert resolve(chunk) == 20.0
    assert router.get_deployment.call_count == 1

    # Past the TTL: the config-reload disable is now observed.
    clock["t"] = ps._KEEPALIVE_CACHE_TTL_SECONDS + 0.01
    assert resolve(chunk) == 0.0
    assert router.get_deployment.call_count == 2


def test_keepalive_seconds_in_all_litellm_params():
    from litellm.types.utils import all_litellm_params

    assert "keepalive_seconds" in all_litellm_params


def test_allow_client_keepalive_override_in_all_litellm_params():
    """allow_client_keepalive_override is a deployment-only control flag: if it's
    missing from all_litellm_params, it leaks straight through into the actual
    provider API call as an unrecognized field and gets rejected (confirmed live
    against the real Anthropic API, which returns 'Extra inputs are not
    permitted')."""
    from litellm.types.utils import all_litellm_params

    assert "allow_client_keepalive_override" in all_litellm_params


@pytest.mark.asyncio
async def test_async_data_generator_emits_ping_heartbeat(monkeypatch):
    """When keepalive_seconds is set on a deployment that allows client override,
    ': ping' frames appear during upstream stalls."""
    import asyncio
    from unittest.mock import MagicMock

    _patch_logging_flags(monkeypatch)
    monkeypatch.setattr(ps, "_KEEPALIVE_MIN_SECONDS", 0.05)

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = None
    router.get_model_list.return_value = [{"litellm_params": {"allow_client_keepalive_override": True}}]
    monkeypatch.setattr(ps, "llm_router", router)

    async def _slow_response():
        yield _simple_chunk(content="hello")
        await asyncio.sleep(0.4)
        yield _simple_chunk(content="world")

    out = []
    async for line in async_data_generator(
        response=_slow_response(),
        user_api_key_dict=_user_auth(),
        request_data={"model": "gpt-4", "keepalive_seconds": 0.05},
    ):
        out.append(line)

    pings = [item for item in out if item == ": ping\n\n"]
    assert len(pings) >= 2, f"expected >= 2 ping frames; got {len(pings)}"
    assert out[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_async_data_generator_emits_ping_heartbeat_from_global_default_without_router(monkeypatch):
    """The global sse_keepalive_ping_interval_seconds must produce ': ping'
    frames even on a proxy with no router, where the wrap was previously
    skipped entirely because no deployment could ever resolve a non-zero
    interval."""
    import asyncio

    import litellm

    _patch_logging_flags(monkeypatch)
    monkeypatch.setattr(ps, "_KEEPALIVE_MIN_SECONDS", 0.05)
    monkeypatch.setattr(ps, "llm_router", None)
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)

    async def _slow_response():
        yield _simple_chunk(content="hello")
        await asyncio.sleep(0.4)
        yield _simple_chunk(content="world")

    out = []
    async for line in async_data_generator(
        response=_slow_response(),
        user_api_key_dict=_user_auth(),
        request_data={"model": "gpt-4"},
    ):
        out.append(line)

    pings = [item for item in out if item == ": ping\n\n"]
    assert len(pings) >= 2, f"expected >= 2 ping frames; got {len(pings)}"
    assert out[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_async_data_generator_no_keepalive_no_pings(monkeypatch):
    """Without keepalive_seconds, no ': ping' frames are emitted."""
    _patch_logging_flags(monkeypatch)

    out = []
    async for line in async_data_generator(
        response=_async_iter([_simple_chunk(content="hello")]),
        user_api_key_dict=_user_auth(),
        request_data={"model": "gpt-4"},
    ):
        out.append(line)

    assert ": ping\n\n" not in out
    assert out[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_async_data_generator_resolves_deployment_once_per_steady_stream(monkeypatch):
    """Regression test for the per-chunk resolver cost: a stream where every
    real chunk comes from the same deployment (the common, no-fallback case)
    must only pay for one `llm_router.get_deployment()` call, not one per
    chunk. Before caching, this asserted 1 but got len(chunks) since the
    resolver re-ran the full deployment lookup after every single chunk.

    The very first resolve happens on the raw `response` object before any
    chunk is yielded; a bare async generator (unlike the real
    CustomStreamWrapper this stands in for) can't carry `_hidden_params`, so
    that one call goes through the model_name fallback instead of
    `get_deployment` — hence it's asserted separately.
    """
    from unittest.mock import MagicMock

    _patch_logging_flags(monkeypatch)

    deployment = MagicMock()
    deployment.litellm_params.keepalive_seconds = None
    deployment.litellm_params.allow_client_keepalive_override = False

    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment.return_value = deployment
    router.get_model_list.return_value = [{"litellm_params": {}}]
    monkeypatch.setattr(ps, "llm_router", router)

    async def _steady_response():
        for content in ("a", "b", "c", "d", "e"):
            chunk = _simple_chunk(content=content)
            chunk._hidden_params = {"model_id": "deploy-steady"}
            yield chunk

    out = []
    async for line in async_data_generator(
        response=_steady_response(),
        user_api_key_dict=_user_auth(),
        request_data={"model": "gpt-4"},
    ):
        out.append(line)

    assert router.get_deployment.call_count == 1
    assert router.get_model_list.call_count == 1
    assert out[-1] == "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# run_thread: SSE keepalives during the time-to-first-token
# ---------------------------------------------------------------------------


class _SlowAssistantsStream(_FakeAssistantsStream):
    """The assistants run only contacts the upstream when the stream is entered,
    and `create_response` buffers that first chunk, so the whole
    time-to-first-token is spent before a byte can be written."""

    def __init__(self, chunks, delay):
        super().__init__(chunks)
        self._delay = delay

    async def __aenter__(self):
        await asyncio.sleep(self._delay)
        return self


async def _run_thread_streaming(monkeypatch, interval, delay=0.3, fails_with=None):
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", interval)

    router = route_entry_points_to_stubs(MagicMock())
    router.get_model_list.return_value = []
    if fails_with is None:
        router.arun_thread = AsyncMock(return_value=_SlowAssistantsStream([_simple_chunk(content="hi")], delay))
    else:

        async def _fails_after_the_first_ping(**kwargs):
            await asyncio.sleep(delay)
            raise fails_with

        router.arun_thread = _fails_after_the_first_ping
    monkeypatch.setattr(ps, "llm_router", router)

    async def _passthrough_hook(*, user_api_key_dict, response, data, **kwargs):
        return response

    monkeypatch.setattr(ps.proxy_logging_obj, "async_post_call_streaming_hook", _passthrough_hook)

    async def _add_data(data, **kwargs):
        return data

    monkeypatch.setattr(ps, "add_litellm_data_to_request", _add_data)

    request = MagicMock()
    request.body = AsyncMock(return_value=b'{"assistant_id": "asst_1", "stream": true}')
    request.is_disconnected = AsyncMock(return_value=False)

    return await ps.run_thread(
        request=request,
        thread_id="thr_1",
        fastapi_response=Response(),
        user_api_key_dict=_user_auth(),
    )


@pytest.mark.asyncio
async def test_run_thread_pings_while_the_assistants_run_is_still_silent(monkeypatch):
    """Regression for LIT-5737. A streaming assistants run wrote zero bytes for the
    whole time-to-first-token, so an idle-timeout hop drops a healthy connection."""
    response = await _run_thread_streaming(monkeypatch, interval=0.05)

    assert isinstance(response, StreamingResponse)
    assert response.headers["x-accel-buffering"] == "no"
    chunks = [chunk async for chunk in response.body_iterator]

    assert chunks[0] == b": ping\n\n"
    assert chunks.count(b": ping\n\n") >= 3
    assert chunks[-1] == b"data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_run_thread_audits_a_failure_that_arrives_after_the_first_ping(monkeypatch):
    """Once a ping is on the wire the run can no longer raise, so the handler's own
    `except` never runs. The failure still has to reach post_call_failure_hook or it
    goes unaudited, and it has to reach the client as an SSE frame."""
    audited = []

    async def _record_failure(*, user_api_key_dict, original_exception, request_data, **kwargs):
        audited.append(original_exception)
        return None

    monkeypatch.setattr(ps.proxy_logging_obj, "post_call_failure_hook", _record_failure)

    boom = RuntimeError("upstream died after the wire was already open")
    response = await _run_thread_streaming(monkeypatch, interval=0.05, fails_with=boom)

    assert isinstance(response, StreamingResponse)
    chunks = [chunk async for chunk in response.body_iterator]

    assert chunks[0] == b": ping\n\n"
    # The hook is the only thing that still sees the real exception; the client
    # gets the sanitized frame, under the 200 the ping already committed.
    assert audited == [boom]
    assert b"upstream died after the wire was already open" not in chunks[-2]
    assert json.loads(chunks[-2].removeprefix(b"data: "))["error"]["code"] == "500"
    assert chunks[-1] == b"data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_run_thread_stream_is_untouched_while_keepalives_are_unconfigured(monkeypatch):
    """Off until an operator sets an interval, so the default run is unchanged."""
    response = await _run_thread_streaming(monkeypatch, interval=None, delay=0.15)

    assert isinstance(response, StreamingResponse)
    chunks = [chunk async for chunk in response.body_iterator]

    assert not any(chunk.startswith(": ping") for chunk in chunks)
    assert chunks[-1] == "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# async_queue_request: SSE keepalives during the time-to-first-token
# ---------------------------------------------------------------------------


async def _queue_streaming(monkeypatch, interval, delay=0.3, fails_with=None):
    _patch_logging_flags(monkeypatch)
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", interval)

    router = route_entry_points_to_stubs(MagicMock())
    router.get_model_list.return_value = []
    router.split_request_priority.return_value = (0, {})

    async def _schedule_after_the_scheduler_queue_drains(**kwargs):
        await asyncio.sleep(delay)
        if fails_with is not None:
            raise fails_with
        return _async_iter([_simple_chunk(content="queued reply")])

    router.schedule_acompletion = _schedule_after_the_scheduler_queue_drains
    monkeypatch.setattr(ps, "llm_router", router)

    request = MagicMock()
    request.url = "http://testserver/queue/chat/completions"
    request.method = "POST"
    request.headers = {}
    request.json = AsyncMock(
        return_value={
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hi"}],
            "priority": 0,
            "stream": True,
        }
    )
    request.is_disconnected = AsyncMock(return_value=False)

    return await ps.async_queue_request(
        request=request,
        fastapi_response=Response(),
        user_api_key_dict=_user_auth(),
    )


@pytest.mark.asyncio
async def test_queue_request_pings_while_the_scheduler_is_still_waiting(monkeypatch):
    response = await _queue_streaming(monkeypatch, interval=0.05)

    assert isinstance(response, StreamingResponse)
    assert response.headers["x-accel-buffering"] == "no"
    chunks = [chunk async for chunk in response.body_iterator]

    assert chunks[0] == b": ping\n\n"
    assert chunks.count(b": ping\n\n") >= 3
    assert b'"content":"queued reply"' in chunks[-2]
    assert chunks[-1] == b"data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_queue_request_audits_a_failure_that_arrives_after_the_first_ping(monkeypatch):
    audited = []

    async def _record_failure(*, user_api_key_dict, original_exception, request_data, **kwargs):
        audited.append(original_exception)
        return None

    monkeypatch.setattr(ps.proxy_logging_obj, "post_call_failure_hook", _record_failure)

    boom = RuntimeError("scheduler died after the wire was already open")
    response = await _queue_streaming(monkeypatch, interval=0.05, fails_with=boom)

    assert isinstance(response, StreamingResponse)
    chunks = [chunk async for chunk in response.body_iterator]

    assert chunks[0] == b": ping\n\n"
    assert audited == [boom]
    assert json.loads(chunks[-2].removeprefix(b"data: "))["error"]["code"] == "500"
    assert chunks[-1] == b"data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_queue_request_stream_is_untouched_while_keepalives_are_unconfigured(monkeypatch):
    response = await _queue_streaming(monkeypatch, interval=None, delay=0.15)

    assert isinstance(response, StreamingResponse)
    chunks = [chunk if isinstance(chunk, bytes) else chunk.encode() async for chunk in response.body_iterator]

    assert not any(chunk.startswith(b": ping") for chunk in chunks)
    assert chunks[-1] == b"data: [DONE]\n\n"


def test_serialize_streaming_chunk_keeps_served_service_tier():
    chunk = _simple_chunk()
    chunk.service_tier = "priority"

    assert json.loads(_serialize_streaming_chunk(chunk))["service_tier"] == "priority"


@pytest.mark.asyncio
async def test_async_data_generator_lets_other_tasks_run_during_a_stream_that_never_waits(monkeypatch):
    """A stream whose chunks are already buffered never suspends on its own, so
    the generator has to hand the loop back itself once it has held the loop
    long enough: another task must get to run before the stream is over, and
    not before the hold budget is used up."""
    _patch_logging_flags(monkeypatch)
    order: list[str] = []  # mutable-ok: records the interleaving of the two tasks
    clock: list[float] = [0.0]  # mutable-ok: fake monotonic clock, advanced 20 ms per chunk
    monkeypatch.setattr(ps.time, "monotonic", lambda: clock[0])

    async def chunks():
        for index in range(6):
            clock[0] += 0.02
            order.append(f"chunk{index}")
            yield _simple_chunk(content=str(index))

    async def other_task():
        order.append("other")

    other = asyncio.ensure_future(other_task())
    async for _ in async_data_generator(
        response=chunks(),
        user_api_key_dict=_user_auth(),
        request_data={"model": "gpt-4"},
    ):
        pass
    await other

    assert "other" in order[:-1], order
    assert order.index("other") >= 3, order


_FAILING_LUNA_API_BASE: Final = "https://failing.example.com/v1"


@pytest.mark.parametrize(
    "served_from_the_cache", [False, True], ids=["fallback-called-the-provider", "fallback-hit-the-cache"]
)
@pytest.mark.usefixtures("_a_fresh_prometheus_registry")
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_a_chunk_hook_crash_after_a_router_fallback_logs_one_failure_row_and_only_the_failed_call_hurts_its_deployment(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, served_from_the_cache: bool
) -> None:
    respx_mock.post(f"{_FAILING_LUNA_API_BASE}/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": {"message": "the first deployment is down"}})
    )
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    failing_deployment: Final = {
        "model": _CHAT_DEPLOYMENT["model"],
        "api_key": _CHAT_DEPLOYMENT["api_key"],
        "api_base": _FAILING_LUNA_API_BASE,
        "max_retries": 0,
    }
    router: Final = Router(
        model_list=[
            {"model_name": "luna-primary", "litellm_params": failing_deployment},
            {"model_name": "luna", "litellm_params": dict(_CHAT_DEPLOYMENT)},
        ],
        fallbacks=[{"luna-primary": ["luna"]}],
        num_retries=0,
        cache_responses=True,
    )
    body: Final = {**_FOUR_TREES_STREAM, **(_USE_THE_CACHE if served_from_the_cache else {})}
    if served_from_the_cache:
        await _stream_through_the_proxy(monkeypatch, router, [], body)
    logged: Final = _LoggedEvents()
    prometheus: Final = PrometheusLogger()

    events, rows = await _stream_through_the_proxy(
        monkeypatch,
        router,
        [
            _HoldsTheWholeStream(),
            _CrashesOnCedar(ValueError("chunk hook crashed")),
            ProxyDBLogger(),
            logged,
            prometheus,
        ],
        {**body, "model": "luna-primary"},
    )
    await GLOBAL_LOGGING_WORKER.flush()

    assert events[-1]["error"]["message"] == "chunk hook crashed"
    assert [(row["status"], row["cache_hit"], row["spend"] > 0) for row in rows] == [
        ("failure", "False", not served_from_the_cache)
    ]
    assert rows[0]["completion_tokens"] > 0
    assert (logged.provider_calls_started, len(logged.successes)) == (1 if served_from_the_cache else 2, 0)
    assert [failure["api_base"] for failure in logged.failures] == [_FAILING_LUNA_API_BASE]
    assert {labels["api_base"] for labels, _ in _deployment_health_series(prometheus)} == {_FAILING_LUNA_API_BASE}
