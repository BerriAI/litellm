from __future__ import annotations

import asyncio
import datetime
import json
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from typing import Final, TypeVar

import pytest
from integration._support.client import eventually, list_value, object_value, string_value
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm import CustomStreamWrapper, ModelResponse
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import Choices, ModelResponseStream, StreamingChoices

_T = TypeVar("_T")
_JSON: Final = TypeAdapter(dict[str, JsonValue])
_BEDROCK_OPUS: Final = "us.anthropic.claude-opus-4-8"
_JSON_TOOL: Final = "json_tool_call"
_BEDROCK_REJECTION: Final = (
    "The model returned the following errors: output_config.format: Extra inputs are not permitted"
)
_THINKING_REJECTION: Final = "messages.1.content.0: Invalid `signature` in `thinking` block"
_STRICT_TOOLS_REJECTION: Final = "Too many strict tools (1)"
_SCHEMA: Final = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}


class _LockedDict(dict[str, object]):
    """JSON-serializable dict subclass carrying an uncopyable threading.Lock."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._lock = threading.Lock()


class _RecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self._guard = threading.Lock()
        self.success_details: list[dict[str, object]] = []  # mutable-ok: test capture
        self.failure_details: list[dict[str, object]] = []  # mutable-ok: test capture

    def _capture(self, bucket: list[dict[str, object]], kwargs: Mapping[str, object]) -> None:
        litellm_params: Final = kwargs.get("litellm_params")
        metadata: Final = litellm_params.get("metadata") if isinstance(litellm_params, Mapping) else None
        entry: Final[dict[str, object]] = {
            "recovered_provider_errors": kwargs.get("recovered_provider_errors"),
            "retried_request_body": kwargs.get("retried_request_body"),
            "additional_args": kwargs.get("additional_args"),
            "messages": kwargs.get("messages"),
            "call_id": kwargs.get("litellm_call_id"),
            "metadata": metadata,
        }
        with self._guard:
            bucket.append(entry)

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._capture(self.success_details, kwargs)

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._capture(self.success_details, kwargs)

    def log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._capture(self.failure_details, kwargs)

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._capture(self.failure_details, kwargs)


async def _eventually_async(
    read: Callable[[], _T],
    satisfied: Callable[[_T], bool],
    *,
    seconds: float = 10.0,
) -> _T:
    deadline: Final = time.monotonic() + seconds
    while True:
        observed = read()
        if satisfied(observed):
            return observed
        assert time.monotonic() < deadline, f"Async state did not converge: {observed!r}"
        await asyncio.sleep(0.05)


def _has_thinking_block(messages: object) -> bool:
    if not isinstance(messages, list):
        return False
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(block, Mapping) and block.get("type") == "thinking" for block in content
        ):
            return True
    return False


def _has_strict_tool(tools: object) -> bool:
    return isinstance(tools, list) and any(isinstance(tool, Mapping) and tool.get("strict") is True for tool in tools)


def _anthropic_message_reply(message_id: str, text: str) -> Reply:
    payload: Final = {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 6},
    }
    return Reply(body=json.dumps(payload).encode())


def _anthropic_sse_reply(message_id: str, text: str) -> Reply:
    events: Final = (
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-6",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 12, "output_tokens": 0},
                },
            },
        ),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 6},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )
    chunks: Final = tuple(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode() for name, data in events)
    return Reply(content_type="text/event-stream", chunks=chunks)


def _anthropic_error_reply(status: int, error_type: str, message: str) -> Reply:
    return Reply(
        status=status,
        body=json.dumps({"type": "error", "error": {"type": error_type, "message": message}}).encode(),
    )


def _anthropic_thinking_messages(marker: str, *, locked: bool) -> list[dict[str, object]]:
    user_turn: dict[str, object] = {"role": "user", "content": f"probe {marker}"}
    assistant_turn: dict[str, object] = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "prior reasoning", "signature": "sig-invalid"},
            {"type": "text", "text": "prior answer"},
        ],
    }
    followup: dict[str, object] = {"role": "user", "content": f"continue {marker}"}
    if locked:
        return [_LockedDict(user_turn), _LockedDict(assistant_turn), _LockedDict(followup)]
    return [user_turn, assistant_turn, followup]


def _bedrock_converse_handler(marker: str) -> Callable[[Request], Reply]:
    def handle(request: Request) -> Reply:
        body: Final = _JSON.validate_json(request.body)
        output_config: Final = body.get("outputConfig")
        if isinstance(output_config, dict) and "textFormat" in output_config:
            return Reply(status=400, body=json.dumps({"message": _BEDROCK_REJECTION}).encode())
        tools: Final = list_value(object_value(body.get("toolConfig") or {"tools": []})["tools"])
        tool_names: Final = frozenset(
            string_value(object_value(object_value(tool)["toolSpec"])["name"]) for tool in tools
        )
        assert _JSON_TOOL in tool_names, f"expected {_JSON_TOOL} in retry tools, got {tool_names}"
        answer: Final = {"city": marker}
        if "/converse-stream" in request.target:
            from integration.sdk.test_bedrock_native_output_fallback_sdk import _converse_stream_reply

            return _converse_stream_reply(answer)
        payload: Final = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"toolUse": {"toolUseId": "tooluse_scripted", "name": _JSON_TOOL, "input": answer}}],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 11, "outputTokens": 7, "totalTokens": 18},
            "metrics": {"latencyMs": 1},
        }
        return Reply(body=json.dumps(payload).encode())

    return handle


def _install_logger(recorder: _RecordingLogger) -> list[object]:
    previous: Final = list(litellm.callbacks)
    litellm.callbacks = [*previous, recorder]  # test-quality-ok: SDK test restores prior callbacks in finally
    return previous


def _restore_callbacks(previous: list[object]) -> None:
    litellm.callbacks = previous  # test-quality-ok: restores litellm.callbacks saved by _install_logger


def _make_logging_obj(model: str, messages: list[dict[str, object]], *, stream: bool) -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model=model,
        messages=messages,
        stream=stream,
        call_type="anthropic_messages",
        start_time=datetime.datetime.now(),
        litellm_call_id=f"call-{uuid.uuid4().hex}",
        function_id=f"fn-{uuid.uuid4().hex}",
    )


@pytest.mark.asyncio
async def test_python_http_handler_anthropic_messages_non_stream_retry_survives_uncopyable_body() -> None:
    marker: Final = uuid.uuid4().hex
    message_id: Final = f"msg_{marker[:16]}"
    messages: Final = _anthropic_thinking_messages(marker, locked=False)
    logging_obj: Final = _make_logging_obj("claude-sonnet-4-6", messages, stream=False)

    def upstream(request: Request) -> Reply:
        body: Final = _JSON.validate_json(request.body)
        if _has_thinking_block(body.get("messages")):
            return _anthropic_error_reply(400, "invalid_request_error", _THINKING_REJECTION)
        return _anthropic_message_reply(message_id, f"py-ok {marker}")

    handler: Final = BaseLLMHTTPHandler()
    with wire_server(upstream) as wire:
        response: Final = await handler.async_anthropic_messages_handler(
            model="claude-sonnet-4-6",
            messages=messages,
            anthropic_messages_provider_config=AnthropicMessagesConfig(),
            anthropic_messages_optional_request_params={
                "max_tokens": 128,
                "metadata": _LockedDict({"user_id": f"user-{marker}"}),
            },
            litellm_params=GenericLiteLLMParams(api_base=wire.url, api_key="synthetic-anthropic-key"),
            logging_obj=logging_obj,
            api_key="synthetic-anthropic-key",
            api_base=wire.url,
            custom_llm_provider="anthropic",
            stream=False,
        )
        requests: Final = wire.drain()

    assert isinstance(response, Mapping) and response["id"] == message_id
    assert response["content"][0]["text"] == f"py-ok {marker}"
    assert len(requests) == 2
    assert _has_thinking_block(_JSON.validate_json(requests[0].body).get("messages"))
    assert not _has_thinking_block(_JSON.validate_json(requests[1].body).get("messages"))
    recovered: Final = logging_obj.model_call_details.get("recovered_provider_errors")
    assert isinstance(recovered, list) and len(recovered) == 1
    assert recovered[0]["trigger"] == "thinking_strip"
    retried_body: Final = logging_obj.model_call_details.get("retried_request_body")
    assert isinstance(retried_body, Mapping) and not _has_thinking_block(retried_body.get("messages"))
    assert _has_thinking_block(logging_obj.model_call_details.get("messages"))


@pytest.mark.asyncio
async def test_python_http_handler_anthropic_messages_stream_retry_survives_uncopyable_body() -> None:
    marker: Final = uuid.uuid4().hex
    message_id: Final = f"msg_{marker[:16]}"
    messages: Final = _anthropic_thinking_messages(marker, locked=False)
    logging_obj: Final = _make_logging_obj("claude-sonnet-4-6", messages, stream=True)

    def upstream(request: Request) -> Reply:
        body: Final = _JSON.validate_json(request.body)
        if _has_thinking_block(body.get("messages")):
            return _anthropic_error_reply(400, "invalid_request_error", _THINKING_REJECTION)
        return _anthropic_sse_reply(message_id, f"py-stream {marker}")

    handler: Final = BaseLLMHTTPHandler()
    chunks_seen: list[bytes] = []
    with wire_server(upstream) as wire:
        stream: Final = await handler.async_anthropic_messages_handler(
            model="claude-sonnet-4-6",
            messages=messages,
            anthropic_messages_provider_config=AnthropicMessagesConfig(),
            anthropic_messages_optional_request_params={
                "max_tokens": 128,
                "stream": True,
                "metadata": _LockedDict({"user_id": f"user-{marker}"}),
            },
            litellm_params=GenericLiteLLMParams(api_base=wire.url, api_key="synthetic-anthropic-key"),
            logging_obj=logging_obj,
            api_key="synthetic-anthropic-key",
            api_base=wire.url,
            custom_llm_provider="anthropic",
            stream=True,
        )
        async for chunk in stream:
            chunks_seen.append(chunk if isinstance(chunk, bytes) else str(chunk).encode())
        requests: Final = wire.drain()

    joined: Final = b"".join(chunks_seen).decode("utf-8", errors="replace")
    assert message_id in joined and f"py-stream {marker}" in joined, joined
    assert len(requests) == 2
    recovered: Final = logging_obj.model_call_details.get("recovered_provider_errors")
    assert isinstance(recovered, list) and len(recovered) == 1
    assert recovered[0]["trigger"] == "thinking_strip"


@pytest.mark.asyncio
async def test_python_http_handler_strict_tools_retry_survives_uncopyable_messages() -> None:
    marker: Final = uuid.uuid4().hex
    message_id: Final = f"msg_{marker[:16]}"
    messages: Final = [_LockedDict({"role": "user", "content": f"strict {marker}"})]
    logging_obj: Final = _make_logging_obj("claude-sonnet-4-6", messages, stream=False)

    def upstream(request: Request) -> Reply:
        body: Final = _JSON.validate_json(request.body)
        if _has_strict_tool(body.get("tools")):
            return _anthropic_error_reply(400, "invalid_request_error", _STRICT_TOOLS_REJECTION)
        return _anthropic_message_reply(message_id, f"py-strict {marker}")

    handler: Final = BaseLLMHTTPHandler()
    with wire_server(upstream) as wire:
        response: Final = await handler.async_anthropic_messages_handler(
            model="claude-sonnet-4-6",
            messages=messages,
            anthropic_messages_provider_config=AnthropicMessagesConfig(),
            anthropic_messages_optional_request_params={
                "max_tokens": 128,
                "tools": [
                    {
                        "name": "lookup_city",
                        "description": "Look up a city",
                        "input_schema": _SCHEMA,
                        "strict": True,
                    }
                ],
            },
            litellm_params=GenericLiteLLMParams(api_base=wire.url, api_key="synthetic-anthropic-key", drop_params=True),
            logging_obj=logging_obj,
            api_key="synthetic-anthropic-key",
            api_base=wire.url,
            custom_llm_provider="anthropic",
            stream=False,
        )
        requests: Final = wire.drain()

    assert isinstance(response, Mapping) and response["id"] == message_id
    assert len(requests) == 2
    assert _has_strict_tool(_JSON.validate_json(requests[0].body).get("tools"))
    assert not _has_strict_tool(_JSON.validate_json(requests[1].body).get("tools"))
    recovered: Final = logging_obj.model_call_details.get("recovered_provider_errors")
    assert isinstance(recovered, list) and len(recovered) == 1
    assert recovered[0]["trigger"] == "strict_tools_drop"


@pytest.mark.asyncio
async def test_python_http_handler_copyable_control_still_detaches_original_snapshot() -> None:
    marker: Final = uuid.uuid4().hex
    message_id: Final = f"msg_{marker[:16]}"
    messages: Final = _anthropic_thinking_messages(marker, locked=False)
    logging_obj: Final = _make_logging_obj("claude-sonnet-4-6", messages, stream=False)

    def upstream(request: Request) -> Reply:
        body: Final = _JSON.validate_json(request.body)
        if _has_thinking_block(body.get("messages")):
            return _anthropic_error_reply(400, "invalid_request_error", _THINKING_REJECTION)
        return _anthropic_message_reply(message_id, f"py-control {marker}")

    handler: Final = BaseLLMHTTPHandler()
    with wire_server(upstream) as wire:
        response: Final = await handler.async_anthropic_messages_handler(
            model="claude-sonnet-4-6",
            messages=messages,
            anthropic_messages_provider_config=AnthropicMessagesConfig(),
            anthropic_messages_optional_request_params={"max_tokens": 128},
            litellm_params=GenericLiteLLMParams(api_base=wire.url, api_key="synthetic-anthropic-key"),
            logging_obj=logging_obj,
            api_key="synthetic-anthropic-key",
            api_base=wire.url,
            custom_llm_provider="anthropic",
            stream=False,
        )
        requests: Final = wire.drain()

    assert isinstance(response, Mapping) and response["id"] == message_id
    assert len(requests) == 2
    additional_args: Final = logging_obj.model_call_details.get("additional_args")
    assert isinstance(additional_args, Mapping)
    original_body: Final = additional_args.get("complete_input_dict")
    retried_body: Final = logging_obj.model_call_details.get("retried_request_body")
    assert isinstance(original_body, Mapping) and _has_thinking_block(original_body.get("messages")), (
        "copyable request snapshot must stay detached from in-place retry mutation"
    )
    assert isinstance(retried_body, Mapping) and not _has_thinking_block(retried_body.get("messages"))


@pytest.mark.asyncio
async def test_anthropic_messages_non_stream_retry_survives_uncopyable_messages() -> None:
    marker: Final = uuid.uuid4().hex
    message_id: Final = f"msg_{marker[:16]}"
    recorder: Final = _RecordingLogger()

    def upstream(request: Request) -> Reply:
        body: Final = _JSON.validate_json(request.body)
        if _has_thinking_block(body.get("messages")):
            return _anthropic_error_reply(400, "invalid_request_error", _THINKING_REJECTION)
        return _anthropic_message_reply(message_id, f"ok {marker}")

    previous: Final = _install_logger(recorder)
    try:
        with wire_server(upstream) as wire:
            response: Final = await litellm.anthropic.messages.acreate(
                model="anthropic/claude-sonnet-4-6",
                max_tokens=128,
                messages=_anthropic_thinking_messages(marker, locked=True),
                api_base=wire.url,
                api_key="synthetic-anthropic-key",
            )
            requests: Final = wire.drain()
        events: Final = await _eventually_async(lambda: list(recorder.success_details), lambda items: len(items) >= 1)
    finally:
        _restore_callbacks(previous)

    assert isinstance(response, Mapping), response
    assert response["id"] == message_id
    assert response["content"][0]["text"] == f"ok {marker}"
    assert len(requests) == 2, f"expected 2 upstream attempts (400 then 200), got {len(requests)}"
    assert _has_thinking_block(_JSON.validate_json(requests[0].body).get("messages"))
    assert not _has_thinking_block(_JSON.validate_json(requests[1].body).get("messages"))
    recovered: Final = events[0]["recovered_provider_errors"]
    assert isinstance(recovered, list) and len(recovered) == 1, recovered
    assert recovered[0]["status_code"] == 400
    assert recovered[0]["trigger"] == "thinking_strip"


@pytest.mark.asyncio
async def test_anthropic_messages_stream_retry_survives_uncopyable_messages() -> None:
    marker: Final = uuid.uuid4().hex
    message_id: Final = f"msg_{marker[:16]}"
    recorder: Final = _RecordingLogger()

    def upstream(request: Request) -> Reply:
        body: Final = _JSON.validate_json(request.body)
        if _has_thinking_block(body.get("messages")):
            return _anthropic_error_reply(400, "invalid_request_error", _THINKING_REJECTION)
        return _anthropic_sse_reply(message_id, f"stream {marker}")

    previous: Final = _install_logger(recorder)
    chunks_seen: list[bytes] = []
    try:
        with wire_server(upstream) as wire:
            stream: Final = await litellm.anthropic.messages.acreate(
                model="anthropic/claude-sonnet-4-6",
                max_tokens=128,
                messages=_anthropic_thinking_messages(marker, locked=True),
                stream=True,
                api_base=wire.url,
                api_key="synthetic-anthropic-key",
            )
            async for chunk in stream:
                chunks_seen.append(chunk if isinstance(chunk, bytes) else str(chunk).encode())
            requests: Final = wire.drain()
        events: Final = await _eventually_async(lambda: list(recorder.success_details), lambda items: len(items) >= 1)
    finally:
        _restore_callbacks(previous)

    joined: Final = b"".join(chunks_seen).decode("utf-8", errors="replace")
    assert message_id in joined and f"stream {marker}" in joined, joined
    assert len(requests) == 2, f"expected 2 upstream attempts, got {len(requests)}"
    assert _has_thinking_block(_JSON.validate_json(requests[0].body).get("messages"))
    assert not _has_thinking_block(_JSON.validate_json(requests[1].body).get("messages"))
    recovered: Final = events[0]["recovered_provider_errors"]
    assert isinstance(recovered, list) and len(recovered) == 1, recovered
    assert recovered[0]["trigger"] == "thinking_strip"


@pytest.mark.asyncio
async def test_anthropic_messages_strict_tools_retry_survives_uncopyable_messages() -> None:
    marker: Final = uuid.uuid4().hex
    message_id: Final = f"msg_{marker[:16]}"
    recorder: Final = _RecordingLogger()

    def upstream(request: Request) -> Reply:
        body: Final = _JSON.validate_json(request.body)
        if _has_strict_tool(body.get("tools")):
            return _anthropic_error_reply(400, "invalid_request_error", _STRICT_TOOLS_REJECTION)
        return _anthropic_message_reply(message_id, f"strict-ok {marker}")

    previous: Final = _install_logger(recorder)
    try:
        with wire_server(upstream) as wire:
            response: Final = await litellm.anthropic.messages.acreate(
                model="anthropic/claude-sonnet-4-6",
                max_tokens=128,
                messages=[_LockedDict({"role": "user", "content": f"tool {marker}"})],
                tools=[
                    {
                        "name": "lookup_city",
                        "description": "Look up a city",
                        "input_schema": _SCHEMA,
                        "strict": True,
                    }
                ],
                drop_params=True,
                api_base=wire.url,
                api_key="synthetic-anthropic-key",
            )
            requests: Final = wire.drain()
        events: Final = await _eventually_async(lambda: list(recorder.success_details), lambda items: len(items) >= 1)
    finally:
        _restore_callbacks(previous)

    assert isinstance(response, Mapping) and response["id"] == message_id
    assert len(requests) == 2
    assert _has_strict_tool(_JSON.validate_json(requests[0].body).get("tools"))
    assert not _has_strict_tool(_JSON.validate_json(requests[1].body).get("tools"))
    recovered: Final = events[0]["recovered_provider_errors"]
    assert isinstance(recovered, list) and len(recovered) == 1
    assert recovered[0]["trigger"] == "strict_tools_drop"


def _bedrock_request(wire: Wire, marker: str, *, stream: bool) -> Mapping[str, object]:
    return {
        "model": f"bedrock/converse/{_BEDROCK_OPUS}",
        "messages": [_LockedDict({"role": "user", "content": f"Name a city. probe {marker}"})],
        "additional_model_request_fields": {"nested": _LockedDict({"audit_marker": marker})},
        "api_base": wire.url,
        "api_key": "synthetic-bedrock-bearer",
        "aws_region_name": "us-east-1",
        "max_tokens": 2048,
        "thinking": {"type": "adaptive"},
        "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": _SCHEMA}},
        "num_retries": 0,
        "stream": stream,
    }


def test_bedrock_converse_sync_retry_survives_uncopyable_request_fields() -> None:
    marker: Final = uuid.uuid4().hex
    recorder: Final = _RecordingLogger()
    previous: Final = _install_logger(recorder)
    try:
        with wire_server(_bedrock_converse_handler(marker)) as wire:
            response: Final = litellm.completion(**_bedrock_request(wire, marker, stream=False))
            requests: Final = wire.drain()
        events: Final = eventually(lambda: list(recorder.success_details), lambda items: len(items) >= 1, seconds=10)
    finally:
        _restore_callbacks(previous)

    assert isinstance(response, ModelResponse)
    (choice,) = response.choices
    assert isinstance(choice, Choices)
    assert json.loads(string_value(choice.message.content)) == {"city": marker}
    assert len(requests) == 2
    recovered: Final = events[0]["recovered_provider_errors"]
    assert isinstance(recovered, list) and len(recovered) == 1
    assert recovered[0]["status_code"] == 400


@pytest.mark.asyncio
async def test_bedrock_converse_async_retry_survives_uncopyable_request_fields() -> None:
    marker: Final = uuid.uuid4().hex
    recorder: Final = _RecordingLogger()
    previous: Final = _install_logger(recorder)
    try:
        with wire_server(_bedrock_converse_handler(marker)) as wire:
            response: Final = await litellm.acompletion(**_bedrock_request(wire, marker, stream=False))
            requests: Final = wire.drain()
        events: Final = await _eventually_async(lambda: list(recorder.success_details), lambda items: len(items) >= 1)
    finally:
        _restore_callbacks(previous)

    assert isinstance(response, ModelResponse)
    (choice,) = response.choices
    assert isinstance(choice, Choices)
    assert json.loads(string_value(choice.message.content)) == {"city": marker}
    assert len(requests) == 2
    recovered: Final = events[0]["recovered_provider_errors"]
    assert isinstance(recovered, list) and len(recovered) == 1


def test_bedrock_converse_sync_stream_retry_survives_uncopyable_request_fields() -> None:
    marker: Final = uuid.uuid4().hex
    recorder: Final = _RecordingLogger()
    previous: Final = _install_logger(recorder)
    try:
        with wire_server(_bedrock_converse_handler(marker)) as wire:
            stream: Final = litellm.completion(**_bedrock_request(wire, marker, stream=True))
            assert isinstance(stream, CustomStreamWrapper)
            text_parts: list[str] = []
            for chunk in stream:
                assert isinstance(chunk, (ModelResponse, ModelResponseStream))
                if chunk.choices:
                    choice = chunk.choices[0]
                    assert isinstance(choice, StreamingChoices)
                    if choice.delta.content:
                        text_parts.append(choice.delta.content)
            requests: Final = wire.drain()
        events: Final = eventually(lambda: list(recorder.success_details), lambda items: len(items) >= 1, seconds=10)
    finally:
        _restore_callbacks(previous)

    assert json.loads("".join(text_parts)) == {"city": marker}
    assert len(requests) == 2
    recovered: Final = events[0]["recovered_provider_errors"]
    assert isinstance(recovered, list) and len(recovered) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "error_type", "expected_exc"),
    [
        (400, "invalid_request_error", litellm.BadRequestError),
        (401, "authentication_error", litellm.AuthenticationError),
    ],
    ids=["non_recoverable_400", "auth_401"],
)
async def test_anthropic_messages_non_recoverable_error_with_uncopyable_messages_surfaces_provider_error(
    status_code: int, error_type: str, expected_exc: type[Exception]
) -> None:
    marker: Final = uuid.uuid4().hex

    def upstream(request: Request) -> Reply:
        return _anthropic_error_reply(status_code, error_type, f"fatal {marker}")

    with wire_server(upstream) as wire:
        with pytest.raises(expected_exc) as exc_info:
            await litellm.anthropic.messages.acreate(
                model="anthropic/claude-sonnet-4-6",
                max_tokens=128,
                messages=[_LockedDict({"role": "user", "content": f"sad {marker}"})],
                api_base=wire.url,
                api_key="synthetic-anthropic-key",
            )
        requests: Final = wire.drain()

    assert marker in str(exc_info.value)
    assert len(requests) == 1, f"non-recoverable error must not retry, saw {len(requests)} attempts"


@pytest.mark.asyncio
async def test_anthropic_messages_multi_attempt_recovery_survives_uncopyable_messages() -> None:
    marker: Final = uuid.uuid4().hex
    message_id: Final = f"msg_{marker[:16]}"
    recorder: Final = _RecordingLogger()

    def upstream(request: Request) -> Reply:
        body: Final = _JSON.validate_json(request.body)
        if _has_thinking_block(body.get("messages")):
            return _anthropic_error_reply(400, "invalid_request_error", _THINKING_REJECTION)
        if _has_strict_tool(body.get("tools")):
            return _anthropic_error_reply(400, "invalid_request_error", _STRICT_TOOLS_REJECTION)
        return _anthropic_message_reply(message_id, f"multi {marker}")

    previous: Final = _install_logger(recorder)
    try:
        with wire_server(upstream) as wire:
            response: Final = await litellm.anthropic.messages.acreate(
                model="anthropic/claude-sonnet-4-6",
                max_tokens=128,
                messages=_anthropic_thinking_messages(marker, locked=True),
                tools=[
                    {
                        "name": "lookup_city",
                        "description": "Look up a city",
                        "input_schema": _SCHEMA,
                        "strict": True,
                    }
                ],
                drop_params=True,
                api_base=wire.url,
                api_key="synthetic-anthropic-key",
            )
            requests: Final = wire.drain()
        events: Final = await _eventually_async(lambda: list(recorder.success_details), lambda items: len(items) >= 1)
    finally:
        _restore_callbacks(previous)

    assert isinstance(response, Mapping) and response["id"] == message_id
    assert len(requests) == 3, f"expected 3 upstream attempts, got {len(requests)}"
    recovered: Final = events[0]["recovered_provider_errors"]
    assert isinstance(recovered, list) and len(recovered) == 2, recovered
    assert [entry["trigger"] for entry in recovered] == ["thinking_strip", "strict_tools_drop"]


@pytest.mark.asyncio
async def test_anthropic_messages_concurrent_identical_uncopyable_requests_log_idempotently() -> None:
    marker: Final = uuid.uuid4().hex
    counter_lock: Final = threading.Lock()
    counter: list[int] = [0]
    recorder: Final = _RecordingLogger()

    def upstream(request: Request) -> Reply:
        body: Final = _JSON.validate_json(request.body)
        if _has_thinking_block(body.get("messages")):
            return _anthropic_error_reply(400, "invalid_request_error", _THINKING_REJECTION)
        with counter_lock:
            counter[0] += 1
            seq = counter[0]
        return _anthropic_message_reply(f"msg_{marker[:10]}_{seq}", f"concurrent {seq}")

    previous: Final = _install_logger(recorder)
    try:
        with wire_server(upstream) as wire:
            responses: Final = await asyncio.gather(
                *[
                    litellm.anthropic.messages.acreate(
                        model="anthropic/claude-sonnet-4-6",
                        max_tokens=128,
                        messages=_anthropic_thinking_messages(marker, locked=True),
                        api_base=wire.url,
                        api_key="synthetic-anthropic-key",
                    )
                    for _ in range(6)
                ]
            )
            requests: Final = wire.drain()
        events: Final = await _eventually_async(lambda: list(recorder.success_details), lambda items: len(items) == 6)
    finally:
        _restore_callbacks(previous)

    response_ids: Final = {resp["id"] for resp in responses if isinstance(resp, Mapping)}
    assert len(response_ids) == 6
    assert len(requests) == 12, f"expected 12 upstream requests (6x 400 + 6x 200), got {len(requests)}"
    call_ids: Final = {event["call_id"] for event in events}
    assert len(call_ids) == 6
    assert all(
        isinstance(event["recovered_provider_errors"], list) and len(event["recovered_provider_errors"]) == 1
        for event in events
    )


def test_logging_preserving_original_request_retry_lifecycle_survives_uncopyable_body() -> None:
    marker: Final = uuid.uuid4().hex
    messages: Final = [_LockedDict({"role": "user", "content": f"lifecycle {marker}"})]
    logging_obj: Final = _make_logging_obj("claude-sonnet-4-6", messages, stream=False)
    original_body: Final[dict[str, object]] = {
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": f"first {marker}"}],
        "metadata": _LockedDict({"trace": marker}),
    }
    retried_body: Final[dict[str, object]] = {
        "model": "claude-sonnet-4-6",
        "messages": [{"role": "user", "content": f"retry {marker}"}],
        "metadata": _LockedDict({"trace": f"retry-{marker}"}),
    }

    logging_obj.pre_call(
        input=messages,
        api_key="synthetic-key",
        additional_args={"complete_input_dict": original_body, "api_base": "http://127.0.0.1:1"},
    )
    with logging_obj.preserving_original_request_for_retry():
        logging_obj.pre_call(
            input=messages,
            api_key="synthetic-key",
            additional_args={"complete_input_dict": retried_body, "api_base": "http://127.0.0.1:1"},
        )
        logging_obj.record_recovered_provider_errors(
            [
                {
                    "status_code": 400,
                    "error_type": "invalid_request_error",
                    "message": _THINKING_REJECTION,
                    "trigger": "thinking_strip",
                }
            ]
        )
    logging_obj.post_call(
        input=messages,
        api_key="synthetic-key",
        original_response={"id": f"msg_{marker[:16]}"},
        additional_args={"complete_input_dict": retried_body},
    )

    recovered: Final = logging_obj.model_call_details.get("recovered_provider_errors")
    assert isinstance(recovered, list) and len(recovered) == 1
    assert recovered[0]["trigger"] == "thinking_strip"
    logged_retried: Final = logging_obj.model_call_details.get("retried_request_body")
    assert isinstance(logged_retried, Mapping)
    assert logged_retried["messages"] == [{"role": "user", "content": f"retry {marker}"}]
    additional_args: Final = logging_obj.model_call_details.get("additional_args")
    assert isinstance(additional_args, Mapping)
    restored_original: Final = additional_args.get("complete_input_dict")
    assert isinstance(restored_original, Mapping)
    assert restored_original["messages"] == [{"role": "user", "content": f"first {marker}"}]
