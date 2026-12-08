import json
import threading
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Final
from urllib.parse import unquote

import pytest
from integration._support.anthropic_sse import CONTENT_BLOCK_START, message_start, message_stream, sse, text_delta
from integration._support.openai_wire import chat_stream
from integration._support.upstream import _aws_event_frame
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

import litellm
from litellm.types.utils import ModelResponseStream

_PREAMBLE: Final = "Let me check"
_PARTIAL_ARGUMENTS: Final = '{"city": "Par'
_BACKUP_TEXT: Final = "Sunny."
_EVENT_STREAM: Final = "application/vnd.amazon.eventstream"
_BEDROCK_MODEL_ID: Final = "anthropic.claude-scripted-9"
_WEATHER_TOOL: Final[dict[str, JsonValue]] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def _openai_frame(identity: str, delta: Mapping[str, JsonValue]) -> bytes:
    body: Final = {
        "id": identity,
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": dict(delta), "finish_reason": None}],
    }
    return b"data: " + json.dumps(body).encode() + b"\n\n"


def _openai_cut(marker: str) -> tuple[bytes, ...]:
    identity: Final = f"chatcmpl-{marker}"
    tool_call: Final[dict[str, JsonValue]] = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": _PARTIAL_ARGUMENTS},
    }
    return (
        _openai_frame(identity, {"role": "assistant", "content": _PREAMBLE}),
        _openai_frame(identity, {"tool_calls": [tool_call]}),
    )


def _anthropic_cut(marker: str) -> tuple[bytes, ...]:
    return (
        message_start(f"msg_{marker}", "claude-scripted-9"),
        CONTENT_BLOCK_START,
        text_delta(_PREAMBLE),
        sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
        sse(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": f"toolu_{marker}", "name": "get_weather", "input": {}},
            },
        ),
        sse(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": _PARTIAL_ARGUMENTS},
            },
        ),
    )


def _converse_frame(event_type: str, payload: Mapping[str, JsonValue]) -> bytes:
    return _aws_event_frame(event_type, payload, "sc", "u")


def _bedrock_cut(marker: str) -> tuple[bytes, ...]:
    return (
        _converse_frame("messageStart", {"role": "assistant"}),
        _converse_frame("contentBlockDelta", {"delta": {"text": _PREAMBLE}, "contentBlockIndex": 0}),
        _converse_frame("contentBlockStop", {"contentBlockIndex": 0}),
        _converse_frame(
            "contentBlockStart",
            {"start": {"toolUse": {"toolUseId": f"tooluse_{marker}", "name": "get_weather"}}, "contentBlockIndex": 1},
        ),
        _converse_frame(
            "contentBlockDelta", {"delta": {"toolUse": {"input": _PARTIAL_ARGUMENTS}}, "contentBlockIndex": 1}
        ),
    )


def _bedrock_complete(marker: str) -> tuple[bytes, ...]:
    return (
        _converse_frame("messageStart", {"role": "assistant"}),
        _converse_frame("contentBlockDelta", {"delta": {"text": _BACKUP_TEXT}, "contentBlockIndex": 0}),
        _converse_frame("contentBlockStop", {"contentBlockIndex": 0}),
        _converse_frame("messageStop", {"stopReason": "end_turn"}),
        _converse_frame("metadata", {"usage": {"inputTokens": 11, "outputTokens": 4, "totalTokens": 15}}),
    )


@dataclass(frozen=True, slots=True)
class _Provider:
    model: str
    target: str
    content_type: str
    api_base_path: str
    credentials: Mapping[str, str]
    cut: Callable[[str], tuple[bytes, ...]]
    complete: Callable[[str], tuple[bytes, ...]]


_PROVIDERS: Final[Mapping[str, _Provider]] = {
    "openai": _Provider(
        "openai/gpt-4o-mini",
        "/v1/chat/completions",
        "text/event-stream",
        "/v1",
        {"api_key": "synthetic-openai-key"},
        _openai_cut,
        lambda marker: chat_stream(f"chatcmpl-{marker}-backup", "gpt-4o-mini", _BACKUP_TEXT),
    ),
    "anthropic": _Provider(
        "anthropic/claude-scripted-9",
        "/v1/messages",
        "text/event-stream",
        "",
        {"api_key": "synthetic-anthropic-key"},
        _anthropic_cut,
        lambda marker: message_stream(f"msg_{marker}_backup", "claude-scripted-9", _BACKUP_TEXT),
    ),
    "bedrock_converse": _Provider(
        f"bedrock/converse/{_BEDROCK_MODEL_ID}",
        f"/model/{_BEDROCK_MODEL_ID}/converse-stream",
        _EVENT_STREAM,
        "",
        {
            "aws_access_key_id": "AKIASCRIPTEDPROVIDER",
            "aws_secret_access_key": "scripted-secret",
            "aws_region_name": "us-east-1",
        },
        _bedrock_cut,
        _bedrock_complete,
    ),
}


def _deployment(name: str, provider: _Provider, wire: Wire) -> dict[str, JsonValue]:
    return {
        "model_name": name,
        "litellm_params": {
            "model": provider.model,
            "api_base": wire.url + provider.api_base_path,
            **provider.credentials,
        },
    }


def _has_tool_call(chunks: Iterable[ModelResponseStream]) -> bool:
    return any(choice.delta.tool_calls for chunk in chunks for choice in chunk.choices)


def _text(chunks: Iterable[ModelResponseStream]) -> str:
    return "".join(choice.delta.content or "" for chunk in chunks for choice in chunk.choices)


def _posted(wire: Wire) -> tuple[Request, ...]:
    return tuple(request for request in wire.drain() if request.method == "POST")


@pytest.mark.parametrize("provider_name", sorted(_PROVIDERS))
def test_sync_router_stream_cut_after_a_tool_call_keeps_the_error_and_sends_no_fallback(provider_name: str) -> None:
    provider: Final = _PROVIDERS[provider_name]
    marker: Final = uuid.uuid4().hex
    caller_saw_tool_call: Final = threading.Event()

    def primary(request: Request) -> Reply:
        assert unquote(request.target) == provider.target, request.target
        return Reply(
            content_type=provider.content_type,
            chunks=(b"".join(provider.cut(marker)), b"never sent"),
            abort_after=1,
            gate_after_first=caller_saw_tool_call,
        )

    def backup(request: Request) -> Reply:
        return Reply(content_type=provider.content_type, chunks=provider.complete(marker))

    seen: Final[list[ModelResponseStream]] = []
    error: litellm.APIConnectionError | None = None
    with wire_server(primary) as primary_wire, wire_server(backup) as backup_wire:
        router: Final = litellm.Router(
            model_list=[_deployment("primary", provider, primary_wire), _deployment("backup", provider, backup_wire)],
            fallbacks=[{"primary": ["backup"]}],
            num_retries=0,
        )
        try:
            for chunk in router.completion(
                model="primary",
                messages=[{"role": "user", "content": f"What is the weather in Paris? {marker}"}],
                tools=[_WEATHER_TOOL],
                stream=True,
                max_tokens=64,
            ):
                seen.append(chunk)
                if _has_tool_call(seen):
                    caller_saw_tool_call.set()
        except litellm.APIConnectionError as raised:
            error = raised
        finally:
            caller_saw_tool_call.set()
        primary_requests: Final = _posted(primary_wire)
        backup_requests: Final = _posted(backup_wire)

    assert _text(seen).startswith(_PREAMBLE) and _has_tool_call(seen), seen
    assert backup_requests == (), (
        "a stream cut after a tool call went on to the fallback, which loses the tool call: "
        f"{[json.loads(request.body)['messages'] for request in backup_requests]}"
    )
    assert len(primary_requests) == 1, primary_requests
    assert error is not None, _text(seen)
