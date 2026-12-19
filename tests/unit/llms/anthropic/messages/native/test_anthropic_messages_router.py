from __future__ import annotations

import asyncio
import json
import logging
import struct
import time
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Mapping
from datetime import datetime
from typing import Final
from zlib import crc32

import httpx
import pytest
import respx

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.anthropic.messages.native import handler as python_messages
from litellm.router import Router
from litellm.types.llms.anthropic import (
    AnthropicMessagesTextParam,
    AnthropicMessagesTool,
    AnthropicMessagesUserMessageParam,
    AnthropicToolSearchToolRegex,
)
from litellm.types.utils import StandardLoggingPayload

_ALIAS: Final = "claude-special-alias"
_ANTHROPIC_MODEL: Final = "claude-haiku-4-5-20251001"
_BEDROCK_SONNET: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
_OPENAI_MODEL: Final = "openai/gpt-4.1-mini"
_JOKE: Final = "why did the chicken cross the road"
_PROMPT: Final = "Hello, can you tell me a short joke?"
_ANTHROPIC_URL: Final = r".*api\.anthropic\.com/v1/messages.*"
_SERVER_SIDE_FALLBACKS: Final = "_anthropic_server_side_fallbacks"
_OPENAI_RESPONSES_URL: Final = r".*api\.openai\.com/v1/responses.*"
_BEDROCK_CONVERSE_URL: Final = r".*bedrock-runtime.*/converse$"
_BEDROCK_CONVERSE_STREAM_URL: Final = r".*bedrock-runtime.*/converse-stream$"


def _anthropic_body(model: str = _ANTHROPIC_MODEL, msg_id: str = "msg_1") -> Mapping[str, object]:
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": _JOKE}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }


_CONVERSE_BODY: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": _JOKE}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 10, "outputTokens": 20, "totalTokens": 30},
}

_OPENAI_BODY: Final = {
    "id": "resp_1",
    "object": "response",
    "status": "completed",
    "created_at": 1700000000,
    "model": "gpt-4.1-mini",
    "output": [
        {
            "type": "message",
            "id": "msg_out_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": _JOKE, "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
}

_STREAM_EVENTS: Final = (
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": _ANTHROPIC_MODEL,
            "content": [],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 1,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        },
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": _JOKE}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 20}},
    {"type": "message_stop"},
)


class _RecordingLogger(CustomLogger):
    def __init__(self, messages: list[AnthropicMessagesUserMessageParam]) -> None:
        super().__init__()
        self.messages: Final = messages
        self.payloads: tuple[StandardLoggingPayload, ...] = ()
        self.received: Final = asyncio.Event()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        payload: Final = kwargs.get("standard_logging_object")
        if payload is not None and payload["messages"] == self.messages:
            self.payloads = (*self.payloads, payload)
            self.received.set()


def _unique_messages() -> list[AnthropicMessagesUserMessageParam]:
    return [{"role": "user", "content": f"{_PROMPT} {uuid.uuid4().hex}"}]


def _router(model_name: str, model: str, **router_kwargs: object) -> Router:
    return Router(
        model_list=[{"model_name": model_name, "litellm_params": {"model": model, "api_key": "fake-key"}}],
        **router_kwargs,
    )


def _event_frame(event_type: str, payload: Mapping[str, object]) -> bytes:
    def header(name: str, value: str) -> bytes:
        name_b: Final = name.encode()
        value_b: Final = value.encode()
        return (
            struct.pack("!B", len(name_b)) + name_b + struct.pack("!B", 7) + struct.pack("!H", len(value_b)) + value_b
        )

    payload_b: Final = json.dumps(payload).encode()
    headers_b: Final = (
        header(":event-type", event_type)
        + header(":content-type", "application/json")
        + header(":message-type", "event")
    )
    prelude: Final = struct.pack("!II", 16 + len(headers_b) + len(payload_b), len(headers_b))
    prelude_crc: Final = crc32(prelude) & 0xFFFFFFFF
    message: Final = struct.pack("!I", prelude_crc) + headers_b + payload_b
    return prelude + message + struct.pack("!I", crc32(message, prelude_crc) & 0xFFFFFFFF)


def _anthropic_sse_body() -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _STREAM_EVENTS).encode()


def _converse_stream_body() -> bytes:
    return (
        _event_frame("messageStart", {"role": "assistant"})
        + _event_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": _JOKE}})
        + _event_frame("contentBlockStop", {"contentBlockIndex": 0})
        + _event_frame("messageStop", {"stopReason": "end_turn"})
        + _event_frame(
            "metadata",
            {
                "usage": {
                    "inputTokens": 10,
                    "outputTokens": 20,
                    "totalTokens": 530,
                    "cacheReadInputTokens": 500,
                    "cacheWriteInputTokens": 0,
                },
                "metrics": {"latencyMs": 10},
            },
        )
    )


def _set_fake_aws_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")


def _sse_events(raw: str) -> tuple[Mapping[str, object], ...]:
    return tuple(json.loads(line[len("data: ") :]) for line in raw.splitlines() if line.startswith("data: "))


async def _stream_events(stream: object) -> tuple[Mapping[str, object], ...]:
    assert isinstance(stream, AsyncIterable), type(stream)
    chunks: Final = [chunk async for chunk in stream]
    raw: Final = "".join(chunk.decode() for chunk in chunks if isinstance(chunk, bytes))
    dict_events: Final = tuple(chunk for chunk in chunks if isinstance(chunk, Mapping))
    return _sse_events(raw) + dict_events


async def _wait_for_payload(recorder: _RecordingLogger) -> None:
    await asyncio.wait_for(recorder.received.wait(), timeout=30.0)


def _assert_anthropic_message(response: object, model: str) -> None:
    assert isinstance(response, dict), type(response)
    assert response["type"] == "message"
    assert response["role"] == "assistant"
    assert response["model"] == model
    assert isinstance(response["id"], str) and response["id"]
    block: Final = response["content"][0]
    assert isinstance(block, dict), type(block)
    assert block["type"] == "text"
    assert block["text"] == _JOKE


@pytest.fixture(autouse=True)
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


@pytest.fixture(autouse=True)
def _python_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "anthropic_messages", python_messages.anthropic_messages)


@pytest.mark.asyncio
async def test_router_aanthropic_messages_non_streaming_posts_anthropic_body(respx_mock):
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=_anthropic_body())
    )
    response: Final = await _router(_ALIAS, _ANTHROPIC_MODEL).aanthropic_messages(
        messages=[{"role": "user", "content": _PROMPT}],
        model=_ALIAS,
        max_tokens=100,
    )
    sent: Final = json.loads(route.calls.last.request.read())
    assert sent["model"] == _ANTHROPIC_MODEL
    assert sent["max_tokens"] == 100
    assert sent["messages"] == [{"role": "user", "content": _PROMPT}]
    _assert_anthropic_message(response, _ANTHROPIC_MODEL)


@pytest.mark.asyncio
async def test_router_aanthropic_messages_latency_routing_forwards_user_id(respx_mock):
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=_anthropic_body())
    )
    response: Final = await _router(
        _ALIAS, _ANTHROPIC_MODEL, routing_strategy="latency-based-routing"
    ).aanthropic_messages(
        messages=[{"role": "user", "content": _PROMPT}],
        model=_ALIAS,
        max_tokens=100,
        metadata={"user_id": "hello"},
    )
    sent: Final = json.loads(route.calls.last.request.read())
    assert sent["model"] == _ANTHROPIC_MODEL
    assert sent["metadata"] == {"user_id": "hello"}
    _assert_anthropic_message(response, _ANTHROPIC_MODEL)


@pytest.mark.asyncio
async def test_router_aanthropic_messages_bedrock_converse(respx_mock, monkeypatch):
    _set_fake_aws_env(monkeypatch)
    converse_route: Final = respx_mock.post(url__regex=_BEDROCK_CONVERSE_URL).mock(
        return_value=httpx.Response(200, json=_CONVERSE_BODY)
    )
    converse_model: Final = f"bedrock/converse/{_BEDROCK_SONNET}"
    router: Final = Router(model_list=[{"model_name": converse_model, "litellm_params": {"model": converse_model}}])
    converse_response: Final = await router.aanthropic_messages(
        messages=[{"role": "user", "content": _PROMPT}], model=converse_model, max_tokens=100
    )
    assert converse_route.call_count == 1
    converse_request: Final = converse_route.calls.last.request
    assert "authorization" in converse_request.headers
    assert json.loads(converse_request.read())["messages"] == [{"role": "user", "content": [{"text": _PROMPT}]}]
    _assert_anthropic_message(converse_response, _BEDROCK_SONNET)


def test_sync_openai_bridge_anthropic_messages_returns_content_blocks(respx_mock):
    route: Final = respx_mock.post(url__regex=_OPENAI_RESPONSES_URL).mock(
        return_value=httpx.Response(200, json=_OPENAI_BODY)
    )
    response: Final = litellm.anthropic.messages.create(
        messages=[{"role": "user", "content": _PROMPT}],
        model=_OPENAI_MODEL,
        max_tokens=100,
        api_key="fake-key",
    )
    sent: Final = json.loads(route.calls.last.request.read())
    assert sent["model"] == "gpt-4.1-mini"
    assert isinstance(response, dict)
    assert response["content"][0]["text"] == _JOKE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "url", "body", "expected_model"),
    [
        pytest.param(_ANTHROPIC_MODEL, _ANTHROPIC_URL, _anthropic_body(), _ANTHROPIC_MODEL, id="anthropic"),
        pytest.param(_OPENAI_MODEL, _OPENAI_RESPONSES_URL, _OPENAI_BODY, "gpt-4.1-mini", id="openai-bridge"),
    ],
)
async def test_acreate_non_streaming_returns_dict_content_blocks(
    respx_mock, monkeypatch, model: str, url: str, body: Mapping[str, object], expected_model: str
):
    _set_fake_aws_env(monkeypatch)
    route: Final = respx_mock.post(url__regex=url).mock(return_value=httpx.Response(200, json=body))
    response: Final = await python_messages.anthropic_messages(
        messages=[{"role": "user", "content": _PROMPT}],
        model=model,
        max_tokens=100,
        api_key="fake-key",
    )
    assert route.call_count == 1
    _assert_anthropic_message(response, expected_model)


@pytest.mark.asyncio
async def test_router_aanthropic_messages_non_streaming_logs_usage_model_and_cost(respx_mock, monkeypatch):
    messages: Final = _unique_messages()
    recorder: Final = _RecordingLogger(messages)
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    respx_mock.post(url__regex=_ANTHROPIC_URL).mock(return_value=httpx.Response(200, json=_anthropic_body()))
    response: Final = await _router(_ALIAS, _ANTHROPIC_MODEL).aanthropic_messages(
        messages=messages, model=_ALIAS, max_tokens=100
    )
    await _wait_for_payload(recorder)
    assert len(recorder.payloads) == 1
    payload: Final = recorder.payloads[0]
    assert payload["status"] == "success"
    assert payload["messages"] == messages
    assert payload["response"] is not None
    assert payload["model"] == _ANTHROPIC_MODEL
    assert payload["model_group"] == _ALIAS
    assert payload["response_cost"] > 0
    assert payload["prompt_tokens"] == response["usage"]["input_tokens"] == 10
    assert payload["completion_tokens"] == response["usage"]["output_tokens"] == 20


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "url", "content_type", "body", "expected_model"),
    [
        pytest.param(
            _ANTHROPIC_MODEL,
            _ANTHROPIC_URL,
            "text/event-stream",
            _anthropic_sse_body(),
            _ANTHROPIC_MODEL,
            id="anthropic",
        ),
    ],
)
async def test_router_aanthropic_messages_streaming_logs_usage_model_and_cost(
    respx_mock, monkeypatch, model: str, url: str, content_type: str, body: bytes, expected_model: str
):
    _set_fake_aws_env(monkeypatch)
    messages: Final = _unique_messages()
    recorder: Final = _RecordingLogger(messages)
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    respx_mock.post(url__regex=url).mock(
        return_value=httpx.Response(200, content=body, headers={"content-type": content_type})
    )
    stream: Final = await _router(_ALIAS, model).aanthropic_messages(
        messages=messages, model=_ALIAS, max_tokens=100, stream=True
    )
    events: Final = await _stream_events(stream)
    usages: Final = tuple(
        event["usage"] if "usage" in event else event["message"]["usage"]
        for event in events
        if "usage" in event or (event.get("type") == "message_start" and "usage" in event["message"])
    )
    assert usages, events
    await _wait_for_payload(recorder)
    assert len(recorder.payloads) == 1
    payload: Final = recorder.payloads[0]
    assert payload["status"] == "success"
    assert payload["messages"] == messages
    assert payload["response"] is not None
    assert payload["model"] == expected_model
    assert payload["response_cost"] > 0
    assert payload["prompt_tokens"] == max(usage.get("input_tokens", 0) for usage in usages) == 10
    assert payload["completion_tokens"] == max(usage.get("output_tokens", 0) for usage in usages) == 20


_PER_SECOND_RATE: Final = 0.5
_UPSTREAM_PAUSE_SECONDS: Final = 0.3


def _priced_router(**pricing: float) -> Router:
    return Router(
        model_list=[
            {
                "model_name": _ALIAS,
                "litellm_params": {"model": _ANTHROPIC_MODEL, "api_key": "fake-key", **pricing},
            }
        ]
    )


def _per_second_router() -> Router:
    return _priced_router(input_cost_per_second=_PER_SECOND_RATE, output_cost_per_second=_PER_SECOND_RATE)


def _anthropic_sse_event(event: Mapping[str, object]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


async def _route_like_the_proxy(router: Router, **request: object) -> object:
    logging_obj, routed_request = litellm.utils.function_setup(
        original_function="aanthropic_messages",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        litellm_call_id=str(uuid.uuid4()),
        model=_ALIAS,
        max_tokens=100,
        **request,
    )
    return await router.aanthropic_messages(**routed_request, litellm_logging_obj=logging_obj)


async def _sse_pausing_after_the_first_event() -> AsyncIterator[bytes]:
    yield _anthropic_sse_event(_STREAM_EVENTS[0])
    await asyncio.sleep(_UPSTREAM_PAUSE_SECONDS)
    for event in _STREAM_EVENTS[1:]:
        yield _anthropic_sse_event(event)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pricing",
    [
        {"input_cost_per_second": _PER_SECOND_RATE, "output_cost_per_second": _PER_SECOND_RATE},
        {"cost_per_second": _PER_SECOND_RATE},
    ],
)
async def test_router_aanthropic_messages_bills_a_per_second_deployment_for_the_call_duration(
    respx_mock, monkeypatch, pricing: Mapping[str, float]
):
    messages: Final = _unique_messages()
    recorder: Final = _RecordingLogger(messages)
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    async def slow_upstream(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(_UPSTREAM_PAUSE_SECONDS)
        return httpx.Response(200, json=_anthropic_body())

    respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=slow_upstream)
    started: Final = time.monotonic()
    await _route_like_the_proxy(_priced_router(**pricing), messages=messages)
    await _wait_for_payload(recorder)
    elapsed: Final = time.monotonic() - started

    assert (
        _PER_SECOND_RATE * _UPSTREAM_PAUSE_SECONDS
        <= recorder.payloads[0]["response_cost"]
        <= _PER_SECOND_RATE * elapsed
    )


@pytest.mark.asyncio
async def test_router_aanthropic_messages_bills_a_per_second_deployment_for_the_whole_stream(respx_mock, monkeypatch):
    messages: Final = _unique_messages()
    recorder: Final = _RecordingLogger(messages)
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        side_effect=lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse_pausing_after_the_first_event()
        )
    )
    started: Final = time.monotonic()
    stream: Final = await _route_like_the_proxy(_per_second_router(), messages=messages, stream=True)
    await _stream_events(stream)
    await _wait_for_payload(recorder)
    elapsed: Final = time.monotonic() - started

    assert (
        _PER_SECOND_RATE * _UPSTREAM_PAUSE_SECONDS
        <= recorder.payloads[0]["response_cost"]
        <= _PER_SECOND_RATE * elapsed
    )


async def _wait_for_payloads(recorder: _RecordingLogger, count: int) -> None:
    async def arrived() -> None:
        while len(recorder.payloads) < count:
            await asyncio.sleep(0.05)

    await asyncio.wait_for(arrived(), timeout=30.0)


@pytest.mark.asyncio
async def test_router_aanthropic_messages_bills_a_short_call_on_a_long_context_rate_like_a_deployment_without_one(
    respx_mock, monkeypatch
):
    messages: Final = _unique_messages()
    recorder: Final = _RecordingLogger(messages)
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        side_effect=lambda request: httpx.Response(200, json=_anthropic_body())
    )

    await _route_like_the_proxy(_priced_router(), messages=messages)
    await _route_like_the_proxy(
        _priced_router(input_cost_per_token_above_200k_tokens=1.0, output_cost_per_token_above_200k_tokens=1.0),
        messages=messages,
    )
    await _wait_for_payloads(recorder, 2)

    costs: Final = {payload["response_cost"] for payload in recorder.payloads}
    assert len(costs) == 1, costs
    assert costs.pop() > 0


_LARGE_SYSTEM_PROMPT: Final = "This is a comprehensive legal agreement between Party A and Party B. " * 100


def _cached_system() -> list[AnthropicMessagesTextParam]:
    return [{"type": "text", "text": _LARGE_SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]


@pytest.mark.asyncio
async def test_bedrock_converse_system_prompt_caching_returns_cache_tokens(respx_mock, monkeypatch):
    _set_fake_aws_env(monkeypatch)
    route: Final = respx_mock.post(url__regex=_BEDROCK_CONVERSE_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                **_CONVERSE_BODY,
                "usage": {
                    "inputTokens": 10,
                    "outputTokens": 20,
                    "totalTokens": 580,
                    "cacheReadInputTokens": 500,
                    "cacheWriteInputTokens": 50,
                },
            },
        )
    )
    response: Final = await python_messages.anthropic_messages(
        model=f"bedrock/converse/{_BEDROCK_SONNET}",
        messages=[{"role": "user", "content": "What are the key terms?"}],
        system=_cached_system(),
        max_tokens=100,
    )
    sent: Final = json.loads(route.calls.last.request.read())
    assert sent["system"] == [{"text": _LARGE_SYSTEM_PROMPT}, {"cachePoint": {"type": "default"}}]
    assert isinstance(response, dict)
    assert response["usage"]["cache_creation_input_tokens"] == 50
    assert response["usage"]["cache_read_input_tokens"] == 500


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "url", "body"),
    [
        pytest.param(
            f"bedrock/converse/{_BEDROCK_SONNET}", _BEDROCK_CONVERSE_STREAM_URL, _converse_stream_body(), id="converse"
        ),
    ],
)
async def test_bedrock_streaming_message_start_carries_cache_usage_fields(
    respx_mock, monkeypatch, model: str, url: str, body: bytes
):
    _set_fake_aws_env(monkeypatch)
    route: Final = respx_mock.post(url__regex=url).mock(
        return_value=httpx.Response(200, content=body, headers={"content-type": "application/vnd.amazon.eventstream"})
    )
    stream: Final = await python_messages.anthropic_messages(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _LARGE_SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "What are the payment terms in this agreement?"},
                ],
            }
        ],
        max_tokens=100,
        stream=True,
    )
    events: Final = await _stream_events(stream)
    assert route.call_count == 1
    message_starts: Final = [event for event in events if event.get("type") == "message_start"]
    assert len(message_starts) == 1, events
    usage: Final = message_starts[0]["message"]["usage"]
    assert "cache_creation_input_tokens" in usage, usage
    assert "cache_read_input_tokens" in usage, usage


def _tool_search_tools() -> list[AnthropicToolSearchToolRegex | AnthropicMessagesTool]:
    def deferred(name: str, description: str, field: str) -> AnthropicMessagesTool:
        return {
            "name": name,
            "description": description,
            "input_schema": {"type": "object", "properties": {field: {"type": "string"}}, "required": [field]},
            "defer_loading": True,
        }

    return [
        {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
        deferred("get_weather", "Get the current weather for a location", "location"),
        deferred("get_stock_price", "Get the current stock price for a ticker symbol", "ticker"),
        deferred("search_web", "Search the web for information", "query"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "tool_name", "tool_input"),
    [
        pytest.param(
            "I need to know the current weather in New York City. Please use the appropriate tool.",
            "get_weather",
            {"location": "New York, NY"},
            id="discovers-weather-tool",
        ),
        pytest.param(
            "What's the stock price of Apple (AAPL)?", "get_stock_price", {"ticker": "AAPL"}, id="multiple-deferred"
        ),
    ],
)
async def test_tool_search_forwards_deferred_tools_and_beta_header(
    respx_mock, prompt: str, tool_name: str, tool_input: Mapping[str, str]
):
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                **_anthropic_body(model="claude-sonnet-4-5-20250929", msg_id="msg_tool"),
                "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": tool_name, "input": tool_input},
                ],
                "stop_reason": "tool_use",
            },
        )
    )
    response: Final = await python_messages.anthropic_messages(
        model="anthropic/claude-sonnet-4-5-20250929",
        messages=[{"role": "user", "content": prompt}],
        tools=[dict(tool) for tool in _tool_search_tools()],
        max_tokens=1024,
        api_key="fake-key",
        extra_headers={"anthropic-beta": "advanced-tool-use-2025-11-20"},
    )
    request: Final = route.calls.last.request
    assert "advanced-tool-use-2025-11-20" in request.headers["anthropic-beta"].split(",")
    assert json.loads(request.read())["tools"] == _tool_search_tools()
    assert isinstance(response, dict)
    assert response["stop_reason"] == "tool_use"
    assert [block for block in response["content"] if block["type"] == "tool_use"] == [
        {"type": "tool_use", "id": "toolu_1", "name": tool_name, "input": tool_input}
    ]


async def _native_output_config_sent(
    respx_mock: respx.MockRouter, effort: str, model_info: Mapping[str, object] | None, **params: object
) -> object:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=_anthropic_body("claude-sonnet-4-6"))
    )
    deployment: Final = {
        "model_name": _ALIAS,
        "litellm_params": {"model": "anthropic/claude-sonnet-4-6", "api_key": "fake-key"},
        **({"model_info": model_info} if model_info is not None else {}),
    }
    await Router(model_list=[deployment]).aanthropic_messages(
        messages=[{"role": "user", "content": _PROMPT}],
        model=_ALIAS,
        max_tokens=100,
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        **params,
    )
    return json.loads(route.calls.last.request.read()).get("output_config")


@pytest.mark.asyncio
async def test_native_messages_round_output_config_effort_onto_the_deployment_declaration(
    respx_mock: respx.MockRouter,
) -> None:
    declared: Final = {"reasoning_effort_levels": ["low", "high"]}

    assert await _native_output_config_sent(respx_mock, "medium", declared) == {"effort": "high"}
    assert await _native_output_config_sent(respx_mock, "medium", None) == {"effort": "medium"}


@pytest.mark.asyncio
async def test_native_messages_drop_an_undeclared_effort_under_drop_params(respx_mock: respx.MockRouter) -> None:
    declared: Final = {"reasoning_effort_levels": ["low", "high"]}

    assert await _native_output_config_sent(respx_mock, "turbo", declared, drop_params=True) is None
    assert await _native_output_config_sent(respx_mock, "turbo", declared) == {"effort": "turbo"}


_DECLARING_LOW_AND_HIGH: Final = {"reasoning_effort_levels": ["low", "high"]}


async def _native_opus_body_sent(
    respx_mock: respx.MockRouter, model_info: Mapping[str, object] | None, **params: object
) -> Mapping[str, object]:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=_anthropic_body("claude-opus-5-5"))
    )
    deployment: Final = {
        "model_name": _ALIAS,
        "litellm_params": {"model": "anthropic/claude-opus-5-5", "api_key": "fake-key"},
        **({"model_info": model_info} if model_info is not None else {}),
    }
    await Router(model_list=[deployment]).aanthropic_messages(
        messages=[{"role": "user", "content": _PROMPT}], model=_ALIAS, max_tokens=4096, **params
    )
    return json.loads(route.calls.last.request.read())


@pytest.mark.asyncio
@pytest.mark.parametrize("model_info, expected_effort", [(_DECLARING_LOW_AND_HIGH, "high"), (None, "medium")])
async def test_native_messages_round_a_thinking_budget_on_an_adaptive_claude_deployment(
    respx_mock: respx.MockRouter, model_info: Mapping[str, object] | None, expected_effort: str
) -> None:
    sent: Final = await _native_opus_body_sent(
        respx_mock, model_info, thinking={"type": "enabled", "budget_tokens": 2048, "display": "summarized"}
    )

    assert sent["output_config"] == {"effort": expected_effort}
    assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped_effort", ["turbo", "none"])
async def test_native_messages_drop_params_leave_the_thinking_budget_to_set_the_effort_beside_a_dropped_level(
    respx_mock: respx.MockRouter, dropped_effort: str
) -> None:
    budget: Final = {"type": "enabled", "budget_tokens": 2048}

    dropped: Final = await _native_opus_body_sent(
        respx_mock,
        _DECLARING_LOW_AND_HIGH,
        thinking=budget,
        output_config={"effort": dropped_effort, "format": {"type": "json_schema", "schema": {"type": "object"}}},
        drop_params=True,
    )
    budget_alone: Final = await _native_opus_body_sent(
        respx_mock,
        _DECLARING_LOW_AND_HIGH,
        thinking=budget,
        output_config={"format": {"type": "json_schema", "schema": {"type": "object"}}},
        drop_params=True,
    )

    assert budget_alone["output_config"] == {
        "effort": "high",
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    }
    assert dropped == budget_alone


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [["none"], []])
async def test_native_messages_drop_params_drop_a_budget_effort_the_deployment_does_not_declare(
    respx_mock: respx.MockRouter, declared: list[str]
) -> None:
    model_info: Final = {"reasoning_effort_levels": declared}

    sent: Final = await _native_opus_body_sent(
        respx_mock,
        model_info,
        thinking={"type": "enabled", "budget_tokens": 2048, "display": "summarized"},
        drop_params=True,
    )

    assert "output_config" not in sent
    assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", [False, True])
async def test_native_messages_send_no_effort_for_a_default_effort_beside_a_thinking_budget(
    respx_mock: respx.MockRouter, drop_params: bool
) -> None:
    sent: Final = await _native_opus_body_sent(
        respx_mock,
        _DECLARING_LOW_AND_HIGH,
        thinking={"type": "enabled", "budget_tokens": 2048},
        output_config={"effort": "default"},
        drop_params=drop_params,
    )

    assert "output_config" not in sent
    assert sent["thinking"] == {"type": "adaptive"}


@pytest.mark.asyncio
@pytest.mark.parametrize("model_info", [None, _DECLARING_LOW_AND_HIGH])
@pytest.mark.parametrize("drop_globally", [False, True])
async def test_native_messages_drop_params_drops_a_non_numeric_thinking_budget_on_adaptive_claude_with_one_warning(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    model_info: Mapping[str, object] | None,
    drop_globally: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_globally)
    request_drop: Final = {} if drop_globally else {"drop_params": True}

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        dropped: Final = await _native_opus_body_sent(
            respx_mock, model_info, thinking={"type": "enabled", "budget_tokens": "lots"}, **request_drop
        )
    drop_warnings: Final = [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()]
    adaptive_alone: Final = await _native_opus_body_sent(
        respx_mock, model_info, thinking={"type": "adaptive"}, **request_drop
    )

    assert "output_config" not in adaptive_alone
    assert dropped == adaptive_alone
    assert len(drop_warnings) == 1
    assert all(
        fragment in drop_warnings[0]
        for fragment in ("thinking.budget_tokens='lots'", "claude-opus-5-5", "(drop_params=True)")
    )


_MIXED_GROUP: Final = "gpt-5.6-mixed"
_MIXED_AZURE_API_BASE: Final = "https://mixed-group.openai.azure.com"
_MIXED_AZURE_CHAT_URL: Final = r".*mixed-group\.openai\.azure\.com/openai/deployments/.*/chat/completions.*"
_MIXED_DEPLOYMENT_IDS: Final = ("mixed-openai-responses-bridge", "mixed-azure-chat-bridge")
_MIXED_AZURE_CHAT_BODY: Final = {
    "id": "chatcmpl-mixed",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-5.6",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": _JOKE}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
}


def _mixed_openai_azure_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": _MIXED_GROUP,
                "litellm_params": {"model": "openai/gpt-5.6", "api_key": "fake-key"},
                "model_info": {"id": _MIXED_DEPLOYMENT_IDS[0]},
            },
            {
                "model_name": _MIXED_GROUP,
                "litellm_params": {"model": "azure/gpt-5.6", "api_key": "fake-key", "api_base": _MIXED_AZURE_API_BASE},
                "model_info": {"id": _MIXED_DEPLOYMENT_IDS[1]},
            },
        ],
        num_retries=0,
    )


async def _null_tool_result_text_rejection(router: Router, deployment_id: str) -> litellm.BadRequestError:
    with pytest.raises(litellm.BadRequestError) as rejected:
        await router.aanthropic_messages(
            model=deployment_id,
            max_tokens=64,
            messages=[
                {"role": "user", "content": "run the build"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_build", "name": "bash", "input": {"cmd": "make"}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_build",
                            "content": [{"type": "text", "text": "build ok"}, {"type": "text", "text": None}],
                        }
                    ],
                },
            ],
        )
    return rejected.value


@pytest.mark.asyncio
async def test_mixed_openai_azure_group_answers_the_same_400_for_a_null_tool_result_text_on_either_deployment(
    respx_mock,
):
    openai_route: Final = respx_mock.post(url__regex=_OPENAI_RESPONSES_URL).mock(
        return_value=httpx.Response(200, json=_OPENAI_BODY)
    )
    azure_route: Final = respx_mock.post(url__regex=_MIXED_AZURE_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_MIXED_AZURE_CHAT_BODY)
    )
    router: Final = _mixed_openai_azure_router()

    rejections: Final = [
        await _null_tool_result_text_rejection(router, deployment_id) for deployment_id in _MIXED_DEPLOYMENT_IDS
    ]

    assert [(rejection.status_code, rejection.llm_provider) for rejection in rejections] == [
        (400, "openai"),
        (400, "azure"),
    ]
    assert {rejection.message.partition("\n\n")[0] for rejection in rejections} == {
        "litellm.BadRequestError: tool_result toolu_build content.1.text: Input should be a valid string"
    }
    assert openai_route.call_count == 0
    assert azure_route.call_count == 0


_NON_STRING_TEXTS: Final = (pytest.param(None, id="null"), pytest.param(5, id="number"))


def _prompt_with_text(text: object) -> list[dict[str, object]]:
    return [{"role": "user", "content": [{"type": "text", "text": _PROMPT}, {"type": "text", "text": text}]}]


_CLEAN_PROMPT: Final = [{"role": "user", "content": [{"type": "text", "text": _PROMPT}]}]
_BLANK_BEFORE_NULL_PROMPT: Final = [
    {
        "role": "user",
        "content": [{"type": "text", "text": ""}, {"type": "text", "text": None}, {"type": "text", "text": _PROMPT}],
    }
]


async def _bridge_rejection(
    router: Router, deployment_id: str, messages: list[dict[str, object]]
) -> litellm.BadRequestError:
    with pytest.raises(litellm.BadRequestError) as rejected:
        await router.aanthropic_messages(model=deployment_id, max_tokens=64, messages=messages)
    return rejected.value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "field"),
    (
        pytest.param(_prompt_with_text(None), "messages.0.content.1.text", id="null-beside-text"),
        pytest.param(_prompt_with_text(5), "messages.0.content.1.text", id="number-beside-text"),
        pytest.param(
            [{"role": "user", "content": [{"type": "text", "text": None}]}], "messages.0.content.0.text", id="only-null"
        ),
        pytest.param(_BLANK_BEFORE_NULL_PROMPT, "messages.0.content.1.text", id="blank-before-null"),
    ),
)
async def test_mixed_openai_azure_group_answers_the_same_400_for_a_non_string_user_text_on_either_deployment(
    respx_mock: respx.MockRouter, messages: list[dict[str, object]], field: str
) -> None:
    openai_route: Final = respx_mock.post(url__regex=_OPENAI_RESPONSES_URL).mock(
        return_value=httpx.Response(200, json=_OPENAI_BODY)
    )
    azure_route: Final = respx_mock.post(url__regex=_MIXED_AZURE_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_MIXED_AZURE_CHAT_BODY)
    )
    router: Final = _mixed_openai_azure_router()

    rejections: Final = [
        await _bridge_rejection(router, deployment_id, messages) for deployment_id in _MIXED_DEPLOYMENT_IDS
    ]

    assert [(rejection.status_code, rejection.llm_provider) for rejection in rejections] == [
        (400, "openai"),
        (400, "azure"),
    ]
    assert {rejection.message.partition("\n\n")[0] for rejection in rejections} == {
        f"litellm.BadRequestError: {field}: Input should be a valid string"
    }
    assert openai_route.call_count == 0
    assert azure_route.call_count == 0


def _dropping_mixed_router() -> Router:
    return Router(
        model_list=[
            {
                **deployment,
                "litellm_params": {**deployment["litellm_params"], "drop_params": True},
            }
            for deployment in _mixed_openai_azure_router().model_list
        ],
        num_retries=0,
    )


async def _bridged_bodies(
    respx_mock: respx.MockRouter, router: Router, messages: list[dict[str, object]]
) -> tuple[object, object]:
    openai_route: Final = respx_mock.post(url__regex=_OPENAI_RESPONSES_URL).mock(
        return_value=httpx.Response(200, json=_OPENAI_BODY)
    )
    azure_route: Final = respx_mock.post(url__regex=_MIXED_AZURE_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_MIXED_AZURE_CHAT_BODY)
    )
    for deployment_id in _MIXED_DEPLOYMENT_IDS:
        await router.aanthropic_messages(model=deployment_id, max_tokens=64, messages=messages)
    return (
        json.loads(openai_route.calls.last.request.read())["input"],
        json.loads(azure_route.calls.last.request.read())["messages"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("text", _NON_STRING_TEXTS)
async def test_mixed_group_deployment_drop_params_drops_a_non_string_user_text_on_either_deployment(
    respx_mock: respx.MockRouter, text: object
) -> None:
    router: Final = _dropping_mixed_router()

    dropped: Final = await _bridged_bodies(respx_mock, router, _prompt_with_text(text))
    clean: Final = await _bridged_bodies(respx_mock, router, _CLEAN_PROMPT)

    assert dropped == clean


@pytest.mark.asyncio
async def test_mixed_group_drop_params_drops_a_user_turn_left_with_no_content(respx_mock: respx.MockRouter) -> None:
    router: Final = _dropping_mixed_router()
    history: Final[list[dict[str, object]]] = [
        *_CLEAN_PROMPT,
        {"role": "assistant", "content": [{"type": "text", "text": _JOKE}]},
    ]

    dropped: Final = await _bridged_bodies(
        respx_mock, router, [*history, {"role": "user", "content": [{"type": "text", "text": None}]}]
    )
    clean: Final = await _bridged_bodies(respx_mock, router, history)

    assert dropped == clean


async def _native_body_sent(
    respx_mock: respx.MockRouter,
    messages: list[dict[str, object]],
    deployment_params: Mapping[str, object],
    **params: object,
) -> Mapping[str, object]:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=_anthropic_body("claude-opus-5-5"))
    )
    deployment: Final = {
        "model_name": _ALIAS,
        "litellm_params": {"model": "anthropic/claude-opus-5-5", "api_key": "fake-key", **deployment_params},
    }
    await Router(model_list=[deployment]).aanthropic_messages(messages=messages, model=_ALIAS, max_tokens=64, **params)
    return json.loads(route.calls.last.request.read())


_DROP_PARAMS_SOURCES: Final = (
    pytest.param({"drop_params": True}, {}, False, id="deployment"),
    pytest.param({}, {"drop_params": True}, False, id="request"),
    pytest.param({}, {}, True, id="global"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("text", _NON_STRING_TEXTS)
@pytest.mark.parametrize(("deployment_params", "request_params", "drop_globally"), _DROP_PARAMS_SOURCES)
async def test_native_anthropic_drop_params_drops_a_non_string_user_text_from_every_source(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    text: object,
    deployment_params: Mapping[str, object],
    request_params: Mapping[str, object],
    drop_globally: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_globally)

    dropped: Final = await _native_body_sent(respx_mock, _prompt_with_text(text), deployment_params, **request_params)
    only_null: Final = await _native_body_sent(
        respx_mock,
        [*_CLEAN_PROMPT, {"role": "user", "content": [{"type": "text", "text": text}]}],
        deployment_params,
        **request_params,
    )

    assert dropped["messages"] == _CLEAN_PROMPT
    assert only_null["messages"] == _CLEAN_PROMPT


@pytest.mark.asyncio
@pytest.mark.parametrize(("deployment_params", "request_params", "drop_globally"), _DROP_PARAMS_SOURCES)
async def test_native_anthropic_drop_params_strips_a_blank_text_beside_a_dropped_user_text_from_every_source(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    deployment_params: Mapping[str, object],
    request_params: Mapping[str, object],
    drop_globally: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_globally)

    sent: Final = await _native_body_sent(respx_mock, _BLANK_BEFORE_NULL_PROMPT, deployment_params, **request_params)

    assert sent["messages"] == _CLEAN_PROMPT


_SYSTEM_TEXT: Final = {"type": "text", "text": "Answer in one word"}


@pytest.mark.asyncio
@pytest.mark.parametrize("text", _NON_STRING_TEXTS)
@pytest.mark.parametrize(("deployment_params", "request_params", "drop_globally"), _DROP_PARAMS_SOURCES)
async def test_native_anthropic_drop_params_drops_a_non_string_system_text_and_a_system_prompt_it_empties(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    text: object,
    deployment_params: Mapping[str, object],
    request_params: Mapping[str, object],
    drop_globally: bool,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_globally)
    non_string: Final = {"type": "text", "text": text}

    dropped: Final = await _native_body_sent(
        respx_mock, _CLEAN_PROMPT, deployment_params, system=[non_string, _SYSTEM_TEXT], **request_params
    )
    emptied: Final = await _native_body_sent(
        respx_mock, _CLEAN_PROMPT, deployment_params, system=[non_string], **request_params
    )

    assert dropped["system"] == [_SYSTEM_TEXT]
    assert dropped["messages"] == emptied["messages"] == _CLEAN_PROMPT
    assert "system" not in emptied


@pytest.mark.asyncio
async def test_native_anthropic_still_strips_empty_user_text_and_non_string_assistant_text_without_drop_params(
    respx_mock: respx.MockRouter,
) -> None:
    sent: Final = await _native_body_sent(
        respx_mock,
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": _PROMPT}, {"type": "text", "text": " "}, {"type": "text"}],
            },
            {"role": "assistant", "content": [{"type": "text", "text": None}, {"type": "text", "text": _JOKE}]},
            {"role": "user", "content": [{"type": "text", "text": ""}, {"type": "text", "text": "again"}]},
        ],
        {},
    )

    assert sent["messages"] == [
        *_CLEAN_PROMPT,
        {"role": "assistant", "content": [{"type": "text", "text": _JOKE}]},
        {"role": "user", "content": [{"type": "text", "text": "again"}]},
    ]


_EMPTIED_MESSAGES_ERROR: Final = (
    "litellm.BadRequestError: messages: no message has content left after dropping empty or non-string text blocks"
)


def _non_string_text_error(field: str) -> str:
    return f"litellm.BadRequestError: {field}: Input should be a valid string"


_REJECTED_REQUESTS: Final = (
    pytest.param(
        [{"role": "user", "content": [{"type": "text", "text": None}]}],
        {"drop_params": True},
        _EMPTIED_MESSAGES_ERROR,
        id="only-null-dropped",
    ),
    pytest.param(
        [
            {"role": "user", "content": [{"type": "text", "text": 5}]},
            {"role": "user", "content": [{"type": "text", "text": " "}, {"type": "text", "text": None}]},
        ],
        {"drop_params": True},
        _EMPTIED_MESSAGES_ERROR,
        id="every-turn-emptied",
    ),
    pytest.param(
        _prompt_with_text(None), {}, _non_string_text_error("messages.0.content.1.text"), id="null-beside-text"
    ),
    pytest.param(
        _BLANK_BEFORE_NULL_PROMPT, {}, _non_string_text_error("messages.0.content.1.text"), id="blank-before-null"
    ),
    pytest.param(
        _CLEAN_PROMPT,
        {"system": [{"type": "text", "text": "Answer in one word"}, {"type": "text", "text": None}]},
        _non_string_text_error("system.1.text"),
        id="null-system-text",
    ),
    pytest.param(
        _prompt_with_text(None),
        {"system": [{"type": "text", "text": "Answer in one word"}, {"type": "text", "text": None}]},
        _non_string_text_error("messages.0.content.1.text"),
        id="null-user-text-before-null-system-text",
    ),
)
_EVERY_MESSAGES_PATH: Final = (
    pytest.param("anthropic/claude-opus-5-5", id="native-anthropic"),
    pytest.param("openai/gpt-5.6", id="responses-bridge"),
    pytest.param("gemini/gemini-3.8-flash", id="chat-completions-bridge"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("non-streaming", "streaming"))
@pytest.mark.parametrize(("messages", "request_params", "error"), _REJECTED_REQUESTS)
@pytest.mark.parametrize("model", _EVERY_MESSAGES_PATH)
async def test_a_non_string_user_text_or_a_request_left_with_no_message_answers_400_before_any_provider_call(
    respx_mock: respx.MockRouter,
    model: str,
    messages: list[dict[str, object]],
    request_params: Mapping[str, object],
    error: str,
    stream: bool,
) -> None:
    upstream: Final = respx_mock.route().mock(return_value=httpx.Response(200, json=_anthropic_body()))
    router: Final = Router(
        model_list=[{"model_name": _ALIAS, "litellm_params": {"model": model, "api_key": "fake-key"}}], num_retries=0
    )

    with pytest.raises(litellm.BadRequestError) as rejected:
        await router.aanthropic_messages(
            model=_ALIAS, max_tokens=64, messages=messages, stream=stream, **request_params
        )

    assert rejected.value.status_code == 400
    assert rejected.value.message.partition("\n\n")[0] == error
    assert upstream.call_count == 0


@pytest.mark.asyncio
async def test_a_non_string_user_text_answers_its_own_400_when_the_model_names_no_known_provider(
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.route().mock(return_value=httpx.Response(200, json=_anthropic_body()))

    with pytest.raises(litellm.BadRequestError) as rejected:
        await litellm.anthropic.messages.acreate(
            model="unknown-provider-model", api_key="fake-key", max_tokens=64, messages=_prompt_with_text(None)
        )

    assert rejected.value.message.partition("\n\n")[0] == _non_string_text_error("messages.0.content.1.text")
    assert upstream.call_count == 0


@pytest.mark.parametrize(("messages", "request_params", "error"), _REJECTED_REQUESTS)
def test_sync_messages_create_answers_the_same_400_for_a_non_string_user_text_or_no_message_left(
    respx_mock: respx.MockRouter, messages: list[dict[str, object]], request_params: Mapping[str, object], error: str
) -> None:
    upstream: Final = respx_mock.route().mock(return_value=httpx.Response(200, json=_anthropic_body()))

    with pytest.raises(litellm.BadRequestError) as rejected:
        litellm.anthropic.messages.create(
            model="anthropic/claude-opus-5-5", api_key="fake-key", max_tokens=64, messages=messages, **request_params
        )

    assert rejected.value.message.partition("\n\n")[0] == error
    assert rejected.value.llm_provider == "anthropic"
    assert upstream.call_count == 0


@pytest.mark.asyncio
async def test_native_messages_strip_empty_blocks_beside_a_non_string_tool_result_text(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=_anthropic_body())
    )
    tool_use: Final = {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {}}
    tool_result: Final = {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": None}]}

    await _router(_ALIAS, _ANTHROPIC_MODEL).aanthropic_messages(
        model=_ALIAS,
        max_tokens=64,
        messages=[
            {"role": "user", "content": _PROMPT},
            {"role": "assistant", "content": [{"type": "text", "text": ""}, tool_use]},
            {"role": "user", "content": [tool_result, {"type": "text", "text": " "}]},
        ],
    )

    assert json.loads(route.calls.last.request.read())["messages"] == [
        {"role": "user", "content": _PROMPT},
        {"role": "assistant", "content": [tool_use]},
        {"role": "user", "content": [tool_result]},
    ]


_FABLE: Final = "claude-fable-5"
_OPUS_4_8: Final = "claude-opus-4-8"
_SONNET_5_5: Final = "claude-sonnet-5-5"
_SERVER_SIDE_FALLBACK_BETA: Final = {"anthropic-beta": "server-side-fallback-2026-07-01"}
_ANTHROPIC_FALLBACKS: Final = [{"model": _OPUS_4_8}]
_OVERLOADED: Final = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
_BETA_SOURCES: Final = (
    pytest.param({"extra_headers": _SERVER_SIDE_FALLBACK_BETA}, id="extra_headers"),
    pytest.param(
        {"provider_specific_header": {"custom_llm_provider": "anthropic", "extra_headers": _SERVER_SIDE_FALLBACK_BETA}},
        id="provider_specific_header",
    ),
)


def _claude_router(**router_kwargs: object) -> Router:
    return Router(
        model_list=[
            *(
                {"model_name": name, "litellm_params": {"model": f"anthropic/{name}", "api_key": "<API_KEY>"}}
                for name in (_FABLE, _OPUS_4_8, _SONNET_5_5)
            ),
            {"model_name": _OPENAI_MODEL, "litellm_params": {"model": _OPENAI_MODEL, "api_key": "<API_KEY>"}},
        ],
        num_retries=0,
        **router_kwargs,
    )


def _refusal_body(model: str) -> Mapping[str, object]:
    return {**_anthropic_body(model), "content": [], "stop_reason": "refusal"}


def _fable_overloaded(request: httpx.Request) -> httpx.Response:
    model: Final = json.loads(request.content)["model"]
    return (
        httpx.Response(529, json=_OVERLOADED) if model == _FABLE else httpx.Response(200, json=_anthropic_body(model))
    )


def _sent_bodies(route: respx.Route) -> list[Mapping[str, object]]:
    return [json.loads(call.request.read()) for call in route.calls]


@pytest.mark.asyncio
@pytest.mark.parametrize("fallbacks", [_ANTHROPIC_FALLBACKS, "default"], ids=["list", "default"])
@pytest.mark.parametrize("beta", _BETA_SOURCES)
async def test_router_sends_anthropic_server_side_fallbacks_to_anthropic_and_returns_its_refusal(
    respx_mock: respx.MockRouter, fallbacks: object, beta: Mapping[str, object]
) -> None:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=_refusal_body(_FABLE))
    )

    response: Final = await _claude_router().aanthropic_messages(
        model=_FABLE, max_tokens=16, messages=[{"role": "user", "content": _PROMPT}], fallbacks=fallbacks, **beta
    )

    assert [(body["model"], body.get("fallbacks")) for body in _sent_bodies(route)] == [(_FABLE, fallbacks)]
    assert isinstance(response, dict)
    assert response["stop_reason"] == "refusal"


@pytest.mark.asyncio
async def test_router_keeps_anthropic_server_side_fallbacks_on_another_deployment_of_the_same_model_group(
    respx_mock: respx.MockRouter,
) -> None:
    primary: Final = respx_mock.post(url__regex=r"https://primary\.example/v1/messages").mock(
        return_value=httpx.Response(529, json=_OVERLOADED)
    )
    backup: Final = respx_mock.post(url__regex=r"https://backup\.example/v1/messages").mock(
        return_value=httpx.Response(200, json=_anthropic_body(_FABLE))
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": _FABLE,
                "litellm_params": {
                    "model": f"anthropic/{_FABLE}",
                    "api_key": "<API_KEY>",
                    "api_base": f"https://{name}.example",
                    "order": order,
                },
            }
            for name, order in (("primary", 1), ("backup", 2))
        ],
        num_retries=0,
    )

    response: Final = await router.aanthropic_messages(
        model=_FABLE,
        max_tokens=16,
        messages=[{"role": "user", "content": _PROMPT}],
        fallbacks=_ANTHROPIC_FALLBACKS,
        extra_headers=_SERVER_SIDE_FALLBACK_BETA,
    )

    assert [body.get("fallbacks") for body in (*_sent_bodies(primary), *_sent_bodies(backup))] == [
        _ANTHROPIC_FALLBACKS,
        _ANTHROPIC_FALLBACKS,
    ]
    _assert_anthropic_message(response, _FABLE)


@pytest.mark.asyncio
async def test_router_never_sends_anthropic_server_side_fallbacks_to_the_model_a_complexity_router_picks(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=_anthropic_body(_SONNET_5_5))
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": _SONNET_5_5,
                "litellm_params": {"model": f"anthropic/{_SONNET_5_5}", "api_key": "<API_KEY>"},
            },
            {
                "model_name": "smart-router",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_default_model": _SONNET_5_5,
                    "complexity_router_config": {
                        "tiers": {tier: _SONNET_5_5 for tier in ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")}
                    },
                },
            },
        ],
        num_retries=0,
    )

    await router.aanthropic_messages(
        model="smart-router",
        max_tokens=16,
        messages=[{"role": "user", "content": _PROMPT}],
        fallbacks=_ANTHROPIC_FALLBACKS,
        extra_headers=_SERVER_SIDE_FALLBACK_BETA,
    )

    assert [(body["model"], body.get("fallbacks")) for body in _sent_bodies(route)] == [(_SONNET_5_5, None)]


@pytest.mark.asyncio
async def test_router_never_sends_anthropic_server_side_fallbacks_to_a_default_fallback_after_a_parameter_hop(
    respx_mock: respx.MockRouter,
) -> None:
    responses: Final = iter(
        (httpx.Response(529, json=_OVERLOADED), httpx.Response(200, json=_anthropic_body(_SONNET_5_5)))
    )
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=lambda _: next(responses))
    router: Final = Router(
        model_list=[
            {"model_name": _SONNET_5_5, "litellm_params": {"model": f"anthropic/{_SONNET_5_5}", "api_key": "<API_KEY>"}}
        ],
        default_fallbacks=[_SONNET_5_5],
        fallbacks=[{_FABLE: [{"timeout": 30}]}],
        num_retries=0,
    )

    await router.aanthropic_messages(
        model=_FABLE,
        max_tokens=16,
        messages=[{"role": "user", "content": _PROMPT}],
        fallbacks=_ANTHROPIC_FALLBACKS,
        extra_headers=_SERVER_SIDE_FALLBACK_BETA,
    )

    assert [(body["model"], body.get("fallbacks")) for body in _sent_bodies(route)] == [
        (_SONNET_5_5, None),
        (_SONNET_5_5, None),
    ]


@pytest.mark.asyncio
async def test_router_never_sends_anthropic_server_side_fallbacks_to_a_silent_model(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        side_effect=lambda request: httpx.Response(200, json=_anthropic_body(json.loads(request.content)["model"]))
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": _FABLE,
                "litellm_params": {"model": f"anthropic/{_FABLE}", "api_key": "<API_KEY>", "silent_model": _SONNET_5_5},
            },
            {
                "model_name": _SONNET_5_5,
                "litellm_params": {"model": f"anthropic/{_SONNET_5_5}", "api_key": "<API_KEY>"},
            },
        ],
        num_retries=0,
    )

    await router.aanthropic_messages(
        model=_FABLE,
        max_tokens=16,
        messages=[{"role": "user", "content": _PROMPT}],
        fallbacks=_ANTHROPIC_FALLBACKS,
        extra_headers=_SERVER_SIDE_FALLBACK_BETA,
    )
    for _ in range(200):
        if len(route.calls) >= 2:
            break
        await asyncio.sleep(0.05)
    else:
        pytest.fail(f"the silent model was never called: {_sent_bodies(route)}")

    assert sorted((body["model"], json.dumps(body.get("fallbacks"))) for body in _sent_bodies(route)) == [
        (_FABLE, json.dumps(_ANTHROPIC_FALLBACKS)),
        (_SONNET_5_5, "null"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["fable-deployment", f"anthropic/{_FABLE}"], ids=["deployment_id", "litellm_model"])
async def test_router_keeps_anthropic_server_side_fallbacks_on_a_deployment_named_another_way(
    respx_mock: respx.MockRouter, model: str
) -> None:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=_refusal_body(_FABLE))
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "my-fable",
                "litellm_params": {"model": f"anthropic/{_FABLE}", "api_key": "<API_KEY>"},
                "model_info": {"id": "fable-deployment"},
            },
            {
                "model_name": _SONNET_5_5,
                "litellm_params": {"model": f"anthropic/{_SONNET_5_5}", "api_key": "<API_KEY>"},
            },
        ],
        default_fallbacks=[_SONNET_5_5],
        num_retries=0,
    )

    await router.aanthropic_messages(
        model=model,
        max_tokens=16,
        messages=[{"role": "user", "content": _PROMPT}],
        fallbacks=_ANTHROPIC_FALLBACKS,
        extra_headers=_SERVER_SIDE_FALLBACK_BETA,
    )

    assert [(body["model"], body.get("fallbacks")) for body in _sent_bodies(route)] == [(_FABLE, _ANTHROPIC_FALLBACKS)]


@pytest.mark.asyncio
async def test_router_never_sends_anthropic_server_side_fallbacks_to_a_default_fallback(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, json=_anthropic_body(_SONNET_5_5))
    )
    router: Final = Router(
        model_list=[
            {"model_name": _SONNET_5_5, "litellm_params": {"model": f"anthropic/{_SONNET_5_5}", "api_key": "<API_KEY>"}}
        ],
        default_fallbacks=[_SONNET_5_5],
        num_retries=0,
    )

    response: Final = await router.aanthropic_messages(
        model=_FABLE,
        max_tokens=16,
        messages=[{"role": "user", "content": _PROMPT}],
        fallbacks=_ANTHROPIC_FALLBACKS,
        extra_headers=_SERVER_SIDE_FALLBACK_BETA,
    )

    assert [(body["model"], body.get("fallbacks")) for body in _sent_bodies(route)] == [(_SONNET_5_5, None)]
    _assert_anthropic_message(response, _SONNET_5_5)


@pytest.mark.asyncio
async def test_router_sends_anthropic_server_side_fallbacks_on_a_streamed_call(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_anthropic_sse_body())
    )

    stream: Final = await _claude_router().aanthropic_messages(
        model=_FABLE,
        max_tokens=16,
        messages=[{"role": "user", "content": _PROMPT}],
        fallbacks=_ANTHROPIC_FALLBACKS,
        extra_headers=_SERVER_SIDE_FALLBACK_BETA,
        stream=True,
    )
    events: Final = await _stream_events(stream)

    assert [(body["model"], body.get("fallbacks"), body.get("stream")) for body in _sent_bodies(route)] == [
        (_FABLE, _ANTHROPIC_FALLBACKS, True)
    ]
    assert [event["type"] for event in events] == [event["type"] for event in _STREAM_EVENTS]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_fields", "sent_fallbacks"),
    [
        pytest.param({}, None, id="no_request_fallbacks"),
        pytest.param(
            {"fallbacks": _ANTHROPIC_FALLBACKS, "extra_headers": _SERVER_SIDE_FALLBACK_BETA},
            _ANTHROPIC_FALLBACKS,
            id="anthropic_server_side_fallbacks",
        ),
    ],
)
async def test_router_configured_fallback_fires_on_an_overloaded_error(
    respx_mock: respx.MockRouter, request_fields: Mapping[str, object], sent_fallbacks: object
) -> None:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_fable_overloaded)

    response: Final = await _claude_router(fallbacks=[{_FABLE: [_SONNET_5_5]}]).aanthropic_messages(
        model=_FABLE, max_tokens=16, messages=[{"role": "user", "content": _PROMPT}], **request_fields
    )

    assert [(body["model"], body.get("fallbacks")) for body in _sent_bodies(route)] == [
        (_FABLE, sent_fallbacks),
        (_SONNET_5_5, None),
    ]
    _assert_anthropic_message(response, _SONNET_5_5)


@pytest.mark.asyncio
async def test_router_reads_request_fallbacks_without_the_beta_as_its_own_list(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_fable_overloaded)

    response: Final = await _claude_router(fallbacks=[{_FABLE: [_SONNET_5_5]}]).aanthropic_messages(
        model=_FABLE, max_tokens=16, messages=[{"role": "user", "content": _PROMPT}], fallbacks=[_OPUS_4_8]
    )

    assert [(body["model"], body.get("fallbacks")) for body in _sent_bodies(route)] == [
        (_FABLE, None),
        (_OPUS_4_8, None),
    ]
    _assert_anthropic_message(response, _OPUS_4_8)


@pytest.mark.asyncio
async def test_router_never_sends_anthropic_server_side_fallbacks_to_a_bridged_fallback(
    respx_mock: respx.MockRouter,
) -> None:
    anthropic: Final = respx_mock.post(url__regex=_ANTHROPIC_URL).mock(side_effect=_fable_overloaded)
    openai: Final = respx_mock.post(url__regex=_OPENAI_RESPONSES_URL).mock(
        return_value=httpx.Response(200, json=_OPENAI_BODY)
    )

    response: Final = await _claude_router(fallbacks=[{_FABLE: [_OPENAI_MODEL]}]).aanthropic_messages(
        model=_FABLE,
        max_tokens=16,
        messages=[{"role": "user", "content": _PROMPT}],
        fallbacks=_ANTHROPIC_FALLBACKS,
        extra_headers=_SERVER_SIDE_FALLBACK_BETA,
    )

    assert [body["model"] for body in _sent_bodies(anthropic)] == [_FABLE]
    assert [sorted({"fallbacks", _SERVER_SIDE_FALLBACKS} & body.keys()) for body in _sent_bodies(openai)] == [[]]
    assert isinstance(response, dict)
    assert response["content"][0]["text"] == _JOKE


@pytest.mark.asyncio
async def test_router_never_sends_anthropic_server_side_fallbacks_to_a_bridged_model(
    respx_mock: respx.MockRouter,
) -> None:
    openai: Final = respx_mock.post(url__regex=_OPENAI_RESPONSES_URL).mock(
        return_value=httpx.Response(200, json=_OPENAI_BODY)
    )

    response: Final = await _claude_router().aanthropic_messages(
        model=_OPENAI_MODEL,
        max_tokens=16,
        messages=[{"role": "user", "content": _PROMPT}],
        fallbacks=_ANTHROPIC_FALLBACKS,
        extra_headers=_SERVER_SIDE_FALLBACK_BETA,
    )

    assert [sorted({"fallbacks", _SERVER_SIDE_FALLBACKS} & body.keys()) for body in _sent_bodies(openai)] == [[]]
    assert isinstance(response, dict)
    assert response["content"][0]["text"] == _JOKE
