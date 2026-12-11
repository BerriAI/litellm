from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import httpx
import pytest
import respx

import litellm
from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from tests._support.sdk_blackbox import (
    anthropic_message_response,
    anthropic_sse_bytes,
    disable_aiohttp_transport,
)

ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_COMPLETE_URL = "https://api.anthropic.com/v1/complete"
TEST_API_KEY = "test-anthropic-key"

WEATHER_TOOL: dict[str, object] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def _anthropic_tool_sse_bytes(
    *,
    tool_id: str = "toolu_stream_1",
    tool_name: str = "get_weather",
    arg_fragments: Sequence[str] = ('{"city": ', '"Paris"}'),
    model: str = "claude-sonnet-4-20250514",
) -> bytes:
    events = (
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_tool_stream_1",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 15, "output_tokens": 0},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": tool_id, "name": tool_name, "input": {}},
            },
        ),
        *(
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": fragment},
                },
            )
            for fragment in arg_fragments
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {"output_tokens": 9},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )
    return "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode("utf-8")


def _anthropic_thinking_sse_bytes(
    *,
    thinking_parts: Sequence[str] = ("Step 1. ", "Step 2."),
    text_parts: Sequence[str] = ("Final ", "answer."),
    model: str = "claude-sonnet-4-20250514",
) -> bytes:
    events = (
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_think_stream_1",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 20, "output_tokens": 0},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": ""},
            },
        ),
        *(
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": part},
                },
            )
            for part in thinking_parts
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig-stream-1"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        *(
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": part},
                },
            )
            for part in text_parts
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 14},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )
    return "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode("utf-8")


def _anthropic_text_sse_bytes(chunks: Sequence[Mapping[str, object]]) -> bytes:
    return "".join(f"event: completion\ndata: {json.dumps(chunk)}\n\n" for chunk in chunks).encode("utf-8")


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs", "expected_wire_model"),
    [
        ("anthropic/claude-sonnet-4-20250514", {}, "claude-sonnet-4-20250514"),
        (
            "claude-sonnet-4-20250514",
            {"custom_llm_provider": "anthropic"},
            "claude-sonnet-4-20250514",
        ),
    ],
)
def test_anthropic_completion_request_transform_and_response_parsing(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
    expected_wire_model: str,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(ANTHROPIC_MESSAGES_URL).mock(
            return_value=httpx.Response(
                200,
                json=anthropic_message_response(
                    text="Anthropic reply",
                    model=expected_wire_model,
                    input_tokens=18,
                    output_tokens=7,
                ),
            )
        )

        response = litellm.completion(
            model=model_arg,
            messages=[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
            ],
            max_tokens=256,
            temperature=0.3,
            top_p=0.9,
            stop=["END"],
            user="caller-42",
            **extra_kwargs,
        )

    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["x-api-key"] == TEST_API_KEY
    assert request.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(request.content)
    assert body["model"] == expected_wire_model
    assert body["max_tokens"] == 256
    assert body["temperature"] == 0.3
    assert body["top_p"] == 0.9
    assert body["stop_sequences"] == ["END"]
    assert body["metadata"] == {"user_id": "caller-42"}
    assert body["system"] == [{"type": "text", "text": "Be concise."}]
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]

    assert response.choices[0].message.content == "Anthropic reply"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 18
    assert response.usage.completion_tokens == 7
    assert response.usage.total_tokens == 25


def test_anthropic_thinking_and_prompt_cache_control(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", TEST_API_KEY)
    upstream_payload = {
        "id": "msg_thinking_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-20250514",
        "content": [
            {"type": "thinking", "thinking": "Let me analyze this.", "signature": "sig-123"},
            {"type": "text", "text": "42"},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 100,
            "cache_creation_input_tokens": 50,
            "cache_read_input_tokens": 30,
            "output_tokens": 20,
        },
    }
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(ANTHROPIC_MESSAGES_URL).mock(return_value=httpx.Response(200, json=upstream_payload))

        response = litellm.completion(
            model="anthropic/claude-sonnet-4-20250514",
            messages=[
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "Cached instructions.", "cache_control": {"type": "ephemeral"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "What is 6 * 7?", "cache_control": {"type": "ephemeral"}}],
                },
            ],
            max_tokens=4096,
            thinking={"type": "enabled", "budget_tokens": 2048},
        )

    request = route.calls[0].request
    body = json.loads(request.content)
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}

    message = response.choices[0].message
    assert message.content == "42"
    assert message.reasoning_content == "Let me analyze this."
    assert message.thinking_blocks == [{"type": "thinking", "thinking": "Let me analyze this.", "signature": "sig-123"}]
    assert response.usage.cache_creation_input_tokens == 50
    assert response.usage.cache_read_input_tokens == 30
    assert response.usage.prompt_tokens_details.cached_tokens == 30


def test_anthropic_tool_calls_request_and_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(ANTHROPIC_MESSAGES_URL).mock(
            return_value=httpx.Response(
                200,
                json=anthropic_message_response(
                    stop_reason="tool_use",
                    content_blocks=[
                        {"type": "text", "text": "Checking weather."},
                        {
                            "type": "tool_use",
                            "id": "toolu_01",
                            "name": "get_weather",
                            "input": {"city": "Tokyo"},
                        },
                    ],
                ),
            )
        )

        response = litellm.completion(
            model="anthropic/claude-sonnet-4-20250514",
            messages=[{"role": "user", "content": "Weather in Tokyo?"}],
            tools=[WEATHER_TOOL],
            tool_choice="required",
        )

    body = json.loads(route.calls[0].request.content)
    assert body["tools"] == [
        {
            "name": "get_weather",
            "type": "custom",
            "description": "Get the current weather for a city",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    ]
    assert body["tool_choice"] == {"type": "any"}

    assert response.choices[0].finish_reason == "tool_calls"
    tool_calls = response.choices[0].message.tool_calls
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0].id == "toolu_01"
    assert tool_calls[0].function.name == "get_weather"
    assert json.loads(tool_calls[0].function.arguments) == {"city": "Tokyo"}


def test_anthropic_sync_streaming_text_thinking_and_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(ANTHROPIC_MESSAGES_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=anthropic_sse_bytes(tokens=("Hello", " Anthropic")),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_anthropic_thinking_sse_bytes(),
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=_anthropic_tool_sse_bytes(),
                ),
            ]
        )

        text_chunks = list(
            litellm.completion(
                model="anthropic/claude-sonnet-4-20250514",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )
        think_chunks = list(
            litellm.completion(
                model="anthropic/claude-sonnet-4-20250514",
                messages=[{"role": "user", "content": "Think"}],
                stream=True,
            )
        )
        tool_chunks = list(
            litellm.completion(
                model="anthropic/claude-sonnet-4-20250514",
                messages=[{"role": "user", "content": "Paris weather"}],
                tools=[WEATHER_TOOL],
                stream=True,
            )
        )

    assert "".join(c.choices[0].delta.content or "" for c in text_chunks) == "Hello Anthropic"
    assert "".join(getattr(c.choices[0].delta, "reasoning_content", None) or "" for c in think_chunks) == (
        "Step 1. Step 2."
    )
    assert "".join(c.choices[0].delta.content or "" for c in think_chunks) == "Final answer."

    built = litellm.stream_chunk_builder(tool_chunks)
    assert built is not None
    assert built.choices[0].finish_reason == "tool_calls"
    assert built.choices[0].message.tool_calls is not None
    assert built.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert json.loads(built.choices[0].message.tool_calls[0].function.arguments) == {"city": "Paris"}


@pytest.mark.asyncio
async def test_anthropic_acompletion_non_stream_and_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(ANTHROPIC_MESSAGES_URL).mock(
            side_effect=[
                httpx.Response(200, json=anthropic_message_response(text="Async Anthropic")),
                httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=anthropic_sse_bytes(tokens=("Async", " stream")),
                ),
            ]
        )

        resp = await litellm.acompletion(
            model="anthropic/claude-sonnet-4-20250514",
            messages=[{"role": "user", "content": "Hi"}],
        )
        stream = await litellm.acompletion(
            model="anthropic/claude-sonnet-4-20250514",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        chunks = [chunk async for chunk in stream]

    assert resp.choices[0].message.content == "Async Anthropic"
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Async stream"


@pytest.mark.parametrize(
    ("status_code", "error_type", "expected_exc", "expected_status"),
    [
        (400, "invalid_request_error", BadRequestError, 400),
        (401, "authentication_error", AuthenticationError, 401),
        (403, "permission_error", PermissionDeniedError, 403),
        (404, "not_found_error", NotFoundError, 404),
        (429, "rate_limit_error", RateLimitError, 429),
        (500, "api_error", InternalServerError, 500),
        (529, "overloaded_error", InternalServerError, 500),
    ],
)
def test_anthropic_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    error_type: str,
    expected_exc: type[Exception],
    expected_status: int,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", TEST_API_KEY)
    error_body = {"type": "error", "error": {"type": error_type, "message": f"anthropic {status_code}"}}
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(ANTHROPIC_MESSAGES_URL).mock(return_value=httpx.Response(status_code, json=error_body))

        with pytest.raises(expected_exc) as exc_info:
            litellm.completion(
                model="anthropic/claude-sonnet-4-20250514",
                messages=[{"role": "user", "content": "Trigger error"}],
                num_retries=0,
            )

    assert getattr(exc_info.value, "status_code", None) == expected_status


@pytest.mark.parametrize(
    ("model_arg", "extra_kwargs", "expected_wire_model"),
    [
        ("anthropic_text/claude-2", {}, "claude-2"),
        ("claude-2", {"custom_llm_provider": "anthropic_text"}, "claude-2"),
        ("anthropic/claude-2", {}, "claude-2"),
    ],
)
def test_anthropic_text_completion_request_and_response(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    extra_kwargs: dict[str, object],
    expected_wire_model: str,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", TEST_API_KEY)
    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(ANTHROPIC_COMPLETE_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "type": "completion",
                    "id": "compl_01",
                    "completion": " Legacy Claude reply",
                    "stop_reason": "stop_sequence",
                    "model": expected_wire_model,
                },
            )
        )

        response = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "Hello legacy"}],
            max_tokens=128,
            temperature=0.2,
            top_p=0.8,
            stop=["\n\nHuman:"],
            user="legacy-user",
            **extra_kwargs,
        )

    assert route.call_count == 1
    request = route.calls[0].request
    assert request.headers["x-api-key"] == TEST_API_KEY
    assert request.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(request.content)
    assert body["model"] == expected_wire_model
    assert body["prompt"] == "\n\nHuman: Hello legacy\n\nAssistant: "
    assert body["max_tokens_to_sample"] == 128
    assert body["temperature"] == 0.2
    assert body["top_p"] == 0.8
    assert body["stop_sequences"] == ["\n\nHuman:"]
    assert body["metadata"] == {"user_id": "legacy-user"}

    assert response.choices[0].message.content == " Legacy Claude reply"
    assert response.choices[0].finish_reason == "stop_sequence"
    assert response.usage.prompt_tokens > 0
    assert response.usage.completion_tokens > 0


@pytest.mark.asyncio
async def test_anthropic_text_streaming_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", TEST_API_KEY)
    sse_payload = _anthropic_text_sse_bytes(
        [
            {"completion": "Hello", "stop_reason": None, "model": "claude-2"},
            {"completion": " legacy", "stop_reason": "stop_sequence", "model": "claude-2"},
        ]
    )
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(ANTHROPIC_COMPLETE_URL).mock(
            side_effect=[
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_payload),
                httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_payload),
            ]
        )

        sync_chunks = list(
            litellm.completion(
                model="anthropic_text/claude-2",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model="anthropic_text/claude-2",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert "".join(c.choices[0].delta.content or "" for c in sync_chunks) == "Hello legacy"
    assert "".join(c.choices[0].delta.content or "" for c in async_chunks) == "Hello legacy"


@pytest.mark.parametrize(
    ("status_code", "expected_exc", "expected_status"),
    [
        (400, BadRequestError, 400),
        (401, AuthenticationError, 401),
        (403, PermissionDeniedError, 403),
        (404, NotFoundError, 404),
        (429, RateLimitError, 429),
        (500, InternalServerError, 500),
        (529, InternalServerError, 500),
    ],
)
def test_anthropic_text_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
    expected_status: int,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", TEST_API_KEY)
    error_body = {"error": {"type": "api_error", "message": f"anthropic_text {status_code}"}}
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(ANTHROPIC_COMPLETE_URL).mock(return_value=httpx.Response(status_code, json=error_body))

        with pytest.raises(expected_exc) as exc_info:
            litellm.completion(
                model="anthropic_text/claude-2",
                messages=[{"role": "user", "content": "Trigger error"}],
                num_retries=0,
            )

    assert getattr(exc_info.value, "status_code", None) == expected_status
