from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import respx

import litellm
from litellm.anthropic_interface.exceptions import (
    AnthropicExceptionMapping,
    anthropic_error_sse_frame,
)
from tests._support.sdk_blackbox import (
    anthropic_message_response,
    anthropic_sse_bytes,
    disable_aiohttp_transport,
    openai_chat_response,
    openai_responses_api_response,
    openai_sse_response,
)

LoopbackHandler = Callable[[str, dict[str, str], bytes], tuple[int, dict[str, str], bytes]]


@contextmanager
def _loopback_server(handler: LoopbackHandler) -> Iterator[str]:
    class _RequestHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802  # BaseHTTPRequestHandler dispatch name
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            req_headers = {k.lower(): v for k, v in self.headers.items()}
            status, resp_headers, resp_body = handler(self.path, req_headers, raw_body)
            self.send_response(status)
            for key, value in resp_headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.skip(
    reason="main finding: litellm.anthropic.messages.create raises ValueError('anthropic_messages_handler is not implemented for sync calls') on native anthropic models"
)
def test_anthropic_messages_create_sync_native_anthropic() -> None:
    def handler(path: str, headers: dict[str, str], raw_body: bytes) -> tuple[int, dict[str, str], bytes]:
        payload = json.dumps(anthropic_message_response(text="sync anthropic reply", message_id="msg_sync_1")).encode()
        return 200, {"content-type": "application/json"}, payload

    with _loopback_server(handler) as base_url:
        response = litellm.anthropic.messages.create(
            model="anthropic/claude-sonnet-4-20250514",
            max_tokens=128,
            messages=[{"role": "user", "content": "Say hi"}],
            api_key="test-api-key",
            api_base=base_url,
        )

    assert response["id"] == "msg_sync_1"
    assert response["content"] == [{"type": "text", "text": "sync anthropic reply"}]


@pytest.mark.asyncio
async def test_anthropic_messages_acreate_forwards_params_and_parses_response() -> None:
    captured: list[tuple[str, dict[str, str], dict[str, object]]] = []

    def handler(path: str, headers: dict[str, str], raw_body: bytes) -> tuple[int, dict[str, str], bytes]:
        captured.append((path, headers, json.loads(raw_body.decode("utf-8"))))
        payload = json.dumps(
            anthropic_message_response(
                text="async anthropic reply",
                model="claude-sonnet-4-20250514",
                message_id="msg_async_1",
                input_tokens=14,
                output_tokens=7,
            )
        ).encode("utf-8")
        return 200, {"content-type": "application/json"}, payload

    with _loopback_server(handler) as base_url:
        response = await litellm.anthropic.messages.acreate(
            model="anthropic/claude-sonnet-4-20250514",
            max_tokens=128,
            messages=[{"role": "user", "content": "Say hi"}],
            system="Be terse.",
            temperature=0.4,
            top_p=0.9,
            top_k=20,
            stop_sequences=["DONE"],
            metadata={"user_id": "u-1"},
            api_key="test-api-key",
            api_base=base_url,
        )

    assert len(captured) == 1
    path, headers, body = captured[0]
    assert path == "/v1/messages"
    assert headers["x-api-key"] == "test-api-key"
    assert "anthropic-version" in headers
    assert body["model"] == "claude-sonnet-4-20250514"
    assert body["max_tokens"] == 128
    assert body["system"] == "Be terse."
    assert body["temperature"] == 0.4
    assert body["top_p"] == 0.9
    assert body["top_k"] == 20
    assert body["stop_sequences"] == ["DONE"]
    assert body["metadata"] == {"user_id": "u-1"}

    assert response["id"] == "msg_async_1"
    assert response["content"] == [{"type": "text", "text": "async anthropic reply"}]
    assert response["stop_reason"] == "end_turn"
    assert response["usage"]["input_tokens"] == 14
    assert response["usage"]["output_tokens"] == 7


@pytest.mark.asyncio
async def test_top_level_anthropic_messages_and_is_async_handler() -> None:
    call_count = 0

    def handler(path: str, headers: dict[str, str], raw_body: bytes) -> tuple[int, dict[str, str], bytes]:
        nonlocal call_count
        call_count += 1
        payload = json.dumps(
            anthropic_message_response(text=f"reply-{call_count}", message_id=f"msg_{call_count}")
        ).encode("utf-8")
        return 200, {"content-type": "application/json"}, payload

    with _loopback_server(handler) as base_url:
        resp_a = await litellm.anthropic_messages(
            model="anthropic/claude-sonnet-4-20250514",
            max_tokens=64,
            messages=[{"role": "user", "content": "first"}],
            api_key="test-api-key",
            api_base=base_url,
        )
        resp_b = await litellm.anthropic_messages_handler(
            model="anthropic/claude-sonnet-4-20250514",
            max_tokens=64,
            messages=[{"role": "user", "content": "second"}],
            is_async=True,
            api_key="test-api-key",
            api_base=base_url,
        )

    assert call_count == 2
    assert resp_a["content"][0]["text"] == "reply-1"
    assert resp_b["content"][0]["text"] == "reply-2"


@pytest.mark.asyncio
async def test_anthropic_messages_tools_thinking_and_beta_headers() -> None:
    captured_headers: dict[str, str] = {}
    captured_body: dict[str, object] = {}

    def handler(path: str, headers: dict[str, str], raw_body: bytes) -> tuple[int, dict[str, str], bytes]:
        captured_headers.update(headers)
        captured_body.update(json.loads(raw_body.decode("utf-8")))
        payload = json.dumps(
            anthropic_message_response(
                model="claude-sonnet-4-20250514",
                stop_reason="tool_use",
                content_blocks=[
                    {"type": "thinking", "thinking": "checking weather", "signature": "sig-1"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "get_weather",
                        "input": {"city": "Boston"},
                    },
                ],
            )
        ).encode("utf-8")
        return 200, {"content-type": "application/json"}, payload

    tools = [
        {
            "name": "get_weather",
            "description": "Get weather for a city",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    ]
    thinking = {"type": "enabled", "budget_tokens": 1024}

    with _loopback_server(handler) as base_url:
        response = await litellm.anthropic.messages.acreate(
            model="anthropic/claude-sonnet-4-20250514",
            max_tokens=2048,
            messages=[{"role": "user", "content": "Weather in Boston?"}],
            tools=tools,
            tool_choice={"type": "auto"},
            thinking=thinking,
            extra_headers={"anthropic-beta": "interleaved-thinking-2025-05-14"},
            api_key="test-api-key",
            api_base=base_url,
        )

    assert captured_body["tools"] == tools
    assert captured_body["tool_choice"] == {"type": "auto"}
    assert captured_body["thinking"] == thinking
    assert "interleaved-thinking-2025-05-14" in captured_headers.get("anthropic-beta", "")
    assert response["stop_reason"] == "tool_use"
    assert response["content"][0]["type"] == "thinking"
    assert response["content"][1]["name"] == "get_weather"
    assert response["content"][1]["input"] == {"city": "Boston"}


@pytest.mark.asyncio
async def test_anthropic_messages_async_streaming_yields_sse_events() -> None:
    sse = anthropic_sse_bytes(tokens=("async", " tokens"), message_id="msg_stream_async")

    def handler(path: str, headers: dict[str, str], raw_body: bytes) -> tuple[int, dict[str, str], bytes]:
        return 200, {"content-type": "text/event-stream"}, sse

    with _loopback_server(handler) as base_url:
        stream = await litellm.anthropic.messages.acreate(
            model="anthropic/claude-sonnet-4-20250514",
            max_tokens=64,
            messages=[{"role": "user", "content": "stream"}],
            stream=True,
            api_key="test-api-key",
            api_base=base_url,
        )
        chunks = [chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk) async for chunk in stream]

    joined = "".join(chunks)
    assert "message_start" in joined
    assert "async" in joined
    assert " tokens" in joined
    assert "message_stop" in joined


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "error_type", "expected_exc"),
    [
        (400, "invalid_request_error", litellm.BadRequestError),
        (401, "authentication_error", litellm.AuthenticationError),
        (429, "rate_limit_error", litellm.RateLimitError),
        (500, "api_error", litellm.InternalServerError),
    ],
)
async def test_anthropic_messages_error_mapping(
    status_code: int,
    error_type: str,
    expected_exc: type[Exception],
) -> None:
    def handler(path: str, headers: dict[str, str], raw_body: bytes) -> tuple[int, dict[str, str], bytes]:
        payload = json.dumps(
            {"type": "error", "error": {"type": error_type, "message": f"err-{status_code}"}}
        ).encode("utf-8")
        return status_code, {"content-type": "application/json"}, payload

    with _loopback_server(handler) as base_url:
        with pytest.raises(expected_exc):
            await litellm.anthropic.messages.acreate(
                model="anthropic/claude-sonnet-4-20250514",
                max_tokens=32,
                messages=[{"role": "user", "content": "fail"}],
                api_key="test-api-key",
                api_base=base_url,
            )


def test_anthropic_messages_openai_bridging_via_chat_completions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", True)
    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json=openai_chat_response(content="bridged from chat completions", model="gpt-4o-mini"),
        )

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(side_effect=handler)

        response = litellm.anthropic.messages.create(
            model="openai/gpt-4o-mini",
            max_tokens=50,
            system="You are helpful.",
            messages=[{"role": "user", "content": "bridge me"}],
            api_key="test-api-key",
        )

    assert captured_body["model"] == "gpt-4o-mini"
    assert captured_body["max_tokens"] == 50
    assert response["type"] == "message"
    assert response["role"] == "assistant"
    assert response["content"] == [{"type": "text", "text": "bridged from chat completions"}]


@pytest.mark.asyncio
async def test_anthropic_messages_openai_bridging_via_responses_api(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", False)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(
                200,
                json=openai_responses_api_response(text="bridged from responses", model="gpt-4o-mini"),
            )
        )

        response = await litellm.anthropic.messages.acreate(
            model="openai/gpt-4o-mini",
            max_tokens=64,
            messages=[{"role": "user", "content": "bridge responses"}],
            api_key="test-api-key",
        )

    assert response["type"] == "message"
    assert response["role"] == "assistant"
    assert response["content"][0]["text"] == "bridged from responses"


@pytest.mark.asyncio
async def test_anthropic_messages_openai_bridging_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", True)

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=openai_sse_response(tokens=("bridged", " stream"), model="gpt-4o-mini")
        )

        stream = await litellm.anthropic.messages.acreate(
            model="openai/gpt-4o-mini",
            max_tokens=64,
            messages=[{"role": "user", "content": "stream bridge"}],
            stream=True,
            api_key="test-api-key",
        )
        chunks = [chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk) async for chunk in stream]

    joined = "".join(chunks)
    assert "message_start" in joined
    assert "bridged" in joined
    assert " stream" in joined
    assert "message_stop" in joined


def test_anthropic_exception_mapping_and_error_sse_frame() -> None:
    assert AnthropicExceptionMapping.get_error_type(400) == "invalid_request_error"
    assert AnthropicExceptionMapping.get_error_type(529) == "overloaded_error"
    assert AnthropicExceptionMapping.get_error_type(418) == "api_error"

    created = AnthropicExceptionMapping.create_error_response(429, "slow down", request_id="req_1")
    assert created == {
        "type": "error",
        "error": {"type": "rate_limit_error", "message": "slow down"},
        "request_id": "req_1",
    }

    assert AnthropicExceptionMapping.extract_error_message('{"detail": {"message": "bedrock msg"}}') == "bedrock msg"
    assert AnthropicExceptionMapping.extract_error_message('{"Message": "aws msg"}') == "aws msg"
    assert AnthropicExceptionMapping.extract_error_message('{"message": "generic msg"}') == "generic msg"
    assert AnthropicExceptionMapping.extract_error_message("plain error") == "plain error"

    passthrough = AnthropicExceptionMapping.transform_to_anthropic_error(
        400,
        json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "already anthropic"}}),
        request_id="req_2",
    )
    assert passthrough["error"]["message"] == "already anthropic"
    assert passthrough["request_id"] == "req_2"

    wrapped_with_details = AnthropicExceptionMapping.transform_to_anthropic_error(
        404,
        'NotFoundError - {"type": "error", "error": {"type": "not_found_error", "message": "missing", '
        '"details": {"code": "thread_not_found"}}}',
    )
    assert wrapped_with_details["error"]["type"] == "not_found_error"
    assert wrapped_with_details["error"]["details"] == {"code": "thread_not_found"}

    assert AnthropicExceptionMapping.embedded_error_details("no json here") is None
    assert AnthropicExceptionMapping.embedded_error_details("bad {json") is None
    assert AnthropicExceptionMapping.embedded_error_details('{"type": "other", "error": {"details": {}}}') is None

    frame = anthropic_error_sse_frame(500, '{"message": "boom"}', provider_specific_fields={"provider": "anthropic"})
    assert frame.status_code == 500
    assert frame.startswith("event: error\ndata: ")
    assert frame.json_body(None)["error"]["provider_specific_fields"] == {"provider": "anthropic"}
    assert frame.json_body("call-1")["error"]["litellm_call_id"] == "call-1"

    plain_frame = anthropic_error_sse_frame(400, '{"detail": {"message": "bad"}}')
    assert plain_frame.json_body(None)["error"]["message"] == "bad"
