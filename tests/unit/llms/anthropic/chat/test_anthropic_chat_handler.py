import json
import logging
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.types.chat import ChatCompletionChunk

import litellm
from litellm._uuid import uuid
from litellm.constants import NON_LLM_CONNECTION_TIMEOUT, RESPONSE_FORMAT_TOOL_NAME
from litellm.litellm_core_utils.get_retry_from_policy import get_num_retries_from_retry_policy
from litellm.litellm_core_utils.prompt_templates import image_handling
from litellm.litellm_core_utils.prompt_templates.factory import anthropic_messages_pt
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
from litellm.llms.anthropic.chat.handler import (
    ModelResponseIterator,
    _asend_repairing_rejected_requests,
    _envelope_verdict,
    _RequestTarget,
    _send_repairing_rejected_requests,
    make_call,
    make_sync_call,
)
from litellm.llms.anthropic.common_utils import AnthropicError, anthropic_server_tool_call_params
from litellm.llms.base_llm.base_utils import response_format_schema, unwrap_response_format_envelope
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.proxy.utils import _provider_billed_the_failure
from litellm.types.llms.openai import (
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
)
from litellm.types.responses.main import OutputCodeInterpreterCall
from litellm.types.router import RetryPolicy
from litellm.types.utils import ChatCompletionDeltaToolCall, ChatCompletionMessageToolCall, Choices, ModelResponseStream
from tests.unit.llms.anthropic.anthropic_docs_refusal import ANTHROPIC_DOCS_REFUSAL_MESSAGE


def _text_delta_stream(text: str) -> bytes:
    events: Final = (
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        ),
    )
    return "".join(
        f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n" for name, payload in events
    ).encode()


def _streamed_text(chunks: list[object]) -> str:
    return "".join(chunk.choices[0].delta.content or "" for chunk in chunks if isinstance(chunk, ModelResponseStream))


@pytest.mark.asyncio
async def test_make_call_passes_logging_obj_to_client_post():
    """make_call must pass logging_obj to client.post so track_llm_api_timing can set llm_api_duration_ms for litellm_overhead_time_ms."""
    mock_client = AsyncMock()
    mock_client.post.return_value = httpx.Response(200, stream=httpx.ByteStream(_text_delta_stream("Hi there")))

    logging_obj = MagicMock()

    completion_stream, _ = await make_call(
        client=mock_client,
        api_base="https://api.anthropic.com/v1/messages",
        headers={},
        data="{}",
        model="claude-haiku-5-5",
        messages=[{"role": "user", "content": "Hi"}],
        logging_obj=logging_obj,
        timeout=60.0,
        json_mode=False,
    )

    mock_client.post.assert_called_once()
    call_kwargs = mock_client.post.call_args[1]
    assert call_kwargs.get("logging_obj") is logging_obj
    assert _streamed_text([chunk async for chunk in completion_stream]) == "Hi there"


_LINE_SEPARATED_TEXT: Final = "before\u2028between\u2029after"


async def _streamed_chunks(sync_stream: bool, text: str) -> list[object]:
    transport: Final = httpx.MockTransport(
        lambda request: httpx.Response(200, stream=httpx.ByteStream(_text_delta_stream(text)))
    )
    call_args: Final = {
        "api_base": "https://api.anthropic.com/v1/messages",
        "headers": {},
        "data": "{}",
        "model": "claude-haiku-5-5",
        "messages": [{"role": "user", "content": "Hi"}],
        "logging_obj": MagicMock(),
        "timeout": 60.0,
        "json_mode": False,
    }
    if sync_stream:
        sync_iterator, _ = make_sync_call(client=HTTPHandler(client=httpx.Client(transport=transport)), **call_args)
        return list(sync_iterator)
    async_iterator, _ = await make_call(client=AsyncHTTPHandler(transport=transport), **call_args)
    return [chunk async for chunk in async_iterator]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_stream", [True, False])
async def test_streamed_text_keeps_unicode_line_separators(sync_stream: bool) -> None:
    chunks: Final = await _streamed_chunks(sync_stream, _LINE_SEPARATED_TEXT)

    assert _streamed_text(chunks) == _LINE_SEPARATED_TEXT


_RELAYED_MODEL_DENIAL: Final = {
    "type": "error",
    "error": {
        "type": "not_found_error",
        "message": "The requested model 'claude-haiku-5-5' is not available for this API key.",
        "litellm_error_type": "team_model_access_denied",
    },
}
_UNKNOWN_MODEL: Final = {"type": "error", "error": {"type": "not_found_error", "message": "model: claude-haiku-5-5"}}
_NOT_FOUND_RETRY_POLICY: Final = RetryPolicy(NotFoundErrorRetries=3, DefaultRetries=1)


async def _completion_answer(sync_call: bool, stream: bool, reply: Mapping[str, object]) -> object:
    transport: Final = httpx.MockTransport(lambda request: httpx.Response(404, json=reply))
    call_args: Final = {
        "model": "anthropic/claude-haiku-5-5",
        "messages": [{"role": "user", "content": "Hi"}],
        "api_key": "<API_KEY>",
        "stream": stream,
    }
    if sync_call:
        sync_answer: Final = litellm.completion(
            **call_args, client=HTTPHandler(client=httpx.Client(transport=transport))
        )
        return list(sync_answer) if stream else sync_answer
    async_answer: Final = await litellm.acompletion(**call_args, client=AsyncHTTPHandler(transport=transport))
    return [chunk async for chunk in async_answer] if stream else async_answer


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("sync_call", [True, False])
@pytest.mark.parametrize(
    ("reply", "retries"),
    [
        (_RELAYED_MODEL_DENIAL, _NOT_FOUND_RETRY_POLICY.DefaultRetries),
        (_UNKNOWN_MODEL, _NOT_FOUND_RETRY_POLICY.NotFoundErrorRetries),
    ],
)
async def test_a_relayed_model_denial_keeps_its_retry_budget_on_streamed_calls(
    sync_call: bool, stream: bool, reply: Mapping[str, object], retries: int
) -> None:
    with pytest.raises(litellm.NotFoundError) as caught:
        await _completion_answer(sync_call, stream, reply)

    assert get_num_retries_from_retry_policy(caught.value, retry_policy=_NOT_FOUND_RETRY_POLICY) == retries


def test_anthropic_completion_does_not_send_deployment_default_limits():
    captured_requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_default_limits",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-haiku-20241022",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        litellm.completion(
            model="anthropic/claude-3-5-haiku-20241022",
            messages=[{"role": "user", "content": "Hello"}],
            api_key="test-key",
            client=client,
            default_api_key_rpm_limit=60,
            default_api_key_tpm_limit=5000000,
        )
    finally:
        client.close()

    request_body = json.loads(captured_requests[0].content)
    assert "default_api_key_rpm_limit" not in request_body
    assert "default_api_key_tpm_limit" not in request_body


def test_anthropic_completion_sends_extra_body_fields_top_level_and_drops_guarded_keys_under_drop_params() -> None:
    captured_requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_extra_body",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        litellm.completion(
            model="anthropic/claude-sonnet-5-5",
            messages=[{"role": "user", "content": "Hello"}],
            api_key="test-key",
            client=client,
            max_tokens=16,
            drop_params=True,
            extra_body={
                "stop_sequences": ["5"],
                "model": "claude-opus-5-5",
                "messages": [{"role": "user", "content": "unchecked"}],
                "system": "unchecked",
                "tools": [{"name": "unchecked", "input_schema": {"type": "object"}}],
                "stream": True,
            },
        )
    finally:
        client.close()

    request_body: Final = json.loads(captured_requests[0].content)
    assert request_body == {
        "model": "claude-sonnet-5-5",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
        "max_tokens": 16,
        "stop_sequences": ["5"],
    }, request_body


@pytest.mark.parametrize(
    ("max_tokens", "extra_body_max_tokens", "drop_params", "sent_max_tokens"),
    [(16, 4096, True, 16), (16, 5, False, 5), (None, 5, False, 5)],
)
def test_anthropic_completion_lets_extra_body_lower_max_tokens_and_caps_a_raise_under_drop_params(
    max_tokens: int | None,
    extra_body_max_tokens: int,
    drop_params: bool,
    sent_max_tokens: int,
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_max_tokens",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )

    litellm.completion(
        model="anthropic/claude-sonnet-5-5",
        messages=[{"role": "user", "content": "Hello"}],
        api_key="test-key",
        max_tokens=max_tokens,
        drop_params=drop_params,
        extra_body={"max_tokens": extra_body_max_tokens},
    )

    assert json.loads(route.calls.last.request.content)["max_tokens"] == sent_max_tokens


def test_anthropic_completion_answers_400_when_extra_body_raises_max_tokens_without_drop_params(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(return_value=httpx.Response(500))

    with pytest.raises(
        litellm.BadRequestError,
        match=re.escape("extra_body can't raise max_tokens above the request's max_tokens (16)"),
    ):
        litellm.completion(
            model="anthropic/claude-sonnet-5-5",
            messages=[{"role": "user", "content": "Hello"}],
            api_key="test-key",
            max_tokens=16,
            extra_body={"max_tokens": 4096},
        )

    assert not route.called


def test_anthropic_completion_answers_400_for_guarded_extra_body_keys_without_drop_params(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(return_value=httpx.Response(500))

    with pytest.raises(litellm.BadRequestError, match="extra_body can't set messages, model, stream, system, tools"):
        litellm.completion(
            model="anthropic/claude-sonnet-5-5",
            messages=[{"role": "user", "content": "Hello"}],
            api_key="test-key",
            max_tokens=16,
            extra_body={
                "model": "claude-opus-5-5",
                "messages": [{"role": "user", "content": "unchecked"}],
                "system": "unchecked",
                "tools": [{"name": "unchecked", "input_schema": {"type": "object"}}],
                "stream": True,
                "stop_sequences": ["5"],
            },
        )

    assert not route.called


def _anthropic_beta_header_sent(
    respx_mock: respx.MockRouter, request_fields: Mapping[str, object]
) -> tuple[str, Mapping[str, object]]:
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_beta",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    )
    litellm.completion(
        model="anthropic/claude-sonnet-5-5",
        messages=[{"role": "user", "content": "Hello"}],
        api_key="test-key",
        max_tokens=16,
        **request_fields,
    )
    sent: Final = route.calls.last.request
    return sent.headers.get("anthropic-beta", ""), json.loads(sent.content)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("context_management", {"edits": [{"type": "clear_tool_uses_20250919"}]}),
        ("mcp_servers", [{"type": "url", "url": "https://mcp.example.com/sse", "name": "example"}]),
        ("container", {"skills": [{"type": "anthropic", "skill_id": "pptx", "version": "latest"}]}),
    ],
)
def test_anthropic_completion_adds_the_same_beta_header_for_a_field_in_extra_body(
    field: str, value: object, respx_mock: respx.MockRouter
) -> None:
    plain_beta, _ = _anthropic_beta_header_sent(respx_mock, {})
    top_level_beta, top_level_body = _anthropic_beta_header_sent(respx_mock, {field: value})
    extra_body_beta, extra_body_body = _anthropic_beta_header_sent(respx_mock, {"extra_body": {field: value}})

    assert set(top_level_beta.split(",")) - set(plain_beta.split(","))
    assert extra_body_beta == top_level_beta
    assert extra_body_body[field] == top_level_body[field]


def test_anthropic_completion_sends_the_extra_body_output_config_over_the_mapped_reasoning_effort(
    respx_mock: respx.MockRouter,
) -> None:
    _, sent_body = _anthropic_beta_header_sent(
        respx_mock, {"reasoning_effort": "low", "extra_body": {"output_config": {"effort": "high"}}}
    )

    assert sent_body["output_config"] == {"effort": "high"}


def test_anthropic_completion_rejects_a_non_object_extra_body_before_calling_anthropic() -> None:
    captured_requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(500)

    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        with pytest.raises(litellm.BadRequestError, match="Invalid type for 'extra_body': expected an object, got str"):
            litellm.completion(
                model="anthropic/claude-sonnet-5-5",
                messages=[{"role": "user", "content": "Hello"}],
                api_key="test-key",
                client=client,
                max_tokens=16,
                extra_body='{"top_k": 5}',
            )
    finally:
        client.close()

    assert captured_requests == []


def _anthropic_request_with_fallbacks(extra_headers: dict[str, str] | None, drop_params: bool) -> httpx.Request:
    captured_requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_fallbacks",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        litellm.completion(
            model="anthropic/claude-sonnet-5-5",
            messages=[{"role": "user", "content": "Hello"}],
            api_key="test-key",
            client=client,
            max_tokens=16,
            extra_body={"fallbacks": [{"model": "claude-opus-5-5"}]},
            extra_headers=extra_headers,
            drop_params=drop_params,
        )
    finally:
        client.close()
    return captured_requests[0]


@pytest.mark.parametrize(
    ("fallback_beta", "drop_params", "fallbacks_kept"),
    [
        ("server-side-fallback-2026-07-01", True, True),
        ("server-side-fallback-2026-06-01", True, True),
        (None, False, True),
        (None, True, False),
    ],
)
def test_anthropic_chat_drops_fallbacks_under_drop_params_only_when_the_request_lacks_a_fallback_beta(
    fallback_beta: str | None,
    drop_params: bool,
    fallbacks_kept: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both betas unlock ``fallbacks`` per https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
    (fetched 2026-11-03)"""
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "true")
    monkeypatch.setattr(litellm, "drop_params", False)
    request: Final = _anthropic_request_with_fallbacks(
        None if fallback_beta is None else {"anthropic-beta": fallback_beta}, drop_params
    )
    sent_betas: Final = request.headers.get("anthropic-beta", "").split(",")
    assert json.loads(request.content).get("fallbacks") == ([{"model": "claude-opus-5-5"}] if fallbacks_kept else None)
    assert fallback_beta is None or fallback_beta in sent_betas


def test_anthropic_tool_history_without_tools_injects_a_dummy_tool(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "modify_params", False)
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_tool_history",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5-20251001",
                "content": [{"type": "text", "text": "San Francisco is 72 degrees"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 4, "output_tokens": 6},
            },
        )
    )

    response: Final = litellm.completion(
        model="anthropic/claude-haiku-4-5-20251001",
        messages=[
            {"role": "user", "content": "What's the weather like in San Francisco?"},
            {
                "role": "assistant",
                "content": "Here are the current weather conditions",
                "tool_calls": [
                    {
                        "id": "tooluse_weather",
                        "type": "function",
                        "function": {
                            "name": "get_current_weather",
                            "arguments": '{"location": "San Francisco, CA", "unit": "fahrenheit"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tooluse_weather",
                "name": "get_current_weather",
                "content": '{"temperature": "72"}',
            },
        ],
        api_key="anthropic-test-key",
        max_tokens=32,
    )

    request_body: Final = json.loads(route.calls.last.request.read())
    assert request_body["tools"] == [
        {
            "name": "dummy_tool",
            "input_schema": {"type": "object", "properties": {}},
            "type": "custom",
            "description": "This is a dummy tool call",
        }
    ]
    assert request_body["messages"][1:] == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Here are the current weather conditions"},
                {
                    "type": "tool_use",
                    "id": "tooluse_weather",
                    "name": "get_current_weather",
                    "input": {"location": "San Francisco, CA", "unit": "fahrenheit"},
                },
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tooluse_weather", "content": '{"temperature": "72"}'}],
        },
    ]
    assert response.choices[0].message.content == "San Francisco is 72 degrees"


@respx.mock
def test_anthropic_tool_call_error_is_mapped_from_the_provider_response():
    route = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            400,
            json={
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "tool input is invalid"},
            },
        )
    )

    with pytest.raises(litellm.BadRequestError) as exc_info:
        litellm.completion(
            model="anthropic/claude-3-5-haiku-20241022",
            messages=[{"role": "user", "content": "call the tool"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "look up a value",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            api_key="anthropic-test-key",
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.llm_provider == "anthropic"
    assert "tool input is invalid" in str(exc_info.value)
    assert len(route.calls) == 1


async def test_anthropic_async_completion_inlines_http_images_off_the_event_loop(async_only_image_fetch):
    http_image_url = f"http://img.example/{uuid.uuid4()}.png"
    https_image_url = f"https://img.example/{uuid.uuid4()}.png"
    https_pdf_link = f"https://img.example/{uuid.uuid4()}/page.pdf?w=600"
    captured = {}

    def handle(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "Green"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response = await litellm.acompletion(
        model="anthropic/claude-sonnet-4-6",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What colour is this?"},
                    {"type": "image_url", "image_url": {"url": http_image_url}},
                    {"type": "image_url", "image_url": {"url": https_image_url}},
                    {"type": "image_url", "image_url": {"url": https_pdf_link}},
                ],
            }
        ],
        api_key="test-key",
        client=client,
    )

    assert response.choices[0].message.content == "Green"
    assert async_only_image_fetch.fetched == [http_image_url, https_pdf_link]
    sources = [part["source"] for part in captured["body"]["messages"][0]["content"] if part["type"] == "image"]
    assert sources == [
        {"type": "base64", "media_type": "image/png", "data": async_only_image_fetch.base64_png},
        {"type": "url", "url": https_image_url},
        {"type": "url", "url": https_pdf_link},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("download_limit_mb", (0, 50), ids=("downloads-disabled", "link-unreachable"))
async def test_anthropic_async_completion_sends_a_pdf_path_link_it_cannot_download_as_a_link(
    monkeypatch: pytest.MonkeyPatch, download_limit_mb: int
) -> None:
    pdf_link: Final = f"https://img.example/{uuid.uuid4()}/page.pdf?fm=png"
    captured: Final[dict[str, object]] = {}

    async def unreachable(client: object, url: str, **kwargs: object) -> httpx.Response:
        return httpx.Response(404, request=httpx.Request("GET", url))

    def handle(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "A chart"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    monkeypatch.setattr(image_handling, "async_safe_get", unreachable)
    monkeypatch.setattr(image_handling, "MAX_IMAGE_URL_DOWNLOAD_SIZE_MB", download_limit_mb)
    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response: Final = await litellm.acompletion(
        model="anthropic/claude-haiku-5-5",
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": pdf_link}}]}],
        client=client,
        api_key="sk-ant-unit-test",
    )

    assert response.choices[0].message.content == "A chart"
    assert captured["body"]["messages"][0]["content"] == [{"type": "image", "source": {"type": "url", "url": pdf_link}}]


@pytest.mark.asyncio
async def test_anthropic_async_completion_gives_up_on_a_pdf_link_within_the_non_llm_connection_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_link: Final = f"https://unreachable.example/{uuid.uuid4()}/report.pdf"
    fetch_timeouts: Final[list[object]] = []
    captured: Final[dict[str, object]] = {}

    async def unreachable(client: object, url: str, **kwargs: object) -> httpx.Response:
        fetch_timeouts.append(kwargs.get("timeout"))
        raise httpx.ConnectTimeout("no route to host")

    def handle(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "A chart"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    monkeypatch.setattr(image_handling, "async_safe_get", unreachable)
    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    await litellm.acompletion(
        model="anthropic/claude-haiku-5-5",
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": pdf_link}}]}],
        client=client,
        api_key="sk-ant-unit-test",
    )

    assert captured["body"]["messages"][0]["content"] == [{"type": "image", "source": {"type": "url", "url": pdf_link}}]
    assert fetch_timeouts == [NON_LLM_CONNECTION_TIMEOUT]


def _anthropic_reply(captured: dict[str, object]) -> Callable[[httpx.Request], httpx.Response]:
    def handle(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "A report"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    return handle


def _served_pdf_slice(url: str) -> httpx.Response:
    return httpx.Response(
        206, content=b"%PDF-1.7\n", headers={"content-type": "binary/octet-stream"}, request=httpx.Request("GET", url)
    )


@pytest.mark.asyncio
async def test_anthropic_async_completion_sends_a_link_that_serves_a_pdf_as_a_url_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_link: Final = f"https://files.example/{uuid.uuid4()}/download?file=report.pdf"
    probes: Final[list[object]] = []
    captured: Final[dict[str, object]] = {}

    async def serve_pdf_slice(client: object, url: str, **kwargs: object) -> httpx.Response:
        probes.append(kwargs.get("headers"))
        return _served_pdf_slice(url)

    monkeypatch.setattr(image_handling, "async_safe_get", serve_pdf_slice)
    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(_anthropic_reply(captured)))

    await litellm.acompletion(
        model="anthropic/claude-haiku-5-5",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": pdf_link}, "cache_control": {"type": "ephemeral"}}
                ],
            }
        ],
        client=client,
        api_key="sk-ant-unit-test",
    )

    assert captured["body"]["messages"][0]["content"] == [
        {"type": "document", "source": {"type": "url", "url": pdf_link}, "cache_control": {"type": "ephemeral"}}
    ]
    assert probes == [{"Range": "bytes=0-1023"}]


def test_anthropic_sync_completion_sends_a_link_that_serves_a_pdf_as_a_url_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_link: Final = f"https://files.example/{uuid.uuid4()}/report.pdf"
    png_at_pdf_link: Final = f"https://files.example/{uuid.uuid4()}/page.pdf?fm=png"
    captured: Final[dict[str, object]] = {}

    def serve(client: object, url: str, **kwargs: object) -> httpx.Response:
        if url == pdf_link:
            return _served_pdf_slice(url)
        return httpx.Response(
            200, content=b"\x89PNG", headers={"content-type": "image/png"}, request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(image_handling, "safe_get", serve)
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_anthropic_reply(captured))))

    litellm.completion(
        model="anthropic/claude-haiku-5-5",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": pdf_link}},
                    {"type": "image_url", "image_url": {"url": png_at_pdf_link}},
                ],
            }
        ],
        client=client,
        api_key="sk-ant-unit-test",
    )

    assert captured["body"]["messages"][0]["content"] == [
        {"type": "document", "source": {"type": "url", "url": pdf_link}},
        {"type": "image", "source": {"type": "url", "url": png_at_pdf_link}},
    ]


def test_redacted_thinking_content_block_delta():
    chunk = {
        "type": "content_block_start",
        "index": 58,
        "content_block": {
            "type": "redacted_thinking",
            "data": "EuoBCoYBGAIiQJ/SxkPAgqxhKok29YrpJHRUJ0OT8ahCHKAwyhmRuUhtdmDX9+mn4gDzKNv3fVpQdB01zEPMzNY3QuTCd+1bdtEqQK6JuKHqdndbwpr81oVWb4wxd1GqF/7Jkw74IlQa27oobX+KuRkopr9Dllt/RDe7Se0sI1IkU7tJIAQCoP46OAwSDF51P09q67xhHlQ3ihoM2aOVlkghq/X0w8NlIjBMNvXYNbjhyrOcIg6kPFn2ed/KK7Cm5prYAtXCwkb4Wr5tUSoSHu9T5hKdJRbr6WsqEc7Lle7FULqMLZGkhqXyc3BA",
        },
    }
    model_response_iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=False, json_mode=False)
    model_response = model_response_iterator.chunk_parser(chunk=chunk)
    print(f"\n\nmodel_response: {model_response}\n\n")
    assert model_response.choices[0].delta.thinking_blocks is not None
    assert len(model_response.choices[0].delta.thinking_blocks) == 1
    print(
        f"\n\nmodel_response.choices[0].delta.thinking_blocks[0]: {model_response.choices[0].delta.thinking_blocks[0]}\n\n"
    )
    assert model_response.choices[0].delta.thinking_blocks[0]["type"] == "redacted_thinking"

    assert model_response.choices[0].delta.provider_specific_fields is not None
    assert "thinking_blocks" in model_response.choices[0].delta.provider_specific_fields


def test_streaming_thinking_blocks_are_replayable_after_signature_delta():
    model_response_iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    chunks = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Step 1. "},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Step 2."},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig-final"},
        },
    ]

    parsed_chunks = [model_response_iterator.chunk_parser(chunk=chunk) for chunk in chunks]
    reasoning_content = "".join(
        getattr(chunk.choices[0].delta, "reasoning_content", None) or "" for chunk in parsed_chunks
    )
    thinking_blocks = tuple(
        block for chunk in parsed_chunks for block in (getattr(chunk.choices[0].delta, "thinking_blocks", None) or [])
    )
    expected_delta_blocks = (
        {"type": "thinking", "thinking": "Step 1. ", "index": 0},
        {"type": "thinking", "thinking": "Step 2.", "index": 0},
    )
    expected_signature_block = {"type": "thinking", "thinking": "", "signature": "sig-final", "index": 0}

    assert reasoning_content == "Step 1. Step 2."
    assert thinking_blocks == (*expected_delta_blocks, expected_signature_block)
    assert "".join(block.get("thinking") or "" for block in thinking_blocks) == reasoning_content
    assert parsed_chunks[1].choices[0].delta.provider_specific_fields == {"thinking_blocks": [expected_delta_blocks[0]]}
    assert parsed_chunks[-1].choices[0].delta.provider_specific_fields == {
        "thinking_blocks": [expected_signature_block]
    }


def test_streamed_signed_thinking_round_trips_to_the_next_turn_once():
    iterator: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    thinking_parts: Final = ("Paris needs both tools. ", "Call weather first.")
    thinking_text: Final = "".join(thinking_parts)
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_paris",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 20, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": thinking_parts[0]}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": thinking_parts[1]}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-paris"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "toolu_paris", "name": "get_weather", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 30},
        },
        {"type": "message_stop"},
    )
    user_message: Final = {"role": "user", "content": "What's the weather in Paris?"}

    streamed: Final = litellm.stream_chunk_builder(
        chunks=[iterator.chunk_parser(event) for event in events], messages=[user_message]
    )
    assistant: Final = streamed.choices[0].message

    assert assistant.reasoning_content == thinking_text
    assert assistant.thinking_blocks == [{"type": "thinking", "thinking": thinking_text, "signature": "sig-paris"}]
    assert [call.id for call in assistant.tool_calls] == ["toolu_paris"]

    saved_history: Final = json.loads(
        json.dumps(
            [
                user_message,
                assistant.model_dump(),
                {"role": "tool", "tool_call_id": "toolu_paris", "content": "22C and sunny"},
            ]
        )
    )
    replayed: Final = anthropic_messages_pt(messages=saved_history, model="claude-sonnet-4-5", llm_provider="anthropic")

    assert replayed[1]["content"][0] == {"type": "thinking", "thinking": thinking_text, "signature": "sig-paris"}
    replayed_tool_use_ids: Final = [block["id"] for block in replayed[1]["content"] if block["type"] == "tool_use"]
    assert replayed_tool_use_ids == ["toolu_paris"]
    assert replayed[2]["content"][0]["type"] == "tool_result"


@respx.mock
def test_streaming_relays_a_chunk_for_each_empty_thinking_delta_sent_while_the_model_thinks():
    heartbeat: Final = {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": ""}}
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-6",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        heartbeat,
        heartbeat,
        heartbeat,
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Summary."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "42"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    )
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode(),
        )
    )

    chunks: Final = list(
        litellm.completion(
            model="anthropic/claude-opus-5-6",
            messages=[{"role": "user", "content": "think hard"}],
            stream=True,
            api_key="anthropic-test-key",
        )
    )

    relayed: Final = [
        (getattr(chunk.choices[0].delta, "reasoning_content", None), chunk.choices[0].delta.content)
        for chunk in chunks
        if chunk.choices[0].finish_reason is None
    ]
    assert relayed == [("", ""), ("", ""), ("", ""), ("Summary.", ""), (None, "42")]


def test_streaming_unsigned_thinking_deltas_keep_reasoning_content():
    model_response_iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    chunks = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Step 1. "},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Step 2."},
        },
        {"type": "content_block_stop", "index": 0},
    ]

    parsed_chunks = [model_response_iterator.chunk_parser(chunk=chunk) for chunk in chunks]
    reasoning_content = "".join(
        getattr(chunk.choices[0].delta, "reasoning_content", None) or "" for chunk in parsed_chunks
    )
    thinking_blocks = tuple(
        block for chunk in parsed_chunks for block in (getattr(chunk.choices[0].delta, "thinking_blocks", None) or [])
    )

    assert reasoning_content == "Step 1. Step 2."
    assert thinking_blocks == (
        {"type": "thinking", "thinking": "Step 1. ", "index": 0},
        {"type": "thinking", "thinking": "Step 2.", "index": 0},
    )


def test_streaming_truncated_thinking_deltas_keep_reasoning_content():
    model_response_iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    chunks = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Step 1. "},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Step 2."},
        },
    ]

    parsed_chunks = [model_response_iterator.chunk_parser(chunk=chunk) for chunk in chunks]
    reasoning_content = "".join(
        getattr(chunk.choices[0].delta, "reasoning_content", None) or "" for chunk in parsed_chunks
    )
    thinking_blocks = tuple(
        block for chunk in parsed_chunks for block in (getattr(chunk.choices[0].delta, "thinking_blocks", None) or [])
    )

    assert reasoning_content == "Step 1. Step 2."
    assert thinking_blocks == (
        {"type": "thinking", "thinking": "Step 1. ", "index": 0},
        {"type": "thinking", "thinking": "Step 2.", "index": 0},
    )


def test_streamed_thinking_blocks_accumulate_in_the_openai_sdk_and_replay_without_index():
    """`client.chat.completions.stream()` feeds every delta through the OpenAI SDK's `ChatCompletionStreamState`,
    which requires each dict inside a list to carry a list-position `index`. Unindexed `thinking_blocks` crashed it
    with `RuntimeError: Expected list delta entry to have an \`index\` key` on the second thinking chunk"""
    iterator: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_two_blocks",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 20, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Step 1. "}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Step 2."}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-a"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Paris"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "thinking_delta", "thinking": "Step 3."}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "signature_delta", "signature": "sig-b"}},
        {"type": "content_block_stop", "index": 2},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    )

    state: Final = ChatCompletionStreamState()
    for event in events:
        state.handle_chunk(ChatCompletionChunk.model_validate(iterator.chunk_parser(chunk=event).model_dump()))
    message: Final = state.get_final_completion().choices[0].message.model_dump()

    assert message["content"] == "Paris"
    assert message["thinking_blocks"] == [
        {"type": "thinking", "thinking": "Step 1. Step 2.", "signature": "sig-a", "index": 0},
        {"type": "thinking", "thinking": "Step 3.", "signature": "sig-b", "index": 1, "text_offset": len("Paris")},
    ]

    next_turn: Final = {
        "role": "assistant",
        "content": message["content"],
        "thinking_blocks": message["thinking_blocks"],
    }
    replayed: Final = anthropic_messages_pt(
        messages=[
            {"role": "user", "content": "Capital of France?"},
            next_turn,
            {"role": "user", "content": "And Spain?"},
        ],
        model="claude-haiku-4-5",
        llm_provider="anthropic",
    )

    assert replayed[1]["content"] == [
        {"type": "thinking", "thinking": "Step 1. Step 2.", "signature": "sig-a"},
        {"type": "text", "text": "Paris"},
        {"type": "thinking", "thinking": "Step 3.", "signature": "sig-b"},
    ]


def test_handle_json_mode_chunk_response_format_tool():
    model_response_iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=True)
    response_format_tool = ChatCompletionToolCallChunk(
        id="tool_123",
        type="function",
        function=ChatCompletionToolCallFunctionChunk(
            name=RESPONSE_FORMAT_TOOL_NAME,
            arguments='{"question": "What is the weather?", "answer": "It is sunny"}',
        ),
        index=0,
    )

    text, tool_use = model_response_iterator._handle_json_mode_chunk("", response_format_tool)
    print(f"\n\nresponse_format_tool text: {text}\n\n")
    print(f"\n\nresponse_format_tool tool_use: {tool_use}\n\n")

    assert text == '{"question": "What is the weather?", "answer": "It is sunny"}'
    assert tool_use is None


def test_handle_json_mode_chunk_regular_tool():
    model_response_iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=True)
    regular_tool = ChatCompletionToolCallChunk(
        id="tool_456",
        type="function",
        function=ChatCompletionToolCallFunctionChunk(name="get_weather", arguments='{"location": "San Francisco, CA"}'),
        index=0,
    )

    text, tool_use = model_response_iterator._handle_json_mode_chunk("", regular_tool)
    print(f"\n\nregular_tool text: {text}\n\n")
    print(f"\n\nregular_tool tool_use: {tool_use}\n\n")

    assert text == ""
    assert tool_use is not None
    assert tool_use["function"]["name"] == "get_weather"


def test_handle_json_mode_chunk_streaming_response_format_tool():
    model_response_iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=True)

    # First chunk: response_format tool with id and name, but no arguments
    first_chunk = ChatCompletionToolCallChunk(
        id="tool_123",
        type="function",
        function=ChatCompletionToolCallFunctionChunk(name=RESPONSE_FORMAT_TOOL_NAME, arguments=""),
        index=0,
    )

    # Second chunk: continuation with arguments delta (no id)
    second_chunk = ChatCompletionToolCallChunk(
        id=None,
        type="function",
        function=ChatCompletionToolCallFunctionChunk(name=None, arguments='{"question": "What is the weather?"'),
        index=0,
    )

    # Third chunk: more arguments delta (no id)
    third_chunk = ChatCompletionToolCallChunk(
        id=None,
        type="function",
        function=ChatCompletionToolCallFunctionChunk(name=None, arguments=', "answer": "It is sunny"}'),
        index=0,
    )

    # Process first chunk - should set tracking flag but not convert yet (no args)
    text1, tool_use1 = model_response_iterator._handle_json_mode_chunk("", first_chunk)
    print(f"\n\nfirst_chunk text: {text1}\n\n")
    print(f"\n\nfirst_chunk tool_use: {tool_use1}\n\n")

    # Process second chunk - should convert arguments to text
    text2, tool_use2 = model_response_iterator._handle_json_mode_chunk("", second_chunk)
    print(f"\n\nsecond_chunk text: {text2}\n\n")
    print(f"\n\nsecond_chunk tool_use: {tool_use2}\n\n")

    # Process third chunk - should convert arguments to text
    text3, tool_use3 = model_response_iterator._handle_json_mode_chunk("", third_chunk)
    print(f"\n\nthird_chunk text: {text3}\n\n")
    print(f"\n\nthird_chunk tool_use: {tool_use3}\n\n")

    # Verify response_format tool chunks are converted to content
    assert text1 == ""  # First chunk has no arguments
    assert tool_use1 is None  # Tool call suppressed

    assert text2 == '{"question": "What is the weather?"'  # Second chunk arguments
    assert tool_use2 is None  # Tool call suppressed

    assert text3 == ', "answer": "It is sunny"}'  # Third chunk arguments
    assert tool_use3 is None  # Tool call suppressed


def test_handle_json_mode_chunk_streaming_regular_tool():
    model_response_iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=True)

    # First chunk: regular tool with id and name, but no arguments
    first_chunk = ChatCompletionToolCallChunk(
        id="tool_456",
        type="function",
        function=ChatCompletionToolCallFunctionChunk(name="get_weather", arguments=""),
        index=0,
    )

    # Second chunk: continuation with arguments delta (no id)
    second_chunk = ChatCompletionToolCallChunk(
        id=None,
        type="function",
        function=ChatCompletionToolCallFunctionChunk(name=None, arguments='{"location": "San Francisco, CA"}'),
        index=0,
    )

    # Process first chunk - should pass through as regular tool
    text1, tool_use1 = model_response_iterator._handle_json_mode_chunk("", first_chunk)
    print(f"\n\nregular first_chunk text: {text1}\n\n")
    print(f"\n\nregular first_chunk tool_use: {tool_use1}\n\n")

    # Process second chunk - should pass through as regular tool
    text2, tool_use2 = model_response_iterator._handle_json_mode_chunk("", second_chunk)
    print(f"\n\nregular second_chunk text: {text2}\n\n")
    print(f"\n\nregular second_chunk tool_use: {tool_use2}\n\n")

    # Verify regular tool chunks are passed through unchanged
    assert text1 == ""  # Original text unchanged
    assert tool_use1 is not None  # Tool call preserved
    assert tool_use1["function"]["name"] == "get_weather"

    assert text2 == ""  # Original text unchanged
    assert tool_use2 is not None  # Tool call preserved
    assert tool_use2["function"]["arguments"] == '{"location": "San Francisco, CA"}'


def test_response_format_tool_finish_reason():
    model_response_iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=True)

    # First chunk: response_format tool
    response_format_tool = ChatCompletionToolCallChunk(
        id="tool_123",
        type="function",
        function=ChatCompletionToolCallFunctionChunk(name=RESPONSE_FORMAT_TOOL_NAME, arguments='{"answer": "test"}'),
        index=0,
    )

    # Process the tool call (should set converted_response_format_tool flag)
    text, tool_use = model_response_iterator._handle_json_mode_chunk("", response_format_tool)
    print(f"\n\nconverted_response_format_tool flag: {model_response_iterator.converted_response_format_tool}\n\n")

    # Simulate message_delta chunk with tool_use stop_reason
    message_delta_chunk = {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 10},
    }

    # Process the message_delta chunk
    model_response = model_response_iterator.chunk_parser(message_delta_chunk)
    print(f"\n\nfinish_reason: {model_response.choices[0].finish_reason}\n\n")

    # Verify that finish_reason is overridden to "stop" for response_format tools
    assert model_response_iterator.converted_response_format_tool is True
    assert model_response.choices[0].finish_reason == "stop"


def test_regular_tool_finish_reason():
    model_response_iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=True)

    # First chunk: regular tool (not response_format)
    regular_tool = ChatCompletionToolCallChunk(
        id="tool_456",
        type="function",
        function=ChatCompletionToolCallFunctionChunk(name="get_weather", arguments='{"location": "San Francisco, CA"}'),
        index=0,
    )

    # Process the tool call (should NOT set converted_response_format_tool flag)
    text, tool_use = model_response_iterator._handle_json_mode_chunk("", regular_tool)
    print(f"\n\nconverted_response_format_tool flag: {model_response_iterator.converted_response_format_tool}\n\n")

    # Simulate message_delta chunk with tool_use stop_reason
    message_delta_chunk = {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 10},
    }

    # Process the message_delta chunk
    model_response = model_response_iterator.chunk_parser(message_delta_chunk)
    print(f"\n\nfinish_reason: {model_response.choices[0].finish_reason}\n\n")

    # Verify that finish_reason remains "tool_calls" for regular tools
    assert model_response_iterator.converted_response_format_tool is False
    assert model_response.choices[0].finish_reason == "tool_calls"


def test_text_only_streaming_has_index_zero():
    """Test that text-only streaming responses have choice index=0"""
    chunks = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hello"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": " world"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 2},
        },
    ]

    iterator = ModelResponseIterator(None, sync_stream=True)

    # Check all chunks have choice index=0
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        if parsed.choices:
            assert parsed.choices[0].index == 0, f"Expected index=0, got {parsed.choices[0].index}"


def _anthropic_sse(*events: dict) -> bytes:
    return b"".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events)


@pytest.mark.respx(assert_all_called=True)
def test_streamed_completion_sets_assistant_role_on_exactly_one_chunk(respx_mock):
    stream_body: Final = _anthropic_sse(
        {
            "type": "message_start",
            "message": {
                "id": "msg_role_once",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5-20250929",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "I will call the tool."}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "toolu_role_once", "name": "call_me_please", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"a_number": "sixty-five thousand"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}},
        {"type": "message_stop"},
    )
    respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream_body)
    )

    response: Final = litellm.completion(
        model="anthropic/claude-sonnet-4-5-20250929",
        api_key="mock_api_key",
        messages=[{"role": "user", "content": "Call the tool and say what you are doing first."}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "call_me_please",
                    "parameters": {
                        "type": "object",
                        "properties": {"a_number": {"type": "string"}},
                        "required": ["a_number"],
                    },
                },
            }
        ],
        stream=True,
        client=HTTPHandler(),
    )
    roles: Final = tuple(chunk.choices[0].delta.role for chunk in response if chunk.choices)

    assert tuple(role for role in roles if role is not None) == ("assistant",)
    assert roles[0] == "assistant"


def test_streaming_citation_delta_is_provider_specific():
    citation = {
        "type": "char_location",
        "cited_text": "The grass is green.",
        "document_index": 0,
        "document_title": "My Document",
        "start_char_index": 0,
        "end_char_index": 19,
    }
    iterator = ModelResponseIterator(None, sync_stream=True)

    parsed = iterator.chunk_parser(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "citations_delta", "citation": citation},
        }
    )

    assert parsed.choices[0].delta.provider_specific_fields == {"citation": citation}


def test_message_delta_without_usage_returns_chunk_with_no_usage():
    iterator: Final = ModelResponseIterator(None, sync_stream=True)

    model_response: Final = iterator.chunk_parser(
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        }
    )

    assert model_response.choices[0].finish_reason == "stop"
    assert model_response.usage is None


async def _collect_anthropic_stream(sync_mode: bool, **kwargs: object) -> tuple[ModelResponseStream, ...]:
    if sync_mode:
        return tuple(litellm.completion(**kwargs))
    return tuple([chunk async for chunk in await litellm.acompletion(**kwargs)])


@pytest.mark.parametrize("sync_mode", [True, False])
@respx.mock
async def test_anthropic_stream_options_return_usage_after_the_finish_chunk(
    monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_stream_options",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [],
                "usage": {
                    "input_tokens": 3,
                    "output_tokens": 1,
                    "cache_read_input_tokens": 12,
                    "cache_creation_input_tokens": 4,
                },
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Blue sky."},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 2},
        },
        {"type": "message_stop"},
    )
    body: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    route: Final = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
    )
    chunks: Final = await _collect_anthropic_stream(
        sync_mode,
        model="anthropic/claude-sonnet-4-6",
        api_key="test-key",
        messages=[{"role": "user", "content": "Describe the weather"}],
        stream=True,
        stream_options={"include_usage": True},
    )
    finish_indices: Final = tuple(
        index for index, chunk in enumerate(chunks) if chunk.choices and chunk.choices[0].finish_reason is not None
    )
    finish_reasons: Final = tuple(
        chunk.choices[0].finish_reason
        for chunk in chunks
        if chunk.choices and chunk.choices[0].finish_reason is not None
    )
    usage_indices: Final = tuple(
        index for index, chunk in enumerate(chunks) if getattr(chunk, "usage", None) is not None
    )
    usage_chunk: Final = chunks[usage_indices[0]]

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "Blue sky."
    assert finish_reasons == ("stop",)
    assert finish_indices == (len(chunks) - 2,)
    assert usage_indices == (len(chunks) - 1,)
    assert usage_chunk.usage.prompt_tokens == 19
    assert usage_chunk.usage.completion_tokens == 2
    assert usage_chunk.usage.total_tokens == 21
    assert usage_chunk.usage.cache_read_input_tokens == 12
    assert usage_chunk.usage.cache_creation_input_tokens == 4
    assert json.loads(route.calls[0].request.content)["stream"] is True


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    "non_object_frame",
    [
        "data: 5\n\n",
        "event: ping\ndata: null\n\n",
        "data: [1]\n\n",
        "data: " + '{"a": ' * 100_000 + "1" + "}" * 100_000 + "\n\n",
        'event: ping\ndata: {"type": "ping", "n": ' + "9" * 5000 + "}\n\n",
        "data: " + "9" * 5000 + "\n\n",
    ],
    ids=["number", "null", "array", "deep-object", "huge-number-in-object", "huge-number"],
)
@pytest.mark.parametrize("split_block_start", [False, True], ids=["whole-frames", "after-a-split-frame"])
async def test_anthropic_chat_stream_skips_a_data_line_it_cannot_read_as_an_object(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    sync_mode: bool,
    non_object_frame: str,
    split_block_start: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_non_object",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [],
                "usage": {"input_tokens": 3, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Blue sky."}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 2},
        },
        {"type": "message_stop"},
    )
    frames: Final = tuple(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    block_start: Final = (
        'event: content_block_start\ndata: {"type": "content_block_start", "index": 0,\n'
        'data: "content_block": {"type": "text", "text": ""}}\n\n'
        if split_block_start
        else frames[1]
    )
    respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            text="".join((frames[0], block_start, non_object_frame, *frames[2:])),
            headers={"content-type": "text/event-stream"},
        )
    )

    chunks: Final = await _collect_anthropic_stream(
        sync_mode,
        model="anthropic/claude-sonnet-5-5",
        api_key="test-key",
        messages=[{"role": "user", "content": "Describe the weather"}],
        stream=True,
    )

    assert _streamed_text(list(chunks)) == "Blue sky."
    assert chunks[-1].choices[0].finish_reason == "stop"


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("text_block_start", [{"type": "text"}, {"type": "text", "text": None}])
async def test_anthropic_chat_stream_delivers_text_when_the_text_block_start_has_no_text(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    sync_mode: bool,
    text_block_start: dict[str, str | None],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_no_block_text",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [],
                "usage": {"input_tokens": 3, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": text_block_start},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Blue sky."}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 2},
        },
        {"type": "message_stop"},
    )
    respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            text="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events),
            headers={"content-type": "text/event-stream"},
        )
    )

    chunks: Final = await _collect_anthropic_stream(
        sync_mode,
        model="anthropic/claude-sonnet-4-6",
        api_key="test-key",
        messages=[{"role": "user", "content": "Describe the weather"}],
        stream=True,
    )

    assert _streamed_text(list(chunks)) == "Blue sky."
    assert chunks[-1].choices[0].finish_reason == "stop"


_SNOOZE_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "snooze",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


def _stream_one_anthropic_tool_use(content_block: dict[str, object]) -> tuple[ChatCompletionDeltaToolCall, ...]:
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_snooze",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [],
                "usage": {"input_tokens": 12, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": content_block},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": ""}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    )
    body: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    with respx.mock:
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        )
        chunks: Final = tuple(
            litellm.completion(
                model="anthropic/claude-sonnet-4-6",
                api_key="test-key",
                messages=[{"role": "user", "content": "Hit the snooze button."}],
                tools=[_SNOOZE_TOOL],
                stream=True,
            )
        )
    return tuple(
        chunk.choices[0].delta.tool_calls[0] for chunk in chunks if chunk.choices and chunk.choices[0].delta.tool_calls
    )


def test_anthropic_stream_no_argument_tool_call_streams_an_empty_json_object():
    tool_calls: Final = _stream_one_anthropic_tool_use(
        {"type": "tool_use", "id": "toolu_snooze", "name": "snooze", "input": {}}
    )

    assert tuple(tool_call.id for tool_call in tool_calls if tool_call.id is not None) == ("toolu_snooze",)
    assert tool_calls[0].function.name == "snooze"
    assert json.loads("".join(tool_call.function.arguments or "" for tool_call in tool_calls)) == {}


def test_anthropic_stream_tool_call_keeps_the_programmatic_caller():
    caller: Final = {"type": "code_execution_20250825", "tool_id": "srvtoolu_snooze"}

    tool_calls: Final = _stream_one_anthropic_tool_use(
        {"type": "tool_use", "id": "toolu_snooze", "name": "snooze", "input": {}, "caller": caller}
    )

    assert tool_calls[0].id == "toolu_snooze"
    assert tool_calls[0].model_dump()["caller"] == caller


def test_streaming_thinking_deltas_count_reasoning_tokens_in_usage():
    """Anthropic streaming usage should account for emitted thinking deltas."""
    chunks = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "thinking_delta",
                "thinking": "First I need to count the favorable outcomes. ",
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "thinking_delta",
                "thinking": "Then I compare that count with all possible outcomes.",
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "sig_123"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "The probability is 3/8."},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 50},
        },
    ]

    iterator = ModelResponseIterator(None, sync_stream=True)
    final_usage = None
    reasoning_deltas = []

    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        reasoning_content = getattr(parsed.choices[0].delta, "reasoning_content", None)
        if reasoning_content:
            reasoning_deltas.append(reasoning_content)
        if parsed.usage is not None:
            final_usage = parsed.usage

    assert reasoning_deltas == [
        "First I need to count the favorable outcomes. ",
        "Then I compare that count with all possible outcomes.",
    ]
    assert final_usage is not None
    completion_tokens_details = final_usage.completion_tokens_details
    assert completion_tokens_details is not None
    assert completion_tokens_details.reasoning_tokens > 0
    assert completion_tokens_details.text_tokens == (
        final_usage.completion_tokens - completion_tokens_details.reasoning_tokens
    )


def test_anthropic_completion_streaming_usage_matches_non_streaming_with_thinking():
    """The completion API should preserve Anthropic thinking usage in streaming mode."""
    thinking_parts = [
        "First I need to count the favorable outcomes. ",
        "Then I compare that count with all possible outcomes.",
    ]
    thinking_text = "".join(thinking_parts)
    answer_text = "The probability is 3/8."
    requests_seen = []

    class MockAnthropicHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # type: ignore[no-untyped-def]
            return

        def do_POST(self):  # type: ignore[no-untyped-def]
            content_length = int(self.headers.get("content-length", "0"))
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            requests_seen.append(
                {
                    "path": self.path,
                    "model": payload.get("model"),
                    "stream": payload.get("stream", False),
                    "thinking": payload.get("thinking"),
                }
            )

            if payload.get("stream"):
                events = [
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_mock",
                            "type": "message",
                            "role": "assistant",
                            "model": payload.get("model"),
                            "content": [],
                            "usage": {"input_tokens": 10, "output_tokens": 1},
                        },
                    },
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "thinking", "thinking": ""},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": thinking_parts[0],
                        },
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": thinking_parts[1],
                        },
                    },
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {
                            "type": "signature_delta",
                            "signature": "sig_mock",
                        },
                    },
                    {"type": "content_block_stop", "index": 0},
                    {
                        "type": "content_block_start",
                        "index": 1,
                        "content_block": {"type": "text", "text": ""},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {"type": "text_delta", "text": answer_text},
                    },
                    {"type": "content_block_stop", "index": 1},
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                        "usage": {"output_tokens": 50},
                    },
                    {"type": "message_stop"},
                ]
                self._write_response(
                    content_type="text/event-stream",
                    body="".join(f"data: {json.dumps(event)}\n\n" for event in events).encode("utf-8"),
                )
                return

            self._write_response(
                content_type="application/json",
                body=json.dumps(
                    {
                        "id": "msg_mock",
                        "type": "message",
                        "role": "assistant",
                        "model": payload.get("model"),
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": thinking_text,
                                "signature": "sig_mock",
                            },
                            {"type": "text", "text": answer_text},
                        ],
                        "stop_reason": "end_turn",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 50},
                    }
                ).encode("utf-8"),
            )

        def _write_response(self, content_type: str, body: bytes) -> None:
            self.send_response(200)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockAnthropicHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        request_kwargs = {
            "model": "anthropic/claude-sonnet-4-6",
            "api_base": f"http://127.0.0.1:{server.server_port}",
            "api_key": "test",
            "messages": [
                {
                    "role": "user",
                    "content": "Solve a probability problem and show thinking.",
                }
            ],
            "thinking": {"type": "adaptive"},
            "max_tokens": 128,
        }

        non_stream_response = litellm.completion(**request_kwargs, stream=False)
        non_stream_details = non_stream_response.usage.completion_tokens_details
        assert non_stream_details is not None
        assert non_stream_details.reasoning_tokens > 0

        reasoning_chunks = []
        content_chunks = []
        stream_usage = None
        for chunk in litellm.completion(
            **request_kwargs,
            stream=True,
            stream_options={"include_usage": True},
        ):
            chunk_dict = chunk.model_dump(exclude_none=True)
            choices = chunk_dict.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning_chunks.append(delta["reasoning_content"])
                if delta.get("content"):
                    content_chunks.append(delta["content"])
            if chunk_dict.get("usage"):
                stream_usage = chunk_dict["usage"]

        assert reasoning_chunks == thinking_parts
        assert content_chunks == [answer_text]
        assert stream_usage is not None
        stream_completion_details = stream_usage["completion_tokens_details"]
        assert stream_completion_details["reasoning_tokens"] == non_stream_details.reasoning_tokens
        assert stream_completion_details["text_tokens"] == (
            stream_usage["completion_tokens"] - stream_completion_details["reasoning_tokens"]
        )
        assert requests_seen == [
            {
                "path": "/v1/messages",
                "model": "claude-sonnet-4-6",
                "stream": False,
                "thinking": {"type": "adaptive"},
            },
            {
                "path": "/v1/messages",
                "model": "claude-sonnet-4-6",
                "stream": True,
                "thinking": {"type": "adaptive"},
            },
        ]
    finally:
        server.shutdown()


def test_text_and_tool_streaming_has_index_zero():
    """Test that mixed text and tool streaming responses have choice index=0"""
    chunks = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        # Reasoning content at index 0
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "I need to search..."},
        },
        {"type": "content_block_stop", "index": 0},
        # Regular content at index 1
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "Let me help you"},
        },
        {"type": "content_block_stop", "index": 1},
        # Tool call at index 2
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {
                "type": "tool_use",
                "id": "tool_123",
                "name": "search",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "input_json_delta", "partial_json": '{"query"'},
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "input_json_delta", "partial_json": ': "test"}'},
        },
        {"type": "content_block_stop", "index": 2},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 10},
        },
    ]

    iterator = ModelResponseIterator(None, sync_stream=True)

    # Check all chunks have choice index=0 despite different Anthropic indices
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        if parsed.choices:
            assert parsed.choices[0].index == 0, (
                f"Expected index=0 for chunk type {chunk.get('type')}, got {parsed.choices[0].index}"
            )


def test_multiple_tools_streaming_has_index_zero():
    """Test that multiple tool calls all have choice index=0"""
    chunks = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        # First tool at index 0
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "tool_1",
                "name": "search",
                "input": {},
            },
        },
        {"type": "content_block_stop", "index": 0},
        # Second tool at index 1
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "tool_2",
                "name": "get",
                "input": {},
            },
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 5},
        },
    ]

    iterator = ModelResponseIterator(None, sync_stream=True)

    # All tool chunks should have choice index=0
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        if parsed.choices:
            assert parsed.choices[0].index == 0, f"Expected index=0, got {parsed.choices[0].index}"


def test_streamed_tool_search_tool_result_is_kept_in_tool_results():
    search_result: Final = {
        "type": "tool_search_tool_result",
        "tool_use_id": "srvtoolu_01Search",
        "content": {
            "type": "tool_search_tool_search_result",
            "tool_references": [{"type": "tool_reference", "tool_name": "get_weather"}],
        },
    }
    iterator: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    parsed: Final = iterator.chunk_parser(
        chunk={"type": "content_block_start", "index": 1, "content_block": search_result}
    )

    assert parsed.choices[0].delta.provider_specific_fields == {"tool_results": [search_result]}


def test_streaming_chunks_have_stable_ids():
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=False, json_mode=False)
    first_chunk = {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Hello"},
    }
    second_chunk = {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " world"},
    }

    response_one = iterator.chunk_parser(chunk=first_chunk)
    response_two = iterator.chunk_parser(chunk=second_chunk)

    assert response_one.id == response_two.id == iterator.response_id


def test_partial_json_chunk_accumulation():
    """
    Test that partial JSON chunks are accumulated correctly.

    This tests the fix for https://github.com/BerriAI/litellm/issues/17473
    where network fragmentation can cause SSE data to arrive in partial chunks.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    partial_chunk_1 = '{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel'
    partial_chunk_2 = 'lo"}}'

    # First partial chunk should return None (still accumulating)
    result1 = iterator._parse_sse_data(f"data:{partial_chunk_1}")
    assert result1 is None, "First partial chunk should return None while accumulating"
    assert iterator.chunk_type == "accumulated_json", "Should switch to accumulated_json mode"
    assert iterator.accumulated_json == partial_chunk_1, "Should have accumulated first part"

    # Second partial chunk should complete the JSON and return a parsed result
    result2 = iterator._parse_sse_data(f"data:{partial_chunk_2}")
    assert result2 is not None, "Second chunk should return parsed result"
    assert iterator.accumulated_json == "", "Buffer should be cleared after successful parse"
    assert result2.choices[0].delta.content == "Hello", f"Expected 'Hello', got '{result2.choices[0].delta.content}'"


def test_complete_json_chunk_no_accumulation():
    """
    Test that complete JSON chunks are parsed immediately without accumulation.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    complete_chunk = '{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}'

    result = iterator._parse_sse_data(f"data:{complete_chunk}")
    assert result is not None, "Complete chunk should return parsed result immediately"
    assert iterator.chunk_type == "valid_json", "Should remain in valid_json mode"
    assert iterator.accumulated_json == "", "Buffer should remain empty"
    assert result.choices[0].delta.content == "Hello", f"Expected 'Hello', got '{result.choices[0].delta.content}'"


def test_multiple_partial_chunks_accumulation():
    """
    Test that multiple partial chunks can be accumulated across several iterations.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    # Split a JSON chunk into three parts
    part1 = '{"type":"content_block_del'
    part2 = 'ta","index":0,"delta":{"type":"text_del'
    part3 = 'ta","text":"Hello"}}'

    result1 = iterator._parse_sse_data(f"data:{part1}")
    assert result1 is None
    assert iterator.accumulated_json == part1

    result2 = iterator._parse_sse_data(f"data:{part2}")
    assert result2 is None
    assert iterator.accumulated_json == part1 + part2

    result3 = iterator._parse_sse_data(f"data:{part3}")
    assert result3 is not None
    assert iterator.accumulated_json == ""
    assert result3.choices[0].delta.content == "Hello"


def test_accumulated_json_partial_fragment_returns_none_without_parsing():
    """
    Regression test: before the shared JSONFragmentAccumulator, every partial
    fragment triggered a `json.loads` attempt over the whole growing buffer,
    unlike Vertex which already deferred parsing until the buffer could close.
    A fragment that can't close a JSON value must not trigger a decode attempt.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    iterator.chunk_type = "accumulated_json"

    with patch.object(json.JSONDecoder, "raw_decode", autospec=True, side_effect=json.JSONDecoder.raw_decode) as spy:
        result = iterator._handle_accumulated_json_chunk('{"type":"content_block_delta","index":0,"delta":')
        assert result is None
        assert spy.call_count == 0, "incomplete buffer should not be parsed"


def test_accumulated_json_does_not_reparse_every_fragment():
    """
    Regression test for the O(n^2) json.loads-per-fragment anti-pattern: a
    payload split across many fragments must be parsed ~once, not once per
    fragment.
    """
    text = "x" * 200_000
    blob = json.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}})
    fragments = [blob[i : i + 4096] for i in range(0, len(blob), 4096)]
    assert len(fragments) > 10, "need a multi-fragment payload to exercise the bug"

    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    iterator.chunk_type = "accumulated_json"

    parsed = None
    with patch.object(json.JSONDecoder, "raw_decode", autospec=True, side_effect=json.JSONDecoder.raw_decode) as spy:
        for fragment in fragments:
            out = iterator._handle_accumulated_json_chunk(fragment)
            if out is not None:
                parsed = out
        parse_calls = spy.call_count

    assert parsed is not None, "the reassembled chunk must still parse"
    assert parsed.choices[0].delta.content == text
    assert parse_calls <= 2, (
        f"raw_decode was called {parse_calls} times for {len(fragments)} fragments; "
        "the O(n^2) per-fragment re-parse has regressed"
    )


def test_accumulated_json_concatenated_envelopes_do_not_wedge():
    """
    Regression test: Anthropic's single `json.loads(self.accumulated_json)`
    call raised "Extra data" on two concatenated envelopes and, since the
    buffer was never reset on that failure, returned None forever while
    growing without bound. The shared accumulator peels one value at a time
    and keeps the remainder, so both values surface across two calls.
    """
    obj = '{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"a"}}'
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    iterator.chunk_type = "accumulated_json"

    first = iterator._handle_accumulated_json_chunk(obj + obj)
    assert first is not None
    assert first.choices[0].delta.content == "a"

    second = iterator._handle_accumulated_json_chunk("")
    assert second is not None
    assert second.choices[0].delta.content == "a"

    assert iterator.accumulated_json == ""


def test_accumulated_json_heuristic_passes_but_value_still_incomplete():
    """
    A buffer whose newest fragment ends in '}' can still be genuinely
    incomplete (an inner object closed, the outer one didn't). The
    heuristic must let the parse attempt through, and pop_next_value
    finding nothing must propagate as None rather than raising.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    iterator.chunk_type = "accumulated_json"

    result = iterator._handle_accumulated_json_chunk('{"type": {"nested": 1}')
    assert result is None


def test_accumulated_json_setter_and_sync_end_of_stream_drain():
    """
    The accumulated_json setter and __next__'s StopIteration drain branch:
    a buffered partial JSON must still parse and return when the
    underlying stream ends, instead of being silently dropped.
    """
    obj = '{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"a"}}'
    iterator = ModelResponseIterator(streaming_response=iter([]), sync_stream=True, json_mode=False)
    iterator.chunk_type = "accumulated_json"
    iterator.accumulated_json = obj  # exercises the setter

    result = iterator.__next__()
    assert result is not None
    assert result.choices[0].delta.content == "a"


def test_accumulated_json_async_end_of_stream_drain():
    """Async twin of the sync end-of-stream drain test: __anext__'s
    StopAsyncIteration branch must also parse a buffered value."""
    import asyncio

    obj = '{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"a"}}'
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=False, json_mode=False)
    iterator.chunk_type = "accumulated_json"
    iterator.accumulated_json = obj
    mock_async_iterator = MagicMock()
    mock_async_iterator.__anext__ = AsyncMock(side_effect=StopAsyncIteration)
    iterator.async_response_iterator = mock_async_iterator

    result = asyncio.run(iterator.__anext__())
    assert result is not None
    assert result.choices[0].delta.content == "a"


def test_web_search_tool_result_no_extra_tool_calls():
    """
    Test that web_search_tool_result blocks don't emit tool call chunks.

    This tests the fix for https://github.com/BerriAI/litellm/issues/17254
    where streaming with Anthropic web search was adding trailing {} to tool call arguments.

    The issue was that web_search_tool_result blocks have input_json_delta events with {}
    that were incorrectly being converted to tool calls.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    # Simulate the streaming sequence:
    # 1. server_tool_use block starts (web_search)
    # 2. input_json_delta with the query
    # 3. content_block_stop
    # 4. web_search_tool_result block starts
    # 5. input_json_delta with {} (this should NOT emit a tool call)
    # 6. content_block_stop

    chunks = [
        # 1. server_tool_use block starts
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC123",
                "name": "web_search",
            },
        },
        # 2. input_json_delta with the query
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"query": "test"}'},
        },
        # 3. content_block_stop for server_tool_use
        {"type": "content_block_stop", "index": 0},
        # 4. web_search_tool_result block starts
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_01ABC123",
                "content": [],
            },
        },
        # 5. input_json_delta with {} - this should NOT emit a tool call
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": "{}"},
        },
        # 6. content_block_stop for web_search_tool_result
        {"type": "content_block_stop", "index": 1},
        # 7. Another web_search_tool_result with {} - also should NOT emit
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_01ABC123",
                "content": [],
            },
        },
        {
            "type": "content_block_delta",
            "index": 2,
            "delta": {"type": "input_json_delta", "partial_json": "{}"},
        },
        {"type": "content_block_stop", "index": 2},
    ]

    tool_calls_emitted = []
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        if parsed.choices and parsed.choices[0].delta.tool_calls:
            for tc in parsed.choices[0].delta.tool_calls:
                tool_calls_emitted.append(tc)

    assert tool_calls_emitted == []


def _server_tool_input_delta(fragment: str) -> dict[str, object]:
    return {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": fragment}}


def _server_search_then_answer(*partial_json: str) -> tuple[dict[str, object], ...]:
    return (
        {
            "type": "message_start",
            "message": {"id": "msg_01", "model": "claude-opus-5-5", "usage": {"input_tokens": 9}},
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "server_tool_use", "id": "srvtoolu_01Web", "name": "web_search", "input": {}},
        },
        *(_server_tool_input_delta(fragment) for fragment in partial_json),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_01Web", "content": []},
        },
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "Paris is in France."}},
        {"type": "content_block_stop", "index": 2},
    )


_SERVER_SEARCH_THEN_ANSWER: Final = _server_search_then_answer('{"query": "Paris"}')
_CLIENT_TOOL_CALL: Final[tuple[dict[str, object], ...]] = (
    {
        "type": "content_block_start",
        "index": 3,
        "content_block": {"type": "tool_use", "id": "toolu_01Weather", "name": "get_weather", "input": {}},
    },
    {
        "type": "content_block_delta",
        "index": 3,
        "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'},
    },
    {"type": "content_block_stop", "index": 3},
)


def _message_delta(stop_reason: str) -> dict[str, object]:
    return {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 20}}


_PARIS_SEARCH: Final = ("srvtoolu_01Web", "web_search", '{"query": "Paris"}')


@pytest.mark.parametrize(
    ("events", "expected_tool_calls", "expected_finish_reason", "expected_server_tool_call"),
    [
        pytest.param(
            (*_SERVER_SEARCH_THEN_ANSWER, _message_delta("end_turn")), [], "stop", _PARIS_SEARCH, id="server_tool_only"
        ),
        pytest.param(
            (*_SERVER_SEARCH_THEN_ANSWER, *_CLIENT_TOOL_CALL, _message_delta("tool_use")),
            [("toolu_01Weather", "get_weather", '{"city": "Paris"}')],
            "tool_calls",
            _PARIS_SEARCH,
            id="server_tool_then_client_tool",
        ),
        pytest.param(
            (*_server_search_then_answer('{"que', 'ry": "Pa', 'ris"}'), _message_delta("end_turn")),
            [],
            "stop",
            _PARIS_SEARCH,
            id="server_tool_input_split_across_deltas",
        ),
        pytest.param(
            (*_server_search_then_answer(), _message_delta("end_turn")),
            [],
            "stop",
            ("srvtoolu_01Web", "web_search", "{}"),
            id="server_tool_with_empty_input",
        ),
    ],
)
def test_streamed_server_tool_use_is_not_returned_as_a_client_tool_call(
    events: tuple[dict[str, object], ...],
    expected_tool_calls: list[tuple[str, str, str]],
    expected_finish_reason: str,
    expected_server_tool_call: tuple[str, str, str],
):
    choice: Final = _assemble_stream(events).choices[0]
    assert isinstance(choice, Choices)

    assert (choice.message.tool_calls is None) == (not expected_tool_calls)
    assert [
        (call.id, call.function.name, call.function.arguments)
        for call in choice.message.tool_calls or ()
        if isinstance(call, ChatCompletionMessageToolCall)
    ] == expected_tool_calls
    assert choice.finish_reason == expected_finish_reason
    assert choice.message.content == "Paris is in France."
    assert [
        (call["id"], call["function"].get("name"), call["function"].get("arguments"))
        for call in anthropic_server_tool_call_params(choice.message)
    ] == [expected_server_tool_call]
    web_search_results: Final = message_field(choice.message.provider_specific_fields, "web_search_results")
    assert [message_field(result, "tool_use_id") for result in parts_of(web_search_results)] == ["srvtoolu_01Web"]


def test_current_content_block_type_tracking():
    """
    Test that current_content_block_type is properly tracked and reset.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    # Initially should be None
    assert iterator.current_content_block_type is None

    # After server_tool_use block start
    chunk1 = {
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "server_tool_use",
            "id": "srvtoolu_01ABC",
            "name": "web_search",
        },
    }
    iterator.chunk_parser(chunk1)
    assert iterator.current_content_block_type == "server_tool_use"

    # After content_block_stop
    chunk2 = {"type": "content_block_stop", "index": 0}
    iterator.chunk_parser(chunk2)
    assert iterator.current_content_block_type is None

    # After web_search_tool_result block start
    chunk3 = {
        "type": "content_block_start",
        "index": 1,
        "content_block": {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_01ABC",
            "content": [],
        },
    }
    iterator.chunk_parser(chunk3)
    assert iterator.current_content_block_type == "web_search_tool_result"

    # After content_block_stop
    chunk4 = {"type": "content_block_stop", "index": 1}
    iterator.chunk_parser(chunk4)
    assert iterator.current_content_block_type is None


def test_web_search_calls_are_cumulative_through_incomplete_search():
    iterator = ModelResponseIterator(None, sync_stream=True)
    first_start = iterator.chunk_parser(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_A",
                "name": "web_search",
                "input": {"query": "a"},
            },
        }
    )
    first_result = iterator.chunk_parser(
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_A",
                "content": [],
            },
        }
    )
    second_start = iterator.chunk_parser(
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_B",
                "name": "web_search",
                "input": {"query": "b"},
            },
        }
    )

    assert list(first_start.choices[0].delta.provider_specific_fields["web_search_calls"]) == ["srvtoolu_A"]
    assert (
        first_result.choices[0].delta.provider_specific_fields["web_search_calls"]["srvtoolu_A"].status == "completed"
    )
    calls = second_start.choices[0].delta.provider_specific_fields["web_search_calls"]
    assert list(calls) == ["srvtoolu_A", "srvtoolu_B"]
    assert calls["srvtoolu_A"].status == "completed"
    assert calls["srvtoolu_B"].status == "in_progress"


def test_web_search_tool_result_captured_in_provider_specific_fields():
    """
    Test that web_search_tool_result content is captured in provider_specific_fields.

    This tests the fix for https://github.com/BerriAI/litellm/issues/17737
    where streaming with Anthropic web search wasn't capturing web_search_tool_result
    blocks, causing multi-turn conversations to fail.

    The web_search_tool_result content comes ALL AT ONCE in content_block_start,
    not in deltas, so we need to capture it there.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    # Simulate the streaming sequence with web_search_tool_result
    chunks = [
        # 1. message_start
        {
            "type": "message_start",
            "message": {
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        # 2. server_tool_use block starts (web_search)
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC123",
                "name": "web_search",
            },
        },
        # 3. input_json_delta with the query
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "input_json_delta",
                "partial_json": '{"query": "otter facts"}',
            },
        },
        # 4. content_block_stop for server_tool_use
        {"type": "content_block_stop", "index": 0},
        # 5. web_search_tool_result block starts - THIS IS WHERE THE RESULTS ARE
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_01ABC123",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example.com/otters",
                        "title": "Fun Otter Facts",
                        "encrypted_content": "abc123encrypted",
                    },
                    {
                        "type": "web_search_result",
                        "url": "https://example.com/otters2",
                        "title": "More Otter Facts",
                        "encrypted_content": "def456encrypted",
                    },
                ],
            },
        },
        # 6. content_block_stop for web_search_tool_result
        {"type": "content_block_stop", "index": 1},
    ]

    web_search_results = None
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        if (
            parsed.choices
            and parsed.choices[0].delta.provider_specific_fields
            and "web_search_results" in parsed.choices[0].delta.provider_specific_fields
        ):
            web_search_results = parsed.choices[0].delta.provider_specific_fields["web_search_results"]

    # Verify web_search_results was captured
    assert web_search_results is not None, "web_search_results should be captured"
    assert len(web_search_results) == 1, "Should have 1 web_search_tool_result block"
    assert web_search_results[0]["type"] == "web_search_tool_result", "Block type should be web_search_tool_result"
    assert web_search_results[0]["tool_use_id"] == "srvtoolu_01ABC123", "tool_use_id should match"
    assert len(web_search_results[0]["content"]) == 2, "Should have 2 search results"
    assert web_search_results[0]["content"][0]["title"] == "Fun Otter Facts", "First result title should match"


def test_web_fetch_tool_result_captured_in_provider_specific_fields():
    """
    Test that web_fetch_tool_result content is captured in provider_specific_fields.

    This tests the fix for https://github.com/BerriAI/litellm/issues/18137
    where streaming with Anthropic web fetch wasn't capturing web_fetch_tool_result
    blocks, causing multi-turn conversations to fail.

    The web_fetch_tool_result content comes ALL AT ONCE in content_block_start,
    not in deltas, so we need to capture it there.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    # Simulate the streaming sequence with web_fetch_tool_result
    chunks = [
        # 1. message_start
        {
            "type": "message_start",
            "message": {
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        # 2. server_tool_use block starts (web_fetch)
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC123",
                "name": "web_fetch",
            },
        },
        # 3. input_json_delta with the url
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "input_json_delta",
                "partial_json": '{"url": "https://example.com"}',
            },
        },
        # 4. content_block_stop for server_tool_use
        {"type": "content_block_stop", "index": 0},
        # 5. web_fetch_tool_result block starts - THIS IS WHERE THE RESULTS ARE
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "web_fetch_tool_result",
                "tool_use_id": "srvtoolu_01ABC123",
                "content": {
                    "type": "web_fetch_result",
                    "url": "https://example.com",
                    "retrieved_at": "2025-12-16T19:28:29.758000+00:00",
                    "content": {
                        "type": "document",
                        "source": {
                            "type": "text",
                            "media_type": "text/plain",
                            "data": "Hello World",
                        },
                        "title": "Example Page",
                    },
                },
            },
        },
        # 6. content_block_stop for web_fetch_tool_result
        {"type": "content_block_stop", "index": 1},
    ]

    web_search_results = None
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        if (
            parsed.choices
            and parsed.choices[0].delta.provider_specific_fields
            and "web_search_results" in parsed.choices[0].delta.provider_specific_fields
        ):
            web_search_results = parsed.choices[0].delta.provider_specific_fields["web_search_results"]

    # Verify web_fetch_tool_result was captured (stored in web_search_results list)
    assert web_search_results is not None, "web_search_results should be captured"
    assert len(web_search_results) == 1, "Should have 1 web_fetch_tool_result block"
    assert web_search_results[0]["type"] == "web_fetch_tool_result", "Block type should be web_fetch_tool_result"
    assert web_search_results[0]["tool_use_id"] == "srvtoolu_01ABC123", "tool_use_id should match"
    assert web_search_results[0]["content"]["url"] == "https://example.com", "URL should match"
    assert web_search_results[0]["content"]["content"]["title"] == "Example Page", "Title should match"


def test_web_fetch_tool_result_no_extra_tool_calls():
    """
    Test that web_fetch_tool_result blocks don't emit tool call chunks.

    This tests the fix for https://github.com/BerriAI/litellm/issues/18137
    where streaming with Anthropic web fetch was causing issues with tool call arguments.

    The issue was that web_fetch_tool_result blocks have input_json_delta events with {}
    that were incorrectly being converted to tool calls.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    # to verify it doesn't emit tool calls
    chunks = [
        # 1. web_fetch_tool_result block starts
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "web_fetch_tool_result",
                "tool_use_id": "srvtoolu_01ABC123",
                "content": {
                    "type": "web_fetch_result",
                    "url": "https://example.com",
                    "retrieved_at": "2025-12-16T19:28:29.758000+00:00",
                    "content": {
                        "type": "document",
                        "source": {
                            "type": "text",
                            "media_type": "text/plain",
                            "data": "Hello World",
                        },
                        "title": "Example Page",
                    },
                },
            },
        },
        # 2. input_json_delta with {} - this should NOT emit a tool call
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": "{}"},
        },
        # 3. content_block_stop for web_fetch_tool_result
        {"type": "content_block_stop", "index": 1},
    ]

    tool_call_count = 0
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        if parsed.choices and parsed.choices[0].delta.tool_calls:
            tool_call_count += 1

    # Should have 0 tool calls - web_fetch_tool_result should not emit tool calls
    assert tool_call_count == 0, (
        f"Expected 0 tool calls, got {tool_call_count}. web_fetch_tool_result should not emit tool calls"
    )


def test_container_in_provider_specific_fields_streaming():
    """
    Test that container is captured in provider_specific_fields for streaming responses.

    When container with skills is used, the container field should be present in
    the provider_specific_fields of the message_delta chunk.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    # Simulate streaming chunks
    chunks = [
        # 1. message_start
        {
            "type": "message_start",
            "message": {
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 98976, "output_tokens": 1},
            },
        },
        # 2. content_block_start for text
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "text",
                "text": "",
            },
        },
        # 3. content_block_delta with text
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hello, this is a response"},
        },
        # 4. content_block_stop for text
        {"type": "content_block_stop", "index": 0},
        # 5. message_delta with container - THIS IS WHAT WE'RE TESTING
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "container": {
                    "id": "container_011CW9hA9zpZ8xD3bjjShy4p",
                    "expires_at": "2025-12-16T04:57:16.913181Z",
                    "skills": [
                        {
                            "type": "anthropic",
                            "skill_id": "pptx",
                            "version": "20251013",
                        }
                    ],
                },
            },
            "usage": {
                "input_tokens": 98976,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 931,
                "server_tool_use": {"web_search_requests": 0},
            },
        },
    ]

    container_field = None
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        if (
            parsed.choices
            and parsed.choices[0].delta.provider_specific_fields
            and "container" in parsed.choices[0].delta.provider_specific_fields
        ):
            container_field = parsed.choices[0].delta.provider_specific_fields["container"]

    # Verify container was captured
    assert container_field is not None, "container should be captured in provider_specific_fields"
    assert container_field["id"] == "container_011CW9hA9zpZ8xD3bjjShy4p", "container id should match"
    assert container_field["expires_at"] == "2025-12-16T04:57:16.913181Z", "expires_at should match"
    assert len(container_field["skills"]) == 1, "Should have 1 skill"
    assert container_field["skills"][0]["skill_id"] == "pptx", "skill_id should be pptx"
    assert container_field["skills"][0]["version"] == "20251013", "version should match"


def test_container_in_provider_specific_fields_non_streaming():
    """
    Test that container is captured in provider_specific_fields for non-streaming responses.

    When container with skills is used in non-streaming, the container field should be
    present in the provider_specific_fields of the response.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=False, json_mode=False)

    # Simulate a message_delta chunk with container (as it would appear in non-streaming)
    message_delta_chunk = {
        "type": "message_delta",
        "delta": {
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "container": {
                "id": "container_abc123xyz",
                "expires_at": "2025-12-20T10:30:00.000000Z",
                "skills": [
                    {
                        "type": "anthropic",
                        "skill_id": "code_execution",
                        "version": "latest",
                    },
                    {
                        "type": "anthropic",
                        "skill_id": "pptx",
                        "version": "20251013",
                    },
                ],
            },
        },
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 200,
        },
    }

    model_response = iterator.chunk_parser(message_delta_chunk)

    # Verify container is in provider_specific_fields
    assert model_response.choices[0].delta.provider_specific_fields is not None
    assert "container" in model_response.choices[0].delta.provider_specific_fields
    container_field = model_response.choices[0].delta.provider_specific_fields["container"]

    assert container_field["id"] == "container_abc123xyz", "container id should match"
    assert container_field["expires_at"] == "2025-12-20T10:30:00.000000Z", "expires_at should match"
    assert len(container_field["skills"]) == 2, "Should have 2 skills"
    assert container_field["skills"][0]["skill_id"] == "code_execution", "First skill_id should be code_execution"
    assert container_field["skills"][1]["skill_id"] == "pptx", "Second skill_id should be pptx"


def test_container_absent_when_not_provided():
    """
    Test that container is not added to provider_specific_fields when not provided.

    This ensures we don't add empty or None container fields.
    """
    iterator = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=False, json_mode=False)

    # message_delta without container
    message_delta_chunk = {
        "type": "message_delta",
        "delta": {
            "stop_reason": "end_turn",
            "stop_sequence": None,
        },
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 200,
        },
    }

    model_response = iterator.chunk_parser(message_delta_chunk)

    # Verify container is NOT in provider_specific_fields when not provided
    if model_response.choices[0].delta.provider_specific_fields:
        assert "container" not in model_response.choices[0].delta.provider_specific_fields, (
            "container should not be present when not provided in delta"
        )


def test_streaming_code_execution_produces_code_interpreter_results():
    """
    Test that bash_code_execution_tool_result content blocks in streaming
    produce code_interpreter_results in provider_specific_fields, so the
    Responses API layer can use them without Anthropic-specific knowledge.
    """

    chunks = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_01XYZ",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 100, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "text",
                "text": "",
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Running code..."},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC",
                "name": "bash_code_execution",
                "input": {"command": "echo hello"},
            },
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01ABC",
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": "hello\n",
                    "stderr": "",
                    "return_code": 0,
                },
            },
        },
        {"type": "content_block_stop", "index": 2},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 50},
        },
    ]

    iterator = ModelResponseIterator(None, sync_stream=True)

    found_code_interpreter_results = False
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        psf = None
        if parsed.choices and parsed.choices[0].delta:
            psf = getattr(parsed.choices[0].delta, "provider_specific_fields", None)
        if psf and "code_interpreter_results" in psf:
            found_code_interpreter_results = True
            results = psf["code_interpreter_results"]
            assert len(results) == 1
            assert isinstance(results[0], OutputCodeInterpreterCall)
            assert results[0].type == "code_interpreter_call"
            assert results[0].id == "srvtoolu_01ABC"
            assert results[0].code == "echo hello"
            assert results[0].outputs is not None
            assert len(results[0].outputs) == 1
            assert results[0].outputs[0].logs == "hello\n"

    assert found_code_interpreter_results, (
        "code_interpreter_results should appear in provider_specific_fields "
        "when bash_code_execution_tool_result is streamed"
    )


def test_streaming_multiple_code_executions_no_duplicates():
    """
    Test that multiple code executions in a single streaming response emit
    cumulative code_interpreter_results on each chunk (matching stream_chunk_builder's
    "last value wins" contract).  The final emission must contain ALL results.
    """
    chunks = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_01XYZ",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 100, "output_tokens": 1},
            },
        },
        # First code execution
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_01AAA",
                "name": "bash_code_execution",
                "input": {"command": "echo first"},
            },
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01AAA",
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": "first\n",
                    "stderr": "",
                    "return_code": 0,
                },
            },
        },
        {"type": "content_block_stop", "index": 1},
        # Second code execution
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_01BBB",
                "name": "bash_code_execution",
                "input": {"command": "echo second"},
            },
        },
        {"type": "content_block_stop", "index": 2},
        {
            "type": "content_block_start",
            "index": 3,
            "content_block": {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01BBB",
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": "second\n",
                    "stderr": "",
                    "return_code": 0,
                },
            },
        },
        {"type": "content_block_stop", "index": 3},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 50},
        },
    ]

    iterator = ModelResponseIterator(None, sync_stream=True)

    # Collect each emission of code_interpreter_results
    emissions = []
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        psf = None
        if parsed.choices and parsed.choices[0].delta:
            psf = getattr(parsed.choices[0].delta, "provider_specific_fields", None)
        if psf and "code_interpreter_results" in psf:
            emissions.append(psf["code_interpreter_results"])

    # Should have 2 emissions (one per tool_result block)
    assert len(emissions) == 2, f"Expected 2 emissions, got {len(emissions)}"

    # First emission: cumulative list with 1 result
    assert len(emissions[0]) == 1
    assert emissions[0][0].id == "srvtoolu_01AAA"
    assert emissions[0][0].code == "echo first"
    assert emissions[0][0].outputs[0].logs == "first\n"

    # Second (final) emission: cumulative list with BOTH results
    # This is what stream_chunk_builder will pick as "last value wins"
    assert len(emissions[1]) == 2, (
        f"Expected final emission to have 2 results, got {len(emissions[1])}. IDs: {[r.id for r in emissions[1]]}"
    )
    assert emissions[1][0].id == "srvtoolu_01AAA"
    assert emissions[1][0].code == "echo first"
    assert emissions[1][0].outputs[0].logs == "first\n"
    assert emissions[1][1].id == "srvtoolu_01BBB"
    assert emissions[1][1].code == "echo second"
    assert emissions[1][1].outputs[0].logs == "second\n"


def test_streaming_code_execution_input_assembled_from_deltas():
    """
    In real Anthropic streaming, content_block_start for server_tool_use has
    input: {}.  The actual input arrives via input_json_delta deltas and must
    be assembled at content_block_stop so the code field is populated.

    This test uses realistic chunk shapes (empty input in start, partial JSON
    in deltas) to exercise the input assembly path.
    """
    chunks = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_01XYZ",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 100, "output_tokens": 1},
            },
        },
        # server_tool_use with empty input (real streaming behaviour)
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_01AAA",
                "name": "code_execution",
                "input": {},
            },
        },
        # Input arrives via deltas, split across two chunks
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "input_json_delta",
                "partial_json": '{"comma',
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "input_json_delta",
                "partial_json": 'nd": "echo hello"}',
            },
        },
        {"type": "content_block_stop", "index": 0},
        # Tool result
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01AAA",
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": "hello\n",
                    "stderr": "",
                    "return_code": 0,
                },
            },
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 50},
        },
    ]

    iterator = ModelResponseIterator(None, sync_stream=True)

    code_results = None
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        psf = None
        if parsed.choices and parsed.choices[0].delta:
            psf = getattr(parsed.choices[0].delta, "provider_specific_fields", None)
        if psf and "code_interpreter_results" in psf:
            code_results = psf["code_interpreter_results"]

    # The code field must contain the assembled input, not be empty
    assert code_results is not None, "No code_interpreter_results emitted"
    assert len(code_results) == 1
    assert code_results[0].id == "srvtoolu_01AAA"
    assert code_results[0].code == "echo hello"
    assert code_results[0].outputs[0].logs == "hello\n"


def test_empty_output_produces_null_outputs():
    """
    When both stdout and stderr are empty, outputs should be None
    (matching OpenAI's native behavior) rather than [{logs: ""}].
    """
    chunks = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_01XYZ",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 100, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_01AAA",
                "name": "bash_code_execution",
                "input": {"command": "true"},
            },
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01AAA",
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": "",
                    "stderr": "",
                    "return_code": 0,
                },
            },
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 50},
        },
    ]

    iterator = ModelResponseIterator(None, sync_stream=True)

    code_results = None
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        psf = None
        if parsed.choices and parsed.choices[0].delta:
            psf = getattr(parsed.choices[0].delta, "provider_specific_fields", None)
        if psf and "code_interpreter_results" in psf:
            code_results = psf["code_interpreter_results"]

    assert code_results is not None, "No code_interpreter_results emitted"
    assert len(code_results) == 1
    assert code_results[0].id == "srvtoolu_01AAA"
    assert code_results[0].outputs is None, f"Expected outputs=None for empty execution, got {code_results[0].outputs}"


def test_non_bash_tool_result_skipped():
    """
    Tool result types other than bash_code_execution_tool_result (e.g.
    text_editor_code_execution_tool_result) should be skipped and NOT
    produce code_interpreter_call items.
    """
    chunks = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_01XYZ",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 100, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_01AAA",
                "name": "text_editor",
                "input": {"command": "view", "path": "/tmp/test.py"},
            },
        },
        {"type": "content_block_stop", "index": 0},
        # text_editor result — should NOT become a code_interpreter_call
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "text_editor_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01AAA",
                "content": [
                    {"type": "text", "text": "file contents here"},
                ],
            },
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 50},
        },
    ]

    iterator = ModelResponseIterator(None, sync_stream=True)

    code_results = None
    for chunk in chunks:
        parsed = iterator.chunk_parser(chunk)
        psf = None
        if parsed.choices and parsed.choices[0].delta:
            psf = getattr(parsed.choices[0].delta, "provider_specific_fields", None)
        if psf and "code_interpreter_results" in psf:
            code_results = psf["code_interpreter_results"]

    # code_interpreter_results should be emitted but empty (no bash results)
    assert code_results is not None, "Expected code_interpreter_results key to be emitted"
    assert len(code_results) == 0, (
        f"Expected 0 code_interpreter_results for text_editor result, got {len(code_results)}"
    )


class TestAnthropicChatCompletionPreCallLogging:
    @staticmethod
    def _completion_kwargs(**overrides):
        from litellm.types.utils import ModelResponse

        kwargs = {
            "model": "claude-sonnet-4-5",
            "messages": [{"role": "user", "content": "hi"}],
            "api_base": "https://api.anthropic.com/v1/messages",
            "custom_llm_provider": "anthropic",
            "custom_prompt_dict": {},
            "model_response": ModelResponse(),
            "print_verbose": lambda *_args, **_kwargs: None,
            "encoding": None,
            "api_key": "sk-ant-test",
            "logging_obj": MagicMock(),
            "optional_params": {"max_tokens": 16},
            "timeout": 30.0,
            "litellm_params": {},
            "acompletion": False,
            "headers": {},
            "client": None,
        }
        kwargs.update(overrides)
        return kwargs

    def test_pre_call_logging_fires_once_on_the_python_path(self):
        from litellm.llms.anthropic.chat.handler import AnthropicChatCompletion
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig

        calls = {"pre_call": []}
        logging_obj = MagicMock()
        logging_obj.pre_call.side_effect = lambda **kwargs: calls["pre_call"].append(kwargs)
        with patch.object(AnthropicConfig, "transform_request", return_value={"model": "m", "messages": []}):
            try:
                AnthropicChatCompletion().completion(**self._completion_kwargs(logging_obj=logging_obj))
            except Exception:
                # The Python path goes on to make an HTTP call; reaching it is
                # the assertion, so the network failure below is expected.
                pass

        assert len(calls["pre_call"]) == 1
        assert calls["pre_call"][0]["additional_args"]["complete_input_dict"] == {
            "model": "m",
            "messages": [],
        }


def _served_model_stream_chunks(model: str | None) -> list[dict[str, object]]:
    return [
        {
            "type": "message_start",
            "message": {
                "id": "msg_served",
                "type": "message",
                "role": "assistant",
                "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
                **({"model": model} if model is not None else {}),
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hello"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 2},
        },
        {"type": "message_stop"},
    ]


def test_message_start_model_is_carried_on_stream_chunks():
    iterator: Final = ModelResponseIterator(None, sync_stream=True)

    parsed: Final = [iterator.chunk_parser(chunk) for chunk in _served_model_stream_chunks("claude-served-1")]

    assert all(chunk.model == "claude-served-1" for chunk in parsed)


def test_message_start_without_model_leaves_chunk_model_unset():
    iterator: Final = ModelResponseIterator(None, sync_stream=True)

    parsed: Final = [iterator.chunk_parser(chunk) for chunk in _served_model_stream_chunks(None)]

    assert all(chunk.model is None for chunk in parsed)


def test_served_model_reaches_assembled_stream_through_custom_stream_wrapper():
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    served_model: Final = "claude-served-1"
    sse_lines: Final = [f"data: {json.dumps(chunk)}\n".encode() for chunk in _served_model_stream_chunks(served_model)]
    iterator: Final = ModelResponseIterator(iter(sse_lines), sync_stream=True)
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(iterator),
        model="anthropic/claude-requested",
        custom_llm_provider="anthropic",
        logging_obj=MagicMock(),
    )

    chunks: Final = list(wrapper)

    assert len(chunks) > 1
    for chunk in chunks[1:]:
        assert chunk._hidden_params["provider_response_model"] == served_model
    assembled: Final = litellm.stream_chunk_builder(chunks=list(chunks), messages=[{"role": "user", "content": "hi"}])
    assert assembled._hidden_params["provider_response_model"] == served_model


_STREAMED_RISK_SCHEMA: Final = {
    "type": "object",
    "properties": {"tier": {"type": "integer"}, "summary": {"type": "string"}},
    "required": ["tier", "summary"],
}
_STREAMED_RISK_OBJECT: Final = {"tier": 3, "summary": "Two-hour read-only window on the loyalty APIs"}
_STREAMED_CONTACT_SCHEMA: Final = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
    "additionalProperties": False,
}
_STREAMED_BOOK_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "author": {"type": "string"}},
            "required": ["title", "author"],
        },
    },
    "required": ["name", "parameters"],
    "additionalProperties": False,
}
_STREAMED_CONTACT: Final = {"name": "Ada", "email": "ada@example.com"}
_STREAMED_PERSON_SCHEMA: Final = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
}
_STREAMED_PERSON: Final = {"name": "Ada", "age": 36}


def _json_tool_events(fragments: tuple[str, ...]) -> tuple[dict[str, object], ...]:
    return (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-emulated-structured-output",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "toolu_1", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {}},
        },
        *(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": fragment}}
            for fragment in fragments
        ),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 20},
        },
    )


def _streamed_json_mode_contents(
    fragments: tuple[str, ...], schema: dict[str, object] = _STREAMED_RISK_SCHEMA
) -> tuple[str, ...]:
    iterator = ModelResponseIterator(
        streaming_response=MagicMock(),
        sync_stream=True,
        json_mode=True,
        response_format_schema=response_format_schema(schema),
    )
    chunks = tuple(iterator.chunk_parser(event) for event in _json_tool_events(fragments))
    assert all(chunk.choices[0].delta.tool_calls is None for chunk in chunks)
    assert chunks[-1].choices[0].finish_reason == "stop"
    return tuple(chunk.choices[0].delta.content or "" for chunk in chunks)


def _schemaless_streamed_json_mode_contents(fragments: tuple[str, ...]) -> str:
    iterator: Final = ModelResponseIterator(streaming_response=iter(()), sync_stream=True, json_mode=True)
    chunks: Final = tuple(iterator.chunk_parser(event) for event in _json_tool_events(fragments))
    assert all(chunk.choices[0].delta.tool_calls is None for chunk in chunks)
    assert chunks[-1].choices[0].finish_reason == "stop"
    return "".join(chunk.choices[0].delta.content or "" for chunk in chunks)


@pytest.mark.parametrize(
    "fragments",
    [
        ('{"summary":"', "48420083852775e76508", '"}'),
        ('{"summary":"', "1e5", '"}'),
        ('{"outer":', '{"values": [3, 5]}', "}"),
    ],
)
def test_streamed_json_mode_without_schema_preserves_argument_fragments(fragments: tuple[str, ...]) -> None:
    assert _schemaless_streamed_json_mode_contents(fragments) == "".join(fragments)


_DIGITS_PAST_THE_INT_LIMIT: Final = "1" * (sys.get_int_max_str_digits() + 1)


@pytest.mark.parametrize(
    ("fragments", "expected"),
    [
        (('{"values": [3, 5]}',), "[3, 5]"),
        ((" ", '{"values": [3, 5]}', " "), " [3, 5] "),
        (('{"count": 1e400}',), '{"count": 1e400}'),
        (('{"values": [1e400]}',), "[1e400]"),
        pytest.param(
            ('{"values": [' + _DIGITS_PAST_THE_INT_LIMIT + "]}",),
            "[" + _DIGITS_PAST_THE_INT_LIMIT + "]",
            id="values-int-over-digit-limit",
        ),
        pytest.param(
            ('{"n": ' + _DIGITS_PAST_THE_INT_LIMIT + "}",),
            '{"n": ' + _DIGITS_PAST_THE_INT_LIMIT + "}",
            id="int-over-digit-limit",
        ),
        (('{"n": 1e5}',), '{"n": 1e5}'),
        (('{"values": false}',), "false"),
        (('{"values": null}',), '{"values": null}'),
        (("[1, 2]",), "[1, 2]"),
        (('"x"',), '"x"'),
        (("5",), "5"),
        pytest.param(
            ('{"values": ' + "[" * 300 + "]" * 300 + "}",),
            "[" * 300 + "]" * 300,
            id="values-nested-300-levels",
        ),
        pytest.param(
            ('{"values": ' + "[" * 100000 + "]" * 100000 + "}",),
            '{"values": ' + "[" * 100000 + "]" * 100000 + "}",
            id="nesting-over-recursion-limit",
        ),
    ],
)
def test_streamed_json_mode_without_schema_unwraps_values_only_from_a_one_piece_input(
    fragments: tuple[str, ...], expected: str
) -> None:
    assert _schemaless_streamed_json_mode_contents(fragments) == expected


def test_streamed_json_mode_without_schema_unwraps_each_json_tool_blocks_one_piece_input() -> None:
    json_tool_block: Final = {"type": "tool_use", "id": "toolu_1", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {}}
    events: Final = _message_events(
        (json_tool_block, ({"type": "input_json_delta", "partial_json": '{"values": [1]}'},)),
        ({**json_tool_block, "id": "toolu_2"}, ({"type": "input_json_delta", "partial_json": '{"values": [2]}'},)),
    )
    iterator: Final = ModelResponseIterator(streaming_response=iter(()), sync_stream=True, json_mode=True)
    chunks: Final = tuple(iterator.chunk_parser(event) for event in events)
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "[1][2]"


def test_streamed_json_mode_envelope_is_unwrapped_when_the_block_ends():
    envelope = json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _STREAMED_RISK_OBJECT})
    fragments = (envelope[:9], envelope[9:40], envelope[40:])

    contents = _streamed_json_mode_contents(fragments)

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT
    assert contents[:-2] == ("",) * (len(contents) - 2)


def test_streamed_json_mode_schema_object_streams_as_it_arrives():
    answer = json.dumps(_STREAMED_RISK_OBJECT)
    fragments = (answer[:4], answer[4:12], answer[12:])

    contents = _streamed_json_mode_contents(fragments)

    assert "".join(contents) == answer
    assert contents[3:] == (answer[:12], answer[12:-1], "", "}")


def test_streamed_json_mode_truncated_output_is_passed_through_untouched():
    contents = _streamed_json_mode_contents(('{"na', 'me": "json_tool_call", "parameters": {"tier": 3'))

    assert "".join(contents) == '{"name": "json_tool_call", "parameters": {"tier": 3'


def _block_events(
    index: int, block: dict[str, object], deltas: tuple[dict[str, object], ...]
) -> tuple[dict[str, object], ...]:
    return (
        {"type": "content_block_start", "index": index, "content_block": block},
        *({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas),
        {"type": "content_block_stop", "index": index},
    )


def _message_events(*blocks: tuple[dict[str, object], tuple[dict[str, object], ...]]) -> tuple[dict[str, object], ...]:
    starts_and_deltas: Final = tuple(
        chain.from_iterable(_block_events(index, block, deltas) for index, (block, deltas) in enumerate(blocks))
    )
    return (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        *starts_and_deltas,
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 40},
        },
    )


_THINKING_BLOCK: Final = (
    {"type": "thinking", "thinking": "", "signature": ""},
    ({"type": "thinking_delta", "thinking": "7 * 142 = 994"}, {"type": "signature_delta", "signature": "sig"}),
)
_PREAMBLE_BLOCK: Final = (
    {"type": "text", "text": ""},
    ({"type": "text_delta", "text": "**Working it out:** "}, {"type": "text_delta", "text": "the count is **120**"}),
)


def _json_tool_block(answer: dict[str, object]) -> tuple[dict[str, object], tuple[dict[str, object], ...]]:
    encoded: Final = json.dumps(answer)
    return (
        {"type": "tool_use", "id": "toolu_1", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {}},
        tuple({"type": "input_json_delta", "partial_json": part} for part in (encoded[:5], encoded[5:])),
    )


def _parse_stream(
    events: tuple[dict[str, object], ...], schema: dict[str, object] | None = _STREAMED_PERSON_SCHEMA
) -> tuple[ModelResponseStream, ...]:
    iterator: Final = ModelResponseIterator(
        streaming_response=MagicMock(),
        sync_stream=True,
        json_mode=True,
        response_format_schema=None if schema is None else response_format_schema(schema),
    )
    return tuple(iterator.chunk_parser(event) for event in events)


def _joined_content(chunks: tuple[ModelResponseStream, ...]) -> str:
    return "".join(chunk.choices[0].delta.content or "" for chunk in chunks)


def test_streamed_json_mode_drops_prose_written_before_the_json_tool():
    chunks: Final = _parse_stream(_message_events(_THINKING_BLOCK, _PREAMBLE_BLOCK, _json_tool_block(_STREAMED_PERSON)))

    assert json.loads(_joined_content(chunks)) == _STREAMED_PERSON
    assert "".join(getattr(chunk.choices[0].delta, "reasoning_content", None) or "" for chunk in chunks) == (
        "7 * 142 = 994"
    )
    assert all(chunk.choices[0].delta.tool_calls is None for chunk in chunks)


def test_streamed_json_mode_returns_prose_when_claude_skips_the_json_tool():
    chunks: Final = _parse_stream(_message_events(_THINKING_BLOCK, _PREAMBLE_BLOCK))

    assert _joined_content(chunks) == "**Working it out:** the count is **120**"


def test_streamed_json_mode_sends_prose_ahead_of_a_caller_tool_call():
    caller_tool: Final = (
        {"type": "tool_use", "id": "toolu_2", "name": "get_weather", "input": {}},
        ({"type": "input_json_delta", "partial_json": '{"city": "Paris"}'},),
    )

    chunks: Final = _parse_stream(_message_events(_PREAMBLE_BLOCK, caller_tool))
    tool_chunk_index: Final = next(i for i, chunk in enumerate(chunks) if chunk.choices[0].delta.tool_calls)

    assert _joined_content(chunks[: tool_chunk_index + 1]) == "**Working it out:** the count is **120**"
    assert chunks[tool_chunk_index].choices[0].delta.tool_calls[0].function.name == "get_weather"


def test_streamed_native_output_text_is_not_held_back():
    answer: Final = json.dumps(_STREAMED_PERSON)
    text_block: Final = (
        {"type": "text", "text": ""},
        tuple({"type": "text_delta", "text": part} for part in (answer[:6], answer[6:])),
    )

    chunks: Final = _parse_stream(_message_events(text_block), schema=None)

    assert tuple(chunk.choices[0].delta.content for chunk in chunks[2:4]) == (answer[:6], answer[6:])


def test_streamed_json_mode_tool_name_envelope_is_unwrapped_when_name_is_a_schema_property():
    envelope = json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _STREAMED_CONTACT})

    contents = _streamed_json_mode_contents((envelope[:6], envelope[6:24], envelope[24:]), _STREAMED_CONTACT_SCHEMA)

    assert json.loads("".join(contents)) == _STREAMED_CONTACT
    assert contents[:-2] == ("",) * (len(contents) - 2)


def test_streamed_json_mode_name_property_answer_streams_once_its_name_value_is_known():
    answer = json.dumps(_STREAMED_CONTACT)

    contents = _streamed_json_mode_contents((answer[:6], answer[6:24], answer[24:]), _STREAMED_CONTACT_SCHEMA)

    assert "".join(contents) == answer
    assert contents[2:] == ("", answer[:24], answer[24:-1], "", "}")


def test_streamed_json_mode_partial_name_value_waits_for_the_value_to_close():
    answer = json.dumps({"name": "Ada"})

    contents = _streamed_json_mode_contents((answer[:11], answer[11:]), _STREAMED_CONTACT_SCHEMA)

    assert "".join(contents) == answer
    assert contents[2:] == ("", answer[:-1], "", "}")


@pytest.mark.parametrize(
    "schema, answer",
    [
        pytest.param(
            {"type": "object", "additionalProperties": {"type": "integer"}},
            {"alpha": 1, "beta": 2, "gamma": 3},
            id="schema_without_properties",
        ),
        pytest.param(
            _STREAMED_RISK_SCHEMA,
            {"rev": 2, **_STREAMED_RISK_OBJECT},
            id="undeclared_first_key_holding_a_number",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "additionalProperties": {"type": "object"},
            },
            {"user_1": {"summary": "likes tea", "visits": 3}},
            id="undeclared_key_the_schema_allows",
        ),
    ],
)
def test_streamed_json_mode_answer_that_cannot_be_an_envelope_streams_as_it_arrives(
    schema: dict[str, object], answer: dict[str, object]
):
    encoded = json.dumps(answer)

    contents = _streamed_json_mode_contents((encoded[:12], encoded[12:24], encoded[24:]), schema)

    assert "".join(contents) == encoded
    assert contents[2:] == (encoded[:12], encoded[12:24], encoded[24:-1], "}", "")


def test_streamed_json_mode_text_label_then_an_object_streams_once_the_object_opens():
    encoded = json.dumps({"note": "read-only window", "meta": {"score": 7}})
    object_opens = encoded.index('{"score"') + 1

    contents = _streamed_json_mode_contents(
        (encoded[:12], encoded[12:object_opens], encoded[object_opens:]),
        {"type": "object", "properties": {"score": {"type": "integer"}}},
    )

    assert contents[2:] == ("", encoded[:object_opens], encoded[object_opens:-1], "}", "")


@pytest.mark.parametrize(
    "schema, values",
    [
        pytest.param(
            {"type": "object", "additionalProperties": True}, {"alpha": 1, "beta": 2}, id="schema_without_properties"
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "additionalProperties": {"type": "object"},
            },
            {"user_1": {"summary": "likes tea"}},
            id="undeclared_key_the_schema_allows",
        ),
        pytest.param(_STREAMED_RISK_SCHEMA, [3, 5, 8], id="values_holding_a_list"),
    ],
)
def test_streamed_json_mode_values_wrapper_is_unwrapped_like_the_non_stream_answer(
    schema: dict[str, object], values: object
):
    wrapped = {"values": values}
    encoded = json.dumps(wrapped)

    contents = _streamed_json_mode_contents((encoded[:6], encoded[6:14], encoded[14:]), schema)

    assert json.loads("".join(contents)) == values
    assert json.loads("".join(contents)) == unwrap_response_format_envelope(
        wrapped, response_format_schema(schema), RESPONSE_FORMAT_TOOL_NAME
    )


def test_streamed_json_mode_declared_values_key_streams_as_it_arrives():
    schema = {"type": "object", "properties": {"values": {"type": "array"}}, "required": ["values"]}
    answer = json.dumps({"values": [3, 5, 8]})

    contents = _streamed_json_mode_contents((answer[:6], answer[6:14], answer[14:]), schema)

    assert "".join(contents) == answer
    assert contents[3:] == (answer[:14], answer[14:-1], "", "}")


def test_streamed_json_mode_string_label_answer_streams_once_the_next_key_is_declared():
    answer = json.dumps({"note": "read-only window", **_STREAMED_RISK_OBJECT})

    contents = _streamed_json_mode_contents((answer[:12], answer[12:40], answer[40:]))

    assert "".join(contents) == answer
    assert contents[2:] == ("", answer[:40], answer[40:-1], "}", "")


@pytest.mark.parametrize(
    "envelope",
    [
        pytest.param(
            {"parameter_name": "RiskAssessment", "parameter_value": _STREAMED_RISK_OBJECT}, id="schema_name_label"
        ),
        pytest.param(
            {"$FUNCTION_NAME": RESPONSE_FORMAT_TOOL_NAME, "PARAMETER_VALUE": _STREAMED_RISK_OBJECT},
            id="foreign_tool_name_key",
        ),
    ],
)
def test_streamed_json_mode_string_label_envelope_is_unwrapped_when_the_block_ends(envelope: dict[str, object]):
    encoded = json.dumps(envelope)

    contents = _streamed_json_mode_contents((encoded[:12], encoded[12:40], encoded[40:]))

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT
    assert contents[:-2] == ("",) * (len(contents) - 2)


def test_streamed_json_mode_two_level_envelope_is_unwrapped_when_the_block_ends():
    envelope = json.dumps({"parameter": {"value": _STREAMED_RISK_OBJECT}})

    contents = _streamed_json_mode_contents((envelope[:9], envelope[9:30], envelope[30:]))

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT
    assert contents[:-2] == ("",) * (len(contents) - 2)


def test_streamed_json_mode_accepted_answer_naming_the_tool_is_kept_whole():
    answer = json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": {"title": "Dune", "author": "Frank Herbert"}})

    contents = _streamed_json_mode_contents((answer[:9], answer[9:40], answer[40:]), _STREAMED_BOOK_SCHEMA)

    assert json.loads("".join(contents)) == json.loads(answer)
    assert contents[:-2] == ("",) * (len(contents) - 2)


@pytest.mark.parametrize(
    "answer, schema",
    [
        pytest.param(
            '{"name":"json_tool_call","parameters":{"title":"Dune","author":"Frank Herbert"}}',
            _STREAMED_BOOK_SCHEMA,
            id="answer_naming_the_tool",
        ),
        pytest.param('{"city":"café 東京","country":"France"}', _STREAMED_RISK_SCHEMA, id="string_labels_only"),
    ],
)
def test_streamed_json_mode_held_answer_without_an_envelope_keeps_the_model_text(
    answer: str, schema: dict[str, object]
):
    contents = _streamed_json_mode_contents((answer[:9], answer[9:30], answer[30:]), schema)

    assert "".join(contents) == answer
    assert contents[:-2] == ("",) * (len(contents) - 2)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        pytest.param(
            '{"name":"json_tool_call","parameters":{"tier":1e400,"summary":"x"}}',
            '{"tier": 1e400, "summary": "x"}',
            id="number_past_a_float",
        ),
        pytest.param(
            '{"name":"json_tool_call","parameters":{"tier":-' + _DIGITS_PAST_THE_INT_LIMIT + ',"summary":"x"}}',
            '{"tier": -' + _DIGITS_PAST_THE_INT_LIMIT + ', "summary": "x"}',
            id="negative_integer_past_the_digit_limit",
        ),
        pytest.param('{"values":[1e400, 2.5]}', "[1e400, 2.5]", id="values_number_past_a_float"),
        pytest.param(
            '{"name":"json_tool_call","parameters":{"tier":1e-400,"summary":"x"}}',
            '{"tier": 1e-400, "summary": "x"}',
            id="number_below_a_float",
        ),
        pytest.param(
            '{"values":[1e400, 1e-400, 0.0e5]}', "[1e400, 1e-400, 0.0]", id="values_numbers_past_a_float_both_ways"
        ),
    ],
)
def test_streamed_json_mode_held_answer_keeps_out_of_range_numbers_as_the_model_wrote_them(answer: str, expected: str):
    contents = _streamed_json_mode_contents((answer[:9], answer[9:30], answer[30:]))

    assert "".join(contents) == expected


def test_envelope_verdict_holds_a_prefix_that_stays_undecided_past_the_limit():
    schema = response_format_schema(_STREAMED_RISK_SCHEMA)
    assert schema is not None
    never_closing_key = '{"' + "k" * 5000

    assert _envelope_verdict(never_closing_key[:100], schema, RESPONSE_FORMAT_TOOL_NAME) == "undecided"
    assert _envelope_verdict(never_closing_key, schema, RESPONSE_FORMAT_TOOL_NAME) == "hold"


def test_streamed_json_mode_answer_with_a_foreign_name_matches_the_non_streamed_answer():
    answer = {"name": "Person", "parameters": _STREAMED_PERSON}
    encoded = json.dumps(answer)
    schema = response_format_schema(_STREAMED_PERSON_SCHEMA)
    assert schema is not None

    contents = _streamed_json_mode_contents((encoded[:16], encoded[16:34], encoded[34:]), _STREAMED_PERSON_SCHEMA)

    assert "".join(contents) == encoded
    assert unwrap_response_format_envelope(answer, schema, RESPONSE_FORMAT_TOOL_NAME) == answer


def test_streamed_json_mode_tool_name_envelope_around_an_input_wrapper_is_unwrapped_to_the_answer():
    envelope = json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "arguments": {"input": _STREAMED_RISK_OBJECT}})

    contents = _streamed_json_mode_contents((envelope[:9], envelope[9:40], envelope[40:]))

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT


def test_streamed_json_mode_unwrapped_answer_keeps_non_ascii_text():
    answer = {"tier": 3, "summary": "Hôtel Lutetia, 東京"}
    envelope = json.dumps({"input": answer}, ensure_ascii=False)

    contents = _streamed_json_mode_contents((envelope[:9], envelope[9:30], envelope[30:]))

    assert "Hôtel Lutetia, 東京" in "".join(contents)
    assert json.loads("".join(contents)) == answer


def test_streamed_json_mode_unwrapped_answer_with_a_lone_surrogate_stays_utf8_encodable():
    answer = {"tier": 3, "summary": "smile \ud83d end"}
    envelope = json.dumps({"input": answer})

    contents = _streamed_json_mode_contents((envelope[:9], envelope[9:30], envelope[30:]))

    assert json.loads("".join(contents).encode("utf-8")) == answer


_CUT_STREAM_FRAGMENTS: Final = (
    pytest.param(
        json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _STREAMED_RISK_OBJECT})[:-1],
        id="held_envelope",
    ),
    pytest.param(json.dumps(_STREAMED_RISK_OBJECT), id="streamed_answer"),
)


def _cut_stream_lines(sent: str) -> tuple[bytes, ...]:
    events: Final = _json_tool_events((sent[:9], sent[9:30], sent[30:]))
    return tuple(f"data: {json.dumps(event)}\n".encode() for event in events[:-2])


def _cut_stream_iterator(sync_stream: bool, streaming_response: object) -> ModelResponseIterator:
    return ModelResponseIterator(
        streaming_response=streaming_response,
        sync_stream=sync_stream,
        json_mode=True,
        response_format_schema=response_format_schema(_STREAMED_RISK_SCHEMA),
    )


@pytest.mark.parametrize("sent", _CUT_STREAM_FRAGMENTS)
def test_streamed_json_mode_text_is_delivered_when_the_stream_ends_before_the_block_stops(sent: str):
    iterator = _cut_stream_iterator(True, iter(_cut_stream_lines(sent)))

    assert "".join(chunk.choices[0].delta.content or "" for chunk in iterator) == sent


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", _CUT_STREAM_FRAGMENTS)
async def test_async_streamed_json_mode_text_is_delivered_when_the_stream_ends_before_the_block_stops(sent: str):
    async def lines():
        for line in _cut_stream_lines(sent):
            yield line

    iterator = _cut_stream_iterator(False, lines())

    assert "".join([chunk.choices[0].delta.content or "" async for chunk in iterator]) == sent


def test_streamed_json_mode_complete_envelope_is_unwrapped_when_the_stream_ends_before_the_block_stops():
    envelope = json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _STREAMED_RISK_OBJECT})

    iterator = _cut_stream_iterator(True, iter(_cut_stream_lines(envelope)))

    assert json.loads("".join(chunk.choices[0].delta.content or "" for chunk in iterator)) == _STREAMED_RISK_OBJECT


def test_streamed_json_mode_answer_keyed_by_a_required_only_name_is_kept_whole():
    required_only_schema = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["payload"]}
    encoded = json.dumps({"payload": {"id": "abc", "rows": 3}})

    contents = _streamed_json_mode_contents((encoded[:12], encoded[12:24], encoded[24:]), required_only_schema)

    assert "".join(contents) == encoded


def _json_tool_block_events(index: int, encoded: str) -> tuple[dict[str, object], ...]:
    return (
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {
                "type": "tool_use",
                "id": f"toolu_{index}",
                "name": RESPONSE_FORMAT_TOOL_NAME,
                "input": {},
            },
        },
        *(
            {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": part}}
            for part in (encoded[:7], encoded[7:])
        ),
        {"type": "content_block_stop", "index": index},
    )


def _streamed_json_tool_blocks(
    blocks: tuple[str, ...], schema: dict[str, object] = _STREAMED_RISK_SCHEMA
) -> tuple[str, ...]:
    message_start, *_, message_delta = _json_tool_events(())
    events = (
        message_start,
        *chain.from_iterable(_json_tool_block_events(index, encoded) for index, encoded in enumerate(blocks)),
        message_delta,
    )
    iterator = ModelResponseIterator(
        streaming_response=MagicMock(),
        sync_stream=True,
        json_mode=True,
        response_format_schema=response_format_schema(schema),
    )
    chunks = tuple(iterator.chunk_parser(event) for event in events)
    assert all(chunk.choices[0].delta.tool_calls is None for chunk in chunks)
    assert chunks[-1].choices[0].finish_reason == "stop"
    return tuple(chunk.choices[0].delta.content or "" for chunk in chunks)


_STREAMED_TIER_FIELD: Final = json.dumps(
    {"$FUNCTION_NAME": "RiskAssessment", "$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": _STREAMED_RISK_OBJECT["tier"]}
)
_STREAMED_SUMMARY_FIELD: Final = json.dumps(
    {
        "$FUNCTION_NAME": "RiskAssessment",
        "$PARAMETER_NAME": "summary",
        "$PARAMETER_VALUE": _STREAMED_RISK_OBJECT["summary"],
    }
)


def test_streamed_json_mode_answer_split_into_one_block_per_field_arrives_as_one_object():
    contents = _streamed_json_tool_blocks((_STREAMED_TIER_FIELD, _STREAMED_SUMMARY_FIELD))

    assert json.loads(contents[-1]) == _STREAMED_RISK_OBJECT
    assert contents[:-1] == ("",) * (len(contents) - 1)


def test_streamed_json_mode_field_block_alone_keeps_the_model_text():
    contents = _streamed_json_tool_blocks((_STREAMED_TIER_FIELD,))

    assert "".join(contents) == _STREAMED_TIER_FIELD


def test_streamed_json_mode_whole_answer_after_a_field_block_keeps_the_order_the_model_sent():
    whole_answer = json.dumps(_STREAMED_RISK_OBJECT)

    contents = _streamed_json_tool_blocks((_STREAMED_TIER_FIELD, whole_answer))

    assert "".join(contents) == _STREAMED_TIER_FIELD + whole_answer


@pytest.mark.parametrize(
    "schema, answer",
    [
        pytest.param(_STREAMED_RISK_SCHEMA, _STREAMED_RISK_OBJECT, id="schema_with_a_required_list"),
        pytest.param(
            _STREAMED_CONTACT_SCHEMA, {"name": "unknown", "email": "unknown"}, id="every_field_holds_the_same_string"
        ),
    ],
)
def test_streamed_json_mode_answer_split_into_one_partial_object_per_field_arrives_as_one_object(
    schema: dict[str, object], answer: dict[str, object]
):
    blocks = tuple(json.dumps({name: value}) for name, value in answer.items())

    contents = _streamed_json_tool_blocks(blocks, schema)

    assert json.loads("".join(contents)) == answer
    assert contents[3] == blocks[0][:-1]


@pytest.mark.parametrize(
    ("blocks", "expected"),
    [
        pytest.param(
            ('{"tier": 1e400}', '{"summary": "x"}'), '{"tier": 1e400, "summary": "x"}', id="number_past_a_float_first"
        ),
        pytest.param(
            ('{"summary": "x"}', '{"tier": ' + _DIGITS_PAST_THE_INT_LIMIT + "}"),
            '{"summary": "x", "tier": ' + _DIGITS_PAST_THE_INT_LIMIT + "}",
            id="integer_past_the_digit_limit_last",
        ),
        pytest.param(
            (
                '{"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 1e400}',
                '{"$PARAMETER_NAME": "summary", "$PARAMETER_VALUE": "x"}',
            ),
            '{"tier": 1e400, "summary": "x"}',
            id="named_field_number_past_a_float_first",
        ),
        pytest.param(
            (
                ' {"$PARAMETER_NAME":"summary","$PARAMETER_VALUE":"Jos\u00e9"} ',
                '{"$PARAMETER_NAME":"tier","$PARAMETER_VALUE":' + _DIGITS_PAST_THE_INT_LIMIT + "}",
            ),
            '{"summary": "Jos\u00e9", "tier": ' + _DIGITS_PAST_THE_INT_LIMIT + "}",
            id="compact_named_field_integer_past_the_digit_limit_last",
        ),
    ],
)
def test_streamed_json_mode_split_fields_keep_out_of_range_numbers_as_the_model_wrote_them(
    blocks: tuple[str, ...], expected: str
):
    assert "".join(_streamed_json_tool_blocks(blocks)) == expected


@pytest.mark.parametrize(
    "blocks",
    [
        pytest.param((_STREAMED_TIER_FIELD, _STREAMED_SUMMARY_FIELD), id="one_block_per_field"),
        pytest.param(
            tuple(json.dumps({name: value}) for name, value in _STREAMED_RISK_OBJECT.items()),
            id="one_partial_object_per_field",
        ),
    ],
)
def test_streamed_json_mode_split_answer_arrives_as_one_object_when_the_stream_ends_in_its_last_block(
    blocks: tuple[str, ...],
):
    message_start, *_ = _json_tool_events(())
    events = (
        message_start,
        *chain.from_iterable(_json_tool_block_events(index, encoded) for index, encoded in enumerate(blocks)),
    )[:-1]

    iterator = _cut_stream_iterator(True, iter(tuple(f"data: {json.dumps(event)}\n".encode() for event in events)))

    assert json.loads("".join(chunk.choices[0].delta.content or "" for chunk in iterator)) == _STREAMED_RISK_OBJECT


def test_streamed_json_mode_empty_object_then_field_blocks_arrives_as_one_object():
    blocks = ("{}", *(json.dumps({name: value}) for name, value in _STREAMED_RISK_OBJECT.items()))

    contents = _streamed_json_tool_blocks(blocks)

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT


def test_streamed_json_mode_partial_objects_that_repeat_a_field_keep_the_order_the_model_sent():
    blocks = (json.dumps({"tier": 3}), json.dumps({"tier": 4}))

    contents = _streamed_json_tool_blocks(blocks)

    assert "".join(contents) == "".join(blocks)


def test_streamed_json_mode_text_after_the_answer_is_dropped_like_the_non_streamed_reply():
    answer = json.dumps(_STREAMED_RISK_OBJECT)
    message_start, *_, message_delta = _json_tool_events(())
    text_block = (
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": " Done."}},
        {"type": "content_block_stop", "index": 1},
    )

    chunks = _json_mode_stream_chunks((message_start, *_json_tool_block_events(0, answer), *text_block, message_delta))

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == answer


def test_streamed_json_mode_envelope_whose_label_is_a_property_name_is_still_unwrapped():
    envelope = json.dumps({"$FUNCTION_NAME": "summary", "PARAMETER_VALUE": _STREAMED_RISK_OBJECT})

    contents = _streamed_json_tool_blocks((envelope,))

    assert json.loads("".join(contents)) == _STREAMED_RISK_OBJECT


_STREAMED_OPTIONAL_RISK_SCHEMA: Final = {
    "type": "object",
    "properties": {"tier": {"type": "integer"}, "summary": {"type": "string"}},
}


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(_STREAMED_OPTIONAL_RISK_SCHEMA, id="no_required_keys"),
        pytest.param(
            {**_STREAMED_OPTIONAL_RISK_SCHEMA, "additionalProperties": True}, id="no_required_keys_and_open_to_others"
        ),
    ],
)
@pytest.mark.parametrize(
    "leading_label",
    [
        pytest.param({}, id="field_name_label_first"),
        pytest.param({"$FUNCTION_NAME": RESPONSE_FORMAT_TOOL_NAME}, id="tool_name_label_first"),
        pytest.param({"$FUNCTION_NAME": "RiskAssessment"}, id="schema_name_label_first"),
        pytest.param({"$FUNCTION_NAME": "RiskAssessment", "$CALL": "first"}, id="two_text_labels_first"),
    ],
)
def test_streamed_json_mode_split_answer_arrives_as_one_object_when_the_schema_requires_no_key(
    schema: dict[str, object], leading_label: dict[str, str]
):
    blocks = tuple(
        json.dumps({**leading_label, "$PARAMETER_NAME": name, "$PARAMETER_VALUE": value})
        for name, value in _STREAMED_RISK_OBJECT.items()
    )

    contents = _streamed_json_tool_blocks(blocks, schema)

    assert json.loads(contents[-1]) == _STREAMED_RISK_OBJECT
    assert contents[:-1] == ("",) * (len(contents) - 1)


def _json_mode_stream_chunks(events: tuple[dict[str, object], ...]) -> tuple[ModelResponseStream, ...]:
    iterator = ModelResponseIterator(
        streaming_response=MagicMock(),
        sync_stream=True,
        json_mode=True,
        response_format_schema=response_format_schema(_STREAMED_RISK_SCHEMA),
    )
    return tuple(iterator.chunk_parser(event) for event in events)


def test_streamed_json_mode_answer_beside_a_client_tool_call_keeps_that_call_usable():
    answer = json.dumps(_STREAMED_RISK_OBJECT)
    message_start, *_, message_delta = _json_tool_events(())
    weather_call = (
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "toolu_weather", "name": "get_weather", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'},
        },
        {"type": "content_block_stop", "index": 1},
    )

    chunks = _json_mode_stream_chunks(
        (message_start, *_json_tool_block_events(0, answer), *weather_call, message_delta)
    )

    tool_calls = tuple(chain.from_iterable(chunk.choices[0].delta.tool_calls or () for chunk in chunks))
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == answer
    assert {call.index for call in tool_calls} == {0}
    assert tool_calls[0].function.name == "get_weather"
    assert "".join(call.function.arguments or "" for call in tool_calls) == '{"city": "Paris"}'
    assert chunks[-1].choices[0].finish_reason == "tool_calls"


def test_streamed_json_mode_answer_cut_at_max_tokens_ends_with_length():
    cut_answer = '{"tier": 3, "summ'
    *events, message_delta = _json_tool_events((cut_answer,))
    cut_message_delta = {**message_delta, "delta": {"stop_reason": "max_tokens", "stop_sequence": None}}

    chunks = _json_mode_stream_chunks((*events, cut_message_delta))

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == cut_answer
    assert chunks[-1].choices[0].finish_reason == "length"


@respx.mock
def test_anthropic_streaming_function_call_arguments_are_assembled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_tool_stream",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5-20251001",
                "content": [],
                "usage": {"input_tokens": 5, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_weather",
                "name": "get_current_weather",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"location":"Bos'},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": 'ton","unit":"fahrenheit"}'},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 7},
        },
        {"type": "message_stop"},
    )
    body: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            text=body,
            headers={"content-type": "text/event-stream"},
        )
    )
    messages: Final = [{"role": "user", "content": "Check the weather in Boston"}]
    stream: Final = litellm.completion(
        model="anthropic/claude-haiku-4-5-20251001",
        messages=messages,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "description": "Get the weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                            "unit": {"type": "string"},
                        },
                        "required": ["location", "unit"],
                    },
                },
            }
        ],
        stream=True,
        api_key="test-anthropic-key",
    )
    chunks: Final = tuple(stream)
    tool_call_deltas: Final = tuple(
        chain.from_iterable(chunk.choices[0].delta.tool_calls or () for chunk in chunks if chunk.choices)
    )
    assert tuple(tool_call.function.name for tool_call in tool_call_deltas if tool_call.function.name is not None) == (
        "get_current_weather",
    )
    arguments: Final = "".join(tool_call.function.arguments or "" for tool_call in tool_call_deltas)
    assert json.loads(arguments) == {"location": "Boston", "unit": "fahrenheit"}
    assembled: Final = litellm.stream_chunk_builder(chunks=list(chunks), messages=messages)
    assert assembled.choices[0].message.tool_calls[0].function.name == "get_current_weather"
    assert json.loads(assembled.choices[0].message.tool_calls[0].function.arguments) == {
        "location": "Boston",
        "unit": "fahrenheit",
    }
    assert assembled.choices[0].finish_reason == "tool_calls"


@respx.mock
def test_anthropic_streaming_invalid_key_maps_to_authentication_error() -> None:
    route: Final = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            401,
            json={
                "type": "error",
                "error": {
                    "type": "authentication_error",
                    "message": "invalid API key",
                },
            },
        )
    )

    with pytest.raises(litellm.AuthenticationError) as exc_info:
        litellm.completion(
            model="anthropic/claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": "Say hello"}],
            stream=True,
            api_key="bad-anthropic-key",
            max_retries=0,
        )

    assert exc_info.value.status_code == 401
    assert exc_info.value.llm_provider == "anthropic"
    assert route.calls.last.request.headers["x-api-key"] == "bad-anthropic-key"


def _message_stream_events(stop_reason: str, stop_details: dict | None) -> tuple[dict, ...]:
    return (
        {
            "type": "message_start",
            "message": {
                "id": ANTHROPIC_DOCS_REFUSAL_MESSAGE["id"],
                "type": "message",
                "role": "assistant",
                "model": ANTHROPIC_DOCS_REFUSAL_MESSAGE["model"],
                "content": [],
                "usage": {"input_tokens": 412, "output_tokens": 0},
            },
        },
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details},
            "usage": {"output_tokens": 0},
        },
        {"type": "message_stop"},
    )


def _assemble_stream(events: tuple[dict, ...]) -> litellm.ModelResponse:
    iterator: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    chunks: Final = [iterator.chunk_parser(event) for event in events]
    return litellm.stream_chunk_builder(chunks=chunks, messages=[{"role": "user", "content": "hi"}])


_STREAMED_WEB_SEARCH: Final = (
    {"type": "server_tool_use", "id": "srvtoolu_01Search", "name": "web_search", "input": {}},
    '{"query": "current Python version"}',
)
_STREAMED_SAVE_NOTE: Final = (
    {"type": "tool_use", "id": "toolu_01Note", "name": "save_note", "input": {}},
    '{"text": "started research"}',
)


def _streamed_tool_block(index: int, block: dict[str, object], partial_json: str) -> tuple[dict[str, object], ...]:
    return (
        {"type": "content_block_start", "index": index, "content_block": block},
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": partial_json},
        },
        {"type": "content_block_stop", "index": index},
    )


@pytest.mark.parametrize(
    "written_order",
    [
        pytest.param((_STREAMED_WEB_SEARCH, _STREAMED_SAVE_NOTE), id="search_then_tool_call"),
        pytest.param((_STREAMED_SAVE_NOTE, _STREAMED_WEB_SEARCH), id="tool_call_then_search"),
    ],
)
def test_streamed_unrun_web_search_is_replayed_in_the_order_claude_wrote_it(
    written_order: tuple[tuple[dict[str, object], str], ...],
) -> None:
    """Later signed thinking is bound to the order Claude wrote the two calls in, and a streamed
    reply has no index shared by a server call and a regular tool call to recover it from."""
    events: Final = (
        {"type": "message_start", "message": {"id": "msg_01", "role": "assistant", "content": [], "usage": {}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Both at once."}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "signed"}},
        {"type": "content_block_stop", "index": 0},
        *chain.from_iterable(
            _streamed_tool_block(index, block, partial_json)
            for index, (block, partial_json) in enumerate(written_order, start=1)
        ),
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}},
    )
    reply: Final = _assemble_stream(events).choices[0].message.model_dump()

    replayed: Final = anthropic_messages_pt(
        messages=[
            {"role": "user", "content": "Save a note, and search for the current Python version."},
            reply,
            {"role": "tool", "tool_call_id": "toolu_01Note", "content": "saved"},
        ],
        model="claude-opus-5-6",
        llm_provider="anthropic",
    )

    assert [(block["type"], block.get("id")) for block in replayed[1]["content"]] == [
        ("thinking", None),
        *((block["type"], block["id"]) for block, _ in written_order),
    ]


def test_streamed_refusal_stop_details_reach_the_assembled_message():
    stop_details: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]
    assembled: Final = _assemble_stream(_message_stream_events("refusal", stop_details))

    assert assembled.choices[0].finish_reason == "content_filter"
    provider_fields: Final = assembled.choices[0].message.provider_specific_fields
    assert provider_fields["stop_reason"] == "refusal"
    assert provider_fields["stop_details"] == stop_details


def test_streamed_refusal_explanation_reaches_the_client_as_the_message_refusal():
    stop_details: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]
    assembled: Final = _assemble_stream(_message_stream_events("refusal", stop_details))

    assert assembled.choices[0].message.refusal == stop_details["explanation"]


def test_streamed_refusal_without_an_explanation_sets_no_message_refusal():
    assembled: Final = _assemble_stream(
        _message_stream_events("refusal", {"type": "refusal", "category": "cyber", "explanation": None})
    )

    assert assembled.choices[0].message.get("refusal") is None


def _paused_search_stream_events() -> tuple[dict, ...]:
    message_start, message_delta, message_stop = _message_stream_events("pause_turn", None)
    return (
        message_start,
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "server_tool_use", "id": "srvtoolu_pending", "name": "web_search", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"query": "next city"}'},
        },
        {"type": "content_block_stop", "index": 0},
        {**message_delta, "delta": {"stop_reason": "pause_turn", "stop_sequence": None}},
        message_stop,
    )


def test_streamed_pause_turn_is_an_unfinished_turn_listing_the_query_it_will_run():
    assembled: Final = _assemble_stream(_paused_search_stream_events())

    assert assembled.choices[0].finish_reason == "length"
    provider_fields: Final = assembled.choices[0].message.provider_specific_fields
    assert provider_fields["stop_reason"] == "pause_turn"
    pending: Final = provider_fields["web_search_calls"]["srvtoolu_pending"]
    assert (pending.status, pending.action.query) == ("in_progress", "next city")


def test_streamed_end_turn_carries_no_stop_details():
    assembled: Final = _assemble_stream(_message_stream_events("end_turn", None))

    assert assembled.choices[0].finish_reason == "stop"
    provider_fields: Final = assembled.choices[0].message.provider_specific_fields or {}
    assert "stop_details" not in provider_fields
    assert "stop_reason" not in provider_fields


def test_message_start_surfaces_input_transformations_on_the_first_chunk() -> None:
    input_transformations: Final = [{"type": "thinking_block_binding", "count": 2}]
    chunk: Final = {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 1},
            "input_transformations": input_transformations,
        },
    }
    iterator: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    first_chunk: Final = iterator.chunk_parser(chunk=chunk)

    assert first_chunk.choices[0].delta.provider_specific_fields == {"input_transformations": input_transformations}
    assert first_chunk.model == "claude-sonnet-4-6"


def test_message_start_without_input_transformations_has_no_provider_specific_fields() -> None:
    chunk: Final = {
        "type": "message_start",
        "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6", "content": []},
    }
    iterator: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)

    assert iterator.chunk_parser(chunk=chunk).choices[0].delta.provider_specific_fields is None


def _anthropic_chat_request_for_bound_thinking(
    extra_headers: dict[str, str] | None, drop_params: bool | None = None
) -> httpx.Request:
    captured_requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_bound",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-4-8",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    thinking: Final = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        litellm.completion(
            model="anthropic/claude-opus-4-8",
            messages=[{"role": "user", "content": "Hello"}],
            api_key="test-key",
            client=client,
            thinking=thinking,
            extra_headers=extra_headers,
            drop_params=drop_params,
        )
    finally:
        client.close()
    assert thinking == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}
    return captured_requests[0]


def _anthropic_chat_body_for_bound_thinking(
    extra_headers: dict[str, str] | None, drop_params: bool | None = None
) -> dict[str, object]:
    return json.loads(_anthropic_chat_request_for_bound_thinking(extra_headers, drop_params).content)


def test_anthropic_chat_keeps_block_binding_when_the_final_header_carries_the_binding_beta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "true")
    body: Final = _anthropic_chat_body_for_bound_thinking(
        {"anthropic-beta": "thinking-binding-controls-2026-08-01"}, drop_params=True
    )
    assert body["thinking"] == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}


@pytest.mark.parametrize("drop_params", [True, False])
def test_anthropic_chat_adds_the_binding_beta_so_block_binding_is_kept(
    drop_params: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "true")
    monkeypatch.setattr(litellm, "drop_params", False)
    request: Final = _anthropic_chat_request_for_bound_thinking(None, drop_params=drop_params)
    assert json.loads(request.content)["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
    }
    assert "thinking-binding-controls-2026-08-01" in request.headers["anthropic-beta"].split(",")


def test_anthropic_chat_sends_block_binding_as_is_without_drop_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "true")
    monkeypatch.setattr(litellm, "drop_params", False)
    body: Final = _anthropic_chat_body_for_bound_thinking(None)
    assert body["thinking"] == {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}


class _AnthropicChatUpstream:
    def __init__(self) -> None:
        self.anthropic_beta: tuple[str, ...] = ()

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.anthropic_beta = tuple(request.headers.get_list("anthropic-beta"))
        return httpx.Response(
            200,
            json={
                "id": "msg_beta_row",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )


_BETAS_FOUNDRY_REJECTS_AND_ACCEPTS: Final = "advisor-tool-2026-03-01,thinking-binding-controls-2026-08-01"


@pytest.mark.parametrize(
    ("api_base", "forwarded_betas"),
    [
        pytest.param(
            "https://res.services.ai.azure.com/anthropic",
            frozenset({"thinking-binding-controls-2026-08-01"}),
            id="foundry",
        ),
        pytest.param(
            "https://res.cognitiveservices.azure.com/anthropic",
            frozenset({"thinking-binding-controls-2026-08-01"}),
            id="foundry-cognitiveservices",
        ),
        pytest.param(
            "https://res.openai.azure.com/anthropic",
            frozenset({"thinking-binding-controls-2026-08-01"}),
            id="foundry-openai",
        ),
        pytest.param(
            "https://api.anthropic.com",
            frozenset(_BETAS_FOUNDRY_REJECTS_AND_ACCEPTS.split(",")),
            id="anthropic",
        ),
    ],
)
def test_anthropic_chat_completion_picks_the_beta_row_by_api_base(
    monkeypatch: pytest.MonkeyPatch, api_base: str, forwarded_betas: frozenset[str]
) -> None:
    from litellm import anthropic_beta_headers_manager

    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
    monkeypatch.setattr(anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", None)
    upstream: Final = _AnthropicChatUpstream()
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream.respond)))
    try:
        litellm.completion(
            model="anthropic/claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Say ok"}],
            api_base=api_base,
            api_key="test-key",
            extra_headers={"anthropic-beta": _BETAS_FOUNDRY_REJECTS_AND_ACCEPTS},
            client=client,
        )
    finally:
        client.close()

    assert frozenset(",".join(upstream.anthropic_beta).split(",")) == forwarded_betas


def _fallback_chain_response(
    refusal_category: str | None, declined_output_tokens: int, final_refusal_category: str | None
) -> dict[str, object]:
    """Claude Fable 5 declines and Claude Opus 4.8 runs next, in the response shape of
    https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback (fetched 2026-11-03). A
    ``final_refusal_category`` makes Opus decline too, which ends the chain with its refusal"""
    served_output_tokens: Final = 264 if final_refusal_category is None else 0
    return {
        "id": "msg_01XFUDYJgAACzvnptvVoYEL",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-4-8",
        "content": [
            {
                "type": "fallback",
                "from": {"model": "claude-fable-5"},
                "to": {"model": "claude-opus-4-8"},
                "trigger": {"type": "refusal", "category": refusal_category},
            },
            *([{"type": "text", "text": "Hi! How can I help you today?"}] if final_refusal_category is None else []),
        ],
        "stop_reason": "end_turn" if final_refusal_category is None else "refusal",
        "stop_details": (
            None
            if final_refusal_category is None
            else {"type": "refusal", "category": final_refusal_category, "explanation": None}
        ),
        "usage": {
            "input_tokens": 412,
            "output_tokens": served_output_tokens,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "iterations": [
                {
                    "type": "message",
                    "model": "claude-fable-5",
                    "input_tokens": 535,
                    "output_tokens": declined_output_tokens,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
                {
                    "type": "fallback_message",
                    "model": "claude-opus-4-8",
                    "input_tokens": 412,
                    "output_tokens": served_output_tokens,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            ],
        },
    }


def _fallback_chain_stream(message: dict[str, object]) -> bytes:
    content: Final = message["content"]
    assert isinstance(content, list)
    events: Final = (
        {
            "type": "message_start",
            "message": {
                **message,
                "content": [],
                "stop_reason": None,
                "stop_details": None,
                "usage": {"input_tokens": 412, "output_tokens": 1},
            },
        },
        *chain.from_iterable(
            (
                {"type": "content_block_start", "index": index, "content_block": block},
                {"type": "content_block_stop", "index": index},
            )
            for index, block in enumerate(content)
        ),
        {
            "type": "message_delta",
            "delta": {"stop_reason": message["stop_reason"], "stop_details": message["stop_details"]},
            "usage": message["usage"],
        },
        {"type": "message_stop"},
    )
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def _fallback_chain_cost(message: dict[str, object], stream: bool) -> float:
    if not stream:
        client: Final = HTTPHandler(
            client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=message)))
        )
        try:
            response: Final = litellm.completion(
                model="anthropic/claude-fable-5",
                messages=[{"role": "user", "content": "Hello"}],
                api_key="test-key",
                client=client,
                max_tokens=300,
            )
        finally:
            client.close()
        return response._hidden_params["response_cost"]
    stream_client: Final = HTTPHandler(
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=_fallback_chain_stream(message)
                )
            )
        )
    )
    try:
        chunks: Final = list(
            litellm.completion(
                model="anthropic/claude-fable-5",
                messages=[{"role": "user", "content": "Hello"}],
                api_key="test-key",
                client=stream_client,
                max_tokens=300,
                stream=True,
            )
        )
    finally:
        stream_client.close()
    return litellm.completion_cost(completion_response=litellm.stream_chunk_builder(chunks))


def _attempt_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    prompt_cost, completion_cost = litellm.cost_per_token(
        model=model, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
    )
    return prompt_cost + completion_cost


@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize(
    ("refusal_category", "declined_output_tokens", "final_refusal_category", "billed_attempts"),
    [
        pytest.param("cyber", 0, None, (("claude-opus-4-8", 412, 264),), id="unbilled_refusal"),
        pytest.param("bio", 0, None, (("claude-fable-5", 535, 0), ("claude-opus-4-8", 412, 264)), id="billed_refusal"),
        pytest.param(None, 0, None, (("claude-opus-4-8", 412, 264),), id="refusal_without_a_category"),
        pytest.param(
            "cyber",
            37,
            None,
            (("claude-fable-5", 535, 37), ("claude-opus-4-8", 412, 264)),
            id="refusal_after_partial_output",
        ),
        pytest.param("cyber", 0, "bio", (("claude-opus-4-8", 412, 0),), id="every_model_declines_billed_last"),
        pytest.param("cyber", 0, "general_harms", (), id="every_model_declines_unbilled"),
    ],
)
def test_anthropic_chat_prices_each_server_side_fallback_attempt_at_its_own_model_rate(
    refusal_category: str | None,
    declined_output_tokens: int,
    final_refusal_category: str | None,
    billed_attempts: tuple[tuple[str, int, int], ...],
    stream: bool,
) -> None:
    """Billing rules from https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback (fetched
    2026-11-03): each attempt bills at its own model's rates, and a refusal before any output bills only for the
    bio, frontier_llm and reasoning_extraction categories"""
    message: Final = _fallback_chain_response(refusal_category, declined_output_tokens, final_refusal_category)

    cost: Final = _fallback_chain_cost(message, stream)

    assert cost == pytest.approx(sum(_attempt_cost(*attempt) for attempt in billed_attempts))


@pytest.mark.parametrize(
    ("refusal_category", "billed_input_tokens"),
    [pytest.param("bio", 535 + 412, id="billed_refusal"), pytest.param("cyber", 412, id="unbilled_refusal")],
)
@pytest.mark.parametrize(
    ("deployment_pricing", "priced_as"),
    [
        pytest.param({"input_cost_per_token": 1e-3, "output_cost_per_token": 2e-3}, None, id="deployment_prices"),
        pytest.param({"base_model": "anthropic/claude-haiku-5-5"}, "claude-haiku-5-5", id="base_model"),
    ],
)
def test_anthropic_chat_prices_a_whole_fallback_chain_by_the_deployment_pricing(
    refusal_category: str,
    billed_input_tokens: int,
    deployment_pricing: dict[str, object],
    priced_as: str | None,
) -> None:
    message: Final = _fallback_chain_response(refusal_category, 0, None)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "fable",
                "litellm_params": {"model": "anthropic/claude-fable-5", "api_key": "test-key", **deployment_pricing},
            }
        ]
    )
    client: Final = HTTPHandler(
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=message)))
    )
    try:
        response: Final = router.completion(
            model="fable", messages=[{"role": "user", "content": "Hello"}], client=client, max_tokens=300
        )
    finally:
        client.close()
    expected: Final = (
        billed_input_tokens * 1e-3 + 264 * 2e-3
        if priced_as is None
        else _attempt_cost(priced_as, billed_input_tokens, 264)
    )

    assert response._hidden_params["response_cost"] == pytest.approx(expected)


_ANTHROPIC_WIRE_REJECTION: Final = (
    b'{"type":"error","error":{"type":"invalid_request_error","message":"wire says no"},"request_id":"req_wire"}'
)
_ANTHROPIC_WIRE_SECRET: Final = "sk-ant-wire-secret-value"


class _UnreadAnthropicBody(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __iter__(self):
        yield _ANTHROPIC_WIRE_REJECTION

    async def __aiter__(self):
        yield _ANTHROPIC_WIRE_REJECTION


def _anthropic_rejection(stream: bool) -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda _request: (
            httpx.Response(400, stream=_UnreadAnthropicBody())
            if stream
            else httpx.Response(400, content=_ANTHROPIC_WIRE_REJECTION)
        )
    )


def _assert_exposes_anthropic_rejection(error: litellm.BadRequestError) -> None:
    assert error.response.status_code == 400
    assert error.response.text == _ANTHROPIC_WIRE_REJECTION.decode()
    assert error.response.json() == json.loads(_ANTHROPIC_WIRE_REJECTION)
    assert "x-api-key" not in error.response.request.headers
    assert _ANTHROPIC_WIRE_SECRET not in repr(error.response.request.headers.raw)


@pytest.mark.parametrize("stream", [False, True])
def test_completion_error_exposes_the_anthropic_reply(stream: bool):
    client: Final = HTTPHandler()
    client.client = httpx.Client(transport=_anthropic_rejection(stream))

    with pytest.raises(litellm.BadRequestError) as caught:
        litellm.completion(
            model="anthropic/claude-sonnet-4-5",
            messages=[{"role": "user", "content": "hi"}],
            api_key=_ANTHROPIC_WIRE_SECRET,
            stream=stream,
            client=client,
        )

    _assert_exposes_anthropic_rejection(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_acompletion_error_exposes_the_anthropic_reply(stream: bool):
    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=_anthropic_rejection(stream))

    with pytest.raises(litellm.BadRequestError) as caught:
        await litellm.acompletion(
            model="anthropic/claude-sonnet-4-5",
            messages=[{"role": "user", "content": "hi"}],
            api_key=_ANTHROPIC_WIRE_SECRET,
            stream=stream,
            client=client,
        )

    _assert_exposes_anthropic_rejection(caught.value)


_LATIN1_REJECTION: Final = '{"type":"error","error":{"type":"invalid_request_error","message":"Café bad"}}'


async def _complete_against(transport: httpx.MockTransport, stream: bool, is_async: bool) -> None:
    call: Final = {
        "model": "anthropic/claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "hi"}],
        "api_key": _ANTHROPIC_WIRE_SECRET,
        "stream": stream,
    }
    if is_async:
        await litellm.acompletion(**call, client=AsyncHTTPHandler(transport=transport))
    litellm.completion(**call, client=HTTPHandler(client=httpx.Client(transport=transport)))


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("is_async", [False, True])
async def test_an_error_body_reads_by_its_declared_charset_streamed_or_not(stream: bool, is_async: bool):
    transport: Final = httpx.MockTransport(
        lambda _request: httpx.Response(
            400,
            content=_LATIN1_REJECTION.encode("latin-1"),
            headers={"content-type": "application/json; charset=iso-8859-1"},
        )
    )

    with pytest.raises(litellm.BadRequestError) as caught:
        await _complete_against(transport, stream=stream, is_async=is_async)

    assert "Café bad" in str(caught.value)


def test_make_sync_call_exposes_a_rejection_the_client_returned_without_raising():
    request: Final = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client: Final = MagicMock()
    client.post.return_value = httpx.Response(400, content=_ANTHROPIC_WIRE_REJECTION, request=request)

    with pytest.raises(AnthropicError) as caught:
        make_sync_call(
            client=client,
            api_base="https://api.anthropic.com/v1/messages",
            headers={},
            data="{}",
            model="claude-sonnet-4-5",
            messages=[],
            logging_obj=MagicMock(),
            timeout=None,
            json_mode=False,
        )

    assert caught.value.response.json() == json.loads(_ANTHROPIC_WIRE_REJECTION)


_TOOL_USE_ID_REJECTION: Final = "messages.1.content.0.tool_use.id: String should match pattern '^[a-zA-Z0-9_-]+$'"
_BASH_TOOL: Final = {
    "type": "function",
    "function": {"name": "Bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}},
}
_KIMI_TOOL_ROUND: Final = [
    {"role": "user", "content": "run ls"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "functions.Bash:0",
                "type": "function",
                "function": {"name": "Bash", "arguments": '{"command": "ls"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "functions.Bash:0", "content": "README.md"},
]
_DONE_MESSAGE: Final = {
    "id": "msg_done",
    "type": "message",
    "role": "assistant",
    "model": "kimi-k2",
    "content": [{"type": "text", "text": "done"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


def _done_stream() -> bytes:
    events: Final = (
        ("message_start", {"type": "message_start", "message": {**_DONE_MESSAGE, "content": []}}),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        ),
        ("message_stop", {"type": "message_stop"}),
    )
    return "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode()


def _sent_tool_use_ids(request: httpx.Request) -> tuple[str, str]:
    assistant, results = json.loads(request.content)["messages"][1:3]
    return (
        next(block["id"] for block in assistant["content"] if block["type"] == "tool_use"),
        next(block["tool_use_id"] for block in results["content"] if block["type"] == "tool_result"),
    )


_KIMI_FUNCTION_RESULT_ROUND: Final = [
    *_KIMI_TOOL_ROUND[:2],
    {"role": "function", "name": "Bash", "tool_call_id": "functions.Bash:0", "content": "README.md"},
]


@pytest.mark.parametrize(
    "messages", [_KIMI_TOOL_ROUND, _KIMI_FUNCTION_RESULT_ROUND], ids=["tool-result", "function-result"]
)
@pytest.mark.parametrize(
    ("api_base", "sent_id"),
    [
        pytest.param("http://vllm.test", "functions.Bash:0", id="vllm-base"),
        pytest.param(None, "functions_Bash_0", id="anthropics-own-api"),
    ],
)
def test_anthropic_chat_renames_tool_call_ids_only_for_an_upstream_that_enforces_anthropics_pattern(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    api_base: str | None,
    sent_id: str,
    messages: list[dict[str, object]],
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    route: Final = respx_mock.post(url__regex=r"/v1/messages").mock(
        return_value=httpx.Response(200, json=_DONE_MESSAGE)
    )

    litellm.completion(
        model="anthropic/kimi-k2", messages=messages, tools=[_BASH_TOOL], api_base=api_base, api_key="sk-test"
    )

    assert _sent_tool_use_ids(route.calls.last.request) == (sent_id, sent_id)


def test_anthropic_chat_sends_an_empty_tool_call_id_as_the_fallback_id_to_a_backend_that_keeps_ids(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    route: Final = respx_mock.post("http://vllm.test/v1/messages").mock(
        return_value=httpx.Response(200, json=_DONE_MESSAGE)
    )
    assistant, tool_result = _KIMI_TOOL_ROUND[1:3]
    empty_id_round: Final = [
        _KIMI_TOOL_ROUND[0],
        {**assistant, "tool_calls": [{**assistant["tool_calls"][0], "id": ""}]},
        {**tool_result, "tool_call_id": ""},
    ]

    litellm.completion(
        model="anthropic/kimi-k2",
        messages=empty_id_round,
        tools=[_BASH_TOOL],
        api_base="http://vllm.test",
        api_key="sk-test",
    )

    assert _sent_tool_use_ids(route.calls.last.request) == ("tool_use_id", "tool_use_id")


def test_anthropic_chat_keeps_tool_call_ids_when_the_global_api_base_points_at_another_backend(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setattr(litellm, "api_base", "http://vllm.test")
    route: Final = respx_mock.post("http://vllm.test/v1/messages").mock(
        return_value=httpx.Response(200, json=_DONE_MESSAGE)
    )

    litellm.completion(model="anthropic/kimi-k2", messages=_KIMI_TOOL_ROUND, tools=[_BASH_TOOL], api_key="sk-test")

    assert _sent_tool_use_ids(route.calls.last.request) == ("functions.Bash:0", "functions.Bash:0")


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize(
    ("rejection", "sent_ids"),
    [
        pytest.param(_TOOL_USE_ID_REJECTION, ["functions.Bash:0", "functions_Bash_0"], id="tool-use-id-pattern"),
        pytest.param("messages: text content blocks must be non-empty", ["functions.Bash:0"], id="other-400"),
    ],
)
async def test_anthropic_chat_retries_once_with_renamed_tool_call_ids_when_the_upstream_rejects_them(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, stream: bool, rejection: str, sent_ids: list[str]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    success: Final = (
        httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_done_stream())
        if stream
        else httpx.Response(200, json=_DONE_MESSAGE)
    )
    with respx.mock as upstream:
        route: Final = upstream.post("http://gateway.test/v1/messages").mock(
            side_effect=[
                httpx.Response(
                    400, json={"type": "error", "error": {"type": "invalid_request_error", "message": rejection}}
                ),
                success,
            ]
        )
        request: Final = {
            "model": "anthropic/sonnet-prod",
            "messages": _KIMI_TOOL_ROUND,
            "tools": [_BASH_TOOL],
            "api_base": "http://gateway.test",
            "api_key": "sk-test",
            "stream": stream,
        }
        try:
            response: Final = await litellm.acompletion(**request) if is_async else litellm.completion(**request)
            if stream:
                _ = [chunk async for chunk in response] if is_async else list(response)
        except litellm.BadRequestError:
            pass

    assert [_sent_tool_use_ids(call.request)[0] for call in route.calls] == sent_ids
    assert [_sent_tool_use_ids(call.request)[1] for call in route.calls] == sent_ids


_MISSING_SIGNATURE_REJECTION: Final = "messages.1.content.0.thinking.signature: Field required"


@pytest.fixture
def gateway_base() -> str:
    return f"http://gateway-{uuid.uuid4().hex}.test"


def _rejection(message: str) -> httpx.Response:
    return httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": message}})


def _schema_rejection() -> httpx.Response:
    return httpx.Response(
        422,
        json={"detail": [{"loc": ["body", "messages", 1, "content", 0, "signature"], "msg": "Field required"}]},
    )


async def _replies(
    request: dict[str, object], is_async: bool, stream: bool
) -> list[litellm.ModelResponse | ModelResponseStream]:
    response: Final = await litellm.acompletion(**request) if is_async else litellm.completion(**request)
    if not stream:
        return [response]
    return [chunk async for chunk in response] if is_async else list(response)


async def _completion_outcome(request: dict[str, object], is_async: bool, stream: bool) -> str:
    try:
        replies: Final = await _replies(request, is_async=is_async, stream=stream)
    except litellm.BadRequestError:
        return "rejected"
    finish_reasons: Final = {choice.finish_reason for choice in chain.from_iterable(reply.choices for reply in replies)}
    return "answered" if "stop" in finish_reasons else f"unfinished {sorted(map(str, finish_reasons))}"


def _sent_assistant_block_types(request: httpx.Request) -> list[str]:
    return [block["type"] for block in json.loads(request.content)["messages"][1]["content"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize(
    ("assistant_reasoning", "rejection", "rejected_again", "sent_blocks", "outcome"),
    [
        pytest.param(
            {"reasoning_content": "I should list the files."},
            partial(_rejection, _MISSING_SIGNATURE_REJECTION),
            False,
            [["thinking", "tool_use"], ["tool_use"]],
            "answered",
            id="unsigned-reasoning-rejected",
        ),
        pytest.param(
            {"reasoning_content": "I should list the files."},
            partial(_rejection, "Upstream rejected the request"),
            False,
            [["thinking", "tool_use"], ["tool_use"]],
            "answered",
            id="reworded-400",
        ),
        pytest.param(
            {"reasoning_content": "I should list the files."},
            _schema_rejection,
            False,
            [["thinking", "tool_use"], ["tool_use"]],
            "answered",
            id="schema-422",
        ),
        pytest.param(
            {"reasoning_content": "I should list the files."},
            partial(_rejection, "messages: text content blocks must be non-empty"),
            True,
            [["thinking", "tool_use"], ["tool_use"]],
            "rejected",
            id="400-not-caused-by-thinking",
        ),
        pytest.param(
            {"thinking_blocks": [{"type": "thinking", "thinking": "I should list the files.", "signature": "bad"}]},
            partial(_rejection, "messages.1.content.0: Invalid `signature` in `thinking` block"),
            False,
            [["thinking", "tool_use"]],
            "rejected",
            id="signed-block-rejected",
        ),
    ],
)
async def test_anthropic_chat_resends_without_unsigned_thinking_when_the_upstream_rejects_the_request(
    monkeypatch: pytest.MonkeyPatch,
    is_async: bool,
    stream: bool,
    assistant_reasoning: dict[str, object],
    rejection: Callable[[], httpx.Response],
    rejected_again: bool,
    sent_blocks: list[list[str]],
    outcome: str,
    gateway_base: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    success: Final = (
        httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_done_stream())
        if stream
        else httpx.Response(200, json=_DONE_MESSAGE)
    )
    tool_round: Final = [_KIMI_TOOL_ROUND[0], {**_KIMI_TOOL_ROUND[1], **assistant_reasoning}, _KIMI_TOOL_ROUND[2]]
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[
                rejection(),
                rejection() if rejected_again else success,
            ]
        )
        request: Final = {
            "model": "anthropic/sonnet-prod",
            "messages": tool_round,
            "tools": [_BASH_TOOL],
            "api_base": gateway_base,
            "api_key": "sk-test",
            "stream": stream,
        }
        observed: Final = await _completion_outcome(request, is_async=is_async, stream=stream)

    assert observed == outcome
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == sent_blocks


@pytest.mark.parametrize(
    "rejections",
    [
        pytest.param((_MISSING_SIGNATURE_REJECTION, _TOOL_USE_ID_REJECTION), id="thinking-then-tool-ids"),
        pytest.param((_TOOL_USE_ID_REJECTION, _MISSING_SIGNATURE_REJECTION), id="tool-ids-then-thinking"),
    ],
)
def test_anthropic_chat_repairs_both_rejections_when_the_upstream_reports_them_one_at_a_time(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, rejections: tuple[str, str], gateway_base: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(f"{gateway_base}/v1/messages").mock(
        side_effect=[
            *map(_rejection, rejections),
            httpx.Response(200, json=_DONE_MESSAGE),
        ]
    )
    tool_round: Final = [
        _KIMI_TOOL_ROUND[0],
        {**_KIMI_TOOL_ROUND[1], "reasoning_content": "I should list the files."},
        _KIMI_TOOL_ROUND[2],
    ]

    response: Final = litellm.completion(
        model="anthropic/sonnet-prod",
        messages=tool_round,
        tools=[_BASH_TOOL],
        api_base=gateway_base,
        api_key="sk-test",
    )

    assert response.choices[0].finish_reason == "stop"
    assert _sent_assistant_block_types(route.calls.last.request) == ["tool_use"]
    assert _sent_tool_use_ids(route.calls.last.request) == ("functions_Bash_0", "functions_Bash_0")


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_anthropic_chat_leaves_unsigned_thinking_out_of_later_turns_to_the_model_that_rejected_it(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, gateway_base: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    tool_round: Final = [
        _KIMI_TOOL_ROUND[0],
        {**_KIMI_TOOL_ROUND[1], "reasoning_content": "I should list the files."},
        _KIMI_TOOL_ROUND[2],
    ]
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[
                _rejection(_MISSING_SIGNATURE_REJECTION),
                *(httpx.Response(200, json=_DONE_MESSAGE) for _ in range(3)),
            ]
        )
        outcomes: Final = [
            await _completion_outcome(
                {
                    "model": model,
                    "messages": tool_round,
                    "tools": [_BASH_TOOL],
                    "api_base": gateway_base,
                    "api_key": "sk-test",
                },
                is_async=is_async,
                stream=False,
            )
            for model in ("anthropic/sonnet-prod", "anthropic/sonnet-prod", "anthropic/kimi-prod")
        ]

    assert outcomes == ["answered", "answered", "answered"]
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [
        ["thinking", "tool_use"],
        ["tool_use"],
        ["tool_use"],
        ["thinking", "tool_use"],
    ]


_ENABLED_THINKING: Final = {"type": "enabled", "budget_tokens": 1024}


def _sent_blocks_and_thinking(request: httpx.Request) -> tuple[list[str], object]:
    return _sent_assistant_block_types(request), json.loads(request.content).get("thinking")


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("modify_params", "thinking_without_unsigned_blocks"),
    [
        pytest.param(True, None, id="modify-params"),
        pytest.param(False, _ENABLED_THINKING, id="no-modify-params"),
    ],
)
async def test_anthropic_chat_drops_thinking_like_the_merge_base_when_no_thinking_block_is_left_for_tool_use(
    monkeypatch: pytest.MonkeyPatch,
    is_async: bool,
    modify_params: bool,
    thinking_without_unsigned_blocks: object,
    gateway_base: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    tool_round: Final = [
        _KIMI_TOOL_ROUND[0],
        {**_KIMI_TOOL_ROUND[1], "reasoning_content": "I should list the files."},
        _KIMI_TOOL_ROUND[2],
    ]
    request: Final = {
        "model": "anthropic/house-model",
        "messages": tool_round,
        "tools": [_BASH_TOOL],
        "thinking": _ENABLED_THINKING,
        "allowed_openai_params": ["thinking"],
        "max_tokens": 4096,
        "api_base": gateway_base,
        "api_key": "sk-test",
    }
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[
                _rejection(_MISSING_SIGNATURE_REJECTION),
                *(httpx.Response(200, json=_DONE_MESSAGE) for _ in range(2)),
            ]
        )
        outcomes: Final = [await _completion_outcome(request, is_async=is_async, stream=False) for _ in range(2)]

    assert outcomes == ["answered", "answered"]
    assert [_sent_blocks_and_thinking(call.request) for call in route.calls] == [
        (["thinking", "tool_use"], _ENABLED_THINKING),
        (["tool_use"], thinking_without_unsigned_blocks),
        (["tool_use"], thinking_without_unsigned_blocks),
    ]


_CLEAR_THINKING_CONTEXT_MANAGEMENT: Final = {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}


def _sent_thinking_and_context_management(request: httpx.Request) -> tuple[object, object]:
    body: Final = json.loads(request.content)
    return body.get("thinking"), body.get("context_management")


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("modify_params", "resent_thinking_and_context_management"),
    [
        pytest.param(True, (None, None), id="thinking-dropped"),
        pytest.param(False, (_ENABLED_THINKING, _CLEAR_THINKING_CONTEXT_MANAGEMENT), id="thinking-kept"),
    ],
)
async def test_anthropic_chat_drops_the_clear_thinking_edit_with_the_thinking_the_unsigned_thinking_resend_drops(
    monkeypatch: pytest.MonkeyPatch,
    is_async: bool,
    modify_params: bool,
    resent_thinking_and_context_management: tuple[object, object],
    gateway_base: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    tool_round: Final = [
        _KIMI_TOOL_ROUND[0],
        {**_KIMI_TOOL_ROUND[1], "reasoning_content": "I should list the files."},
        _KIMI_TOOL_ROUND[2],
    ]
    request: Final = {
        "model": "anthropic/house-model",
        "messages": tool_round,
        "tools": [_BASH_TOOL],
        "thinking": _ENABLED_THINKING,
        "context_management": _CLEAR_THINKING_CONTEXT_MANAGEMENT,
        "allowed_openai_params": ["thinking"],
        "max_tokens": 4096,
        "api_base": gateway_base,
        "api_key": "sk-test",
    }
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[
                _rejection(_MISSING_SIGNATURE_REJECTION),
                *(httpx.Response(200, json=_DONE_MESSAGE) for _ in range(2)),
            ]
        )
        outcomes: Final = [await _completion_outcome(request, is_async=is_async, stream=False) for _ in range(2)]

    assert outcomes == ["answered", "answered"]
    assert [_sent_thinking_and_context_management(call.request) for call in route.calls] == [
        (_ENABLED_THINKING, _CLEAR_THINKING_CONTEXT_MANAGEMENT),
        resent_thinking_and_context_management,
        resent_thinking_and_context_management,
    ]


def test_anthropic_chat_keeps_sending_unsigned_thinking_after_a_rejection_that_does_not_name_it(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, gateway_base: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(f"{gateway_base}/v1/messages").mock(
        side_effect=[
            _rejection("prompt is too long: 200001 tokens > 200000 maximum"),
            httpx.Response(200, json=_DONE_MESSAGE),
            httpx.Response(200, json=_DONE_MESSAGE),
        ]
    )
    tool_round: Final = [
        _KIMI_TOOL_ROUND[0],
        {**_KIMI_TOOL_ROUND[1], "reasoning_content": "I should list the files."},
        _KIMI_TOOL_ROUND[2],
    ]

    for _ in range(2):
        litellm.completion(
            model="anthropic/kimi-prod",
            messages=tool_round,
            tools=[_BASH_TOOL],
            api_base=gateway_base,
            api_key="sk-test",
        )

    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [
        ["thinking", "tool_use"],
        ["tool_use"],
        ["thinking", "tool_use"],
    ]


def test_anthropic_chat_does_not_cache_rejection_for_must_contain_thinking_or_failed_retry(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, gateway_base: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    tool_round: Final = [
        _KIMI_TOOL_ROUND[0],
        {**_KIMI_TOOL_ROUND[1], "reasoning_content": "I should list the files."},
        _KIMI_TOOL_ROUND[2],
    ]
    must_contain_route: Final = respx_mock.post(f"{gateway_base}/must-contain/v1/messages").mock(
        side_effect=[
            _rejection("messages.1.content.0.thinking: each thinking block must contain thinking"),
            httpx.Response(200, json=_DONE_MESSAGE),
            httpx.Response(200, json=_DONE_MESSAGE),
        ]
    )
    for _ in range(2):
        litellm.completion(
            model="anthropic/kimi-prod",
            messages=tool_round,
            tools=[_BASH_TOOL],
            api_base=f"{gateway_base}/must-contain",
            api_key="route-must-contain",
        )
    assert [_sent_assistant_block_types(call.request) for call in must_contain_route.calls] == [
        ["thinking", "tool_use"],
        ["tool_use"],
        ["thinking", "tool_use"],
    ]

    failed_retry_route: Final = respx_mock.post(f"{gateway_base}/failed-retry/v1/messages").mock(
        side_effect=[
            _rejection(_MISSING_SIGNATURE_REJECTION),
            _rejection("messages.1.content.0: Invalid `signature` in `thinking` block"),
            httpx.Response(200, json=_DONE_MESSAGE),
        ]
    )
    with pytest.raises(litellm.BadRequestError):
        litellm.completion(
            model="anthropic/kimi-prod",
            messages=tool_round,
            tools=[_BASH_TOOL],
            api_base=f"{gateway_base}/failed-retry",
            api_key="route-failed-retry",
        )
    litellm.completion(
        model="anthropic/kimi-prod",
        messages=tool_round,
        tools=[_BASH_TOOL],
        api_base=f"{gateway_base}/failed-retry",
        api_key="route-failed-retry",
    )
    assert [_sent_assistant_block_types(call.request) for call in failed_retry_route.calls] == [
        ["thinking", "tool_use"],
        ["tool_use"],
        ["thinking", "tool_use"],
    ]


def test_anthropic_chat_scopes_unsigned_thinking_rejection_cache_by_credentials(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, gateway_base: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    tool_round: Final = [
        _KIMI_TOOL_ROUND[0],
        {**_KIMI_TOOL_ROUND[1], "reasoning_content": "I should list the files."},
        _KIMI_TOOL_ROUND[2],
    ]
    route: Final = respx_mock.post(f"{gateway_base}/v1/messages").mock(
        side_effect=[
            _rejection(_MISSING_SIGNATURE_REJECTION),
            httpx.Response(200, json=_DONE_MESSAGE),
            httpx.Response(200, json=_DONE_MESSAGE),
            httpx.Response(200, json=_DONE_MESSAGE),
        ]
    )
    litellm.completion(
        model="anthropic/shared-alias",
        messages=tool_round,
        tools=[_BASH_TOOL],
        api_base=gateway_base,
        api_key="route-a-cred",
    )
    litellm.completion(
        model="anthropic/shared-alias",
        messages=tool_round,
        tools=[_BASH_TOOL],
        api_base=gateway_base,
        api_key="route-a-cred",
    )
    litellm.completion(
        model="anthropic/shared-alias",
        messages=tool_round,
        tools=[_BASH_TOOL],
        api_base=gateway_base,
        api_key="route-b-cred",
    )
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [
        ["thinking", "tool_use"],
        ["tool_use"],
        ["tool_use"],
        ["thinking", "tool_use"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize(
    ("later_rejection", "later_sent_blocks", "later_outcome"),
    [
        pytest.param(
            "Invalid request: unsupported image format: text/plain",
            [["thinking", "tool_use"]],
            "rejected",
            id="unrelated-400",
        ),
        pytest.param(
            _MISSING_SIGNATURE_REJECTION,
            [["thinking", "tool_use"], ["tool_use"]],
            "answered",
            id="named-signature-400",
        ),
    ],
)
async def test_anthropic_chat_resends_to_a_model_that_answered_unsigned_thinking_only_when_the_error_names_it(
    monkeypatch: pytest.MonkeyPatch,
    is_async: bool,
    stream: bool,
    later_rejection: str,
    later_sent_blocks: list[list[str]],
    later_outcome: str,
    gateway_base: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    def success() -> httpx.Response:
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_done_stream())
        return httpx.Response(200, json=_DONE_MESSAGE)

    tool_round: Final = [
        _KIMI_TOOL_ROUND[0],
        {**_KIMI_TOOL_ROUND[1], "reasoning_content": "I should list the files."},
        _KIMI_TOOL_ROUND[2],
    ]
    request: Final = {
        "model": "anthropic/kimi-prod",
        "messages": tool_round,
        "tools": [_BASH_TOOL],
        "api_base": gateway_base,
        "api_key": "sk-test",
        "stream": stream,
    }
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[success(), _rejection(later_rejection), success()]
        )
        outcomes: Final = [await _completion_outcome(request, is_async=is_async, stream=stream) for _ in range(2)]

    assert outcomes == ["answered", later_outcome]
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [
        ["thinking", "tool_use"],
        *later_sent_blocks,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rejection",
    [partial(_rejection, "Upstream rejected the request"), _schema_rejection],
    ids=["reworded-400", "schema-422"],
)
async def test_anthropic_chat_tells_the_admin_to_set_base_model_when_it_resends_after_an_unnamed_rejection(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    rejection: Callable[[], httpx.Response],
    gateway_base: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    tool_round: Final = [
        _KIMI_TOOL_ROUND[0],
        {**_KIMI_TOOL_ROUND[1], "reasoning_content": "I should list the files."},
        _KIMI_TOOL_ROUND[2],
    ]
    request: Final = {
        "model": "anthropic/house-model",
        "messages": tool_round,
        "tools": [_BASH_TOOL],
        "api_base": gateway_base,
        "api_key": "sk-test",
    }
    with respx.mock as upstream, caplog.at_level(logging.WARNING, logger="LiteLLM"):
        upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[rejection(), httpx.Response(200, json=_DONE_MESSAGE)]
        )
        outcome: Final = await _completion_outcome(request, is_async=False, stream=False)

    base_model_hints: Final = [record.getMessage() for record in caplog.records if "base_model" in record.getMessage()]
    assert outcome == "answered"
    assert len(base_model_hints) == 1
    assert "house-model" in base_model_hints[0]
    assert gateway_base.removeprefix("http://") in base_model_hints[0]


_IMAGE_REJECTION: Final = "Invalid request: failed to decode image: invalid or unsupported image format"


def _rate_limited() -> httpx.Response:
    return httpx.Response(
        429, json={"type": "error", "error": {"type": "rate_limit_error", "message": "Rate limit reached for requests"}}
    )


def _server_error() -> httpx.Response:
    return httpx.Response(500, json={"type": "error", "error": {"type": "api_error", "message": "Internal server error"}})


def _unsigned_reasoning_request(gateway_base: str, stream: bool) -> dict[str, object]:
    return {
        "model": "anthropic/kimi-prod",
        "messages": [
            _KIMI_TOOL_ROUND[0],
            {**_KIMI_TOOL_ROUND[1], "reasoning_content": "I should list the files."},
            _KIMI_TOOL_ROUND[2],
        ],
        "tools": [_BASH_TOOL],
        "api_base": gateway_base,
        "api_key": "<API_KEY>",
        "stream": stream,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize(
    "resend_failure",
    [
        pytest.param(_rate_limited, id="429"),
        pytest.param(_server_error, id="500"),
    ],
)
async def test_anthropic_chat_raises_the_hosts_first_answer_when_the_guessed_resend_without_unsigned_thinking_fails(
    monkeypatch: pytest.MonkeyPatch,
    is_async: bool,
    stream: bool,
    resend_failure: Callable[[], httpx.Response | Exception],
    gateway_base: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[_rejection(_IMAGE_REJECTION), resend_failure()]
        )
        with pytest.raises(litellm.BadRequestError) as raised:
            _ = await _replies(_unsigned_reasoning_request(gateway_base, stream), is_async=is_async, stream=stream)

    assert raised.value.status_code == 400
    assert _IMAGE_REJECTION in str(raised.value)
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [["thinking", "tool_use"], ["tool_use"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize(
    ("resend_rejection", "raised"),
    [
        pytest.param(
            partial(_rejection, "Could not process image"), litellm.BadRequestError, id="400-for-another-reason"
        ),
        pytest.param(
            partial(_rejection, "prompt is too long: 250000 tokens > 200000 maximum"),
            litellm.ContextWindowExceededError,
            id="prompt-too-long",
        ),
    ],
)
async def test_anthropic_chat_raises_the_resends_own_rejection_when_the_guessed_resend_is_rejected_again(
    monkeypatch: pytest.MonkeyPatch,
    is_async: bool,
    stream: bool,
    resend_rejection: Callable[[], httpx.Response],
    raised: type[litellm.BadRequestError],
    gateway_base: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    resend_answer: Final = resend_rejection()
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[_rejection("Upstream rejected the request"), resend_answer]
        )
        with pytest.raises(raised) as caught:
            _ = await _replies(_unsigned_reasoning_request(gateway_base, stream), is_async=is_async, stream=stream)

    assert json.loads(resend_answer.content)["error"]["message"] in str(caught.value)
    assert "Upstream rejected the request" not in str(caught.value)
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [["thinking", "tool_use"], ["tool_use"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
async def test_anthropic_chat_raises_the_timeout_when_the_guessed_resend_times_out(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, stream: bool, gateway_base: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[_rejection(_IMAGE_REJECTION), httpx.ReadTimeout("The read operation timed out")]
        )
        with pytest.raises(litellm.Timeout) as caught:
            _ = await _replies(_unsigned_reasoning_request(gateway_base, stream), is_async=is_async, stream=stream)

    assert _IMAGE_REJECTION not in str(caught.value)
    assert _provider_billed_the_failure(caught.value)
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [["thinking", "tool_use"], ["tool_use"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
async def test_anthropic_chat_raises_the_gateway_timeout_when_the_guessed_resend_gets_a_504(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, stream: bool, gateway_base: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    gateway_timeout: Final = httpx.Response(
        504, json={"type": "error", "error": {"type": "timeout_error", "message": "Gateway timed out"}}
    )
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[_rejection(_IMAGE_REJECTION), gateway_timeout]
        )
        with pytest.raises(litellm.Timeout) as caught:
            _ = await _replies(_unsigned_reasoning_request(gateway_base, stream), is_async=is_async, stream=stream)

    assert _IMAGE_REJECTION not in str(caught.value)
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [["thinking", "tool_use"], ["tool_use"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("resend_failure", [_rate_limited, _server_error], ids=["429", "500"])
async def test_anthropic_chat_raises_the_resends_own_error_once_a_guessed_resend_has_answered_for_that_host(
    monkeypatch: pytest.MonkeyPatch,
    is_async: bool,
    resend_failure: Callable[[], httpx.Response],
    gateway_base: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    request: Final = _unsigned_reasoning_request(gateway_base, stream=False)
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[
                _rejection("Invalid Anthropic Messages API request"),
                httpx.Response(200, json=_DONE_MESSAGE),
                _rejection("Invalid Anthropic Messages API request"),
                resend_failure(),
            ]
        )
        answered: Final = await _replies(request, is_async=is_async, stream=False)
        with pytest.raises((litellm.RateLimitError, litellm.InternalServerError)) as caught:
            _ = await _replies(request, is_async=is_async, stream=False)

    assert answered[0].choices[0].message.content == "done"
    assert caught.value.status_code == resend_failure().status_code
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [
        ["thinking", "tool_use"],
        ["tool_use"],
        ["thinking", "tool_use"],
        ["tool_use"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("resend_failure", [_rate_limited, _server_error], ids=["429", "500"])
async def test_anthropic_chat_raises_the_resends_own_error_for_a_key_whose_host_answered_a_guessed_resend_to_another_key(
    monkeypatch: pytest.MonkeyPatch,
    is_async: bool,
    resend_failure: Callable[[], httpx.Response],
    gateway_base: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    request: Final = _unsigned_reasoning_request(gateway_base, stream=False)
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[
                _rejection("Invalid Anthropic Messages API request"),
                httpx.Response(200, json=_DONE_MESSAGE),
                _rejection("Invalid Anthropic Messages API request"),
                resend_failure(),
            ]
        )
        answered: Final = await _replies({**request, "api_key": "<FIRST_API_KEY>"}, is_async=is_async, stream=False)
        with pytest.raises((litellm.RateLimitError, litellm.InternalServerError)) as caught:
            _ = await _replies({**request, "api_key": "<SECOND_API_KEY>"}, is_async=is_async, stream=False)

    assert answered[0].choices[0].message.content == "done"
    assert caught.value.status_code == resend_failure().status_code
    assert [call.request.headers["x-api-key"] for call in route.calls] == [
        "<FIRST_API_KEY>",
        "<FIRST_API_KEY>",
        "<SECOND_API_KEY>",
        "<SECOND_API_KEY>",
    ]
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [
        ["thinking", "tool_use"],
        ["tool_use"],
        ["thinking", "tool_use"],
        ["tool_use"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("status", "raised"),
    [
        pytest.param(401, litellm.AuthenticationError, id="401"),
        pytest.param(402, litellm.PaymentRequiredError, id="402"),
        pytest.param(403, litellm.PermissionDeniedError, id="403"),
        pytest.param(404, litellm.NotFoundError, id="404"),
        pytest.param(413, litellm.BadRequestError, id="413"),
    ],
)
async def test_anthropic_chat_raises_the_resends_own_error_when_the_guessed_resend_gets_an_error_clients_do_not_retry(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, status: int, raised: type[Exception], gateway_base: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    resend_answer: Final = httpx.Response(
        status, json={"type": "error", "error": {"type": "api_error", "message": f"resend answered {status}"}}
    )
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[_rejection("Invalid Anthropic Messages API request"), resend_answer]
        )
        with pytest.raises(raised) as caught:
            _ = await _replies(_unsigned_reasoning_request(gateway_base, stream=False), is_async=is_async, stream=False)

    assert f"resend answered {status}" in str(caught.value)
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [["thinking", "tool_use"], ["tool_use"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_anthropic_chat_stops_guessing_once_a_host_whose_guessed_resend_answered_accepts_the_reasoning(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, gateway_base: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    request: Final = _unsigned_reasoning_request(gateway_base, stream=False)
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[
                _rejection("Invalid Anthropic Messages API request"),
                httpx.Response(200, json=_DONE_MESSAGE),
                httpx.Response(200, json=_DONE_MESSAGE),
                _rejection(_IMAGE_REJECTION),
            ]
        )
        _ = await _replies(request, is_async=is_async, stream=False)
        _ = await _replies(request, is_async=is_async, stream=False)
        with pytest.raises(litellm.BadRequestError) as caught:
            _ = await _replies(request, is_async=is_async, stream=False)

    assert _IMAGE_REJECTION in str(caught.value)
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [
        ["thinking", "tool_use"],
        ["tool_use"],
        ["thinking", "tool_use"],
        ["thinking", "tool_use"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_anthropic_chat_raises_the_unreadable_answer_when_the_guessed_resend_answers_200_with_broken_json(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, gateway_base: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[_rejection("Upstream rejected the request"), httpx.Response(200, content=b"{not json")]
        )
        with pytest.raises(litellm.APIConnectionError) as caught:
            _ = await _replies(_unsigned_reasoning_request(gateway_base, stream=False), is_async=is_async, stream=False)

    assert "Unable to get json response" in str(caught.value)
    assert "Upstream rejected the request" not in str(caught.value)
    assert len(route.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("rejection", "sent_blocks"),
    [
        pytest.param(_TOOL_USE_ID_REJECTION, [["thinking", "tool_use"], ["thinking", "tool_use"]], id="tool-use-ids"),
        pytest.param(_MISSING_SIGNATURE_REJECTION, [["thinking", "tool_use"], ["tool_use"]], id="named-signature"),
    ],
)
async def test_anthropic_chat_raises_the_resends_own_error_after_a_repair_the_hosts_rejection_named(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, rejection: str, sent_blocks: list[list[str]], gateway_base: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[_rejection(rejection), _rate_limited()]
        )
        with pytest.raises(litellm.RateLimitError):
            _ = await _replies(_unsigned_reasoning_request(gateway_base, stream=False), is_async=is_async, stream=False)

    assert [_sent_assistant_block_types(call.request) for call in route.calls] == sent_blocks


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("third_reply", "raised"),
    [
        pytest.param(_rate_limited, litellm.RateLimitError, id="renamed-resend-429"),
        pytest.param(partial(httpx.Response, 200, json=_DONE_MESSAGE), None, id="renamed-resend-answers"),
    ],
)
async def test_anthropic_chat_keeps_the_later_outcome_when_the_guessed_resend_is_rejected_for_tool_use_ids(
    monkeypatch: pytest.MonkeyPatch,
    is_async: bool,
    third_reply: Callable[[], httpx.Response],
    raised: type[Exception] | None,
    gateway_base: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock as upstream:
        route: Final = upstream.post(f"{gateway_base}/v1/messages").mock(
            side_effect=[_rejection("Upstream rejected the request"), _rejection(_TOOL_USE_ID_REJECTION), third_reply()]
        )
        request: Final = _unsigned_reasoning_request(gateway_base, stream=False)
        if raised is None:
            replies: Final = await _replies(request, is_async=is_async, stream=False)
            assert replies[0].choices[0].message.content == "done"
        else:
            with pytest.raises(raised):
                _ = await _replies(request, is_async=is_async, stream=False)

    assert [_sent_tool_use_ids(call.request)[0] for call in route.calls] == [
        "functions.Bash:0",
        "functions.Bash:0",
        "functions_Bash_0",
    ]
    assert [_sent_assistant_block_types(call.request) for call in route.calls] == [
        ["thinking", "tool_use"],
        ["tool_use"],
        ["tool_use"],
    ]


_ANTHROPIC_REQUEST_WITH_UNSIGNED_THINKING: Final = {
    "model": "kimi-prod",
    "max_tokens": 64,
    "messages": [
        {"role": "user", "content": "run ls"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "I should list the files.", "signature": ""},
                {"type": "tool_use", "id": "toolu_ls", "name": "Bash", "input": {"command": "ls"}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_ls", "content": "README.md"}]},
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_a_litellm_error_reading_the_guessed_resends_answer_is_raised_instead_of_the_hosts_first_answer(
    is_async: bool, gateway_base: str
) -> None:
    sent: Final[list[Mapping[str, object]]] = []

    def send(request: Mapping[str, object]) -> litellm.ModelResponse:
        sent.append(request)
        if len(sent) == 1:
            raise AnthropicError(status_code=400, message=_IMAGE_REJECTION)
        raise RuntimeError("bug while reading the resend's answer")

    async def asend(request: Mapping[str, object]) -> litellm.ModelResponse:
        return send(request)

    target: Final = _RequestTarget(api_base=gateway_base, model="kimi-prod", custom_llm_provider="anthropic")

    async def send_repairing() -> object:
        if is_async:
            return await _asend_repairing_rejected_requests(
                asend, _ANTHROPIC_REQUEST_WITH_UNSIGNED_THINKING, target, frozenset()
            )
        return _send_repairing_rejected_requests(send, _ANTHROPIC_REQUEST_WITH_UNSIGNED_THINKING, target, frozenset())

    with pytest.raises(RuntimeError, match="bug while reading"):
        _ = await send_repairing()

    assert len(sent) == 2


_STRICT_TOOL_REPLY: Final = {
    "id": "msg_strict",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5",
    "content": [{"type": "tool_use", "id": "toolu_save", "name": "save", "input": {"code": "foo"}}],
    "stop_reason": "tool_use",
    "usage": {"input_tokens": 5, "output_tokens": 3},
}


def _strict_tool_with_pattern(pattern: str) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": "save",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "pattern": pattern}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }


def _claude_rejecting_strict_tools(
    rejection: str, strict_flags_sent: list[tuple[object, ...]]
) -> Callable[[httpx.Request], httpx.Response]:
    def reply(request: httpx.Request) -> httpx.Response:
        flags: Final = tuple(tool.get("strict") for tool in json.loads(request.content)["tools"])
        strict_flags_sent.append(flags)
        if True in flags:
            return httpx.Response(
                400, json={"type": "error", "error": {"type": "invalid_request_error", "message": rejection}}
            )
        return httpx.Response(200, json=_STRICT_TOOL_REPLY)

    return reply


_CLAUDE_STRICT_TOOL_REJECTIONS: Final = (
    "tools.0.custom: Unsupported regex feature in pattern field: \\b is not supported.",
    "Schema is too complex.",
    "Grammar compilation timed out",
    "Organization Policy constraint constraints/vertexai.allowedPartnerModelFeatures violated for `projects/1` "
    "attempting to use a disallowed feature structured_outputs for Partner model claude-opus-5",
)


@pytest.mark.parametrize("rejection", _CLAUDE_STRICT_TOOL_REJECTIONS)
def test_a_strict_tool_claude_rejects_is_sent_again_without_strict_under_drop_params(rejection: str):
    strict_flags_sent: Final[list[tuple[object, ...]]] = []
    client: Final = HTTPHandler()
    client.client = httpx.Client(
        transport=httpx.MockTransport(_claude_rejecting_strict_tools(rejection, strict_flags_sent))
    )

    response: Final = litellm.completion(
        model="anthropic/claude-opus-5",
        messages=[{"role": "user", "content": "save foo"}],
        tools=[_strict_tool_with_pattern(r"\bfoo\b")],
        api_key="anthropic-key",
        client=client,
        drop_params=True,
    )

    assert strict_flags_sent == [(True,), (None,)]
    assert response.choices[0].message.tool_calls[0].function.arguments == '{"code": "foo"}'


@pytest.mark.parametrize("callers_value", ["abc", 5, {"a": 1}, [1]])
@pytest.mark.parametrize("tools", [None, [_strict_tool_with_pattern("^foo$")]])
def test_a_callers_own_strict_forwarded_tool_names_field_reaches_claude_and_its_rejection_reaches_the_caller(
    callers_value: object, tools: list[dict[str, object]] | None
):
    fields_claude_got: Final[list[object]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        fields_claude_got.append(json.loads(request.content).get("litellm_strict_forwarded_tool_names"))
        return httpx.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "litellm_strict_forwarded_tool_names: Extra inputs are not permitted",
                },
            },
        )

    client: Final = HTTPHandler()
    client.client = httpx.Client(transport=httpx.MockTransport(reply))

    with pytest.raises(litellm.BadRequestError, match="Extra inputs are not permitted"):
        litellm.completion(
            model="anthropic/claude-opus-5",
            messages=[{"role": "user", "content": "save foo"}],
            tools=tools,
            api_key="anthropic-key",
            client=client,
            litellm_strict_forwarded_tool_names=callers_value,
        )

    assert fields_claude_got == [callers_value]


@pytest.mark.asyncio
async def test_a_strict_tool_claude_rejects_is_sent_again_without_strict_on_the_async_path():
    strict_flags_sent: Final[list[tuple[object, ...]]] = []
    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            _claude_rejecting_strict_tools(_CLAUDE_STRICT_TOOL_REJECTIONS[0], strict_flags_sent)
        )
    )

    response: Final = await litellm.acompletion(
        model="anthropic/claude-opus-5",
        messages=[{"role": "user", "content": "save foo"}],
        tools=[_strict_tool_with_pattern(r"\bfoo\b")],
        api_key="anthropic-key",
        client=client,
        drop_params=True,
    )

    assert strict_flags_sent == [(True,), (None,)]
    assert response.choices[0].message.tool_calls[0].function.arguments == '{"code": "foo"}'


def test_a_rejection_that_is_not_about_strict_tools_is_raised_without_a_second_request():
    strict_flags_sent: Final[list[tuple[object, ...]]] = []
    client: Final = HTTPHandler()
    client.client = httpx.Client(
        transport=httpx.MockTransport(
            _claude_rejecting_strict_tools("max_tokens: must be greater than 0", strict_flags_sent)
        )
    )

    with pytest.raises(litellm.BadRequestError):
        litellm.completion(
            model="anthropic/claude-opus-5",
            messages=[{"role": "user", "content": "save foo"}],
            tools=[_strict_tool_with_pattern("^foo$")],
            api_key="anthropic-key",
            client=client,
        )

    assert strict_flags_sent == [(True,)]


def test_a_rejected_strict_tool_the_caller_wrote_in_anthropic_format_is_raised_with_strict_kept():
    strict_flags_sent: Final[list[tuple[object, ...]]] = []
    client: Final = HTTPHandler()
    client.client = httpx.Client(
        transport=httpx.MockTransport(
            _claude_rejecting_strict_tools(_CLAUDE_STRICT_TOOL_REJECTIONS[0], strict_flags_sent)
        )
    )
    openai_tool: Final = _strict_tool_with_pattern(r"\bfoo\b")["function"]

    with pytest.raises(litellm.BadRequestError):
        litellm.completion(
            model="anthropic/claude-opus-5",
            messages=[{"role": "user", "content": "save foo"}],
            tools=[{"name": "save", "strict": True, "input_schema": openai_tool["parameters"]}],
            api_key="anthropic-key",
            client=client,
        )

    assert strict_flags_sent == [(True,)]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_a_request_claude_rejects_for_tool_use_ids_and_then_for_strict_tools_recovers_from_both(is_async: bool):
    requests_sent: Final[list[tuple[str, object]]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        sent: Final = (body["messages"][1]["content"][0]["id"], body["tools"][0].get("strict"))
        requests_sent.append(sent)
        rejection: Final = (
            _TOOL_USE_ID_REJECTION if "." in sent[0] else _CLAUDE_STRICT_TOOL_REJECTIONS[0] if sent[1] is True else None
        )
        if rejection is None:
            return httpx.Response(200, json=_STRICT_TOOL_REPLY)
        return httpx.Response(
            400, json={"type": "error", "error": {"type": "invalid_request_error", "message": rejection}}
        )

    client: Final = AsyncHTTPHandler() if is_async else HTTPHandler()
    client.client = (
        httpx.AsyncClient(transport=httpx.MockTransport(reply))
        if is_async
        else httpx.Client(transport=httpx.MockTransport(reply))
    )
    request: Final = {
        "model": "anthropic/claude-opus-5",
        "messages": _KIMI_TOOL_ROUND,
        "tools": [{**_BASH_TOOL, "function": {**_BASH_TOOL["function"], "strict": True}}],
        "api_base": "http://gateway.test",
        "api_key": "anthropic-key",
        "client": client,
        "drop_params": True,
    }

    response: Final = await litellm.acompletion(**request) if is_async else litellm.completion(**request)

    assert [strict for _, strict in requests_sent] == [True, True, None]
    assert ["." in tool_use_id for tool_use_id, _ in requests_sent] == [True, False, False]
    assert response.choices[0].message.tool_calls[0].function.arguments == '{"code": "foo"}'


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_a_request_rejected_for_strict_tools_tool_use_ids_and_unsigned_thinking_recovers_from_all_three(
    is_async: bool,
):
    requests_sent: Final[list[tuple[object, bool, bool]]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        blocks: Final = body["messages"][1]["content"]
        strict: Final = body["tools"][0].get("strict")
        has_dotted_id: Final = any("." in block.get("id", "") for block in blocks)
        has_thinking: Final = any(block["type"] == "thinking" for block in blocks)
        requests_sent.append((strict, has_dotted_id, has_thinking))
        rejection: Final = (
            _CLAUDE_STRICT_TOOL_REJECTIONS[0]
            if strict is True
            else _TOOL_USE_ID_REJECTION
            if has_dotted_id
            else _MISSING_SIGNATURE_REJECTION
            if has_thinking
            else None
        )
        return httpx.Response(200, json=_STRICT_TOOL_REPLY) if rejection is None else _rejection(rejection)

    client: Final = AsyncHTTPHandler() if is_async else HTTPHandler()
    client.client = (
        httpx.AsyncClient(transport=httpx.MockTransport(reply))
        if is_async
        else httpx.Client(transport=httpx.MockTransport(reply))
    )
    request: Final = {
        "model": "anthropic/claude-opus-5",
        "messages": [
            _KIMI_TOOL_ROUND[0],
            {**_KIMI_TOOL_ROUND[1], "reasoning_content": "I should list the files."},
            _KIMI_TOOL_ROUND[2],
        ],
        "tools": [{**_BASH_TOOL, "function": {**_BASH_TOOL["function"], "strict": True}}],
        "api_base": f"https://api.deepseek.com/{uuid.uuid4().hex}/anthropic",
        "api_key": "anthropic-key",
        "client": client,
        "drop_params": True,
    }

    response: Final = await litellm.acompletion(**request) if is_async else litellm.completion(**request)

    assert requests_sent == [(True, True, True), (None, True, True), (None, False, True), (None, False, False)]
    assert response.choices[0].message.tool_calls[0].function.arguments == '{"code": "foo"}'


def test_a_rejected_strict_tool_whose_name_anthropic_does_not_accept_is_sent_again_without_strict():
    strict_flags_sent: Final[list[tuple[object, ...]]] = []
    client: Final = HTTPHandler()
    client.client = httpx.Client(
        transport=httpx.MockTransport(
            _claude_rejecting_strict_tools(_CLAUDE_STRICT_TOOL_REJECTIONS[0], strict_flags_sent)
        )
    )
    tool: Final = _strict_tool_with_pattern(r"\bfoo\b")

    litellm.completion(
        model="anthropic/claude-opus-5",
        messages=[{"role": "user", "content": "save foo"}],
        tools=[{**tool, "function": {**tool["function"], "name": "files/save"}}],
        api_key="anthropic-key",
        client=client,
        drop_params=True,
    )

    assert strict_flags_sent == [(True,), (None,)]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_a_strict_tool_claude_rejects_is_raised_without_a_second_request_when_drop_params_is_off(
    is_async: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "drop_params", False)
    strict_flags_sent: Final[list[tuple[object, ...]]] = []
    reply: Final = _claude_rejecting_strict_tools(_CLAUDE_STRICT_TOOL_REJECTIONS[0], strict_flags_sent)
    client: Final = AsyncHTTPHandler() if is_async else HTTPHandler()
    client.client = (
        httpx.AsyncClient(transport=httpx.MockTransport(reply))
        if is_async
        else httpx.Client(transport=httpx.MockTransport(reply))
    )
    tool: Final = _strict_tool_with_pattern(r"\bfoo\b")
    request: Final = {
        "model": "anthropic/claude-opus-5",
        "messages": [{"role": "user", "content": "save foo"}],
        "tools": [tool, {**tool, "function": {**tool["function"], "name": "files/save"}}],
        "api_key": "anthropic-key",
        "client": client,
    }

    with pytest.raises(litellm.BadRequestError, match="Unsupported regex feature"):
        _ = await litellm.acompletion(**request) if is_async else litellm.completion(**request)

    assert strict_flags_sent == [(True, True)]


_WRITTEN_WITH_THINKING_AFTER_TEXT: Final = (
    {"type": "thinking", "thinking": "Which warehouse first?", "signature": "sig-over-nothing"},
    {"type": "text", "text": "I will check Linz first. "},
    {"type": "thinking", "thinking": "Linz or Graz? Linz.", "signature": "sig-over-the-plan"},
    {"type": "text", "text": "Checking Linz now."},
    {"type": "tool_use", "id": "toolu_linz", "name": "get_inventory", "input": {"warehouse": "Linz"}},
)


def _anthropic_stream_events(written: tuple[dict[str, object], ...]) -> tuple[dict[str, object], ...]:
    def block_events(index: int, block: dict[str, object]) -> tuple[dict[str, object], ...]:
        match block:
            case {"type": "thinking", "thinking": thinking, "signature": signature}:
                start = {"type": "thinking", "thinking": "", "signature": ""}
                deltas = (
                    {"type": "thinking_delta", "thinking": thinking},
                    {"type": "signature_delta", "signature": signature},
                )
            case {"type": "text", "text": text}:
                start = {"type": "text", "text": ""}
                deltas = ({"type": "text_delta", "text": text},)
            case {"type": "tool_use", "input": tool_input}:
                start = {**block, "input": {}}
                deltas = ({"type": "input_json_delta", "partial_json": json.dumps(tool_input)},)
            case _:
                raise AssertionError(block)
        return (
            {"type": "content_block_start", "index": index, "content_block": start},
            *({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas),
            {"type": "content_block_stop", "index": index},
        )

    return (
        *chain.from_iterable(block_events(index, block) for index, block in enumerate(written)),
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 30},
        },
        {"type": "message_stop"},
    )


def test_streamed_thinking_written_after_text_goes_back_where_claude_wrote_it():
    iterator: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    chunks: Final = [
        iterator.chunk_parser(event) for event in _anthropic_stream_events(_WRITTEN_WITH_THINKING_AFTER_TEXT)
    ]
    user_message: Final = {"role": "user", "content": "Check a warehouse"}

    assistant: Final = litellm.stream_chunk_builder(chunks=chunks, messages=[user_message]).choices[0].message
    history: Final = json.loads(
        json.dumps(
            [user_message, assistant.model_dump(), {"role": "tool", "tool_call_id": "toolu_linz", "content": "42"}]
        )
    )
    replayed: Final = anthropic_messages_pt(messages=history, model="claude-opus-5-6", llm_provider="anthropic")

    assert assistant.thinking_blocks == [
        {"type": "thinking", "thinking": "Which warehouse first?", "signature": "sig-over-nothing"},
        {
            "type": "thinking",
            "thinking": "Linz or Graz? Linz.",
            "signature": "sig-over-the-plan",
            "text_offset": len("I will check Linz first. "),
        },
    ]
    assert replayed[1]["content"] == list(_WRITTEN_WITH_THINKING_AFTER_TEXT)


def test_streamed_thinking_written_before_all_text_carries_no_text_offset():
    iterator: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    written: Final = (
        _WRITTEN_WITH_THINKING_AFTER_TEXT[0],
        _WRITTEN_WITH_THINKING_AFTER_TEXT[2],
        _WRITTEN_WITH_THINKING_AFTER_TEXT[3],
    )
    chunks: Final = [iterator.chunk_parser(event) for event in _anthropic_stream_events(written)]

    streamed_blocks: Final = [
        block for chunk in chunks for block in (chunk.choices[0].delta.get("thinking_blocks") or [])
    ]
    assistant: Final = litellm.stream_chunk_builder(chunks=chunks, messages=[]).choices[0].message

    assert [block for block in streamed_blocks if "text_offset" in block] == []
    assert assistant.thinking_blocks == [written[0], written[1]]


def _json_mode_chunks(tool: Mapping[str, object], partial_json: str) -> list[ModelResponseStream]:
    iterator: Final = ModelResponseIterator(
        streaming_response=None,
        sync_stream=True,
        json_mode=True,
        response_format_schema=response_format_schema({"type": "object", "properties": {"city": {"type": "string"}}}),
    )
    events: Final = (
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-one"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Here you go."}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "thinking_delta", "thinking": "Paris."}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "signature_delta", "signature": "sig-two"}},
        {"type": "content_block_stop", "index": 2},
        {"type": "content_block_start", "index": 3, "content_block": {"type": "tool_use", "id": "toolu_1", **tool}},
        {
            "type": "content_block_delta",
            "index": 3,
            "delta": {"type": "input_json_delta", "partial_json": partial_json},
        },
        {"type": "content_block_stop", "index": 3},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}},
    )
    return [iterator.chunk_parser(event) for event in events]


def _replayed_assistant_content(chunks: Sequence[ModelResponseStream]) -> object:
    message: Final = litellm.stream_chunk_builder(chunks=list(chunks), messages=[]).choices[0].message
    turn: Final = json.loads(message.model_dump_json(exclude_none=True))
    return anthropic_messages_pt([{"role": "user", "content": "q"}, turn], "claude-opus-5-6", "anthropic")[1]["content"]


def test_streamed_json_answer_that_replaces_held_prose_is_replayed_in_one_piece() -> None:
    chunks: Final = _json_mode_chunks({"name": "json_tool_call", "input": {}}, '{"city": "Paris"}')

    replayed: Final = _replayed_assistant_content(chunks)

    assert [part["type"] for part in replayed] == ["thinking", "thinking", "text"]
    assert json.loads(replayed[2]["text"]) == {"city": "Paris"}


def _replayed_without_provider_specific_fields(chunks: Sequence[ModelResponseStream]) -> object:
    """What a client sends back when it keeps only content, tool_calls and thinking_blocks."""
    message: Final = litellm.stream_chunk_builder(chunks=list(chunks), messages=[]).choices[0].message
    turn: Final = json.loads(message.model_dump_json(exclude_none=True, exclude={"provider_specific_fields"}))
    return anthropic_messages_pt([{"role": "user", "content": "q"}, turn], "claude-opus-5-6", "anthropic")[1]["content"]


def test_streamed_prose_released_before_a_caller_tool_keeps_its_place_without_provider_specific_fields() -> None:
    chunks: Final = _json_mode_chunks({"name": "lookup", "input": {}}, '{"sku": 7}')

    replayed: Final = _replayed_without_provider_specific_fields(chunks)

    assert replayed[:3] == [
        {"type": "thinking", "thinking": "", "signature": "sig-one"},
        {"type": "text", "text": "Here you go."},
        {"type": "thinking", "thinking": "Paris.", "signature": "sig-two"},
    ]
    assert [part["type"] for part in replayed[3:]] == ["tool_use"]
    assert chunks[-1].choices[0].delta.thinking_blocks == [
        {"type": "thinking", "thinking": "", "index": 1, "text_offset": 12}
    ]


def test_a_stream_cut_after_a_caller_tool_started_sends_the_place_of_the_thinking_once() -> None:
    events: Final = (
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Here you go."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "signature_delta", "signature": "sig"}},
        {"type": "content_block_stop", "index": 1},
        {
            "type": "content_block_start",
            "index": 2,
            "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}},
        },
    )
    iterator: Final = ModelResponseIterator(
        streaming_response=iter([f"data: {json.dumps(event)}" for event in events]),
        sync_stream=True,
        json_mode=True,
        response_format_schema=response_format_schema({"type": "object", "properties": {"city": {"type": "string"}}}),
    )

    chunks: Final = list(iterator)

    fragments: Final = [getattr(chunk.choices[0].delta, "thinking_blocks", None) for chunk in chunks]
    assert [fragment for fragment in fragments if fragment] == [
        [{"type": "thinking", "thinking": "", "signature": "sig", "index": 0}],
        [{"type": "thinking", "thinking": "", "index": 0, "text_offset": 12}],
    ]
    assert chunks[-1].choices[0].delta.provider_specific_fields == {"thinking_text_offsets": [12]}
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Here you go."


def test_prose_released_by_a_cut_stream_keeps_the_place_of_the_thinking_after_it() -> None:
    iterator: Final = ModelResponseIterator(
        streaming_response=None,
        sync_stream=True,
        json_mode=True,
        response_format_schema=response_format_schema({"type": "object", "properties": {"city": {"type": "string"}}}),
    )
    events: Final = (
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-one"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Here you go."}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "thinking_delta", "thinking": "Paris."}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "signature_delta", "signature": "sig-two"}},
        {"type": "content_block_stop", "index": 2},
    )
    chunks: Final = [*(iterator.chunk_parser(event) for event in events), iterator.cut_stream_chunk()]

    assert chunks[-1].choices[0].delta.thinking_blocks == [
        {"type": "thinking", "thinking": "", "index": 1, "text_offset": 12}
    ]

    assert _replayed_without_provider_specific_fields([chunk for chunk in chunks if chunk is not None]) == [
        {"type": "thinking", "thinking": "", "signature": "sig-one"},
        {"type": "text", "text": "Here you go."},
        {"type": "thinking", "thinking": "Paris.", "signature": "sig-two"},
    ]


def test_streamed_prose_released_before_a_caller_tool_is_replayed_where_it_was_written() -> None:
    chunks: Final = _json_mode_chunks({"name": "lookup", "input": {}}, '{"sku": 7}')

    replayed: Final = _replayed_assistant_content(chunks)

    assert replayed[:3] == [
        {"type": "thinking", "thinking": "", "signature": "sig-one"},
        {"type": "text", "text": "Here you go."},
        {"type": "thinking", "thinking": "Paris.", "signature": "sig-two"},
    ]
    assert [part["type"] for part in replayed[3:]] == ["tool_use"]
