from __future__ import annotations

import base64
import json
import struct
import zlib
from collections.abc import Mapping, Sequence
from typing import Final

import httpx
import pytest
import respx

import litellm
from tests._support.sdk_blackbox import (
    disable_aiohttp_transport,
    openai_chat_response,
    openai_sse_response,
)

AWS_ACCESS_KEY: Final = "test-aws-access-key"
AWS_SECRET_KEY: Final = "test-aws-secret-key"
AWS_SESSION_TOKEN: Final = "test-aws-session-token"
MANTLE_TOKEN: Final = "test-mantle-bearer-token"
NOVA_KEY: Final = "test-amazon-nova-key"


def _set_aws_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    region: str = "us-east-1",
    session_token: str | None = None,
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", AWS_ACCESS_KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", AWS_SECRET_KEY)
    monkeypatch.setenv("AWS_REGION_NAME", region)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
    monkeypatch.delenv("BEDROCK_MANTLE_REGION", raising=False)
    monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
    if session_token is not None:
        monkeypatch.setenv("AWS_SESSION_TOKEN", session_token)
    else:
        monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)


def _encode_event_stream_message(
    headers: Mapping[str, str],
    payload: bytes,
) -> bytes:
    header_parts = tuple(
        bytes([len(name.encode("utf-8"))])
        + name.encode("utf-8")
        + bytes([7])
        + struct.pack("!H", len(value.encode("utf-8")))
        + value.encode("utf-8")
        for name, value in headers.items()
    )
    encoded_headers = b"".join(header_parts)
    total_length = 12 + len(encoded_headers) + len(payload) + 4
    prelude = struct.pack("!II", total_length, len(encoded_headers))
    prelude_crc = struct.pack("!I", zlib.crc32(prelude) & 0xFFFFFFFF)
    body = prelude + prelude_crc + encoded_headers + payload
    message_crc = struct.pack("!I", zlib.crc32(body) & 0xFFFFFFFF)
    return body + message_crc


def _converse_event_stream_bytes(events: Sequence[tuple[str, Mapping[str, object]]]) -> bytes:
    return b"".join(
        _encode_event_stream_message(
            {
                ":event-type": event_type,
                ":content-type": "application/json",
                ":message-type": "event",
            },
            json.dumps(payload).encode("utf-8"),
        )
        for event_type, payload in events
    )


def _invoke_event_stream_bytes(chunks: Sequence[Mapping[str, object]]) -> bytes:
    return b"".join(
        _encode_event_stream_message(
            {
                ":event-type": "chunk",
                ":content-type": "application/json",
                ":message-type": "event",
            },
            json.dumps(
                {"bytes": base64.b64encode(json.dumps(chunk).encode("utf-8")).decode("ascii")}
            ).encode("utf-8"),
        )
        for chunk in chunks
    )


def _converse_response_body(
    *,
    text: str = "hello from bedrock converse",
    stop_reason: str = "end_turn",
    input_tokens: int = 12,
    output_tokens: int = 6,
    content_blocks: Sequence[Mapping[str, object]] | None = None,
    usage_extra: Mapping[str, object] | None = None,
    trace: Mapping[str, object] | None = None,
) -> dict[str, object]:
    blocks = list(content_blocks) if content_blocks is not None else [{"text": text}]
    usage: dict[str, object] = {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "totalTokens": input_tokens + output_tokens,
        **(dict(usage_extra) if usage_extra is not None else {}),
    }
    body: dict[str, object] = {
        "output": {"message": {"role": "assistant", "content": blocks}},
        "stopReason": stop_reason,
        "usage": usage,
    }
    if trace is not None:
        body["trace"] = dict(trace)
    return body


def _assert_sigv4_headers(
    request: httpx.Request,
    *,
    region: str,
    service: str = "bedrock",
    expect_session_token: bool = False,
) -> None:
    auth = request.headers.get("authorization", "")
    assert auth.startswith("AWS4-HMAC-SHA256 "), f"expected SigV4 header, got: {auth!r}"
    assert f"Credential={AWS_ACCESS_KEY}/" in auth
    assert f"/{region}/{service}/aws4_request" in auth
    assert "x-amz-date" in request.headers
    if expect_session_token:
        assert request.headers.get("x-amz-security-token") == AWS_SESSION_TOKEN


@pytest.mark.parametrize(
    ("model_arg", "expected_url_model"),
    [
        ("bedrock/anthropic.claude-sonnet-4-20250514-v1:0", "anthropic.claude-sonnet-4-20250514-v1%3A0"),
        ("bedrock/meta.llama3-3-70b-instruct-v1:0", "meta.llama3-3-70b-instruct-v1%3A0"),
        ("bedrock/amazon.nova-pro-v1:0", "amazon.nova-pro-v1%3A0"),
        ("bedrock/mistral.mistral-large-2402-v1:0", "mistral.mistral-large-2402-v1%3A0"),
        ("bedrock/converse/amazon.titan-text-express-v1", "amazon.titan-text-express-v1"),
        ("bedrock/converse/cohere.command-r-plus-v1:0", "cohere.command-r-plus-v1%3A0"),
    ],
)
def test_bedrock_converse_completion_across_model_families_and_sigv4(
    monkeypatch: pytest.MonkeyPatch,
    model_arg: str,
    expected_url_model: str,
) -> None:
    _set_aws_env(monkeypatch, region="us-west-2", session_token=AWS_SESSION_TOKEN)
    expected_url = f"https://bedrock-runtime.us-west-2.amazonaws.com/model/{expected_url_model}/converse"

    with respx.mock(assert_all_called=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                json=_converse_response_body(text=f"reply from {model_arg}", input_tokens=15, output_tokens=7),
            )
        )
        response = litellm.completion(
            model=model_arg,
            messages=[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Say hi"},
            ],
            temperature=0.3,
            max_tokens=64,
        )

    assert route.called
    request = route.calls[0].request
    _assert_sigv4_headers(request, region="us-west-2", expect_session_token=True)
    sent_body = json.loads(request.content.decode("utf-8"))
    assert sent_body["messages"] == [{"role": "user", "content": [{"text": "Say hi"}]}]
    assert sent_body["inferenceConfig"]["maxTokens"] == 64
    assert sent_body["inferenceConfig"]["temperature"] == pytest.approx(0.3)
    assert response.choices[0].message.content == f"reply from {model_arg}"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 15
    assert response.usage.completion_tokens == 7
    assert response.usage.total_tokens == 22


def test_bedrock_converse_custom_llm_provider_and_region_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    expected_url = (
        "https://bedrock-runtime.eu-central-1.amazonaws.com/model/amazon.nova-pro-v1%3A0/converse"
    )

    with respx.mock(assert_all_called=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(200, json=_converse_response_body(text="from eu-central-1"))
        )
        response = litellm.completion(
            model="amazon.nova-pro-v1:0",
            custom_llm_provider="bedrock",
            aws_region_name="eu-central-1",
            messages=[{"role": "user", "content": "hello"}],
        )

    _assert_sigv4_headers(route.calls[0].request, region="eu-central-1")
    assert response.choices[0].message.content == "from eu-central-1"


@pytest.mark.asyncio
async def test_bedrock_converse_acompletion_sync_and_async_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    disable_aiohttp_transport(monkeypatch)
    stream_url = (
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/"
        "anthropic.claude-sonnet-4-20250514-v1%3A0/converse-stream"
    )
    stream_bytes = _converse_event_stream_bytes(
        [
            ("messageStart", {"role": "assistant"}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Hello"}}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": " Bedrock"}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "end_turn"}),
            (
                "metadata",
                {
                    "usage": {"inputTokens": 9, "outputTokens": 4, "totalTokens": 13},
                    "metrics": {"latencyMs": 12},
                },
            ),
        ]
    )

    with respx.mock(assert_all_called=True) as router:
        route = router.post(stream_url).mock(
            side_effect=[
                httpx.Response(
                    200,
                    headers={"content-type": "application/vnd.amazon.eventstream"},
                    content=stream_bytes,
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "application/vnd.amazon.eventstream"},
                    content=stream_bytes,
                ),
            ]
        )
        sync_chunks = list(
            litellm.completion(
                model="bedrock/anthropic.claude-sonnet-4-20250514-v1:0",
                messages=[{"role": "user", "content": "stream sync"}],
                stream=True,
                stream_options={"include_usage": True},
            )
        )
        async_stream = await litellm.acompletion(
            model="anthropic.claude-sonnet-4-20250514-v1:0",
            custom_llm_provider="bedrock",
            messages=[{"role": "user", "content": "stream async"}],
            stream=True,
            stream_options={"include_usage": True},
        )
        async_chunks = [chunk async for chunk in async_stream]

    assert len(route.calls) == 2
    for call in route.calls:
        _assert_sigv4_headers(call.request, region="us-east-1")

    sync_text = "".join(c.choices[0].delta.content or "" for c in sync_chunks if c.choices)
    async_text = "".join(c.choices[0].delta.content or "" for c in async_chunks if c.choices)
    assert sync_text == "Hello Bedrock"
    assert async_text == "Hello Bedrock"
    sync_usage_chunks = [c for c in sync_chunks if getattr(c, "usage", None) is not None]
    async_usage_chunks = [c for c in async_chunks if getattr(c, "usage", None) is not None]
    assert sync_usage_chunks and sync_usage_chunks[-1].usage.prompt_tokens == 9
    assert async_usage_chunks and async_usage_chunks[-1].usage.completion_tokens == 4


def test_bedrock_converse_tool_calls_and_tool_results(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-sonnet-4-20250514-v1%3A0/converse"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up weather by city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    tool_response = _converse_response_body(
        stop_reason="tool_use",
        content_blocks=[
            {
                "toolUse": {
                    "toolUseId": "tooluse_weather_1",
                    "name": "get_weather",
                    "input": {"city": "Seattle"},
                }
            }
        ],
    )

    with respx.mock(assert_all_called=True) as router:
        route = router.post(url).mock(return_value=httpx.Response(200, json=tool_response))
        response = litellm.completion(
            model="bedrock/anthropic.claude-sonnet-4-20250514-v1:0",
            messages=[{"role": "user", "content": "Weather in Seattle?"}],
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
        )

    sent_body = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sent_body["toolConfig"]["tools"][0]["toolSpec"]["name"] == "get_weather"
    assert sent_body["toolConfig"]["toolChoice"] == {"tool": {"name": "get_weather"}}
    assert response.choices[0].finish_reason == "tool_calls"
    tool_calls = response.choices[0].message.tool_calls
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0].id == "tooluse_weather_1"
    assert tool_calls[0].function.name == "get_weather"
    assert json.loads(tool_calls[0].function.arguments) == {"city": "Seattle"}


def test_bedrock_converse_guardrails_and_prompt_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-sonnet-4-20250514-v1%3A0/converse"
    guardrail_cfg = {"guardrailIdentifier": "gr-test-123", "guardrailVersion": "1", "trace": "enabled"}
    response_body = _converse_response_body(
        text="guarded answer",
        input_tokens=20,
        output_tokens=5,
        usage_extra={"cacheReadInputTokens": 12, "cacheWriteInputTokens": 8},
        trace={"guardrail": {"action": "NONE"}},
    )

    with respx.mock(assert_all_called=True) as router:
        route = router.post(url).mock(return_value=httpx.Response(200, json=response_body))
        response = litellm.completion(
            model="bedrock/anthropic.claude-sonnet-4-20250514-v1:0",
            messages=[
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "Long cached instructions", "cache_control": {"type": "ephemeral"}}
                    ],
                },
                {"role": "user", "content": "Hello"},
            ],
            guardrailConfig=guardrail_cfg,
        )

    sent_body = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sent_body["guardrailConfig"] == guardrail_cfg
    assert any("cachePoint" in block for block in sent_body["system"])
    assert response.choices[0].message.content == "guarded answer"
    assert response.usage.prompt_tokens_details is not None
    assert response.usage.prompt_tokens_details.cached_tokens == 12


def test_bedrock_converse_claude_thinking_and_nova2_reasoning(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    claude_url = (
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/"
        "anthropic.claude-sonnet-4-20250514-v1%3A0/converse"
    )
    nova_url = (
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/"
        "us.amazon.nova-2-lite-v1%3A0/converse"
    )
    reasoning_response = _converse_response_body(
        content_blocks=[
            {"reasoningContent": {"reasoningText": {"text": "step by step", "signature": "sig-1"}}},
            {"text": "42"},
        ]
    )

    with respx.mock(assert_all_called=True) as router:
        claude_route = router.post(claude_url).mock(return_value=httpx.Response(200, json=reasoning_response))
        nova_route = router.post(nova_url).mock(return_value=httpx.Response(200, json=reasoning_response))

        claude_resp = litellm.completion(
            model="bedrock/anthropic.claude-sonnet-4-20250514-v1:0",
            messages=[{"role": "user", "content": "6 * 7?"}],
            thinking={"type": "enabled", "budget_tokens": 1024},
            max_tokens=2048,
        )
        nova_resp = litellm.completion(
            model="bedrock/us.amazon.nova-2-lite-v1:0",
            messages=[{"role": "user", "content": "6 * 7?"}],
            reasoning_effort="high",
        )

    claude_body = json.loads(claude_route.calls[0].request.content.decode("utf-8"))
    assert claude_body["additionalModelRequestFields"]["thinking"] == {
        "type": "enabled",
        "budget_tokens": 1024,
    }
    assert claude_resp.choices[0].message.content == "42"
    assert claude_resp.choices[0].message.reasoning_content == "step by step"

    nova_body = json.loads(nova_route.calls[0].request.content.decode("utf-8"))
    assert nova_body["additionalModelRequestFields"]["reasoningConfig"] == {
        "type": "enabled",
        "maxReasoningEffort": "high",
    }
    assert nova_resp.choices[0].message.content == "42"
    assert nova_resp.choices[0].message.reasoning_content == "step by step"


def test_bedrock_invoke_claude_sync_and_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    invoke_url = (
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/"
        "anthropic.claude-3-5-sonnet-20240620-v1%3A0/invoke"
    )
    stream_url = (
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/"
        "anthropic.claude-3-5-sonnet-20240620-v1%3A0/invoke-with-response-stream"
    )
    invoke_reply = {
        "id": "msg_bedrock_invoke_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet-20240620",
        "content": [{"type": "text", "text": "hello from invoke"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 11, "output_tokens": 5},
    }
    invoke_stream_bytes = _invoke_event_stream_bytes(
        [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_stream_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "usage": {"input_tokens": 11, "output_tokens": 0},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "invoked "}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "stream"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}},
            {"type": "message_stop"},
        ]
    )

    with respx.mock(assert_all_called=True) as router:
        invoke_route = router.post(invoke_url).mock(return_value=httpx.Response(200, json=invoke_reply))
        stream_route = router.post(stream_url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "application/vnd.amazon.eventstream"},
                content=invoke_stream_bytes,
            )
        )

        resp = litellm.completion(
            model="bedrock/invoke/anthropic.claude-3-5-sonnet-20240620-v1:0",
            messages=[{"role": "user", "content": "hi invoke"}],
            max_tokens=100,
        )
        chunks = list(
            litellm.completion(
                model="bedrock/invoke/anthropic.claude-3-5-sonnet-20240620-v1:0",
                messages=[{"role": "user", "content": "hi invoke stream"}],
                max_tokens=100,
                stream=True,
            )
        )

    _assert_sigv4_headers(invoke_route.calls[0].request, region="us-east-1")
    _assert_sigv4_headers(stream_route.calls[0].request, region="us-east-1")
    sent_invoke = json.loads(invoke_route.calls[0].request.content.decode("utf-8"))
    assert sent_invoke["anthropic_version"] == "bedrock-2023-05-31"
    assert resp.choices[0].message.content == "hello from invoke"
    assert resp.usage.prompt_tokens == 11
    assert resp.usage.completion_tokens == 5
    stream_text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert stream_text == "invoked stream"


@pytest.mark.parametrize(
    ("status_code", "error_body", "expected_exc", "expected_status"),
    [
        (400, {"message": "ValidationException: invalid param"}, litellm.BadRequestError, 400),
        (403, {"message": "AccessDeniedException: forbidden"}, litellm.PermissionDeniedError, 403),
        (404, {"message": "ResourceNotFoundException: model not found"}, litellm.NotFoundError, 404),
        (429, {"message": "ThrottlingException: rate exceeded"}, litellm.RateLimitError, 429),
        (500, {"message": "InternalServerException: internal failure"}, litellm.ServiceUnavailableError, 503),
        (503, {"message": "ServiceUnavailableException: unavailable"}, litellm.ServiceUnavailableError, 503),
    ],
)
def test_bedrock_converse_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    error_body: dict[str, str],
    expected_exc: type[Exception],
    expected_status: int,
) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.nova-pro-v1%3A0/converse"

    with respx.mock(assert_all_called=True) as router:
        router.post(url).mock(return_value=httpx.Response(status_code, json=error_body))
        with pytest.raises(expected_exc) as exc_info:
            litellm.completion(
                model="bedrock/amazon.nova-pro-v1:0",
                messages=[{"role": "user", "content": "trigger error"}],
            )

    assert exc_info.value.status_code == expected_status


@pytest.mark.asyncio
async def test_bedrock_embedding_titan_and_cohere_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    disable_aiohttp_transport(monkeypatch)
    titan_url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.titan-embed-text-v2%3A0/invoke"
    cohere_url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/cohere.embed-english-v3/invoke"

    with respx.mock(assert_all_called=True) as router:
        titan_route = router.post(titan_url).mock(
            return_value=httpx.Response(200, json={"embedding": [0.25, 0.5, 0.75], "inputTextTokenCount": 4})
        )
        cohere_route = router.post(cohere_url).mock(
            return_value=httpx.Response(
                200,
                json={"id": "emb-1", "embeddings": [[0.1, 0.2]], "response_type": "embeddings_floats"},
            )
        )

        titan_resp = litellm.embedding(
            model="bedrock/amazon.titan-embed-text-v2:0",
            input=["hello bedrock"],
        )
        cohere_resp = await litellm.aembedding(
            model="cohere.embed-english-v3",
            custom_llm_provider="bedrock",
            input=["hello cohere"],
        )

    _assert_sigv4_headers(titan_route.calls[0].request, region="us-east-1")
    _assert_sigv4_headers(cohere_route.calls[0].request, region="us-east-1")
    assert titan_resp.data[0]["embedding"] == [0.25, 0.5, 0.75]
    assert titan_resp.usage.prompt_tokens == 4
    assert cohere_resp.data[0]["embedding"] == [0.1, 0.2]


def test_bedrock_rerank_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="us-west-2")
    rerank_url = "https://bedrock-agent-runtime.us-west-2.amazonaws.com/rerank"

    with respx.mock(assert_all_called=True) as router:
        route = router.post(rerank_url).mock(
            return_value=httpx.Response(
                200,
                json={"results": [{"index": 1, "relevanceScore": 0.92}, {"index": 0, "relevanceScore": 0.15}]},
            )
        )
        result = litellm.rerank(
            model="bedrock/cohere.rerank-v3-5:0",
            query="capital of france",
            documents=["Berlin is in Germany", "Paris is the capital of France"],
            top_n=2,
        )

    _assert_sigv4_headers(route.calls[0].request, region="us-west-2")
    assert result.results[0]["index"] == 1
    assert result.results[0]["relevance_score"] == pytest.approx(0.92)


@pytest.mark.asyncio
async def test_bedrock_mantle_bearer_and_sigv4_and_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    disable_aiohttp_transport(monkeypatch)
    mantle_url = "https://bedrock-mantle.us-east-1.api.aws/v1/chat/completions"
    eu_mantle_url = "https://bedrock-mantle.eu-west-1.api.aws/v1/chat/completions"

    with respx.mock(assert_all_called=True) as router:
        bearer_route = router.post(mantle_url).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_chat_response(content="mantle bearer reply", model="openai.gpt-oss-120b"),
                ),
                openai_sse_response(tokens=("mantle ", "stream"), model="openai.gpt-oss-120b"),
            ]
        )
        sigv4_route = router.post(eu_mantle_url).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="mantle sigv4 reply", model="openai.gpt-oss-120b"),
            )
        )

        monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", MANTLE_TOKEN)
        bearer_resp = litellm.completion(
            model="bedrock_mantle/openai.gpt-oss-120b",
            messages=[{"role": "user", "content": "hi mantle"}],
        )
        stream_resp = await litellm.acompletion(
            model="openai.gpt-oss-120b",
            custom_llm_provider="bedrock_mantle",
            messages=[{"role": "user", "content": "stream mantle"}],
            stream=True,
        )
        stream_chunks = [chunk async for chunk in stream_resp]

        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
        sigv4_resp = litellm.completion(
            model="bedrock_mantle/eu-west-1/openai.gpt-oss-120b",
            messages=[{"role": "user", "content": "hi mantle sigv4"}],
        )

    assert bearer_route.calls[0].request.headers["authorization"] == f"Bearer {MANTLE_TOKEN}"
    assert bearer_resp.choices[0].message.content == "mantle bearer reply"
    assert "".join(c.choices[0].delta.content or "" for c in stream_chunks if c.choices) == "mantle stream"

    _assert_sigv4_headers(sigv4_route.calls[0].request, region="eu-west-1", service="bedrock")
    sigv4_body = json.loads(sigv4_route.calls[0].request.content.decode("utf-8"))
    assert sigv4_body["model"] == "openai.gpt-oss-120b"
    assert sigv4_resp.choices[0].message.content == "mantle sigv4 reply"


def test_bedrock_mantle_unsupported_n_and_error_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", MANTLE_TOKEN)
    mantle_url = "https://bedrock-mantle.us-east-1.api.aws/v1/chat/completions"

    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.completion(
            model="bedrock_mantle/openai.gpt-oss-120b",
            messages=[{"role": "user", "content": "hi"}],
            n=2,
        )

    with respx.mock(assert_all_called=True) as router:
        router.post(mantle_url).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_chat_response(content="dropped n", model="openai.gpt-oss-120b"),
                ),
                httpx.Response(429, json={"error": {"message": "ThrottlingException"}}),
            ]
        )
        resp = litellm.completion(
            model="bedrock_mantle/openai.gpt-oss-120b",
            messages=[{"role": "user", "content": "hi"}],
            n=2,
            drop_params=True,
        )
        assert resp.choices[0].message.content == "dropped n"

        with pytest.raises(litellm.RateLimitError):
            litellm.completion(
                model="bedrock_mantle/openai.gpt-oss-120b",
                messages=[{"role": "user", "content": "rate limited"}],
            )


def test_bedrock_invoke_titan_and_cohere_default_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    titan_url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.titan-text-express-v1/invoke"
    cohere_url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/cohere.command-r-plus-v1%3A0/invoke"

    with respx.mock(assert_all_called=True) as router:
        titan_route = router.post(titan_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "inputTextTokenCount": 5,
                    "results": [{"tokenCount": 3, "outputText": "titan reply", "completionReason": "FINISH"}],
                },
            )
        )
        cohere_route = router.post(cohere_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "text": "cohere reply",
                    "finish_reason": "COMPLETE",
                    "meta": {"billed_units": {"input_tokens": 6, "output_tokens": 4}},
                },
            )
        )

        titan_resp = litellm.completion(
            model="bedrock/amazon.titan-text-express-v1",
            messages=[{"role": "user", "content": "hi titan"}],
            max_tokens=32,
        )
        cohere_resp = litellm.completion(
            model="bedrock/cohere.command-r-plus-v1:0",
            messages=[{"role": "user", "content": "hi cohere"}],
            max_tokens=32,
        )

    _assert_sigv4_headers(titan_route.calls[0].request, region="us-east-1")
    _assert_sigv4_headers(cohere_route.calls[0].request, region="us-east-1")
    assert titan_resp.choices[0].message.content == "titan reply"
    assert cohere_resp.choices[0].message.content == "cohere reply"


@pytest.mark.asyncio
async def test_amazon_nova_completion_acompletion_sync_streaming_and_custom_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("AMAZON_NOVA_API_KEY", NOVA_KEY)
    monkeypatch.delenv("AMAZON_NOVA_API_BASE", raising=False)
    nova_url = "https://api.nova.amazon.com/v1/chat/completions"

    with respx.mock(assert_all_called=True) as router:
        route = router.post(nova_url).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=openai_chat_response(content="hello from nova", model="nova-pro-v1"),
                ),
                httpx.Response(
                    200,
                    json=openai_chat_response(content="hello async nova", model="nova-pro-v1"),
                ),
                openai_sse_response(tokens=("nova ", "stream"), model="nova-pro-v1"),
            ]
        )
        sync_resp = litellm.completion(
            model="amazon_nova/nova-pro-v1",
            messages=[{"role": "user", "content": "hi nova"}],
            reasoning_effort="low",
        )
        async_resp = await litellm.acompletion(
            model="nova-pro-v1",
            custom_llm_provider="amazon_nova",
            messages=[{"role": "user", "content": "hi async nova"}],
        )
        stream_chunks = list(
            litellm.completion(
                model="amazon_nova/nova-pro-v1",
                messages=[{"role": "user", "content": "stream nova"}],
                stream=True,
            )
        )

    assert len(route.calls) == 3
    assert route.calls[0].request.headers["authorization"] == f"Bearer {NOVA_KEY}"
    sent_body = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sent_body["model"] == "nova-pro-v1"
    assert sent_body["reasoning_effort"] == "low"
    assert sync_resp.choices[0].message.content == "hello from nova"
    assert sync_resp.model == "amazon_nova/nova-pro-v1"
    assert async_resp.choices[0].message.content == "hello async nova"
    assert "".join(c.choices[0].delta.content or "" for c in stream_chunks if c.choices) == "nova stream"


@pytest.mark.skip(
    reason="main finding: _complete_amazon_nova does not forward acompletion=ctx.acompletion so async streaming fails with AttributeError"
)
@pytest.mark.asyncio
async def test_amazon_nova_async_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("AMAZON_NOVA_API_KEY", NOVA_KEY)
    monkeypatch.delenv("AMAZON_NOVA_API_BASE", raising=False)
    nova_url = "https://api.nova.amazon.com/v1/chat/completions"

    with respx.mock(assert_all_called=True) as router:
        router.post(nova_url).mock(
            return_value=openai_sse_response(tokens=("nova ", "async"), model="nova-pro-v1")
        )
        stream_resp = await litellm.acompletion(
            model="amazon_nova/nova-pro-v1",
            messages=[{"role": "user", "content": "stream nova async"}],
            stream=True,
        )
        chunks = [chunk async for chunk in stream_resp]

    assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "nova async"


def test_amazon_nova_custom_api_base_and_error_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMAZON_NOVA_API_KEY", NOVA_KEY)
    monkeypatch.setenv("AMAZON_NOVA_API_BASE", "https://nova.example.test/v1")

    with respx.mock(assert_all_called=True) as router:
        router.post("https://nova.example.test/v1/chat/completions").mock(
            return_value=httpx.Response(401, json={"error": {"message": "invalid nova key"}})
        )
        with pytest.raises(litellm.AuthenticationError):
            litellm.completion(
                model="amazon_nova/nova-pro-v1",
                messages=[{"role": "user", "content": "hi"}],
            )


@pytest.mark.asyncio
async def test_bedrock_mantle_responses_sync_and_async(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", MANTLE_TOKEN)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
    responses_url = "https://bedrock-mantle.us-east-1.api.aws/v1/responses"
    reply_payload = {
        "id": "resp_mantle_1",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": "openai.gpt-oss-120b",
        "output": [
            {
                "id": "msg_mantle_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello from mantle responses", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 5, "output_tokens": 4, "total_tokens": 9},
    }

    with respx.mock(assert_all_called=True) as router:
        route = router.post(responses_url).mock(
            side_effect=[
                httpx.Response(200, json=reply_payload),
                httpx.Response(200, json=reply_payload),
            ]
        )
        sync_resp = litellm.responses(
            model="bedrock_mantle/openai.gpt-oss-120b",
            input="hello mantle",
        )
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
        async_resp = await litellm.aresponses(
            model="openai.gpt-oss-120b",
            custom_llm_provider="bedrock_mantle",
            input="hello mantle sigv4",
        )

    assert route.calls[0].request.headers["authorization"] == f"Bearer {MANTLE_TOKEN}"
    _assert_sigv4_headers(route.calls[1].request, region="us-east-1")
    assert sync_resp.output_text == "hello from mantle responses"
    assert async_resp.output_text == "hello from mantle responses"
