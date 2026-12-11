from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import httpx
import pytest
import requests
import respx

import litellm
from tests._support.sdk_blackbox import (
    anthropic_message_response,
    anthropic_sse_bytes,
    disable_aiohttp_transport,
    openai_chat_response,
    openai_sse_response,
    write_ephemeral_service_account_json,
)

VERTEX_PROJECT = "test-vertex-project"
VERTEX_LOCATION = "us-central1"
VERTEX_GEMINI_MODEL = "gemini-2.5-flash"
VERTEX_GEMINI_URL = (
    f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/"
    f"projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/publishers/google/models/"
    f"{VERTEX_GEMINI_MODEL}:generateContent"
)
VERTEX_GEMINI_STREAM_URL = (
    f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/"
    f"projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/publishers/google/models/"
    f"{VERTEX_GEMINI_MODEL}:streamGenerateContent?alt=sse"
)
VERTEX_GEMINI_GLOBAL_URL = (
    f"https://aiplatform.googleapis.com/v1/"
    f"projects/{VERTEX_PROJECT}/locations/global/publishers/google/models/"
    f"{VERTEX_GEMINI_MODEL}:generateContent"
)
VERTEX_CLAUDE_MODEL = "claude-sonnet-4@20250514"
VERTEX_CLAUDE_URL = (
    f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/"
    f"projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/publishers/anthropic/models/"
    f"{VERTEX_CLAUDE_MODEL}:rawPredict"
)
VERTEX_CLAUDE_STREAM_URL = (
    f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/"
    f"projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/publishers/anthropic/models/"
    f"{VERTEX_CLAUDE_MODEL}:streamRawPredict"
)
VERTEX_MISTRAL_MODEL = "mistral-large-2411"
VERTEX_MISTRAL_URL = (
    f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/"
    f"projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/publishers/mistralai/models/"
    f"{VERTEX_MISTRAL_MODEL}:rawPredict"
)
VERTEX_MISTRAL_STREAM_URL = (
    f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/"
    f"projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/publishers/mistralai/models/"
    f"{VERTEX_MISTRAL_MODEL}:streamRawPredict"
)
VERTEX_LLAMA_MODEL = "meta/llama-3.1-405b-instruct-maas"
VERTEX_LLAMA_URL = (
    f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/"
    f"projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/endpoints/openapi/chat/completions"
)
VERTEX_EMBED_MODEL = "text-embedding-005"
VERTEX_EMBED_URL = (
    f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1/"
    f"projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}/publishers/google/models/"
    f"{VERTEX_EMBED_MODEL}:predict"
)
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"


def _fake_google_oauth_transport(
    monkeypatch: pytest.MonkeyPatch,
    *,
    access_token: str = "vertex-ephemeral-oauth-token",
) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def _send(self: requests.Session, request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
        calls.append({"url": request.url, "method": request.method})
        resp = requests.Response()
        resp.status_code = 200
        resp.url = request.url or OAUTH_TOKEN_URL
        resp.headers["Content-Type"] = "application/json"
        resp._content = json.dumps({"access_token": access_token, "expires_in": 3600, "token_type": "Bearer"}).encode(
            "utf-8"
        )
        return resp

    monkeypatch.setattr(requests.Session, "send", _send)
    return calls


def _vertex_gemini_response(
    *,
    parts: Sequence[Mapping[str, object]] = ({"text": "hello from vertex gemini"},),
    finish_reason: str = "STOP",
    prompt_tokens: int = 10,
    candidates_tokens: int = 5,
    thoughts_tokens: int | None = None,
) -> dict[str, object]:
    usage: dict[str, object] = {
        "promptTokenCount": prompt_tokens,
        "candidatesTokenCount": candidates_tokens,
        "totalTokenCount": prompt_tokens + candidates_tokens + (thoughts_tokens or 0),
    }
    if thoughts_tokens is not None:
        usage["thoughtsTokenCount"] = thoughts_tokens
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": list(parts)},
                "finishReason": finish_reason,
                "index": 0,
            }
        ],
        "usageMetadata": usage,
    }


def _vertex_sse_response(events: Sequence[Mapping[str, object]]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode("utf-8")
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def test_vertex_ai_gemini_sync_completion_service_account_auth_and_global_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sa_path = write_ephemeral_service_account_json(tmp_path)
    oauth_calls = _fake_google_oauth_transport(monkeypatch, access_token="vertex-sa-token-1")

    with respx.mock(assert_all_called=True) as mock:
        regional = mock.post(VERTEX_GEMINI_URL).mock(
            return_value=httpx.Response(200, json=_vertex_gemini_response(parts=[{"text": "regional ok"}]))
        )
        global_route = mock.post(VERTEX_GEMINI_GLOBAL_URL).mock(
            return_value=httpx.Response(200, json=_vertex_gemini_response(parts=[{"text": "global ok"}]))
        )
        resp_regional = litellm.completion(
            model=f"vertex_ai/{VERTEX_GEMINI_MODEL}",
            messages=[{"role": "system", "content": "System note"}, {"role": "user", "content": "Hello"}],
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
            temperature=0.4,
            max_tokens=100,
        )
        resp_global = litellm.completion(
            model=VERTEX_GEMINI_MODEL,
            custom_llm_provider="vertex_ai",
            messages=[{"role": "user", "content": "Global hello"}],
            vertex_project=VERTEX_PROJECT,
            vertex_location="global",
            vertex_credentials=str(sa_path),
        )

    assert len(oauth_calls) >= 1
    assert oauth_calls[0]["url"] == OAUTH_TOKEN_URL
    assert regional.call_count == 1
    assert global_route.call_count == 1
    assert regional.calls.last.request.headers["authorization"] == " ".join(("Bearer", "vertex-sa-token-1"))
    assert global_route.calls.last.request.headers["authorization"] == " ".join(("Bearer", "vertex-sa-token-1"))

    sent = json.loads(regional.calls.last.request.content.decode("utf-8"))
    assert sent["system_instruction"] == {"parts": [{"text": "System note"}]}
    assert sent["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]
    assert sent["generationConfig"]["temperature"] == 0.4
    assert sent["generationConfig"]["max_output_tokens"] == 100

    assert resp_regional.choices[0].message.content == "regional ok"
    assert resp_global.choices[0].message.content == "global ok"


def test_vertex_ai_gemini_tool_calls_and_streaming_sync_and_async(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-stream-token")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get time for timezone",
                "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
            },
        }
    ]

    with respx.mock(assert_all_called=True) as mock:
        gen_route = mock.post(VERTEX_GEMINI_URL).mock(
            return_value=httpx.Response(
                200,
                json=_vertex_gemini_response(parts=[{"functionCall": {"name": "get_time", "args": {"tz": "UTC"}}}]),
            )
        )
        stream_route = mock.post(VERTEX_GEMINI_STREAM_URL).mock(
            return_value=_vertex_sse_response(
                [
                    _vertex_gemini_response(parts=[{"text": "vertex "}], finish_reason=""),
                    _vertex_gemini_response(parts=[{"text": "stream"}], finish_reason="STOP"),
                ]
            )
        )
        tool_resp = litellm.completion(
            model=f"vertex_ai/{VERTEX_GEMINI_MODEL}",
            messages=[{"role": "user", "content": "Time in UTC?"}],
            tools=tools,
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        chunks = list(
            litellm.completion(
                model=f"vertex_ai/{VERTEX_GEMINI_MODEL}",
                messages=[{"role": "user", "content": "Stream"}],
                stream=True,
                vertex_project=VERTEX_PROJECT,
                vertex_location=VERTEX_LOCATION,
                vertex_credentials=str(sa_path),
            )
        )

    assert gen_route.call_count == 1
    assert stream_route.call_count == 1
    assert tool_resp.choices[0].finish_reason == "tool_calls"
    parsed_calls = tool_resp.choices[0].message.tool_calls
    assert parsed_calls is not None and parsed_calls[0].function.name == "get_time"
    assert json.loads(parsed_calls[0].function.arguments) == {"tz": "UTC"}
    assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "vertex stream"


@pytest.mark.asyncio
async def test_vertex_ai_gemini_async_completion_and_streaming(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-async-token")

    with respx.mock(assert_all_called=True) as mock:
        mock.post(VERTEX_GEMINI_URL).mock(
            return_value=httpx.Response(200, json=_vertex_gemini_response(parts=[{"text": "async vertex"}]))
        )
        mock.post(VERTEX_GEMINI_STREAM_URL).mock(
            return_value=_vertex_sse_response(
                [
                    _vertex_gemini_response(parts=[{"text": "a"}], finish_reason=""),
                    _vertex_gemini_response(parts=[{"text": "b"}], finish_reason="STOP"),
                ]
            )
        )
        resp = await litellm.acompletion(
            model=VERTEX_GEMINI_MODEL,
            custom_llm_provider="vertex_ai",
            messages=[{"role": "user", "content": "Async hi"}],
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        stream = await litellm.acompletion(
            model=f"vertex_ai/{VERTEX_GEMINI_MODEL}",
            messages=[{"role": "user", "content": "Async stream"}],
            stream=True,
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        parts: list[str] = []
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)

    assert resp.choices[0].message.content == "async vertex"
    assert "".join(parts) == "ab"


def test_vertex_ai_beta_sync_completion_streaming_and_custom_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-beta-token")

    with respx.mock(assert_all_called=True) as mock:
        gen_route = mock.post(VERTEX_GEMINI_URL).mock(
            side_effect=[
                httpx.Response(200, json=_vertex_gemini_response(parts=[{"text": "beta prefix"}])),
                httpx.Response(200, json=_vertex_gemini_response(parts=[{"text": "beta custom"}])),
            ]
        )
        stream_route = mock.post(VERTEX_GEMINI_STREAM_URL).mock(
            return_value=_vertex_sse_response(
                [
                    _vertex_gemini_response(parts=[{"text": "beta "}], finish_reason=""),
                    _vertex_gemini_response(parts=[{"text": "stream"}], finish_reason="STOP"),
                ]
            )
        )
        resp_prefix = litellm.completion(
            model=f"vertex_ai_beta/{VERTEX_GEMINI_MODEL}",
            messages=[{"role": "user", "content": "Beta prefix"}],
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        resp_custom = litellm.completion(
            model=VERTEX_GEMINI_MODEL,
            custom_llm_provider="vertex_ai_beta",
            messages=[{"role": "user", "content": "Beta custom"}],
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        chunks = list(
            litellm.completion(
                model=f"vertex_ai_beta/{VERTEX_GEMINI_MODEL}",
                messages=[{"role": "user", "content": "Beta stream"}],
                stream=True,
                vertex_project=VERTEX_PROJECT,
                vertex_location=VERTEX_LOCATION,
                vertex_credentials=str(sa_path),
            )
        )

    assert gen_route.call_count == 2
    assert stream_route.call_count == 1
    assert gen_route.calls[0].request.headers["authorization"] == " ".join(("Bearer", "vertex-beta-token"))
    assert resp_prefix.choices[0].message.content == "beta prefix"
    assert resp_custom.choices[0].message.content == "beta custom"
    assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "beta stream"


@pytest.mark.asyncio
async def test_vertex_ai_beta_async_completion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-beta-async-token")

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(VERTEX_GEMINI_URL).mock(
            return_value=httpx.Response(200, json=_vertex_gemini_response(parts=[{"text": "beta async ok"}]))
        )
        resp = await litellm.acompletion(
            model=f"vertex_ai_beta/{VERTEX_GEMINI_MODEL}",
            messages=[{"role": "user", "content": "Beta async"}],
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )

    assert route.call_count == 1
    assert resp.choices[0].message.content == "beta async ok"


def test_vertex_ai_claude_partner_model_completion_tools_and_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-claude-token")

    tool_blocks = [
        {"type": "tool_use", "id": "toolu_vertex_1", "name": "calc", "input": {"expr": "2+2"}},
    ]

    with respx.mock(assert_all_called=True) as mock:
        raw_route = mock.post(VERTEX_CLAUDE_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=anthropic_message_response(
                        text="hello from vertex claude",
                        model=VERTEX_CLAUDE_MODEL,
                        input_tokens=14,
                        output_tokens=7,
                    ),
                ),
                httpx.Response(
                    200,
                    json=anthropic_message_response(
                        model=VERTEX_CLAUDE_MODEL,
                        stop_reason="tool_use",
                        content_blocks=tool_blocks,
                    ),
                ),
            ]
        )
        stream_route = mock.post(VERTEX_CLAUDE_STREAM_URL).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=anthropic_sse_bytes(tokens=("claude ", "stream"), model=VERTEX_CLAUDE_MODEL),
            )
        )
        resp = litellm.completion(
            model=f"vertex_ai/{VERTEX_CLAUDE_MODEL}",
            messages=[{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hi Claude"}],
            max_tokens=256,
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        tool_resp = litellm.completion(
            model=VERTEX_CLAUDE_MODEL,
            custom_llm_provider="vertex_ai",
            messages=[{"role": "user", "content": "Calculate 2+2"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "calc",
                        "description": "Evaluate expression",
                        "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}},
                    },
                }
            ],
            max_tokens=256,
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        chunks = list(
            litellm.completion(
                model=f"vertex_ai/{VERTEX_CLAUDE_MODEL}",
                messages=[{"role": "user", "content": "Stream Claude"}],
                stream=True,
                max_tokens=256,
                vertex_project=VERTEX_PROJECT,
                vertex_location=VERTEX_LOCATION,
                vertex_credentials=str(sa_path),
            )
        )

    assert raw_route.call_count == 2
    assert stream_route.call_count == 1
    assert raw_route.calls[0].request.headers["authorization"] == " ".join(("Bearer", "vertex-claude-token"))

    sent = json.loads(raw_route.calls[0].request.content.decode("utf-8"))
    assert sent["anthropic_version"] == "vertex-2023-10-16"
    assert sent["max_tokens"] == 256
    assert "model" not in sent

    assert resp.choices[0].message.content == "hello from vertex claude"
    assert resp.usage.prompt_tokens == 14
    assert resp.usage.completion_tokens == 7

    assert tool_resp.choices[0].finish_reason == "tool_calls"
    parsed_calls = tool_resp.choices[0].message.tool_calls
    assert parsed_calls is not None and parsed_calls[0].id == "toolu_vertex_1"
    assert parsed_calls[0].function.name == "calc"
    assert json.loads(parsed_calls[0].function.arguments) == {"expr": "2+2"}

    assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "claude stream"


def test_vertex_ai_partner_models_mistral_and_llama(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-partner-token")

    with respx.mock(assert_all_called=True) as mock:
        mistral_route = mock.post(VERTEX_MISTRAL_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="bonjour mistral", model=VERTEX_MISTRAL_MODEL),
            )
        )
        mistral_stream_route = mock.post(VERTEX_MISTRAL_STREAM_URL).mock(
            return_value=openai_sse_response(tokens=("mis", "tral"), model=VERTEX_MISTRAL_MODEL)
        )
        llama_route = mock.post(VERTEX_LLAMA_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="hello llama", model=VERTEX_LLAMA_MODEL),
            )
        )
        mistral_resp = litellm.completion(
            model=f"vertex_ai/{VERTEX_MISTRAL_MODEL}",
            messages=[{"role": "user", "content": "Hi Mistral"}],
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        mistral_chunks = list(
            litellm.completion(
                model=f"vertex_ai/{VERTEX_MISTRAL_MODEL}",
                messages=[{"role": "user", "content": "Stream Mistral"}],
                stream=True,
                vertex_project=VERTEX_PROJECT,
                vertex_location=VERTEX_LOCATION,
                vertex_credentials=str(sa_path),
            )
        )
        llama_resp = litellm.completion(
            model=f"vertex_ai/{VERTEX_LLAMA_MODEL}",
            messages=[{"role": "user", "content": "Hi Llama"}],
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )

    assert mistral_route.call_count == 1
    assert mistral_stream_route.call_count == 1
    assert llama_route.call_count == 1
    assert mistral_route.calls.last.request.headers["authorization"] == " ".join(("Bearer", "vertex-partner-token"))
    assert llama_route.calls.last.request.headers["authorization"] == " ".join(("Bearer", "vertex-partner-token"))
    assert mistral_resp.choices[0].message.content == "bonjour mistral"
    assert "".join(c.choices[0].delta.content or "" for c in mistral_chunks if c.choices) == "mistral"
    assert llama_resp.choices[0].message.content == "hello llama"


def test_vertex_ai_sync_and_async_embeddings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-embed-token")
    embed_response = {
        "predictions": [
            {"embeddings": {"values": [0.1, 0.2, 0.3], "statistics": {"token_count": 3, "truncated": False}}},
            {"embeddings": {"values": [0.4, 0.5, 0.6], "statistics": {"token_count": 4, "truncated": False}}},
        ]
    }

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(VERTEX_EMBED_URL).mock(return_value=httpx.Response(200, json=embed_response))
        resp_prefix = litellm.embedding(
            model=f"vertex_ai/{VERTEX_EMBED_MODEL}",
            input=["first doc", "second doc"],
            dimensions=3,
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        resp_custom = litellm.embedding(
            model=VERTEX_EMBED_MODEL,
            custom_llm_provider="vertex_ai",
            input=["first doc", "second doc"],
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )

    assert route.call_count == 2
    assert route.calls[0].request.headers["authorization"] == " ".join(("Bearer", "vertex-embed-token"))
    sent = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert len(sent["instances"]) == 2
    assert sent["parameters"]["outputDimensionality"] == 3
    assert [item["embedding"] for item in resp_prefix.data] == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    assert resp_prefix.usage.prompt_tokens == 7
    assert [item["embedding"] for item in resp_custom.data] == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


@pytest.mark.asyncio
async def test_vertex_ai_async_embedding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-aembed-token")
    embed_response = {
        "predictions": [{"embeddings": {"values": [0.9, 0.8], "statistics": {"token_count": 2, "truncated": False}}}]
    }

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(VERTEX_EMBED_URL).mock(return_value=httpx.Response(200, json=embed_response))
        resp = await litellm.aembedding(
            model=f"vertex_ai/{VERTEX_EMBED_MODEL}",
            input=["async doc"],
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )

    assert route.call_count == 1
    assert resp.data[0]["embedding"] == [0.9, 0.8]
    assert resp.usage.prompt_tokens == 2


def test_vertex_ai_responses_api_bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-responses-token")

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(VERTEX_GEMINI_URL).mock(
            return_value=httpx.Response(200, json=_vertex_gemini_response(parts=[{"text": "vertex responses ok"}]))
        )
        response = litellm.responses(
            model=f"vertex_ai/{VERTEX_GEMINI_MODEL}",
            input="Hello via responses",
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )

    assert route.call_count == 1
    assert response.output_text == "vertex responses ok"


@pytest.mark.asyncio
async def test_vertex_ai_async_responses_and_claude_async_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disable_aiohttp_transport(monkeypatch)
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-async-combo-token")

    with respx.mock(assert_all_called=True) as mock:
        gemini_route = mock.post(VERTEX_GEMINI_URL).mock(
            return_value=httpx.Response(200, json=_vertex_gemini_response(parts=[{"text": "async vertex resp"}]))
        )
        claude_raw = mock.post(VERTEX_CLAUDE_URL).mock(
            return_value=httpx.Response(
                200,
                json=anthropic_message_response(text="async claude", model=VERTEX_CLAUDE_MODEL),
            )
        )
        claude_stream = mock.post(VERTEX_CLAUDE_STREAM_URL).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=anthropic_sse_bytes(tokens=("async ", "claude"), model=VERTEX_CLAUDE_MODEL),
            )
        )
        resp_api = await litellm.aresponses(
            model=f"vertex_ai/{VERTEX_GEMINI_MODEL}",
            input="Async responses",
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        claude_resp = await litellm.acompletion(
            model=f"vertex_ai/{VERTEX_CLAUDE_MODEL}",
            messages=[{"role": "user", "content": "Async Claude"}],
            max_tokens=128,
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        stream = await litellm.acompletion(
            model=f"vertex_ai/{VERTEX_CLAUDE_MODEL}",
            messages=[{"role": "user", "content": "Async stream Claude"}],
            stream=True,
            max_tokens=128,
            vertex_project=VERTEX_PROJECT,
            vertex_location=VERTEX_LOCATION,
            vertex_credentials=str(sa_path),
        )
        parts: list[str] = []
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)

    assert gemini_route.call_count == 1
    assert claude_raw.call_count == 1
    assert claude_stream.call_count == 1
    assert resp_api.output_text == "async vertex resp"
    assert claude_resp.choices[0].message.content == "async claude"
    assert "".join(parts) == "async claude"


def test_vertex_ai_json_string_credentials_env_vars_and_psc_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sa_json_str = write_ephemeral_service_account_json(tmp_path).read_text(encoding="utf-8")
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-json-cred-token")
    monkeypatch.setenv("VERTEXAI_PROJECT", VERTEX_PROJECT)
    monkeypatch.setenv("VERTEXAI_LOCATION", VERTEX_LOCATION)

    psc_base = "https://psc-vertex.example.internal"
    psc_url = (
        f"{psc_base}/v1/projects/{VERTEX_PROJECT}/locations/{VERTEX_LOCATION}"
        f"/endpoints/{VERTEX_GEMINI_MODEL}:generateContent"
    )

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(psc_url).mock(
            return_value=httpx.Response(200, json=_vertex_gemini_response(parts=[{"text": "psc ok"}]))
        )
        response = litellm.completion(
            model=f"vertex_ai/{VERTEX_GEMINI_MODEL}",
            messages=[{"role": "user", "content": "PSC"}],
            api_base=psc_base,
            vertex_credentials=sa_json_str,
            use_psc_endpoint_format=True,
        )

    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == " ".join(("Bearer", "vertex-json-cred-token"))
    assert response.choices[0].message.content == "psc ok"


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, litellm.BadRequestError),
        (429, litellm.RateLimitError),
        (500, litellm.InternalServerError),
    ],
)
def test_vertex_ai_claude_and_embedding_error_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-partner-err-token")

    with respx.mock(assert_all_called=True) as mock:
        mock.post(VERTEX_CLAUDE_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"type": "error", "error": {"type": "api_error", "message": f"claude err {status_code}"}},
            )
        )
        mock.post(VERTEX_EMBED_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"code": status_code, "message": f"vembed err {status_code}"}},
            )
        )
        with pytest.raises(expected_exc) as claude_exc:
            litellm.completion(
                model=f"vertex_ai/{VERTEX_CLAUDE_MODEL}",
                messages=[{"role": "user", "content": "fail"}],
                max_tokens=64,
                vertex_project=VERTEX_PROJECT,
                vertex_location=VERTEX_LOCATION,
                vertex_credentials=str(sa_path),
                num_retries=0,
            )
        with pytest.raises(expected_exc) as embed_exc:
            litellm.embedding(
                model=f"vertex_ai/{VERTEX_EMBED_MODEL}",
                input=["fail"],
                vertex_project=VERTEX_PROJECT,
                vertex_location=VERTEX_LOCATION,
                vertex_credentials=str(sa_path),
                num_retries=0,
            )

    assert f"claude err {status_code}" in str(claude_exc.value)
    assert f"vembed err {status_code}" in str(embed_exc.value)


@pytest.mark.parametrize("provider_prefix", ["vertex_ai", "vertex_ai_beta"])
@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, litellm.BadRequestError),
        (401, litellm.AuthenticationError),
        (403, litellm.BadRequestError),
        (404, litellm.NotFoundError),
        (429, litellm.RateLimitError),
        (500, litellm.InternalServerError),
        (503, litellm.ServiceUnavailableError),
    ],
)
def test_vertex_ai_and_beta_http_error_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_prefix: str,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    sa_path = write_ephemeral_service_account_json(tmp_path)
    _fake_google_oauth_transport(monkeypatch, access_token="vertex-err-token")

    with respx.mock(assert_all_called=True) as mock:
        mock.post(VERTEX_GEMINI_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"code": status_code, "message": f"vertex err {status_code}", "status": "ERR"}},
            )
        )
        with pytest.raises(expected_exc) as exc_info:
            litellm.completion(
                model=f"{provider_prefix}/{VERTEX_GEMINI_MODEL}",
                messages=[{"role": "user", "content": "trigger error"}],
                vertex_project=VERTEX_PROJECT,
                vertex_location=VERTEX_LOCATION,
                vertex_credentials=str(sa_path),
                num_retries=0,
            )

    assert f"vertex err {status_code}" in str(exc_info.value)
