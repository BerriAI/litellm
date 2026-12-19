from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import httpx
import pytest
import respx

import litellm
from tests._support.sdk_blackbox import disable_aiohttp_transport

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_GENERATE_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
GEMINI_STREAM_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:streamGenerateContent?alt=sse"
)
GEMINI_EMBED_MODEL = "text-embedding-004"
GEMINI_BATCH_EMBED_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_EMBED_MODEL}:batchEmbedContents"
)


def _gemini_response(
    *,
    parts: Sequence[Mapping[str, object]] = ({"text": "hello from gemini"},),
    finish_reason: str = "STOP",
    prompt_tokens: int = 12,
    candidates_tokens: int = 6,
    thoughts_tokens: int | None = None,
    cached_tokens: int | None = None,
) -> dict[str, object]:
    usage: dict[str, object] = {
        "promptTokenCount": prompt_tokens,
        "candidatesTokenCount": candidates_tokens,
        "totalTokenCount": prompt_tokens + candidates_tokens + (thoughts_tokens or 0),
    }
    if thoughts_tokens is not None:
        usage["thoughtsTokenCount"] = thoughts_tokens
    if cached_tokens is not None:
        usage["cachedContentTokenCount"] = cached_tokens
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


def _gemini_sse_response(events: Sequence[Mapping[str, object]]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode("utf-8")
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def test_gemini_sync_completion_request_translation_and_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    safety_settings = [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"}]
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer_schema",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    }

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GEMINI_GENERATE_URL).mock(
            return_value=httpx.Response(
                200,
                json=_gemini_response(
                    parts=[{"text": '{"answer": "42"}'}],
                    prompt_tokens=20,
                    candidates_tokens=8,
                    cached_tokens=5,
                ),
            )
        )
        response = litellm.completion(
            model=f"gemini/{GEMINI_MODEL}",
            api_key="test-gemini-key",
            messages=[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "What is the answer?"},
                {"role": "assistant", "content": "Thinking."},
                {"role": "user", "content": "Final answer please."},
            ],
            temperature=0.3,
            top_p=0.9,
            max_tokens=128,
            stop=["END"],
            seed=7,
            response_format=response_format,
            safety_settings=safety_settings,
            reasoning_effort="low",
        )

    assert route.call_count == 1
    req = route.calls.last.request
    assert str(req.url) == GEMINI_GENERATE_URL
    assert "key=" not in str(req.url)
    assert req.headers["x-goog-api-key"] == "test-gemini-key"

    body = json.loads(req.content.decode("utf-8"))
    assert body["system_instruction"] == {"parts": [{"text": "Be concise."}]}
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "What is the answer?"}]},
        {"role": "model", "parts": [{"text": "Thinking."}]},
        {"role": "user", "parts": [{"text": "Final answer please."}]},
    ]
    gen_cfg = body["generationConfig"]
    assert gen_cfg["temperature"] == 0.3
    assert gen_cfg["top_p"] == 0.9
    assert gen_cfg["max_output_tokens"] == 128
    assert gen_cfg["stop_sequences"] == ["END"]
    assert gen_cfg["seed"] == 7
    assert gen_cfg["response_mime_type"] == "application/json"
    assert gen_cfg["response_json_schema"]["type"] == "object"
    assert gen_cfg["thinkingConfig"]["includeThoughts"] is True
    assert body["safetySettings"] == safety_settings

    assert response.choices[0].message.content == '{"answer": "42"}'
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 20
    assert response.usage.completion_tokens == 8
    assert response.usage.total_tokens == 28
    assert response.usage.prompt_tokens_details.cached_tokens == 5


def test_gemini_custom_llm_provider_env_key_and_custom_api_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini-key")
    custom_base = "https://gemini-proxy.example.internal/v1beta"
    expected_url = f"{custom_base}/models/{GEMINI_MODEL}:generateContent"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(expected_url).mock(
            return_value=httpx.Response(200, json=_gemini_response(parts=[{"text": "via custom provider"}]))
        )
        response = litellm.completion(
            model=GEMINI_MODEL,
            custom_llm_provider="gemini",
            api_base=custom_base,
            messages=[{"role": "user", "content": "Hello"}],
        )

    assert route.call_count == 1
    assert route.calls.last.request.headers["x-goog-api-key"] == "env-gemini-key"
    assert response.choices[0].message.content == "via custom provider"


def test_gemini_reasoning_thought_parts_and_finish_reason_mapping() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post(GEMINI_GENERATE_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=_gemini_response(
                        parts=[
                            {"thought": True, "text": "step 1: compute 2+2"},
                            {"text": "The answer is 4."},
                        ],
                        finish_reason="STOP",
                        prompt_tokens=10,
                        candidates_tokens=5,
                        thoughts_tokens=9,
                    ),
                ),
                httpx.Response(
                    200,
                    json=_gemini_response(parts=[{"text": "cut off"}], finish_reason="MAX_TOKENS"),
                ),
                httpx.Response(
                    200,
                    json=_gemini_response(parts=[{"text": ""}], finish_reason="SAFETY"),
                ),
            ]
        )
        reasoning_resp = litellm.completion(
            model=f"gemini/{GEMINI_MODEL}",
            api_key="test-gemini-key",
            messages=[{"role": "user", "content": "2+2?"}],
        )
        length_resp = litellm.completion(
            model=f"gemini/{GEMINI_MODEL}",
            api_key="test-gemini-key",
            messages=[{"role": "user", "content": "long"}],
        )
        safety_resp = litellm.completion(
            model=f"gemini/{GEMINI_MODEL}",
            api_key="test-gemini-key",
            messages=[{"role": "user", "content": "blocked"}],
        )

    msg = reasoning_resp.choices[0].message
    assert msg.content == "The answer is 4."
    assert msg.reasoning_content == "step 1: compute 2+2"
    assert reasoning_resp.usage.completion_tokens_details.reasoning_tokens == 9
    assert length_resp.choices[0].finish_reason == "length"
    assert safety_resp.choices[0].finish_reason == "content_filter"


def test_gemini_tool_calls_function_call_and_function_response() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_stock",
                "description": "Get stock price",
                "parameters": {
                    "type": "object",
                    "properties": {"ticker": {"type": "string"}},
                    "required": ["ticker"],
                },
            },
        }
    ]

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GEMINI_GENERATE_URL).mock(
            side_effect=[
                httpx.Response(
                    200,
                    json=_gemini_response(
                        parts=[{"functionCall": {"name": "lookup_stock", "args": {"ticker": "GOOG"}}}],
                        finish_reason="STOP",
                    ),
                ),
                httpx.Response(
                    200,
                    json=_gemini_response(parts=[{"text": "GOOG is at 180 USD."}]),
                ),
            ]
        )
        first = litellm.completion(
            model=f"gemini/{GEMINI_MODEL}",
            api_key="test-gemini-key",
            messages=[{"role": "user", "content": "Price of GOOG?"}],
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "lookup_stock"}},
        )
        tool_calls = first.choices[0].message.tool_calls
        assert first.choices[0].finish_reason == "tool_calls"
        assert tool_calls is not None and len(tool_calls) == 1
        assert tool_calls[0].function.name == "lookup_stock"
        assert json.loads(tool_calls[0].function.arguments) == {"ticker": "GOOG"}

        second = litellm.completion(
            model=f"gemini/{GEMINI_MODEL}",
            api_key="test-gemini-key",
            messages=[
                {"role": "user", "content": "Price of GOOG?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": tool_calls[0].id,
                            "type": "function",
                            "function": {"name": "lookup_stock", "arguments": '{"ticker": "GOOG"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": tool_calls[0].id,
                    "name": "lookup_stock",
                    "content": '{"price": 180}',
                },
            ],
            tools=tools,
        )

    assert route.call_count == 2
    first_body = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert first_body["tools"][0]["function_declarations"][0]["name"] == "lookup_stock"
    assert first_body["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"
    assert first_body["toolConfig"]["functionCallingConfig"]["allowed_function_names"] == ["lookup_stock"]

    second_body = json.loads(route.calls[1].request.content.decode("utf-8"))
    assert second_body["contents"][1]["parts"][0]["function_call"] == {
        "name": "lookup_stock",
        "args": {"ticker": "GOOG"},
    }
    fn_resp = second_body["contents"][2]["parts"][0]["function_response"]
    assert fn_resp["name"] == "lookup_stock"
    assert fn_resp["response"] == {"price": 180}
    assert second.choices[0].message.content == "GOOG is at 180 USD."


def test_gemini_sync_sse_streaming_text_reasoning_and_tool_calls() -> None:
    sse_events = [
        _gemini_response(parts=[{"thought": True, "text": "plan "}], finish_reason=""),
        _gemini_response(parts=[{"text": "Hello"}], finish_reason=""),
        _gemini_response(
            parts=[{"text": " world"}],
            finish_reason="STOP",
            prompt_tokens=11,
            candidates_tokens=4,
            thoughts_tokens=3,
        ),
    ]
    tool_sse_events = [
        _gemini_response(
            parts=[{"functionCall": {"name": "ping", "args": {"host": "example.com"}}}],
            finish_reason="STOP",
        )
    ]

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GEMINI_STREAM_URL).mock(
            side_effect=[_gemini_sse_response(sse_events), _gemini_sse_response(tool_sse_events)]
        )
        chunks = list(
            litellm.completion(
                model=f"gemini/{GEMINI_MODEL}",
                api_key="test-gemini-key",
                messages=[{"role": "user", "content": "Stream text"}],
                stream=True,
                stream_options={"include_usage": True},
            )
        )
        tool_chunks = list(
            litellm.completion(
                model=GEMINI_MODEL,
                custom_llm_provider="gemini",
                api_key="test-gemini-key",
                messages=[{"role": "user", "content": "Stream tool"}],
                stream=True,
            )
        )

    assert route.call_count == 2
    assert route.calls[0].request.headers["x-goog-api-key"] == "test-gemini-key"
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    reasoning = "".join(getattr(c.choices[0].delta, "reasoning_content", None) or "" for c in chunks if c.choices)
    assert text == "Hello world"
    assert reasoning == "plan "

    tool_deltas = [
        tc
        for c in tool_chunks
        if c.choices and c.choices[0].delta.tool_calls
        for tc in c.choices[0].delta.tool_calls
    ]
    assert len(tool_deltas) == 1
    assert tool_deltas[0].function.name == "ping"
    assert json.loads(tool_deltas[0].function.arguments) == {"host": "example.com"}


@pytest.mark.asyncio
async def test_gemini_async_completion_and_sse_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        gen_route = mock.post(GEMINI_GENERATE_URL).mock(
            return_value=httpx.Response(200, json=_gemini_response(parts=[{"text": "async hello"}]))
        )
        stream_route = mock.post(GEMINI_STREAM_URL).mock(
            return_value=_gemini_sse_response(
                [
                    _gemini_response(parts=[{"text": "async "}], finish_reason=""),
                    _gemini_response(parts=[{"text": "stream"}], finish_reason="STOP"),
                ]
            )
        )
        resp = await litellm.acompletion(
            model=GEMINI_MODEL,
            custom_llm_provider="gemini",
            api_key="test-gemini-key",
            messages=[{"role": "user", "content": "Hi async"}],
        )
        stream = await litellm.acompletion(
            model=f"gemini/{GEMINI_MODEL}",
            api_key="test-gemini-key",
            messages=[{"role": "user", "content": "Stream async"}],
            stream=True,
        )
        parts: list[str] = []
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)

    assert gen_route.call_count == 1
    assert stream_route.call_count == 1
    assert resp.choices[0].message.content == "async hello"
    assert "".join(parts) == "async stream"


def test_gemini_sync_embedding_model_prefix_and_custom_provider() -> None:
    embed_payload = {"embeddings": [{"values": [0.1, 0.2, 0.3]}, {"values": [0.4, 0.5, 0.6]}]}

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GEMINI_BATCH_EMBED_URL).mock(return_value=httpx.Response(200, json=embed_payload))
        resp_prefix = litellm.embedding(
            model=f"gemini/{GEMINI_EMBED_MODEL}",
            input=["hello", "world"],
            api_key="test-gemini-key",
            dimensions=3,
        )
        resp_custom = litellm.embedding(
            model=GEMINI_EMBED_MODEL,
            custom_llm_provider="gemini",
            input=["hello", "world"],
            api_key="test-gemini-key",
        )

    assert route.call_count == 2
    assert route.calls[0].request.headers["x-goog-api-key"] == "test-gemini-key"
    sent = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert len(sent["requests"]) == 2
    assert sent["requests"][0]["outputDimensionality"] == 3
    assert [item["embedding"] for item in resp_prefix.data] == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    assert [item["embedding"] for item in resp_custom.data] == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


@pytest.mark.asyncio
async def test_gemini_async_embedding(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    embed_payload = {"embeddings": [{"values": [0.7, 0.8]}]}

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GEMINI_BATCH_EMBED_URL).mock(return_value=httpx.Response(200, json=embed_payload))
        resp = await litellm.aembedding(
            model=f"gemini/{GEMINI_EMBED_MODEL}",
            input=["async embed"],
            api_key="test-gemini-key",
        )

    assert route.call_count == 1
    assert resp.data[0]["embedding"] == [0.7, 0.8]


def test_gemini_responses_api_bridge() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GEMINI_GENERATE_URL).mock(
            return_value=httpx.Response(200, json=_gemini_response(parts=[{"text": "bridged response"}]))
        )
        response = litellm.responses(
            model=f"gemini/{GEMINI_MODEL}",
            input="Say hi via responses",
            api_key="test-gemini-key",
        )

    assert route.call_count == 1
    assert response.output_text == "bridged response"


@pytest.mark.asyncio
async def test_gemini_async_responses_api_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GEMINI_GENERATE_URL).mock(
            return_value=httpx.Response(200, json=_gemini_response(parts=[{"text": "async bridged"}]))
        )
        response = await litellm.aresponses(
            model=f"gemini/{GEMINI_MODEL}",
            input="Async responses",
            api_key="test-gemini-key",
        )

    assert route.call_count == 1
    assert response.output_text == "async bridged"


def test_gemini_google_api_key_env_fallback_and_tool_choice_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-fallback-key")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {"type": "object", "properties": {"host": {"type": "string"}}},
            },
        }
    ]

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(GEMINI_GENERATE_URL).mock(
            side_effect=[
                httpx.Response(200, json=_gemini_response(parts=[{"text": "no tool"}])),
                httpx.Response(200, json=_gemini_response(parts=[{"text": "required tool"}])),
            ]
        )
        litellm.completion(
            model=f"gemini/{GEMINI_MODEL}",
            messages=[{"role": "user", "content": "No tool"}],
            tools=tools,
            tool_choice="none",
        )
        litellm.completion(
            model=f"gemini/{GEMINI_MODEL}",
            messages=[{"role": "user", "content": "Must call tool"}],
            tools=tools,
            tool_choice="required",
        )

    assert route.call_count == 2
    assert route.calls[0].request.headers["x-goog-api-key"] == "google-fallback-key"
    body_none = json.loads(route.calls[0].request.content.decode("utf-8"))
    body_req = json.loads(route.calls[1].request.content.decode("utf-8"))
    assert body_none["toolConfig"]["functionCallingConfig"]["mode"] == "NONE"
    assert body_req["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (400, litellm.BadRequestError),
        (429, litellm.RateLimitError),
    ],
)
def test_gemini_embedding_http_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post(GEMINI_BATCH_EMBED_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"code": status_code, "message": f"embed err {status_code}"}},
            )
        )
        with pytest.raises(expected_exc) as exc_info:
            litellm.embedding(
                model=f"gemini/{GEMINI_EMBED_MODEL}",
                input=["bad"],
                api_key="test-gemini-key",
                num_retries=0,
            )

    assert f"embed err {status_code}" in str(exc_info.value)


def test_gemini_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("PALM_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_key", None)

    with pytest.raises(litellm.APIConnectionError, match="Missing Gemini API key"):
        litellm.completion(
            model=f"gemini/{GEMINI_MODEL}",
            messages=[{"role": "user", "content": "no key"}],
        )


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
def test_gemini_http_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post(GEMINI_GENERATE_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"code": status_code, "message": f"gemini err {status_code}", "status": "ERR"}},
            )
        )
        with pytest.raises(expected_exc) as exc_info:
            litellm.completion(
                model=f"gemini/{GEMINI_MODEL}",
                api_key="test-gemini-key",
                messages=[{"role": "user", "content": "trigger error"}],
                num_retries=0,
            )

    assert f"gemini err {status_code}" in str(exc_info.value)


@pytest.mark.asyncio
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
async def test_gemini_async_http_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    disable_aiohttp_transport(monkeypatch)

    with respx.mock(assert_all_called=True) as mock:
        mock.post(GEMINI_GENERATE_URL).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"code": status_code, "message": f"async gemini err {status_code}", "status": "ERR"}},
            )
        )
        with pytest.raises(expected_exc) as exc_info:
            await litellm.acompletion(
                model=GEMINI_MODEL,
                custom_llm_provider="gemini",
                api_key="test-gemini-key",
                messages=[{"role": "user", "content": "trigger async error"}],
                num_retries=0,
            )

    assert f"async gemini err {status_code}" in str(exc_info.value)
