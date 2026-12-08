import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.proxy.spend_tracking.budget_reservation import estimate_request_max_cost

_API_BASE: Final = "https://api.quickrouter.ai/v1"
_CHAT_URL: Final = f"{_API_BASE}/chat/completions"
_MODEL: Final = "claude-sonnet-5-5"
_KEY: Final = "quickrouter-test-key"


def test_quickrouter_provider_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUICKROUTER_API_KEY", _KEY)

    assert get_llm_provider(model=f"quickrouter/{_MODEL}") == (_MODEL, "quickrouter", _KEY, _API_BASE)
    assert "quickrouter" in litellm.provider_list
    assert f"quickrouter/{_MODEL}" in litellm.models_by_provider["quickrouter"]


def test_quickrouter_model_capabilities_match_chat_completions() -> None:
    assert litellm.supports_function_calling(f"quickrouter/{_MODEL}")
    assert not litellm.supports_function_calling("quickrouter/gpt-6.2-astra")
    assert litellm.supports_vision("quickrouter/gemini-4-carbon")
    assert litellm.supports_response_schema("quickrouter/gemini-4-carbon")


def test_quickrouter_preserves_explicit_credentials_and_nested_model_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUICKROUTER_API_KEY", _KEY)

    assert get_llm_provider(
        model="quickrouter/vendor/custom-model",
        api_base="https://gateway.example/v1",
        api_key="explicit-test-key",
    ) == ("vendor/custom-model", "quickrouter", "explicit-test-key", "https://gateway.example/v1")


@pytest.mark.parametrize("explicit_key", [False, True])
def test_quickrouter_forwards_vision_and_native_schema(monkeypatch: pytest.MonkeyPatch, explicit_key: bool) -> None:
    if explicit_key:
        monkeypatch.delenv("QUICKROUTER_API_KEY", raising=False)
    else:
        monkeypatch.setenv("QUICKROUTER_API_KEY", _KEY)
    monkeypatch.setattr(litellm, "api_key", "sk-other-provider-key")
    model: Final = "gemini-4-carbon"
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image"},
                {"type": "image_url", "image_url": {"url": "https://images.example/pixel.png"}},
            ],
        },
    ]
    response_format: Final = {
        "type": "json_schema",
        "json_schema": {
            "name": "label",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
                "additionalProperties": False,
            },
        },
    }

    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(
            200,
            json={
                "id": "chatcmpl_quickrouter_schema",
                "object": "chat.completion",
                "created": 1_790_000_000,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"label":"test image"}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )
        response: Final = litellm.completion(
            model=f"quickrouter/{model}",
            messages=messages,
            response_format=response_format,
            api_key=_KEY if explicit_key else None,
        )

    assert route.call_count == 1
    request: Final = route.calls.last.request
    payload: Final = json.loads(request.content)
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert payload["model"] == model
    assert payload["messages"] == messages
    assert payload["response_format"] == response_format
    assert json.loads(response.choices[0].message.content) == {"label": "test image"}
    assert response.usage.total_tokens == 15


def test_quickrouter_streams_function_call_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUICKROUTER_API_KEY", _KEY)
    tools: Final = [
        {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}},
    ]
    chunks: Final = (
        {
            "role": "assistant",
            "tool_calls": [
                {"index": 0, "id": "call_lookup", "type": "function", "function": {"name": "lookup", "arguments": "{"}}
            ],
        },
        {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]},
        {},
    )
    events: Final = [
        json.dumps(
            {
                "id": "chatcmpl_quickrouter_stream",
                "object": "chat.completion.chunk",
                "created": 1_790_000_000,
                "model": _MODEL,
                "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls" if not delta else None}],
            }
        )
        for delta in chunks
    ]

    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text="".join(f"data: {event}\n\n" for event in (*events, "[DONE]")),
            ),
        )
        response: Final = list(
            litellm.completion(
                model=f"quickrouter/{_MODEL}",
                messages=[{"role": "user", "content": "Find the sample"}],
                tools=tools,
                tool_choice="auto",
                stream=True,
            )
        )

    assert route.call_count == 1
    request: Final = route.calls.last.request
    payload: Final = json.loads(request.content)
    assert request.headers["authorization"] == f"Bearer {_KEY}"
    assert payload["stream"] is True
    assert payload["tools"] == tools
    assert payload["tool_choice"] == "auto"
    calls: Final = [call for chunk in response for call in chunk.choices[0].delta.tool_calls or ()]
    assert calls[0].id == "call_lookup"
    assert calls[0].function.name == "lookup"
    assert "".join(call.function.arguments or "" for call in calls) == "{}"
    assert any(chunk.choices[0].finish_reason == "tool_calls" for chunk in response)


def test_quickrouter_preserves_upstream_authentication_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUICKROUTER_API_KEY", _KEY)

    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(
            401,
            json={"error": {"message": "Invalid QuickRouter key", "type": "invalid_request_error"}},
        )
        with pytest.raises(litellm.AuthenticationError, match="Invalid QuickRouter key") as error:
            litellm.completion(
                model=f"quickrouter/{_MODEL}",
                messages=[{"role": "user", "content": "Hi"}],
                num_retries=0,
            )

    assert route.call_count == 1
    assert error.value.status_code == 401
    assert error.value.llm_provider == "quickrouter"


def test_quickrouter_does_not_fall_back_to_openai_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUICKROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-test-key")

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(200)
        with pytest.raises(litellm.AuthenticationError, match="QUICKROUTER_API_KEY"):
            litellm.completion(model=f"quickrouter/{_MODEL}", messages=[{"role": "user", "content": "Hi"}])

    assert route.call_count == 0


@pytest.mark.parametrize("experimental_handler", ["false", "true"])
@pytest.mark.asyncio
async def test_quickrouter_cannot_send_global_api_key(
    monkeypatch: pytest.MonkeyPatch, experimental_handler: str
) -> None:
    monkeypatch.delenv("QUICKROUTER_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_key", "sk-other-provider-key")
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", experimental_handler)

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(_CHAT_URL).respond(
            200,
            json={
                "id": "chatcmpl_quickrouter",
                "model": _MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            },
        )
        with pytest.raises(litellm.AuthenticationError, match="QUICKROUTER_API_KEY") as error:
            await litellm.acompletion(model=f"quickrouter/{_MODEL}", messages=[{"role": "user", "content": "Hi"}])
        assert route.call_count == 0

    assert error.value.llm_provider == "quickrouter"


@pytest.mark.parametrize("model", sorted(litellm.models_by_provider["quickrouter"]))
def test_quickrouter_charges_reported_token_usage(model: str) -> None:
    rates: Final = litellm.model_cost[model]
    prompt_tokens, completion_tokens = 1_200, 250
    response: Final = litellm.ModelResponse(
        model=model.removeprefix("quickrouter/"),
        usage=litellm.Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
    expected: Final = prompt_tokens * rates["input_cost_per_token"] + completion_tokens * rates["output_cost_per_token"]

    assert expected > 0
    assert litellm.completion_cost(completion_response=response, model=model, custom_llm_provider="quickrouter") == (
        pytest.approx(expected)
    )


def test_quickrouter_reserves_budget_for_input_and_max_output_tokens() -> None:
    model: Final = f"quickrouter/{_MODEL}"
    request: Final = {"model": model, "messages": [{"role": "user", "content": "Hi"}]}
    input_tokens, max_tokens = 32, 10
    estimated: Final = estimate_request_max_cost(
        {**request, "max_tokens": max_tokens}, "/v1/chat/completions", None, {model: input_tokens}
    )
    rates: Final = litellm.model_cost[model]
    expected: Final = input_tokens * rates["input_cost_per_token"] + max_tokens * rates["output_cost_per_token"]

    assert expected > 0
    assert estimated == pytest.approx(expected)
