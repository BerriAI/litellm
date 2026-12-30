import json
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

SPICYAPI_CHAT_MODELS: Final = (
    "anthropic/claude-opus-5.6/chat",
    "anthropic/claude-sonnet-5.5/chat",
    "anthropic/claude-haiku-5.5/chat",
    "openai/gpt-6.2-sol/chat",
    "google/gemini-3.8-flash/chat",
    "google/gemini-3.1-pro-preview/chat",
    "deepseek/v4.1-flash/chat",
    "deepseek/v4-pro/chat",
    "xai/grok-4.7/chat",
    "xai/grok-4.3/chat",
    "alibaba/qwen-4-35b-a3b/chat",
    "zai/glm-5.3-flash/chat",
    "minimax/m3.1-flash/chat",
)

SPICYAPI_EMBEDDING_MODELS: Final = (
    "openai/text-embedding-3-large/embedding",
    "openai/text-embedding-3-small/embedding",
)


@pytest.mark.parametrize("provider_key", [None, ""])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_missing_spicyapi_key_never_sends_openai_credentials(
    monkeypatch: pytest.MonkeyPatch, provider_key: str | None, asynchronous: bool
) -> None:
    monkeypatch.delenv("SPICY_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-environment-key")
    monkeypatch.setattr(litellm, "openai_key", "fake-openai-global-key")
    monkeypatch.setattr(litellm, "api_key", None)
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post("https://api.spicyapi.ai/v1/chat/completions").respond(401)
        if asynchronous:
            with pytest.raises(litellm.AuthenticationError, match="SPICY_API_KEY"):
                await litellm.acompletion(
                    model="spicyapi/deepseek/v4.1-flash/chat",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key=provider_key,
                    num_retries=0,
                )
        else:
            with pytest.raises(litellm.AuthenticationError, match="SPICY_API_KEY"):
                litellm.completion(
                    model="spicyapi/deepseek/v4.1-flash/chat",
                    messages=[{"role": "user", "content": "Hello"}],
                    api_key=provider_key,
                    num_retries=0,
                )
        assert len(upstream.calls) == 0


@pytest.mark.parametrize("model", SPICYAPI_CHAT_MODELS + SPICYAPI_EMBEDDING_MODELS)
def test_spicyapi_resolves_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    monkeypatch.setenv("SPICY_API_KEY", "sk-spicy-fake-env")
    assert get_llm_provider(model=f"spicyapi/{model}") == (
        model,
        "spicyapi",
        "sk-spicy-fake-env",
        "https://api.spicyapi.ai/v1",
    )
    assert get_llm_provider(
        model=f"spicyapi/{model}",
        api_key="sk-spicy-explicit",
        api_base="https://gateway.example/v1",
    ) == (model, "spicyapi", "sk-spicy-explicit", "https://gateway.example/v1")


@pytest.mark.parametrize("cached_tokens", [0, 80])
@pytest.mark.parametrize("model", SPICYAPI_CHAT_MODELS)
def test_spicyapi_chat_forwards_tools_and_accounts_for_cache(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, cached_tokens: int, model: str
) -> None:
    monkeypatch.setenv("SPICY_API_KEY", "sk-spicy-fake-env")
    tool: Final = {
        "type": "function",
        "function": {"name": "get_quote", "parameters": {"type": "object", "properties": {}}},
    }
    tool_call: Final = {
        "id": "call-spicy-test",
        "type": "function",
        "function": {"name": "get_quote", "arguments": "{}"},
    }
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.spicyapi.ai/v1/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-spicy-test",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
            },
        )
        response: Final = litellm.completion(
            model=f"spicyapi/{model}",
            messages=[{"role": "user", "content": "Get a quote"}],
            max_tokens=64,
            reasoning_effort="low",
            tools=[tool],
            tool_choice="required",
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer sk-spicy-fake-env"
    assert body["model"] == model
    assert body["reasoning_effort"] == "low"
    assert body["tools"] == [tool]
    assert body["tool_choice"] == "required"
    assert response.choices[0].message.tool_calls[0].model_dump() == tool_call
    assert response.choices[0].finish_reason == "tool_calls"
    rates: Final = litellm.model_cost[f"spicyapi/{model}"]
    expected: Final = (
        (100 - cached_tokens) * rates["input_cost_per_token"]
        + cached_tokens * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def _plain_chat_completion(model: str) -> dict[str, object]:
    return {
        "id": "chatcmpl-spicy-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
    }


def test_spicyapi_responses_endpoint_routes_natively(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("SPICY_API_KEY", "sk-spicy-fake-env")
    model: Final = "openai/gpt-6.2-sol/chat"
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post("https://api.spicyapi.ai/v1/chat/completions").respond(
            200, json=_plain_chat_completion(model)
        )
        route: Final = upstream.post("https://api.spicyapi.ai/v1/responses").respond(
            200,
            json={
                "id": "resp_spicy_test",
                "object": "response",
                "created_at": 1,
                "model": model,
                "status": "completed",
                "output": [
                    {
                        "id": "msg_spicy_test",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "pong", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
            },
        )
        response: Final = litellm.responses(
            model=f"spicyapi/{model}",
            input="ping",
            reasoning={"effort": "low"},
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert chat.call_count == 0
    assert request.headers["authorization"] == "Bearer sk-spicy-fake-env"
    assert body["model"] == model
    assert response.output[0].content[0].text == "pong"


@pytest.mark.asyncio
async def test_spicyapi_messages_endpoint_routes_natively(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("SPICY_API_KEY", "sk-spicy-fake-env")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    model: Final = "anthropic/claude-sonnet-5.5/chat"
    with respx.mock(assert_all_called=False) as upstream:
        chat: Final = upstream.post("https://api.spicyapi.ai/v1/chat/completions").respond(
            200, json=_plain_chat_completion(model)
        )
        route: Final = upstream.post("https://api.spicyapi.ai/v1/messages").respond(
            200,
            json={
                "id": "msg_spicy_test",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": "pong"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model=f"spicyapi/{model}",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=256,
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert chat.call_count == 0
    assert request.headers["authorization"] == "Bearer sk-spicy-fake-env"
    assert body["model"] == model
    assert response["content"][0]["text"] == "pong"


@pytest.mark.parametrize("model", SPICYAPI_EMBEDDING_MODELS)
def test_spicyapi_embeddings_endpoint_and_cost(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None, model: str
) -> None:
    monkeypatch.setenv("SPICY_API_KEY", "sk-spicy-fake-env")
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.spicyapi.ai/v1/embeddings").respond(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
                "model": model,
                "usage": {"prompt_tokens": 1000, "total_tokens": 1000},
            },
        )
        response: Final = litellm.embedding(
            model=f"spicyapi/{model}",
            input=["hello world"],
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer sk-spicy-fake-env"
    assert body["model"] == model
    assert response.data[0]["embedding"] == [0.1, 0.2, 0.3]
    rates: Final = litellm.model_cost[f"spicyapi/{model}"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(1000 * rates["input_cost_per_token"])


def test_spicyapi_unlisted_model_keeps_tools_and_stays_unpriced(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setenv("SPICY_API_KEY", "sk-spicy-fake-env")
    model: Final = "vendor/unlisted-preview/chat"
    tool: Final = {
        "type": "function",
        "function": {"name": "get_quote", "parameters": {"type": "object", "properties": {}}},
    }
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.spicyapi.ai/v1/chat/completions").respond(
            200, json=_plain_chat_completion(model)
        )
        response: Final = litellm.completion(
            model=f"spicyapi/{model}",
            messages=[{"role": "user", "content": "Get a quote"}],
            max_tokens=64,
            tools=[tool],
            tool_choice="auto",
        )
    body: Final = json.loads(route.calls.last.request.content)
    assert body["model"] == model
    assert body["tools"] == [tool]
    assert body["tool_choice"] == "auto"
    with pytest.raises(litellm.ModelNotMappedError):
        litellm.completion_cost(completion_response=response)
