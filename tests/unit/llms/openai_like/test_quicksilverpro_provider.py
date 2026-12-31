import json
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache

BASE_URL: Final = "https://api.quicksilverpro.io/v1"
QUICKSILVERPRO_MODELS: Final = (
    "deepseek-v4.1-flash-1214",
    "gemini-4-neon",
    "glm-5.3-flash",
    "glm-5.4",
    "gpt-6.2-sol",
    "gpt-6.3-astra",
    "kimi-k3.1-pro",
    "qwen4-35b-a3b",
    "qwen4-max",
)
LONG_CONTEXT_MODELS: Final = ("gpt-6.2-sol", "gpt-6.3-astra")
TOOL: Final = {
    "type": "function",
    "function": {"name": "get_number", "parameters": {"type": "object", "properties": {}}},
}


def _chat_completion(model: str, prompt_tokens: int, cached_tokens: int) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 5,
            "total_tokens": prompt_tokens + 5,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


@pytest.fixture(autouse=True)
def quicksilverpro_key(monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None) -> None:
    monkeypatch.setenv("QUICKSILVERPRO_API_KEY", "fake-environment-key")
    monkeypatch.delenv("QUICKSILVERPRO_API_BASE", raising=False)


@pytest.mark.parametrize("model", QUICKSILVERPRO_MODELS)
def test_chat_sends_tools_and_effort_and_prices_cached_tokens(model: str) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE_URL}/chat/completions").respond(
            200, json=_chat_completion(model, prompt_tokens=100, cached_tokens=80)
        )
        response: Final = litellm.completion(
            model=f"quicksilverpro/{model}",
            messages=[{"role": "user", "content": "ping"}],
            max_completion_tokens=64,
            reasoning_effort="low",
            tools=[TOOL],
            tool_choice="required",
        )
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(request.content) == {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_completion_tokens": 64,
        "reasoning_effort": "low",
        "tools": [TOOL],
        "tool_choice": "required",
    }
    rates: Final = litellm.model_cost[f"quicksilverpro/{model}"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        20 * rates["input_cost_per_token"]
        + 80 * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )


@pytest.mark.parametrize("model", LONG_CONTEXT_MODELS)
def test_a_prompt_over_200k_tokens_is_priced_at_the_long_context_rates(model: str) -> None:
    with respx.mock() as upstream:
        upstream.post(f"{BASE_URL}/chat/completions").respond(
            200, json=_chat_completion(model, prompt_tokens=200_100, cached_tokens=100)
        )
        response: Final = litellm.completion(
            model=f"quicksilverpro/{model}", messages=[{"role": "user", "content": "ping"}]
        )
    rates: Final = litellm.model_cost[f"quicksilverpro/{model}"]
    assert rates["input_cost_per_token_above_200k_tokens"] > rates["input_cost_per_token"]
    assert litellm.completion_cost(completion_response=response) == pytest.approx(
        200_000 * rates["input_cost_per_token_above_200k_tokens"]
        + 100 * rates["cache_read_input_token_cost_above_200k_tokens"]
        + 5 * rates["output_cost_per_token_above_200k_tokens"]
    )


def test_a_model_the_map_has_not_listed_keeps_its_tools_and_effort() -> None:
    model: Final = "model-the-map-has-not-listed"
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE_URL}/chat/completions").respond(
            200, json=_chat_completion(model, prompt_tokens=10, cached_tokens=0)
        )
        litellm.completion(
            model=f"quicksilverpro/{model}",
            messages=[{"role": "user", "content": "ping"}],
            reasoning_effort="low",
            tools=[TOOL],
        )
    body: Final = json.loads(route.calls.last.request.content)
    assert body["tools"] == [TOOL]
    assert body["reasoning_effort"] == "low"


def test_the_environment_base_url_replaces_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUICKSILVERPRO_API_BASE", "https://gateway.example/v1")
    with respx.mock() as upstream:
        route: Final = upstream.post("https://gateway.example/v1/chat/completions").respond(
            200, json=_chat_completion("glm-5.4", prompt_tokens=10, cached_tokens=0)
        )
        litellm.completion(model="quicksilverpro/glm-5.4", messages=[{"role": "user", "content": "ping"}])
    assert route.call_count == 1


def test_a_missing_key_never_sends_openai_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUICKSILVERPRO_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-environment-key")
    monkeypatch.setattr(litellm, "api_key", None)
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(f"{BASE_URL}/chat/completions").respond(401)
        with pytest.raises(litellm.AuthenticationError, match="QUICKSILVERPRO_API_KEY"):
            litellm.completion(model="quicksilverpro/glm-5.4", messages=[{"role": "user", "content": "ping"}])
    assert route.call_count == 0


def test_a_responses_request_goes_to_the_native_responses_endpoint() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE_URL}/responses").respond(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 1,
                "model": "gpt-6.2-sol",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_test",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "pong", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
            },
        )
        response: Final = litellm.responses(model="quicksilverpro/gpt-6.2-sol", input="ping")
    request: Final = route.calls.last.request
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert json.loads(request.content) == {"model": "gpt-6.2-sol", "input": "ping"}
    assert response.output[0].content[0].text == "pong"


@pytest.mark.parametrize("model", QUICKSILVERPRO_MODELS)
@pytest.mark.asyncio
async def test_a_messages_request_goes_to_the_native_endpoint_with_adaptive_thinking_unchanged(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{BASE_URL}/messages").respond(
            200,
            json={
                "id": "msg_test",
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
            model=f"quicksilverpro/{model}",
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=4096,
            thinking={"type": "adaptive"},
            output_config={"effort": "low"},
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer fake-environment-key"
    assert body["model"] == model
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"] == {"effort": "low"}
    assert response["content"][0]["text"] == "pong"
