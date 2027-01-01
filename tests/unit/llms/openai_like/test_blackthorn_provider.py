import json
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

API_BASE: Final = "https://bt-api.arcium.com/v1"
SEALED_MODEL: Final = "qwen4-35b-a3b-bllm"
CVM_MODEL: Final = "deepseek-v4.1-flash"


def test_blackthorn_resolves_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BLACKTHORN_API_KEY", "fake-environment-key")
    assert get_llm_provider(model=f"blackthorn/{SEALED_MODEL}") == (
        SEALED_MODEL,
        "blackthorn",
        "fake-environment-key",
        API_BASE,
    )
    assert get_llm_provider(
        model=f"blackthorn/{SEALED_MODEL}", api_key="fake-explicit-key", api_base="https://gateway.example/v1"
    ) == (SEALED_MODEL, "blackthorn", "fake-explicit-key", "https://gateway.example/v1")


def test_blackthorn_keeps_the_slash_in_a_full_model_id() -> None:
    model, provider, _, api_base = get_llm_provider(
        model="blackthorn/deepseek-ai/DeepSeek-V4.1-Flash-1214", api_key="fake-test-key"
    )
    assert (model, provider, api_base) == ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "blackthorn", API_BASE)


@pytest.mark.parametrize("model", (SEALED_MODEL, CVM_MODEL))
def test_blackthorn_chat_forwards_reasoning_and_tools_and_prices_cached_tokens(
    local_model_cost_map: None, model: str
) -> None:
    tools: Final = [
        {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}
    ]
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{API_BASE}/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_tokens_details": {"cached_tokens": 80},
                },
            },
        )
        response: Final = litellm.completion(
            model=f"blackthorn/{model}",
            api_key="fake-test-key",
            messages=[{"role": "user", "content": "Say hello"}],
            reasoning_effort="low",
            tools=tools,
            tool_choice="auto",
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer fake-test-key"
    assert body["model"] == model
    assert body["reasoning_effort"] == "low"
    assert body["tools"] == tools
    assert body["tool_choice"] == "auto"
    assert response.choices[0].message.content == "hello"
    rates: Final = litellm.model_cost[f"blackthorn/{model}"]
    expected: Final = (
        20 * rates["input_cost_per_token"]
        + 80 * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_blackthorn_uses_native_responses_endpoint() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{API_BASE}/responses").respond(
            200,
            json={
                "id": "resp-test",
                "object": "response",
                "created_at": 1,
                "model": SEALED_MODEL,
                "status": "completed",
                "output": [
                    {
                        "id": "msg-test",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "hello", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 4, "output_tokens": 3, "total_tokens": 7},
            },
        )
        response: Final = litellm.responses(
            model=f"blackthorn/{SEALED_MODEL}", api_key="fake-test-key", input="Say hello"
        )
    assert route.calls.last.request.headers["authorization"] == "Bearer fake-test-key"
    assert json.loads(route.calls.last.request.content)["model"] == SEALED_MODEL
    assert response.output[0].content[0].text == "hello"


def test_blackthorn_alias_and_full_model_id_share_one_price(local_model_cost_map: None) -> None:
    assert (
        litellm.model_cost[f"blackthorn/{CVM_MODEL}"]
        == litellm.model_cost["blackthorn/deepseek-ai/DeepSeek-V4.1-Flash-1214"]
    )
