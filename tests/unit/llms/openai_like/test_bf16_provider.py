import json
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.utils import trim_messages


def test_bf16_resolves_environment_and_explicit_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BF16_API_KEY", "fake-environment-key")
    monkeypatch.delenv("BF16_API_BASE", raising=False)
    assert get_llm_provider(model="bf16/zai-org/glm-5.3-uncensored") == (
        "zai-org/glm-5.3-uncensored",
        "bf16",
        "fake-environment-key",
        "https://api.bf16.ai/v1",
    )
    assert get_llm_provider(
        model="bf16/zai-org/glm-5.3-uncensored",
        api_key="fake-explicit-key",
        api_base="https://gateway.example/v1",
    ) == ("zai-org/glm-5.3-uncensored", "bf16", "fake-explicit-key", "https://gateway.example/v1")


def test_bf16_chat_forwards_reasoning_and_accounts_for_cache(local_model_cost_map: None) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.bf16.ai/v1/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "zai-org/glm-5.3-uncensored",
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
            model="bf16/zai-org/glm-5.3-uncensored",
            api_key="fake-test-key",
            messages=[{"role": "user", "content": "Say hello"}],
            reasoning_effort="low",
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer fake-test-key"
    assert body["model"] == "zai-org/glm-5.3-uncensored"
    assert body["reasoning_effort"] == "low"
    assert response.choices[0].message.content == "hello"
    rates: Final = litellm.model_cost["bf16/zai-org/glm-5.3-uncensored"]
    expected: Final = (
        20 * rates["input_cost_per_token"]
        + 80 * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)


def test_bf16_uses_native_responses_endpoint() -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post("https://api.bf16.ai/v1/responses").respond(
            200,
            json={
                "id": "resp-test",
                "object": "response",
                "created_at": 1,
                "model": "zai-org/glm-5.3-uncensored",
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
            model="bf16/zai-org/glm-5.3-uncensored",
            api_key="fake-test-key",
            input="Say hello",
            store=False,
        )
    assert route.calls.last.request.headers["authorization"] == "Bearer fake-test-key"
    assert json.loads(route.calls.last.request.content)["model"] == "zai-org/glm-5.3-uncensored"
    assert response.output[0].content[0].text == "hello"


def test_bf16_models_trim_to_their_input_budget(local_model_cost_map: None) -> None:
    model_names: Final = tuple(model for model in litellm.model_cost if model.startswith("bf16/"))
    assert set(model_names) == {
        "bf16/deepseek/deepseek-v4.1-flash-uncensored",
        "bf16/deepseek/deepseek-v4.1-flash-uncensored-fast",
        "bf16/moonshotai/kimi-k3.1-pro-uncensored",
        "bf16/qwen/qwen4-35b-a3b-uncensored",
        "bf16/zai-org/glm-5.3-flash-uncensored",
        "bf16/zai-org/glm-5.3-uncensored",
    }
    deepseek: Final = litellm.model_cost["bf16/deepseek/deepseek-v4.1-flash-uncensored"]
    assert deepseek["input_cost_per_token"] == pytest.approx(7.65e-08)
    assert deepseek["output_cost_per_token"] == pytest.approx(3.42e-07)
    assert deepseek["cache_read_input_token_cost"] == pytest.approx(3e-08)
    assert deepseek["max_output_tokens"] == 131072
    assert "xhigh" in deepseek["reasoning_effort_levels"]
    deepseek_fast: Final = litellm.model_cost["bf16/deepseek/deepseek-v4.1-flash-uncensored-fast"]
    assert deepseek_fast["input_cost_per_token"] == pytest.approx(1.08e-07)
    assert deepseek_fast["output_cost_per_token"] == pytest.approx(4.05e-07)
    assert deepseek_fast["cache_read_input_token_cost"] == pytest.approx(5e-08)
    assert deepseek_fast["max_output_tokens"] == 131072
    assert "xhigh" in deepseek_fast["reasoning_effort_levels"]
    qwen: Final = litellm.model_cost["bf16/qwen/qwen4-35b-a3b-uncensored"]
    assert qwen["input_cost_per_token"] == pytest.approx(5.8e-08)
    assert qwen["output_cost_per_token"] == pytest.approx(3.4e-07)
    assert qwen["cache_read_input_token_cost"] == pytest.approx(2e-08)
    assert qwen["max_output_tokens"] == 131072
    messages: Final = [{"role": "user", "content": "hello " * 500}]
    budget: Final = 100
    for model in model_names:
        trimmed: Final = trim_messages(
            messages,
            model=model,
            trim_ratio=budget / litellm.model_cost[model]["max_input_tokens"],
        )
        assert litellm.token_counter(model=model, messages=messages) > budget
        assert litellm.token_counter(model=model, messages=trimmed) <= budget


@pytest.mark.parametrize("text_completion", (False, True))
def test_bf16_missing_key_rejects_before_openai_fallback(
    monkeypatch: pytest.MonkeyPatch, text_completion: bool
) -> None:
    monkeypatch.delenv("BF16_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-provider-key")
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post(url__regex=r"https://api\.bf16\.ai/v1/.*").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "zai-org/glm-5.3-uncensored",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
            },
        )
        if text_completion:
            with pytest.raises(litellm.AuthenticationError, match="BF16_API_KEY"):
                litellm.text_completion(model="bf16/zai-org/glm-5.3-uncensored", prompt="Hello")
        else:
            with pytest.raises(litellm.AuthenticationError, match="BF16_API_KEY"):
                litellm.completion(
                    model="bf16/zai-org/glm-5.3-uncensored",
                    messages=[{"role": "user", "content": "Hello"}],
                )
    assert route.call_count == 0


def test_bf16_chat_completion_uses_authenticated_client(monkeypatch: pytest.MonkeyPatch) -> None:
    from openai import OpenAI

    monkeypatch.delenv("BF16_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-provider-key")
    with OpenAI(api_key="bf16-client-key", base_url="https://api.bf16.ai/v1") as client:
        with respx.mock() as upstream:
            route: Final = upstream.post("https://api.bf16.ai/v1/chat/completions").respond(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "zai-org/glm-5.3-uncensored",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
                },
            )
            response: Final = litellm.completion(
                model="bf16/zai-org/glm-5.3-uncensored",
                messages=[{"role": "user", "content": "Hello"}],
                client=client,
            )
    assert route.calls.last.request.headers["authorization"] == "Bearer bf16-client-key"
    assert response.choices[0].message.content == "hello"


def test_bf16_http_transport_rejects_unused_sdk_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from openai import OpenAI

    monkeypatch.delenv("BF16_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-provider-key")
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", "true")
    with OpenAI(api_key="bf16-client-key", base_url="https://api.bf16.ai/v1") as client:
        with respx.mock(assert_all_called=False) as upstream:
            route: Final = upstream.post("https://api.bf16.ai/v1/chat/completions").respond(200, json={})
            with pytest.raises(litellm.AuthenticationError, match="BF16_API_KEY"):
                litellm.completion(
                    model="bf16/zai-org/glm-5.3-uncensored",
                    messages=[{"role": "user", "content": "Hello"}],
                    client=client,
                )
    assert route.call_count == 0
