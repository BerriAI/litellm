"""
Unit tests for the CommentLLM OpenAI-like provider.
"""

import json
from typing import Final

import pytest
import respx

import litellm
from litellm.llms.openai_like.dynamic_config import create_config_class
from litellm.llms.openai_like.json_loader import JSONProviderRegistry

COMMENTLLM_BASE_URL: Final = "https://api.commentllm.com/v1"
COMMENTLLM_MODELS: Final = (
    "commentllm/comment-deepseek-v4.1-flash",
    "commentllm/comment-deepseek-v4.1-flash-fast",
    "commentllm/comment-ergo-1.0-cyber",
    "commentllm/comment-glm-5.3",
    "commentllm/comment-glm-5.3-flash",
    "commentllm/comment-glm-5.4",
    "commentllm/comment-hy4",
    "commentllm/comment-kimi-k3.1-pro",
    "commentllm/comment-qwen3.8-27b",
    "commentllm/comment-qwen4-35b",
)
# Models that can answer without reasoning (reasoning effort none), from https://commentllm.com/docs
# (Reasoning) and https://commentllm.com/models/comment-ergo-1.0-cyber, read on 2026-12-25.
COMMENTLLM_REASONING_OFF_MODELS: Final = frozenset(
    {
        "commentllm/comment-deepseek-v4.1-flash",
        "commentllm/comment-deepseek-v4.1-flash-fast",
        "commentllm/comment-ergo-1.0-cyber",
    }
)


def _get_config():
    provider = JSONProviderRegistry.get("commentllm")
    assert provider is not None
    config_class = create_config_class(provider)
    return config_class()


def test_commentllm_provider_registered():
    provider = JSONProviderRegistry.get("commentllm")
    assert provider is not None
    assert provider.base_url == COMMENTLLM_BASE_URL
    assert provider.api_key_env == "COMMENTLLM_API_KEY"


def test_commentllm_resolves_env_api_key(monkeypatch):
    config = _get_config()
    monkeypatch.setenv("COMMENTLLM_API_KEY", "test-key")
    api_base, api_key = config.get_openai_compatible_provider_info(None, None)
    assert api_base == COMMENTLLM_BASE_URL
    assert api_key == "test-key"


def test_commentllm_complete_url_appends_endpoint():
    config = _get_config()
    url = config.get_complete_url(
        api_base=COMMENTLLM_BASE_URL,
        api_key="test-key",
        model="commentllm/comment-deepseek-v4.1-flash",
        optional_params={},
        litellm_params={},
        stream=False,
    )
    assert url == f"{COMMENTLLM_BASE_URL}/chat/completions"


def test_commentllm_models_have_prices_and_limits(local_model_cost_map: None) -> None:
    for model in COMMENTLLM_MODELS:
        row = litellm.model_cost[model]
        assert row["litellm_provider"] == "commentllm"
        assert row["mode"] == "chat"
        assert row["max_output_tokens"] <= row["max_input_tokens"]
        assert row["cache_read_input_token_cost"] < row["input_cost_per_token"] < row["output_cost_per_token"]
        assert row["supports_function_calling"] is True
        assert row["supports_response_schema"] is True
        assert row["supports_reasoning"] is True
        assert ("none" in row["reasoning_effort_levels"]) == (model in COMMENTLLM_REASONING_OFF_MODELS)
        assert row["supports_vision"] is ("image" in row["supported_modalities"])


def test_commentllm_chat_sends_the_key_and_accounts_for_cache(local_model_cost_map: None) -> None:
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{COMMENTLLM_BASE_URL}/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "comment-deepseek-v4.1-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hello", "reasoning_content": "greet"},
                        "finish_reason": "stop",
                    }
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
            model="commentllm/comment-deepseek-v4.1-flash",
            api_key="fake-test-key",
            messages=[{"role": "user", "content": "Say hello"}],
            reasoning_effort="low",
            response_format={"type": "json_object"},
        )
    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer fake-test-key"
    assert body["model"] == "comment-deepseek-v4.1-flash"
    assert body["reasoning_effort"] == "low"
    assert body["response_format"] == {"type": "json_object"}
    assert response.choices[0].message.content == "hello"
    assert response.choices[0].message.reasoning_content == "greet"
    rates: Final = litellm.model_cost["commentllm/comment-deepseek-v4.1-flash"]
    expected: Final = (
        20 * rates["input_cost_per_token"]
        + 80 * rates["cache_read_input_token_cost"]
        + 5 * rates["output_cost_per_token"]
    )
    assert litellm.completion_cost(completion_response=response) == pytest.approx(expected)
