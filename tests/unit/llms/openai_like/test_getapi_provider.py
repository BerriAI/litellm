from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.openai_like.json_loader import JSONProviderRegistry

GETAPI_API_BASE: Final = "https://api.getapi.pro/v1"


def test_getapi_provider_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GETAPI_API_KEY", "test-key")

    provider_config: Final = JSONProviderRegistry.get("getapi")
    assert provider_config is not None
    assert litellm.LlmProviders.GETAPI.value == "getapi"
    assert "getapi" in litellm.openai_compatible_providers
    assert provider_config.base_url == GETAPI_API_BASE
    assert provider_config.api_key_env == "GETAPI_API_KEY"
    assert provider_config.api_base_env == "GETAPI_API_BASE"
    assert provider_config.supported_endpoints == (
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/embeddings",
    )

    model, provider, api_key, api_base = get_llm_provider("getapi/anthropic/claude-sonnet-5.6")
    assert model == "anthropic/claude-sonnet-5.6"
    assert provider == "getapi"
    assert api_key == "test-key"
    assert api_base == GETAPI_API_BASE


def test_getapi_chat_completion_route(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{GETAPI_API_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-getapi-test",
                "object": "chat.completion",
                "created": 1,
                "model": "openai/gpt-6.3-astra",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "total_tokens": 6,
                },
            },
        )
    )

    response: Final = litellm.completion(
        model="getapi/openai/gpt-6.3-astra",
        messages=[{"role": "user", "content": "ping"}],
        api_key="test-key",
    )
    assert route.called
    assert response.choices[0].message.content == "ok"


def test_getapi_cost_map_consistency() -> None:
    entry: Final = litellm.model_cost.get("getapi/anthropic/claude-sonnet-5.6")
    assert entry is not None
    assert entry["litellm_provider"] == "getapi"
    assert entry["mode"] == "chat"
    assert entry["input_cost_per_token"] > 0
    assert entry["output_cost_per_token"] > entry["input_cost_per_token"]
    assert entry["cache_read_input_token_cost"] < entry["input_cost_per_token"]
    assert "/v1/messages" in entry["supported_endpoints"]
