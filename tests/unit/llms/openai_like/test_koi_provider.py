import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
from litellm.utils import ProviderConfigManager

KOI_API_BASE = "https://api.koicompute.co/v1"


def test_koi_chat_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KOI_API_KEY", "test-key")

    provider_config = JSONProviderRegistry.get("koi")
    assert provider_config is not None
    assert litellm.LlmProviders.KOI.value == "koi"
    assert "koi" in litellm.openai_compatible_providers
    assert provider_config.base_url == KOI_API_BASE
    assert provider_config.api_key_env == "KOI_API_KEY"
    assert provider_config.api_base_env == "KOI_API_BASE"

    model, provider, api_key, api_base = get_llm_provider("koi/moonshotai/kimi-k3.1-pro")
    assert model == "moonshotai/kimi-k3.1-pro"
    assert provider == "koi"
    assert api_key == "test-key"
    assert api_base == KOI_API_BASE


def test_koi_completion_request(respx_mock: respx.MockRouter):
    messages = [{"role": "user", "content": "Hello"}]
    route = respx_mock.post(f"{KOI_API_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "req-test",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek/deepseek-v4.1-flash-1214",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )
    )

    litellm.completion(
        model="koi/deepseek/deepseek-v4.1-flash-1214",
        api_key="test-key",
        messages=messages,
    )

    assert route.called
    request = route.calls.last.request
    assert str(request.url) == f"{KOI_API_BASE}/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key"
    request_body = json.loads(request.read())
    assert request_body["model"] == "deepseek/deepseek-v4.1-flash-1214"
    assert request_body["messages"] == messages


def test_koi_responses_provider():
    config = ProviderConfigManager.get_provider_responses_api_config(
        provider="koi",
        model="koi/moonshotai/kimi-k3.1-pro",
    )

    assert config is not None
    assert config.custom_llm_provider == "koi"
    assert config.get_complete_url(api_base=None, litellm_params={}) == f"{KOI_API_BASE}/responses"


def _koi_catalog() -> frozenset[str]:
    return frozenset(name for name, info in litellm.model_cost.items() if info.get("litellm_provider") == "koi")


def test_koi_wildcard_lists_its_priced_models():
    catalog: Final = _koi_catalog()

    assert catalog
    assert frozenset(get_known_models_from_wildcard("koi/*")) == catalog


def test_koi_calls_are_billed_from_their_cost_rows():
    catalog: Final = _koi_catalog()
    assert catalog

    for model in sorted(catalog):
        row: Final = litellm.model_cost[model]
        prompt_cost, completion_cost = litellm.cost_per_token(model=model, prompt_tokens=1000, completion_tokens=500)

        assert prompt_cost == pytest.approx(1000 * row["input_cost_per_token"])
        assert completion_cost == pytest.approx(500 * row["output_cost_per_token"])
        assert prompt_cost > 0 and completion_cost > 0
