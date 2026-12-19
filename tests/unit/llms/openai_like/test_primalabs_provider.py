"""Tests for the PrimaLabs JSON provider (litellm/llms/openai_like/providers.json)."""

import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.llms.openai_like.dynamic_config import create_config_class
from litellm.llms.openai_like.json_loader import JSONProviderRegistry

PRIMALABS_BASE_URL = "https://api.primalabs.ai/v1"
TEST_API_KEY: Final = "primalabs-test-key"
REPO_ROOT = Path(__file__).resolve().parents[4]
PRIMALABS_MODELS = (
    "primalabs-ai/DeepSeek-V4.1-Flash-1017",
    "primalabs-ai/Kimi-K3.1-Pro",
    "primalabs-ai/MiMo-V2.6-Pro",
    "primalabs-ai/Nemotron-3.5-Lightning-NVFP4",
    "primalabs-ai/Nemotron-3.5-Super-VL-NVFP4",
)
PRICE_FILES = (
    REPO_ROOT / "model_prices_and_context_window.json",
    REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json",
)


def _get_config():
    provider = JSONProviderRegistry.get("primalabs")
    config_class = create_config_class(provider)
    return config_class()


def test_primalabs_provider_entry():
    providers = json.loads((REPO_ROOT / "litellm" / "llms" / "openai_like" / "providers.json").read_text())
    entry = providers["primalabs"]
    assert entry["base_url"] == PRIMALABS_BASE_URL
    assert entry["api_key_env"] == "PRIMALABS_API_KEY"
    assert JSONProviderRegistry.get("primalabs") is not None


def test_primalabs_complete_url_appends_endpoint():
    url = _get_config().get_complete_url(
        api_base=PRIMALABS_BASE_URL,
        api_key=TEST_API_KEY,
        model="primalabs/primalabs-ai/Kimi-K3.1-Pro",
        optional_params={},
        litellm_params={},
        stream=False,
    )
    assert url == f"{PRIMALABS_BASE_URL}/chat/completions"


def test_primalabs_model_routes_to_provider():
    model, provider, _, _ = litellm.get_llm_provider("primalabs/primalabs-ai/Kimi-K3.1-Pro")
    assert provider == "primalabs"
    assert model == "primalabs-ai/Kimi-K3.1-Pro"


@pytest.mark.parametrize("path", PRICE_FILES, ids=("main", "backup"))
def test_primalabs_price_rows(path: Path):
    prices = json.loads(path.read_text())
    for model in PRIMALABS_MODELS:
        row = prices[f"primalabs/{model}"]
        assert row["litellm_provider"] == "primalabs"
        assert row["mode"] == "chat"
        assert row["input_cost_per_token"] > 0
        assert row["output_cost_per_token"] > 0
        assert "max_tokens" not in row


@pytest.mark.asyncio
async def test_primalabs_anthropic_messages_request_reaches_primalabs_messages_natively(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(f"{PRIMALABS_BASE_URL}/messages").respond(
            200,
            json={
                "id": "msg_primalabs",
                "type": "message",
                "role": "assistant",
                "model": "primalabs-ai/Kimi-K3.1-Pro",
                "content": [{"type": "text", "text": "Hello from PrimaLabs"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 4, "output_tokens": 3},
            },
        )
        response: Final = await litellm.anthropic.messages.acreate(
            model="primalabs/primalabs-ai/Kimi-K3.1-Pro",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key=TEST_API_KEY,
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    assert body["model"] == "primalabs-ai/Kimi-K3.1-Pro"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert response["content"][0]["text"] == "Hello from PrimaLabs"


@pytest.mark.parametrize("model", PRIMALABS_MODELS)
def test_primalabs_completion_is_charged_at_the_cost_map_rates(model: str):
    with respx.mock() as upstream:
        upstream.post(f"{PRIMALABS_BASE_URL}/chat/completions").respond(
            200,
            json={
                "id": "chatcmpl-primalabs",
                "object": "chat.completion",
                "created": 1_792_000_000,
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 200,
                    "total_tokens": 1200,
                    "prompt_tokens_details": {"cached_tokens": 400},
                },
            },
        )
        response: Final = litellm.completion(
            model=f"primalabs/{model}",
            messages=[{"role": "user", "content": "hello"}],
            api_key=TEST_API_KEY,
        )

    rates: Final = litellm.model_cost[f"primalabs/{model}"]
    cached_rate: Final = rates.get("cache_read_input_token_cost", rates["input_cost_per_token"])
    expected_cost: Final = (
        600 * rates["input_cost_per_token"] + 400 * cached_rate + 200 * rates["output_cost_per_token"]
    )
    assert response._hidden_params["response_cost"] == pytest.approx(expected_cost)
    assert expected_cost > 0
