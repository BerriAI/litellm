import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm._internal_context import pinned_billing_time
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

_DEFAULT_API_BASE: Final = "https://api.apimart.ai/api/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_apimart",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": "gpt-5.5",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from APIMart", "reasoning_content": "Say hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 3,
        "total_tokens": 13,
        "prompt_tokens_details": {"cached_tokens": 4},
    },
}
_EXPECTED_ENDPOINTS: Final = {
    "chat_completions": True,
    "messages": True,
    "responses": True,
    "embeddings": False,
    "image_generations": False,
    "audio_transcriptions": False,
    "audio_speech": False,
    "moderations": False,
    "batches": False,
    "rerank": False,
}
APIMART_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("apimart/")))


def _cost(model: str, prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> float:
    return litellm.completion_cost(
        completion_response=ModelResponse(
            model=model,
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
            ),
        ),
        model=model,
        custom_llm_provider="apimart",
    )


def _expected_cost(
    rates: dict[str, float], prompt_tokens: int, completion_tokens: int, cached_tokens: int, tier: str = ""
) -> float:
    return (
        (prompt_tokens - cached_tokens) * rates[f"input_cost_per_token{tier}"]
        + cached_tokens * rates[f"cache_read_input_token_cost{tier}"]
        + completion_tokens * rates[f"output_cost_per_token{tier}"]
    )


_LONG_CONTEXT_TIERS: Final = {
    "apimart/gpt-5.4": "_above_272k_tokens",
    "apimart/gpt-5.5": "_above_272k_tokens",
    "apimart/gpt-6-sol": "_above_272k_tokens",
    "apimart/gpt-6.2-sol": "_above_272k_tokens",
    "apimart/grok-4.7": "_above_200k_tokens",
}


def test_apimart_is_a_registered_provider():
    assert litellm.LlmProviders.APIMART.value == "apimart"
    assert "apimart" in litellm.provider_list
    assert "apimart" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints
    assert APIMART_MODELS
    assert set(litellm.models_by_provider["apimart"]) == set(APIMART_MODELS)


def test_apimart_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APIMART_API_KEY", "apimart-test-key")
    monkeypatch.delenv("APIMART_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="apimart/gpt-5.5",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "gpt-5.5"
    assert provider == "apimart"
    assert api_key == "apimart-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_apimart_provider_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APIMART_API_KEY", "apimart-env-key")
    monkeypatch.setenv("APIMART_API_BASE", "https://apimart.env.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model="apimart/gpt-5.5",
        custom_llm_provider=None,
        api_base="https://apimart.internal.example/v1",
        api_key="apimart-explicit-key",
    )

    assert provider == "apimart"
    assert api_key == "apimart-explicit-key"
    assert api_base == "https://apimart.internal.example/v1"


def test_apimart_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APIMART_API_KEY", "apimart-env-key")
    monkeypatch.setenv("APIMART_API_BASE", "https://apimart.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="apimart/gpt-5.5",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "apimart"
    assert api_base == "https://apimart.env.example/v1"


def test_apimart_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("APIMART_API_KEY", "apimart-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="gpt-5.5",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "gpt-5.5"
    assert provider == "apimart"
    assert api_key == "apimart-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize("model", APIMART_MODELS)
def test_apimart_bills_the_listed_rates(model: str) -> None:
    with pinned_billing_time(datetime(2026, 12, 23, 13, 59, tzinfo=timezone.utc)):
        assert _cost(model, 100_000, 100_000, 40_000) == pytest.approx(
            _expected_cost(litellm.model_cost[model], 100_000, 100_000, 40_000)
        )


@pytest.mark.parametrize("model", ("apimart/deepseek-v4-pro", "apimart/deepseek-v4.1-flash"))
@pytest.mark.parametrize(
    ("moment", "multiplier"),
    [
        (datetime(2026, 12, 23, 14, 0, tzinfo=timezone.utc), 0.5),
        (datetime(2026, 12, 23, 23, 59, tzinfo=timezone.utc), 0.5),
        (datetime(2026, 12, 24, 0, 0, tzinfo=timezone.utc), 1.0),
    ],
    ids=["14:00", "23:59", "00:00"],
)
def test_apimart_deepseek_bills_half_price_from_1400_utc_until_midnight(
    model: str, moment: datetime, multiplier: float
) -> None:
    """APIMart discounts input, cached input, and output daily (https://apimart.ai/model/llm/deepseek, 2026-12-23)."""
    standard: Final = _expected_cost(litellm.model_cost[model], 100_000, 100_000, 40_000)
    with pinned_billing_time(moment):
        assert _cost(model, 100_000, 100_000, 40_000) == pytest.approx(standard * multiplier)


@pytest.mark.parametrize(("model", "tier"), sorted(_LONG_CONTEXT_TIERS.items()))
def test_apimart_bills_long_prompts_at_the_long_context_rates(model: str, tier: str):
    assert _cost(model, 400_000, 100_000, 160_000) == pytest.approx(
        _expected_cost(litellm.model_cost[model], 400_000, 100_000, 160_000, tier=tier)
    )


@pytest.mark.parametrize("model", APIMART_MODELS)
def test_apimart_rows_declare_their_source_page(model: str):
    assert litellm.model_cost[model]["source"] == f"https://apimart.ai/model/llm/{model.removeprefix('apimart/')}"


@pytest.mark.usefixtures("local_model_cost_map")
def test_apimart_wildcard_expands_to_every_apimart_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("apimart/*")) == set(APIMART_MODELS)


def test_apimart_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("apimart/")}

    assert tuple(sorted(entries)) == APIMART_MODELS
    assert entries == {name: backup[name] for name in entries}


def test_apimart_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    apimart: Final = next(provider for provider in providers if provider["litellm_provider"] == "apimart")

    assert apimart["provider"] == "APIMART"
    assert apimart["default_model_placeholder"] in APIMART_MODELS
    assert {field["key"]: field["required"] for field in apimart["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_apimart_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["apimart"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["apimart"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


def test_apimart_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="apimart/gpt-5.5",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="apimart-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer apimart-test-key"
    assert body["model"] == "gpt-5.5"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from APIMart"
    assert response.choices[0].message.reasoning_content == "Say hi"
    assert response.usage.prompt_tokens == 10
    assert response.usage.prompt_tokens_details.cached_tokens == 4


def test_apimart_responses_request_is_bridged_to_chat_completions():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.responses(
            model="apimart/gpt-5.5",
            input="Say hello",
            api_key="apimart-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer apimart-test-key"
    assert body["model"] == "gpt-5.5"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    message_items: Final = [item for item in response.output if item.type == "message"]
    assert message_items[0].content[0].text == "Hello from APIMart"


@pytest.mark.asyncio
async def test_apimart_anthropic_messages_request_is_bridged_to_chat_completions(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = await litellm.anthropic.messages.acreate(
            model="apimart/gpt-5.5",
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=32,
            api_key="apimart-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert request.headers["authorization"] == "Bearer apimart-test-key"
    assert body["model"] == "gpt-5.5"
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["max_tokens"] == 32
    assert any(block.get("text") == "Hello from APIMart" for block in response["content"])
