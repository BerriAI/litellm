import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

_DEFAULT_API_BASE: Final = "https://api.lunomi.io/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_MODEL: Final = "deepseek-v4.1-flash-uncensored"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_lunomi",
    "object": "chat.completion",
    "created": 1_790_000_000,
    "model": _MODEL,
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from Lunomi", "reasoning_content": "Say hi"},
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
LUNOMI_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("lunomi/")))


def test_lunomi_is_a_registered_provider():
    assert litellm.LlmProviders.LUNOMI.value == "lunomi"
    assert "lunomi" in litellm.provider_list
    assert "lunomi" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints
    assert len(LUNOMI_MODELS) == 4
    assert set(litellm.models_by_provider["lunomi"]) == set(LUNOMI_MODELS)


def test_lunomi_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LUNOMI_API_KEY", "lunomi-test-key")
    monkeypatch.delenv("LUNOMI_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model=f"lunomi/{_MODEL}",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == _MODEL
    assert provider == "lunomi"
    assert api_key == "lunomi-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_lunomi_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LUNOMI_API_KEY", "lunomi-env-key")
    monkeypatch.setenv("LUNOMI_API_BASE", "https://lunomi.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model=f"lunomi/{_MODEL}",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "lunomi"
    assert api_base == "https://lunomi.env.example/v1"


@pytest.mark.parametrize("model", LUNOMI_MODELS)
def test_lunomi_bills_the_listed_rate(model: str):
    rates: Final = litellm.model_cost[model]
    cost: Final = litellm.completion_cost(
        completion_response=ModelResponse(
            model=model,
            usage=Usage(
                prompt_tokens=1_000_000,
                completion_tokens=1_000_000,
                total_tokens=2_000_000,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400_000),
            ),
        ),
        model=model,
        custom_llm_provider="lunomi",
    )

    assert cost == pytest.approx(
        600_000 * rates["input_cost_per_token"]
        + 400_000 * rates["cache_read_input_token_cost"]
        + 1_000_000 * rates["output_cost_per_token"]
    )


def test_lunomi_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("lunomi/")}

    assert tuple(sorted(entries)) == LUNOMI_MODELS
    assert entries == {name: backup[name] for name in entries}


def test_lunomi_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    lunomi: Final = next(provider for provider in providers if provider["litellm_provider"] == "lunomi")

    assert lunomi["provider"] == "LUNOMI"
    assert lunomi["default_model_placeholder"] in LUNOMI_MODELS
    assert {field["key"]: field["required"] for field in lunomi["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_lunomi_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["lunomi"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["lunomi"]["endpoints"]

    assert backup == root
    assert {endpoint: root[endpoint] for endpoint in _EXPECTED_ENDPOINTS} == _EXPECTED_ENDPOINTS


def test_lunomi_chat_completion_request():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model=f"lunomi/{_MODEL}",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            reasoning_effort="high",
            api_key="lunomi-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer lunomi-test-key"
    assert body["model"] == _MODEL
    assert body["messages"] == [{"role": "user", "content": "Say hello"}]
    assert body["reasoning_effort"] == "high"
    assert response.choices[0].message.content == "Hello from Lunomi"
    assert response.choices[0].message.reasoning_content == "Say hi"
    assert response.usage.prompt_tokens_details.cached_tokens == 4
