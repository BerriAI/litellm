import json
from pathlib import Path
from typing import Final

import pytest
import respx

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

_DEFAULT_API_BASE: Final = "https://nodehelix.io/api/v1"
_CHAT_COMPLETIONS_URL: Final = f"{_DEFAULT_API_BASE}/chat/completions"
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl_nodehelix",
    "object": "chat.completion",
    "created": 1_797_000_000,
    "model": "deepseek-v4.1-flash",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from NodeHelix", "reasoning_content": "Say hi"},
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
NODEHELIX_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("nodehelix/")))


def test_nodehelix_is_a_registered_provider():
    assert litellm.LlmProviders.NODEHELIX.value == "nodehelix"
    assert "nodehelix" in litellm.provider_list
    assert "nodehelix" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints
    assert NODEHELIX_MODELS
    assert set(litellm.models_by_provider["nodehelix"]) == set(NODEHELIX_MODELS)


def test_nodehelix_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NODEHELIX_API_KEY", "nodehelix-test-key")
    monkeypatch.delenv("NODEHELIX_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="nodehelix/deepseek-v4.1-flash",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "deepseek-v4.1-flash"
    assert provider == "nodehelix"
    assert api_key == "nodehelix-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_nodehelix_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NODEHELIX_API_KEY", "nodehelix-env-key")
    monkeypatch.setenv("NODEHELIX_API_BASE", "https://nodehelix.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="nodehelix/deepseek-v4.1-flash",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "nodehelix"
    assert api_base == "https://nodehelix.env.example/v1"


NODEHELIX_SINGLE_PRICE_MODELS: Final = tuple(
    name for name in NODEHELIX_MODELS if "off_peak_pricing" not in litellm.model_cost[name]
)
NODEHELIX_OFF_PEAK_MODELS: Final = tuple(name for name in NODEHELIX_MODELS if "off_peak_pricing" in litellm.model_cost[name])


@pytest.mark.parametrize("model", NODEHELIX_SINGLE_PRICE_MODELS)
def test_nodehelix_bills_the_listed_rate(model: str):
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
        custom_llm_provider="nodehelix",
    )

    assert cost == pytest.approx(
        600_000 * rates["input_cost_per_token"]
        + 400_000 * rates["cache_read_input_token_cost"]
        + 1_000_000 * rates["output_cost_per_token"]
    )


def test_nodehelix_off_peak_rows_are_half_the_peak_rate():
    assert set(NODEHELIX_OFF_PEAK_MODELS) == {"nodehelix/deepseek-v4.1-flash", "nodehelix/deepseek-v4.1-flash-economy"}
    for model in NODEHELIX_OFF_PEAK_MODELS:
        peak = litellm.model_cost[model]
        off_peak = peak["off_peak_pricing"]
        for field in ("input_cost_per_token", "cache_read_input_token_cost", "output_cost_per_token"):
            assert off_peak[field] == pytest.approx(peak[field] / 2)


def test_nodehelix_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("nodehelix/")}

    assert tuple(sorted(entries)) == NODEHELIX_MODELS
    assert entries == {name: backup[name] for name in entries}


def test_nodehelix_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    nodehelix: Final = next(provider for provider in providers if provider["litellm_provider"] == "nodehelix")

    assert nodehelix["provider"] == "NODEHELIX"
    assert nodehelix["default_model_placeholder"] in NODEHELIX_MODELS
    assert {field["key"]: field["required"] for field in nodehelix["credential_fields"]} == {
        "api_base": False,
        "api_key": True,
    }


def test_nodehelix_supported_endpoints():
    backup_path: Final = Path(litellm.__file__).parent / "provider_endpoints_support_backup.json"
    root_path: Final = Path(litellm.__file__).parent.parent / "provider_endpoints_support.json"

    backup: Final = json.loads(backup_path.read_text())["providers"]["nodehelix"]["endpoints"]
    root: Final = json.loads(root_path.read_text())["providers"]["nodehelix"]["endpoints"]

    assert backup == root
    assert root["chat_completions"] is True
    assert root["embeddings"] is False
    assert root["video_generations"] is False


def test_nodehelix_chat_completion_request_maps_max_completion_tokens():
    with respx.mock() as upstream:
        route: Final = upstream.post(_CHAT_COMPLETIONS_URL).respond(200, json=_CHAT_COMPLETION)
        response: Final = litellm.completion(
            model="nodehelix/deepseek-v4.1-flash",
            messages=[{"role": "user", "content": "Say hello"}],
            max_completion_tokens=64,
            api_key="nodehelix-test-key",
        )

    request: Final = route.calls.last.request
    body: Final = json.loads(request.content)
    assert route.call_count == 1
    assert str(request.url) == _CHAT_COMPLETIONS_URL
    assert request.headers["authorization"] == "Bearer nodehelix-test-key"
    assert body["model"] == "deepseek-v4.1-flash"
    assert body["max_tokens"] == 64
    assert "max_completion_tokens" not in body
    assert response.choices[0].message.content == "Hello from NodeHelix"
    assert response.usage.prompt_tokens_details.cached_tokens == 4
