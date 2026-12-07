import json
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.types.utils import ModelResponse, Usage
from litellm.utils import ProviderConfigManager

_DEFAULT_API_BASE: Final = "https://api.atlara.ai/v1"
ATLARA_MODELS: Final = tuple(sorted(name for name in litellm.model_cost if name.startswith("atlara/")))


def test_atlara_is_a_registered_provider():
    assert litellm.LlmProviders.ATLARA.value == "atlara"
    assert "atlara" in litellm.provider_list
    assert "atlara" in litellm.constants.openai_compatible_providers
    assert _DEFAULT_API_BASE in litellm.constants.openai_compatible_endpoints
    assert ATLARA_MODELS
    assert set(litellm.models_by_provider["atlara"]) == set(ATLARA_MODELS)


def test_atlara_provider_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ATLARA_API_KEY", "atlara-test-key")
    monkeypatch.delenv("ATLARA_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(
        model="atlara/GLM-5.3",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "GLM-5.3"
    assert provider == "atlara"
    assert api_key == "atlara-test-key"
    assert api_base == _DEFAULT_API_BASE


def test_atlara_keeps_slashes_in_model_ids(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ATLARA_API_KEY", "atlara-test-key")

    model, provider, _, _ = get_llm_provider(
        model="atlara/deepseek/deepseek-v4-pro",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert model == "deepseek/deepseek-v4-pro"
    assert provider == "atlara"


def test_atlara_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ATLARA_API_KEY", "atlara-env-key")
    monkeypatch.setenv("ATLARA_API_BASE", "https://atlara.env.example/v1")

    _, provider, _, api_base = get_llm_provider(
        model="atlara/GLM-5.3",
        custom_llm_provider=None,
        api_base=None,
        api_key=None,
    )

    assert provider == "atlara"
    assert api_base == "https://atlara.env.example/v1"


def test_atlara_api_base_autodetects_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ATLARA_API_KEY", "atlara-env-key")

    model, provider, api_key, api_base = get_llm_provider(
        model="GLM-5.3",
        custom_llm_provider=None,
        api_base=_DEFAULT_API_BASE,
        api_key=None,
    )

    assert model == "GLM-5.3"
    assert provider == "atlara"
    assert api_key == "atlara-env-key"
    assert api_base == _DEFAULT_API_BASE


@pytest.mark.parametrize("model", (*ATLARA_MODELS, "atlara/auto"))
def test_atlara_accepts_tool_calls(model: str):
    config: Final = ProviderConfigManager.get_provider_chat_config(
        model=model.removeprefix("atlara/"), provider=litellm.LlmProviders.ATLARA
    )

    assert config is not None
    assert "tools" in config.get_supported_openai_params(model=model.removeprefix("atlara/"))


@pytest.mark.parametrize("model", ATLARA_MODELS)
def test_atlara_bills_the_listed_rate(model: str):
    rates: Final = litellm.model_cost[model]
    cost: Final = litellm.completion_cost(
        completion_response=ModelResponse(
            model=model,
            usage=Usage(prompt_tokens=1_000_000, completion_tokens=1_000_000, total_tokens=2_000_000),
        ),
        model=model,
        custom_llm_provider="atlara",
    )

    assert cost == pytest.approx(1_000_000 * (rates["input_cost_per_token"] + rates["output_cost_per_token"]))


def test_atlara_backup_registry_mirrors_cost_map():
    package_root: Final = Path(litellm.__file__).parent
    cost_map: Final = json.loads((package_root.parent / "model_prices_and_context_window.json").read_text())
    backup: Final = json.loads((package_root / "model_prices_and_context_window_backup.json").read_text())
    entries: Final = {name: entry for name, entry in cost_map.items() if name.startswith("atlara/")}

    assert tuple(sorted(entries)) == ATLARA_MODELS
    assert entries == {name: backup[name] for name in entries}


def test_atlara_is_available_in_add_model_form():
    fields_path: Final = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
    providers: Final = json.loads(fields_path.read_text())
    atlara: Final = next(provider for provider in providers if provider["litellm_provider"] == "atlara")

    assert atlara["provider"] == "ATLARA"
    assert atlara["default_model_placeholder"] in ATLARA_MODELS
