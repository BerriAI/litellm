"""
Tests for the bInference provider configuration.
"""

import json
from pathlib import Path

import pytest

import litellm

BINFERENCE_MODELS = [
    "binference/deepseek/deepseek-v4.1-flash",
    "binference/anthropic/claude-sonnet-5.5",
    "binference/moonshotai/kimi-k3.1-pro",
]

PACKAGE_ROOT = Path(litellm.__file__).parent


def _resolve(**kwargs):
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    args = {"custom_llm_provider": None, "api_base": None, "api_key": None}
    args.update(kwargs)
    return get_llm_provider(**args)


def test_binference_is_a_registered_provider():
    from litellm import LlmProviders
    from litellm.constants import openai_compatible_providers
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    assert LlmProviders.BINFERENCE.value == "binference"
    assert "binference" in litellm.provider_list
    assert "binference" in openai_compatible_providers
    assert JSONProviderRegistry.exists("binference")


def test_binference_provider_resolution_keeps_maker_prefix():
    model, provider, _, api_base = _resolve(model="binference/deepseek/deepseek-v4.1-flash")

    assert model == "deepseek/deepseek-v4.1-flash"
    assert provider == "binference"
    assert api_base == "https://binference.io/api/v1"


def test_binference_api_key_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BINF_API_KEY", "binf_from_env")
    _, provider, api_key, _ = _resolve(model="binference/anthropic/claude-sonnet-5.5")

    assert provider == "binference"
    assert api_key == "binf_from_env"


def test_binference_keeps_explicit_credentials(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BINF_API_KEY", "binf_from_env")
    _, _, api_key, api_base = _resolve(
        model="binference/deepseek/deepseek-v4.1-flash",
        api_base="https://custom.example.com/v1",
        api_key="binf_explicit",
    )

    assert api_key == "binf_explicit"
    assert api_base == "https://custom.example.com/v1"


def test_binference_api_base_env_overrides_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("BINF_API_BASE", "https://staging.example.com/v1")
    _, _, _, api_base = _resolve(model="binference/deepseek/deepseek-v4.1-flash")

    assert api_base == "https://staging.example.com/v1"


def test_binference_supported_endpoints():
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    config = JSONProviderRegistry.get("binference")
    assert config.base_url == "https://binference.io/api/v1"
    assert config.api_key_env == "BINF_API_KEY"
    assert set(config.supported_endpoints) == {
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
    }


@pytest.mark.parametrize("model", BINFERENCE_MODELS)
def test_binference_model_cost_and_capabilities(model: str):
    info = litellm.get_model_info(model)

    assert info["litellm_provider"] == "binference"
    assert info["input_cost_per_token"] > 0
    assert info["output_cost_per_token"] > info["input_cost_per_token"]
    assert info["supports_function_calling"] is True
    assert info["supports_reasoning"] is True


def test_binference_backup_cost_map_mirrors_main():
    main = json.loads((PACKAGE_ROOT.parent / "model_prices_and_context_window.json").read_text())
    backup = json.loads((PACKAGE_ROOT / "model_prices_and_context_window_backup.json").read_text())

    for model in BINFERENCE_MODELS:
        assert main[model] == backup[model]


@pytest.mark.usefixtures("local_model_cost_map")
def test_binference_wildcard_expands_to_every_binference_row():
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    assert set(get_known_models_from_wildcard("binference/*")) == set(BINFERENCE_MODELS)


def test_binference_model_missing_from_cost_map_uses_provider_defaults():
    from litellm.utils import supports_function_calling, supports_reasoning

    assert supports_function_calling("binference/some-lab/a-model-not-in-the-map") is True
    assert supports_reasoning("binference/some-lab/a-model-not-in-the-map") is True


def test_binference_is_available_in_add_model_form():
    fields = json.loads(
        (PACKAGE_ROOT / "proxy" / "public_endpoints" / "provider_create_fields.json").read_text()
    )
    entry = next(f for f in fields if f["litellm_provider"] == "binference")

    assert entry["provider_display_name"] == "bInference"
    assert {f["key"] for f in entry["credential_fields"]} == {"api_base", "api_key"}
