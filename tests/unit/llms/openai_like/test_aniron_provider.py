import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
)

import litellm
from litellm import LlmProviders
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.openai_like.json_loader import JSONProviderRegistry


def test_aniron_is_registered_json_provider():
    assert LlmProviders.ANIRON.value == "aniron"
    assert "aniron" in litellm.provider_list
    assert JSONProviderRegistry.exists("aniron")


def test_aniron_resolves_base_url_and_key_from_env(monkeypatch):
    monkeypatch.setenv("ANIRON_API_KEY", "test-key")
    monkeypatch.delenv("ANIRON_API_BASE", raising=False)
    config = JSONProviderRegistry.get("aniron")
    _, provider, api_key, api_base = get_llm_provider(model="aniron/some-model")
    assert provider == "aniron"
    assert api_key == "test-key"
    assert api_base == config.base_url


def test_aniron_api_base_env_overrides_base_url(monkeypatch):
    monkeypatch.setenv("ANIRON_API_KEY", "test-key")
    monkeypatch.setenv("ANIRON_API_BASE", "https://example.test/v1")
    _, _, _, api_base = get_llm_provider(model="aniron/some-model")
    assert api_base == "https://example.test/v1"


def test_aniron_prefix_is_stripped_once():
    model, provider, _, _ = get_llm_provider(model="aniron/aniron/llama-3.3-70b")
    assert provider == "aniron"
    assert model == "aniron/llama-3.3-70b"
