"""Unit tests for the Bypassed OpenAI-like provider."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))

from litellm.llms.openai_like.dynamic_config import create_config_class
from litellm.llms.openai_like.json_loader import JSONProviderRegistry

BYPASSED_BASE_URL = "https://api.bypassed.sh/v1"


def _get_config():
    provider = JSONProviderRegistry.get("bypassed")
    assert provider is not None
    config_class = create_config_class(provider)
    return config_class()


def test_bypassed_provider_registered():
    provider = JSONProviderRegistry.get("bypassed")
    assert provider is not None
    assert provider.base_url == BYPASSED_BASE_URL
    assert provider.api_key_env == "BYPASSED_API_KEY"


def test_bypassed_resolves_env_api_key(monkeypatch):
    config = _get_config()
    monkeypatch.setenv("BYPASSED_API_KEY", "test-key")
    api_base, api_key = config.get_openai_compatible_provider_info(None, None)
    assert api_base == BYPASSED_BASE_URL
    assert api_key == "test-key"


def test_bypassed_complete_url_appends_endpoint():
    config = _get_config()
    url = config.get_complete_url(
        api_base=BYPASSED_BASE_URL,
        api_key="test-key",
        model="bypassed/deepseek-v4.1-flash-unlocked",
        optional_params={},
        litellm_params={},
        stream=False,
    )
    assert url == f"{BYPASSED_BASE_URL}/chat/completions"
