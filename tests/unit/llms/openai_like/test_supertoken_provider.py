"""Tests for the SuperToken JSON provider configuration."""

from litellm.llms.openai_like.dynamic_config import create_config_class
from litellm.llms.openai_like.json_loader import JSONProviderRegistry


def test_supertoken_registered():
    assert JSONProviderRegistry.exists("supertoken")
    provider = JSONProviderRegistry.get("supertoken")
    assert provider is not None
    assert provider.base_url == "https://api.supertoken.id/v1"
    assert provider.api_key_env == "SUPERTOKEN_API_KEY"
    assert provider.api_base_env == "SUPERTOKEN_API_BASE"
    assert provider.param_mappings.get("max_completion_tokens") == "max_tokens"


def test_supertoken_config_resolution():
    provider = JSONProviderRegistry.get("supertoken")
    config = create_config_class(provider)()
    api_base, _ = config.get_openai_compatible_provider_info(None, None)
    assert api_base == "https://api.supertoken.id/v1"


def test_supertoken_param_mapping():
    provider = JSONProviderRegistry.get("supertoken")
    config = create_config_class(provider)()
    result = config.map_openai_params(
        {"max_completion_tokens": 100, "temperature": 0.7}, {}, "supertoken/glm-5.3-flash", False
    )
    assert result["max_tokens"] == 100
    assert "max_completion_tokens" not in result
