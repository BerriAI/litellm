"""ZGo JSON-configured provider registration tests."""

from litellm.llms.openai_like.json_loader import JSONProviderRegistry


def test_zgo_provider_registered():
    config = JSONProviderRegistry.get("zgo")
    assert config is not None
    assert config.base_url == "https://zgoapi.cc/v1"
    assert config.api_key_env == "ZGO_API_KEY"
