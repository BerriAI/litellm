from typing import Final

import pytest

from litellm.llms.litellm_proxy.messages.transformation import LiteLLMProxyAnthropicMessagesConfig
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager


@pytest.fixture
def config() -> LiteLLMProxyAnthropicMessagesConfig:
    return LiteLLMProxyAnthropicMessagesConfig()


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        ("https://my-proxy.example.com", "https://my-proxy.example.com/v1/messages"),
        ("https://my-proxy.example.com/", "https://my-proxy.example.com/v1/messages"),
        ("https://my-proxy.example.com/v1", "https://my-proxy.example.com/v1/messages"),
        ("https://my-proxy.example.com/v1/", "https://my-proxy.example.com/v1/messages"),
        ("https://my-proxy.example.com/v1/messages", "https://my-proxy.example.com/v1/messages"),
        ("https://my-proxy.example.com/gateway", "https://my-proxy.example.com/gateway/v1/messages"),
    ],
)
def test_get_complete_url_appends_the_messages_path(
    config: LiteLLMProxyAnthropicMessagesConfig, api_base: str, expected: str
) -> None:
    url: Final = config.get_complete_url(
        api_base=api_base, api_key="test-proxy-key", model="chat-model", optional_params={}, litellm_params={}
    )
    assert url == expected


def test_get_complete_url_falls_back_to_the_env_api_base(
    config: LiteLLMProxyAnthropicMessagesConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://env-proxy.example.com")
    url: Final = config.get_complete_url(
        api_base=None, api_key="test-proxy-key", model="chat-model", optional_params={}, litellm_params={}
    )
    assert url == "https://env-proxy.example.com/v1/messages"


def test_bearer_auth_is_sent_when_no_auth_header_is_present(config: LiteLLMProxyAnthropicMessagesConfig) -> None:
    headers, _ = config.validate_anthropic_messages_environment(
        headers={},
        model="chat-model",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key="test-proxy-key",
        api_base="https://my-proxy.example.com/v1",
    )
    assert headers["authorization"] == "Bearer test-proxy-key"


def test_env_fallback_resolves_the_api_key(
    config: LiteLLMProxyAnthropicMessagesConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "env-proxy-key")
    headers, _ = config.validate_anthropic_messages_environment(
        headers={},
        model="chat-model",
        messages=[],
        optional_params={},
        litellm_params={},
        api_base="https://my-proxy.example.com/v1",
    )
    assert headers["authorization"] == "Bearer env-proxy-key"


def test_provider_config_manager_returns_litellm_proxy_anthropic_messages_config() -> None:
    resolved: Final = ProviderConfigManager.get_provider_anthropic_messages_config(
        model="chat-model", provider=LlmProviders.LITELLM_PROXY
    )
    assert isinstance(resolved, LiteLLMProxyAnthropicMessagesConfig)
    assert resolved.custom_llm_provider == LlmProviders.LITELLM_PROXY
