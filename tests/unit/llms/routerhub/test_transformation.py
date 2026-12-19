from __future__ import annotations

import json
from pathlib import Path
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.routerhub.chat.transformation import (
    RouterHubChatConfig,
    RouterHubMessagesChatConfig,
)
from litellm.llms.routerhub.messages.transformation import RouterHubMessagesConfig
from litellm.llms.routerhub.responses.transformation import RouterHubResponsesConfig
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

_REPO_ROOT: Final = Path(__file__).resolve().parents[4]


@pytest.fixture
def routerhub_catalog(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, object]]:
    raw: Final[dict[str, dict[str, object]]] = json.loads(
        (_REPO_ROOT / "model_prices_and_context_window.json").read_text()
    )
    entries: Final = {k: v for k, v in raw.items() if k.startswith("routerhub/")}
    for key, value in entries.items():
        monkeypatch.setitem(litellm.model_cost, key, value)
    ProviderConfigManager._get_provider_anthropic_messages_config_cached.cache_clear()
    return entries


def test_get_llm_provider_resolves_routerhub_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROUTERHUB_API_KEY", "rh-test-key")
    monkeypatch.delenv("ROUTERHUB_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider("routerhub/deepseek-v4.1-flash")

    assert (model, provider, api_key, api_base) == (
        "deepseek-v4.1-flash",
        "routerhub",
        "rh-test-key",
        "https://routerhub.si/v1",
    )

    monkeypatch.setenv("ROUTERHUB_API_BASE", "https://custom.routerhub.example/v1")
    _, _, _, custom_base = get_llm_provider("routerhub/deepseek-v4.1-flash")
    assert custom_base == "https://custom.routerhub.example/v1"


def test_provider_config_dispatch_matches_model_protocol(routerhub_catalog: dict[str, dict[str, object]]) -> None:
    assert "routerhub/claude-opus-5-5" in routerhub_catalog
    chat_cfg: Final = ProviderConfigManager.get_provider_chat_config("deepseek-v4.1-flash", LlmProviders.ROUTERHUB)
    messages_chat_cfg: Final = ProviderConfigManager.get_provider_chat_config("claude-opus-5-5", LlmProviders.ROUTERHUB)
    native_messages_cfg: Final = ProviderConfigManager.get_provider_anthropic_messages_config(
        "claude-opus-5-5", LlmProviders.ROUTERHUB
    )
    non_messages_cfg: Final = ProviderConfigManager.get_provider_anthropic_messages_config(
        "deepseek-v4.1-flash", LlmProviders.ROUTERHUB
    )
    responses_cfg: Final = ProviderConfigManager.get_provider_responses_api_config(
        LlmProviders.ROUTERHUB, "gpt-6.2-sol"
    )
    non_responses_cfg: Final = ProviderConfigManager.get_provider_responses_api_config(
        LlmProviders.ROUTERHUB, "deepseek-v4.1-flash"
    )

    assert isinstance(chat_cfg, RouterHubChatConfig)
    assert isinstance(messages_chat_cfg, RouterHubMessagesChatConfig)
    assert isinstance(native_messages_cfg, RouterHubMessagesConfig)
    assert non_messages_cfg is None
    assert isinstance(responses_cfg, RouterHubResponsesConfig)
    assert non_responses_cfg is None


def test_chat_completions_headers_and_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROUTERHUB_API_BASE", raising=False)
    config: Final = RouterHubChatConfig()

    headers: Final = config.validate_environment(
        headers={},
        model="deepseek-v4.1-flash",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        api_key="rh-key",
    )
    url: Final = config.get_complete_url(
        api_base=None,
        api_key="rh-key",
        model="deepseek-v4.1-flash",
        optional_params={},
        litellm_params={},
    )

    assert headers == {"Content-Type": "application/json", "Authorization": "Bearer rh-key"}
    assert url == "https://routerhub.si/v1/chat/completions"


def test_responses_headers_and_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROUTERHUB_API_BASE", raising=False)
    config: Final = RouterHubResponsesConfig()

    headers: Final = config.validate_environment(
        headers={},
        model="gpt-6.2-sol",
        litellm_params=GenericLiteLLMParams(api_key="rh-key"),
    )
    url: Final = config.get_complete_url(api_base=None, litellm_params={})

    assert headers == {"Content-Type": "application/json", "Authorization": "Bearer rh-key"}
    assert url == "https://routerhub.si/v1/responses"
    assert config.supports_native_websocket() is False


def test_anthropic_messages_uses_x_api_key_and_never_falls_back_to_anthropic_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ROUTERHUB_API_KEY", raising=False)
    monkeypatch.delenv("ROUTERHUB_API_BASE", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-be-used")

    native_config: Final = RouterHubMessagesConfig()
    with pytest.raises(litellm.AuthenticationError):
        native_config.validate_anthropic_messages_environment(
            headers={},
            model="claude-opus-5-5",
            messages=[{"role": "user", "content": "hi"}],
            optional_params={},
            litellm_params={},
        )

    headers_out, resolved_base = native_config.validate_anthropic_messages_environment(
        headers={"Authorization": "Bearer caller-token"},
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        api_key="rh-key",
    )
    url: Final = native_config.get_complete_url(
        api_base=None,
        api_key="rh-key",
        model="claude-opus-5-5",
        optional_params={},
        litellm_params={},
    )

    assert headers_out["x-api-key"] == "rh-key"
    assert headers_out["anthropic-version"] == "2023-06-01"
    assert "Authorization" not in headers_out
    assert resolved_base == "https://routerhub.si/v1"
    assert url == "https://routerhub.si/v1/messages"


def test_messages_chat_config_applies_default_max_tokens_and_x_api_key(
    routerhub_catalog: dict[str, dict[str, object]],
) -> None:
    assert "routerhub/claude-opus-5-5" in routerhub_catalog
    config: Final = RouterHubMessagesChatConfig()
    headers: Final = config.validate_environment(
        headers={},
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        api_key="rh-key",
    )
    body: Final = config.transform_request(
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        headers=headers,
    )

    assert headers["x-api-key"] == "rh-key"
    assert headers["anthropic-version"] == "2023-06-01"
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 128000


def test_get_models_parses_routerhub_catalogue() -> None:
    config: Final = RouterHubChatConfig()
    fake_response: Final = MagicMock(spec=httpx.Response)
    fake_response.content = json.dumps(
        {
            "models": [
                {"id": "deepseek-v4.1-flash", "protocols": ["chat"]},
                {"id": "gpt-6.2-sol", "protocols": ["responses"]},
                {"id": "claude-opus-5-5", "protocols": ["messages"]},
            ]
        }
    ).encode()
    fake_response.raise_for_status = MagicMock()

    with patch.object(litellm.module_level_client, "get", return_value=fake_response) as mock_get:
        models: Final = config.get_models()

    mock_get.assert_called_once_with(url="https://routerhub.si/models.json")
    assert models == [
        "routerhub/deepseek-v4.1-flash",
        "routerhub/gpt-6.2-sol",
        "routerhub/claude-opus-5-5",
    ]


def test_cost_map_registers_all_three_routerhub_protocols(routerhub_catalog: dict[str, dict[str, object]]) -> None:
    backup: Final[dict[str, dict[str, object]]] = json.loads(
        (_REPO_ROOT / "litellm/model_prices_and_context_window_backup.json").read_text()
    )
    chat_row: Final = routerhub_catalog["routerhub/deepseek-v4.1-flash"]
    responses_row: Final = routerhub_catalog["routerhub/gpt-6.2-sol"]
    messages_row: Final = routerhub_catalog["routerhub/claude-opus-5-5"]

    assert backup["routerhub/deepseek-v4.1-flash"] == chat_row
    assert backup["routerhub/gpt-6.2-sol"] == responses_row
    assert backup["routerhub/claude-opus-5-5"] == messages_row

    assert chat_row["litellm_provider"] == "routerhub"
    assert chat_row["mode"] == "chat"
    assert chat_row["supported_endpoints"] == ["/v1/chat/completions"]
    assert chat_row["input_cost_per_token"] == pytest.approx(0.1 / 1_000_000)

    assert responses_row["litellm_provider"] == "routerhub"
    assert responses_row["mode"] == "responses"
    assert responses_row["supported_endpoints"] == ["/v1/responses"]

    assert messages_row["litellm_provider"] == "routerhub"
    assert messages_row["mode"] == "chat"
    assert messages_row["supported_endpoints"] == ["/v1/messages"]


def test_speech_rejects_routerhub_without_falling_back_to_openai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROUTERHUB_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unused-openai-credential")

    assert "routerhub" not in litellm.openai_compatible_providers
    with pytest.raises(Exception, match="custom llm provider=routerhub"):
        litellm.speech(model="routerhub/gpt-6.2-sol", input="test", voice="alloy")
