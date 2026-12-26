"""
Tests for GitHub Copilot Responses API transformation

Tests the GithubCopilotResponsesAPIConfig class that handles GitHub Copilot-specific
transformations for the Responses API.

Source: litellm/llms/github_copilot/responses/transformation.py
"""

from collections.abc import Callable
from typing import Final
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import httpx
import pytest
import litellm
from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager
from litellm.llms.github_copilot.responses.transformation import (
    GithubCopilotResponsesAPIConfig,
)
from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams


@pytest.fixture(autouse=True)
def use_local_model_cost_map(monkeypatch: pytest.MonkeyPatch):
    """Pin litellm.model_cost to the bundled local backup so tests don't depend
    on remote catalog fetches (and don't change behavior across remote refreshes)."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", get_model_cost_map(url=litellm.model_cost_map_url))
    litellm.add_known_models(model_cost_map=litellm.model_cost)


class TestGithubCopilotResponsesAPITransformation:
    """Test GitHub Copilot Responses API configuration and transformations"""

    def test_github_copilot_provider_config_registration(self):
        """Test that GitHub Copilot provider returns the native Responses API
        config for a Responses-capable catalog model. Exercises the full stack:
        catalog lookup -> github_copilot_supports_responses_api -> native config."""
        config = ProviderConfigManager.get_provider_responses_api_config(
            model="github_copilot/gpt-5.3-codex",
            provider=LlmProviders.GITHUB_COPILOT,
        )

        assert config is not None, "Config should not be None for GitHub Copilot provider"
        assert isinstance(config, GithubCopilotResponsesAPIConfig), (
            f"Expected GithubCopilotResponsesAPIConfig, got {type(config)}"
        )
        assert config.custom_llm_provider == LlmProviders.GITHUB_COPILOT, "custom_llm_provider should be GITHUB_COPILOT"

    @patch("litellm.llms.github_copilot.responses.transformation.Authenticator")
    def test_github_copilot_responses_endpoint_url(self, mock_authenticator_class):
        """Test that get_complete_url returns correct GitHub Copilot endpoint"""
        # Mock authenticator to return default base
        mock_auth_instance = MagicMock()
        mock_auth_instance.get_api_base.return_value = "https://api.individual.githubcopilot.com"
        mock_authenticator_class.return_value = mock_auth_instance

        config = GithubCopilotResponsesAPIConfig()

        # Test with default GitHub Copilot API base (from authenticator)
        url = config.get_complete_url(api_base=None, litellm_params={})
        assert url == "https://api.individual.githubcopilot.com/responses", (
            f"Expected GitHub Copilot responses endpoint, got {url}"
        )

        # Test with custom api_base (overrides authenticator)
        custom_url = config.get_complete_url(api_base="https://custom.githubcopilot.com", litellm_params={})
        assert custom_url == "https://custom.githubcopilot.com/responses", f"Expected custom endpoint, got {custom_url}"

        # Test with trailing slash
        url_with_slash = config.get_complete_url(api_base="https://api.githubcopilot.com/", litellm_params={})
        assert url_with_slash == "https://api.githubcopilot.com/responses", "Should handle trailing slash"

    @patch("litellm.llms.github_copilot.responses.transformation.Authenticator")
    def test_validate_environment_default_headers(self, mock_authenticator_class):
        """Test that validate_environment generates correct default headers"""
        # Mock the authenticator
        mock_auth_instance = MagicMock()
        mock_auth_instance.get_api_key.return_value = "test-api-key-123"
        mock_authenticator_class.return_value = mock_auth_instance

        config = GithubCopilotResponsesAPIConfig()

        headers = config.validate_environment(headers={}, model="gpt-5.1-codex", litellm_params={})

        # Check required headers
        assert headers["Authorization"] == "Bearer test-api-key-123"
        assert headers["content-type"] == "application/json"
        assert headers["copilot-integration-id"] == "vscode-chat"
        assert headers["editor-version"] == "vscode/1.95.0"
        assert headers["editor-plugin-version"] == "copilot-chat/0.26.7"
        assert headers["user-agent"] == "GitHubCopilotChat/0.26.7"
        assert headers["openai-intent"] == "conversation-panel"
        assert headers["x-github-api-version"] == "2025-04-01"
        assert "x-request-id" in headers

    @patch("litellm.llms.github_copilot.responses.transformation.Authenticator")
    def test_validate_environment_user_headers_override(self, mock_authenticator_class):
        """Test that user-provided headers override default headers"""
        mock_auth_instance = MagicMock()
        mock_auth_instance.get_api_key.return_value = "test-api-key-123"
        mock_authenticator_class.return_value = mock_auth_instance

        config = GithubCopilotResponsesAPIConfig()

        custom_headers = {
            "editor-version": "custom/2.0.0",
            "custom-header": "custom-value",
        }

        headers = config.validate_environment(headers=custom_headers, model="gpt-5.1-codex", litellm_params={})

        # User header should override default
        assert headers["editor-version"] == "custom/2.0.0"
        # Custom header should be preserved
        assert headers["custom-header"] == "custom-value"
        # Default headers should still be present
        assert headers["Authorization"] == "Bearer test-api-key-123"

    def test_get_initiator_with_assistant_role(self):
        """Test _get_initiator returns 'agent' for assistant role"""
        config = GithubCopilotResponsesAPIConfig()

        input_with_assistant = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]

        initiator = config._get_initiator(input_with_assistant)
        assert initiator == "agent", "Should return 'agent' for assistant role"

    def test_get_initiator_with_no_role(self):
        """Test _get_initiator returns 'agent' for items without role"""
        config = GithubCopilotResponsesAPIConfig()

        input_without_role = [
            {"role": "user", "content": "Hello"},
            {"type": "reasoning", "content": "thinking..."},  # No role field
        ]

        initiator = config._get_initiator(input_without_role)
        assert initiator == "agent", "Should return 'agent' for items without role"

    def test_get_initiator_with_user_only(self):
        """Test _get_initiator returns 'user' for user-only messages"""
        config = GithubCopilotResponsesAPIConfig()

        input_user_only = [{"role": "user", "content": "Hello"}]

        initiator = config._get_initiator(input_user_only)
        assert initiator == "user", "Should return 'user' for user-only messages"

    def test_get_initiator_with_string_input(self):
        """Test _get_initiator returns 'user' for string input"""
        config = GithubCopilotResponsesAPIConfig()

        initiator = config._get_initiator("Hello, how are you?")
        assert initiator == "user", "Should return 'user' for string input"

    def test_has_vision_input_with_input_image(self):
        """Test _has_vision_input detects input_image type"""
        config = GithubCopilotResponsesAPIConfig()

        input_with_vision = [{"role": "user", "content": [{"type": "input_image", "data": "base64..."}]}]

        has_vision = config._has_vision_input(input_with_vision)
        assert has_vision is True, "Should detect input_image type"

    def test_has_vision_input_nested(self):
        """Test _has_vision_input detects nested input_image"""
        config = GithubCopilotResponsesAPIConfig()

        input_nested_vision = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this image?"},
                    {
                        "type": "multipart",
                        "content": [{"type": "input_image", "data": "base64..."}],
                    },
                ],
            }
        ]

        has_vision = config._has_vision_input(input_nested_vision)
        assert has_vision is True, "Should detect nested input_image"

    def test_has_vision_input_without_vision(self):
        """Test _has_vision_input returns False for text-only input"""
        config = GithubCopilotResponsesAPIConfig()

        input_text_only = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]

        has_vision = config._has_vision_input(input_text_only)
        assert has_vision is False, "Should return False for text-only input"

    def test_has_vision_input_with_string(self):
        """Test _has_vision_input returns False for string input"""
        config = GithubCopilotResponsesAPIConfig()

        has_vision = config._has_vision_input("Just a text message")
        assert has_vision is False, "Should return False for string input"

    @patch("litellm.llms.github_copilot.responses.transformation.Authenticator")
    def test_validate_environment_with_vision_header(self, mock_authenticator_class):
        """Test that copilot-vision-request header is added for vision input"""
        mock_auth_instance = MagicMock()
        mock_auth_instance.get_api_key.return_value = "test-api-key"
        mock_authenticator_class.return_value = mock_auth_instance

        config = GithubCopilotResponsesAPIConfig()

        # Create mock litellm_params with input attribute
        mock_litellm_params = SimpleNamespace()
        mock_litellm_params.input = [
            {
                "role": "user",
                "content": [{"type": "input_image", "data": "base64..."}],
            }
        ]

        headers = config.validate_environment(headers={}, model="gpt-5.1-codex", litellm_params=mock_litellm_params)

        assert headers.get("copilot-vision-request") == "true", (
            "Should add copilot-vision-request header for vision input"
        )

    @patch("litellm.llms.github_copilot.responses.transformation.Authenticator")
    def test_validate_environment_with_x_initiator(self, mock_authenticator_class):
        """Test that X-Initiator header is set based on input"""
        mock_auth_instance = MagicMock()
        mock_auth_instance.get_api_key.return_value = "test-api-key"
        mock_authenticator_class.return_value = mock_auth_instance

        config = GithubCopilotResponsesAPIConfig()

        # Create mock litellm_params with input attribute
        mock_litellm_params = SimpleNamespace()
        mock_litellm_params.input = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]

        headers = config.validate_environment(headers={}, model="gpt-5.1-codex", litellm_params=mock_litellm_params)

        assert headers.get("X-Initiator") == "agent", "Should set X-Initiator to 'agent' for assistant role"

    def test_map_openai_params_no_transformation(self):
        """Test that map_openai_params passes through parameters unchanged"""
        config = GithubCopilotResponsesAPIConfig()

        params = ResponsesAPIOptionalRequestParams(temperature=0.7, max_output_tokens=1000, stream=False)

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="gpt-5.1-codex",
            drop_params=False,
        )

        assert result.get("temperature") == 0.7
        assert result.get("max_output_tokens") == 1000
        assert result.get("stream") is False

    def test_get_supported_openai_params(self):
        """Test that get_supported_openai_params returns expected parameters"""
        config = GithubCopilotResponsesAPIConfig()

        supported = config.get_supported_openai_params("gpt-5.1-codex")

        # Should include standard OpenAI Responses API parameters
        expected_params = [
            "model",
            "input",
            "instructions",
            "temperature",
            "max_output_tokens",
            "stream",
            "tools",
            "tool_choice",
        ]

        for param in expected_params:
            assert param in supported, f"{param} should be in supported params"

    def test_handle_reasoning_item_preserves_encrypted_content(self):
        """Test that _handle_reasoning_item preserves encrypted_content for GitHub Copilot.

        GitHub Copilot uses encrypted_content in reasoning items to maintain
        conversation state across turns. This field must be preserved for
        multi-turn conversations to work.
        """
        config = GithubCopilotResponsesAPIConfig()

        reasoning_item = {
            "type": "reasoning",
            "id": "reasoning-123",
            "summary": ["Step 1", "Step 2"],
            "encrypted_content": "encrypted-blob-abc123",
            "status": None,  # Should be filtered out
            "content": None,  # Should be filtered out
        }

        result = config._handle_reasoning_item(reasoning_item)

        # encrypted_content should be preserved
        assert result.get("encrypted_content") == "encrypted-blob-abc123", (
            "encrypted_content must be preserved for GitHub Copilot multi-turn conversations"
        )
        # status=None should be filtered out
        assert "status" not in result, "status=None should be filtered out"
        # content=None should be filtered out
        assert "content" not in result, "content=None should be filtered out"
        # Other fields should be preserved
        assert result.get("type") == "reasoning"
        assert result.get("id") == "reasoning-123"
        assert result.get("summary") == ["Step 1", "Step 2"]

    def test_handle_reasoning_item_without_encrypted_content(self):
        """Test _handle_reasoning_item when encrypted_content is not present"""
        config = GithubCopilotResponsesAPIConfig()

        reasoning_item = {
            "type": "reasoning",
            "id": "reasoning-456",
            "summary": ["Thinking..."],
            "status": None,
        }

        result = config._handle_reasoning_item(reasoning_item)

        # Should not have encrypted_content key at all
        assert "encrypted_content" not in result
        # status=None should be filtered out
        assert "status" not in result
        # Other fields preserved
        assert result.get("type") == "reasoning"
        assert result.get("id") == "reasoning-456"

    def test_handle_reasoning_item_non_reasoning_passthrough(self):
        """Test _handle_reasoning_item passes through non-reasoning items unchanged"""
        config = GithubCopilotResponsesAPIConfig()

        message_item = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello"}],
        }

        result = config._handle_reasoning_item(message_item)

        # Non-reasoning items should pass through unchanged
        assert result == message_item


class TestGithubCopilotResponsesAPIRouting:
    """``ProviderConfigManager.get_provider_responses_api_config`` for github_copilot
    returns the native Responses config only when the model has ``mode=responses``
    in the (already-merged) model info; otherwise returns None so the dispatcher
    routes through the chat-completions translation bridge."""

    @patch("litellm.llms.github_copilot.responses.transformation.cached_get_model_info_helper")
    def test_returns_config_when_mode_is_responses(self, mock_get_info):
        """``mode=responses`` returns native config."""
        mock_get_info.return_value = {"mode": "responses"}
        config = ProviderConfigManager.get_provider_responses_api_config(
            model="github_copilot/some-responses-model",
            provider=LlmProviders.GITHUB_COPILOT,
        )
        assert isinstance(config, GithubCopilotResponsesAPIConfig)

    @patch("litellm.llms.github_copilot.responses.transformation.cached_get_model_info_helper")
    def test_returns_none_when_mode_is_chat(self, mock_get_info):
        """``mode=chat`` returns None so dispatcher uses bridge."""
        mock_get_info.return_value = {"mode": "chat"}
        config = ProviderConfigManager.get_provider_responses_api_config(
            model="github_copilot/some-chat-only-model",
            provider=LlmProviders.GITHUB_COPILOT,
        )
        assert config is None

    @patch("litellm.llms.github_copilot.responses.transformation.cached_get_model_info_helper")
    def test_returns_none_when_mode_is_unset_and_no_endpoints(self, mock_get_info):
        """Entry without ``mode`` and without ``supported_endpoints`` returns None
        (conservative default)."""
        mock_get_info.return_value = {}
        config = ProviderConfigManager.get_provider_responses_api_config(
            model="github_copilot/some-model",
            provider=LlmProviders.GITHUB_COPILOT,
        )
        assert config is None

    def test_returns_config_when_mode_unset_but_endpoints_have_responses(self):
        """``mode`` unset but ``supported_endpoints`` declaring /v1/responses
        returns native config (endpoint-list fallback for stale-but-correct
        catalog entries that lack ``mode``).

        Exercises the real ``_cached_get_model_info_helper`` plumbing via
        ``register_model`` (no mock). The gate reads ``supported_endpoints``
        from the raw ``litellm.model_cost`` entry; a mock-based test would
        mask that.
        """
        litellm.register_model(
            {
                "github_copilot/test-endpoints-only-model": {
                    "litellm_provider": "github_copilot",
                    "max_tokens": 1,
                    "input_cost_per_token": 0,
                    "output_cost_per_token": 0,
                    "supported_endpoints": [
                        "/v1/chat/completions",
                        "/v1/responses",
                    ],
                }
            }
        )
        config = ProviderConfigManager.get_provider_responses_api_config(
            model="github_copilot/test-endpoints-only-model",
            provider=LlmProviders.GITHUB_COPILOT,
        )
        assert isinstance(config, GithubCopilotResponsesAPIConfig)

    def test_mode_chat_overrides_endpoints_with_responses(self):
        """``mode=chat`` is a hard opt-out: forces bridge even when
        ``supported_endpoints`` includes /v1/responses. Lets users force the
        bridge for dual-endpoint models without clearing endpoint metadata.

        Exercises the real ``_cached_get_model_info_helper`` plumbing via
        ``register_model`` (no mock) so the ``mode``-over-endpoints precedence
        is verified against the actual model-info resolution.
        """
        litellm.register_model(
            {
                "github_copilot/test-chat-override-model": {
                    "litellm_provider": "github_copilot",
                    "max_tokens": 1,
                    "input_cost_per_token": 0,
                    "output_cost_per_token": 0,
                    "mode": "chat",
                    "supported_endpoints": [
                        "/v1/chat/completions",
                        "/v1/responses",
                    ],
                }
            }
        )
        config = ProviderConfigManager.get_provider_responses_api_config(
            model="github_copilot/test-chat-override-model",
            provider=LlmProviders.GITHUB_COPILOT,
        )
        assert config is None

    @pytest.mark.parametrize("model", ["github_copilot/grok-4.7", "github_copilot/grok-latest"])
    def test_grok_4_7_dispatches_to_native_responses(self, model: str):
        config = ProviderConfigManager.get_provider_responses_api_config(
            model=model,
            provider=LlmProviders.GITHUB_COPILOT,
        )
        assert isinstance(config, GithubCopilotResponsesAPIConfig), (
            f"{model} must use Copilot's /responses endpoint. A user reported Copilot rejecting it on "
            "/chat/completions with unsupported_api_for_model on 2026-12-22 "
            "(https://github.com/BerriAI/litellm/issues/60581)"
        )

    def test_returns_config_when_model_is_none(self):
        """Follow-up GET/DELETE operations pass model=None and keep the native
        config path (no per-model lookup is possible)."""
        config = ProviderConfigManager.get_provider_responses_api_config(
            model=None,
            provider=LlmProviders.GITHUB_COPILOT,
        )
        assert isinstance(config, GithubCopilotResponsesAPIConfig)

    @patch("litellm.llms.github_copilot.responses.transformation.cached_get_model_info_helper")
    def test_returns_none_when_get_model_info_raises(self, mock_get_info):
        """Catalog lookup failure (model not registered) returns None
        (conservative default; bridge handles unknown models safely)."""
        mock_get_info.side_effect = Exception("model not in catalog")
        config = ProviderConfigManager.get_provider_responses_api_config(
            model="github_copilot/never-seen-model",
            provider=LlmProviders.GITHUB_COPILOT,
        )
        assert config is None

    @patch("litellm.llms.github_copilot.responses.transformation.cached_get_model_info_helper")
    def test_user_override_via_register_model(self, mock_get_info):
        """User-supplied per-deployment ``model_info`` flows through
        ``litellm.register_model`` (called by the router) into the merged
        catalog read by ``_cached_get_model_info_helper``. Setting ``mode=responses``
        for a model whose catalog entry says ``mode=chat`` therefore opts in
        to native dispatch without any per-call argument plumbing."""
        mock_get_info.return_value = {"mode": "responses"}
        config = ProviderConfigManager.get_provider_responses_api_config(
            model="github_copilot/some-chat-only-model",
            provider=LlmProviders.GITHUB_COPILOT,
        )
        assert isinstance(config, GithubCopilotResponsesAPIConfig)

    @patch("litellm.llms.github_copilot.responses.transformation.cached_get_model_info_helper")
    def test_realistic_chat_only_entry_returns_none(self, mock_get_info):
        """Realistic ``model_prices_and_context_window.json`` shape for a
        chat-only Copilot model (e.g. github_copilot/gemini-3.1-pro-preview)
        returns None so /v1/responses calls fall back to the bridge."""
        mock_get_info.return_value = {
            "litellm_provider": "github_copilot",
            "max_input_tokens": 136000,
            "max_output_tokens": 64000,
            "max_tokens": 64000,
            "mode": "chat",
            "supported_endpoints": ["/v1/chat/completions"],
            "supports_function_calling": True,
            "supports_tool_choice": True,
            "supports_parallel_function_calling": True,
            "supports_vision": True,
            "supports_reasoning": True,
        }
        config = ProviderConfigManager.get_provider_responses_api_config(
            model="github_copilot/some-chat-only-model",
            provider=LlmProviders.GITHUB_COPILOT,
        )
        assert config is None

    @patch("litellm.llms.github_copilot.responses.transformation.cached_get_model_info_helper")
    def test_realistic_responses_only_entry_returns_config(self, mock_get_info):
        """Realistic catalog entry for a Responses-only Copilot model
        (e.g. github_copilot/gpt-5.5) returns the native config."""
        mock_get_info.return_value = {
            "litellm_provider": "github_copilot",
            "max_input_tokens": 272000,
            "max_output_tokens": 128000,
            "max_tokens": 128000,
            "mode": "responses",
            "supported_endpoints": ["/v1/responses"],
            "supports_function_calling": True,
            "supports_tool_choice": True,
            "supports_parallel_function_calling": True,
            "supports_response_schema": True,
            "supports_vision": True,
            "supports_reasoning": True,
            "supports_none_reasoning_effort": True,
            "supports_xhigh_reasoning_effort": True,
        }
        config = ProviderConfigManager.get_provider_responses_api_config(
            model="github_copilot/some-responses-only-model",
            provider=LlmProviders.GITHUB_COPILOT,
        )
        assert isinstance(config, GithubCopilotResponsesAPIConfig)


class TestGithubCopilotReasoningStreamItemIdNormalization:
    """GitHub Copilot's native /responses stream tags every reasoning-summary
    event with a different item_id (and the reasoning output_item.added /
    output_item.done ids also differ). Strict clients (Vercel ai-sdk) key
    reasoning state by item_id and crash when a summary delta references an
    unregistered id. The config normalizes every reasoning event in an
    output_index group to the id from its output_item.added."""

    def _config(self):
        with patch("litellm.llms.github_copilot.responses.transformation.Authenticator"):
            return GithubCopilotResponsesAPIConfig()

    def _transform(self, config, chunk):
        return config.transform_streaming_response(
            model="github_copilot/gpt-5.5",
            parsed_chunk=chunk,
            logging_obj=MagicMock(),
        )

    def test_summary_events_normalized_to_output_item_added_id(self):
        config = self._config()

        self._transform(
            config,
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"id": "stable_rs_id", "type": "reasoning"},
            },
        )

        summary_chunks = [
            {
                "type": "response.reasoning_summary_part.added",
                "output_index": 0,
                "summary_index": 0,
                "item_id": "bad_part_added",
                "part": {"type": "summary_text", "text": ""},
            },
            {
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "summary_index": 0,
                "item_id": "bad_delta_1",
                "delta": "Hello",
            },
            {
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "summary_index": 0,
                "item_id": "bad_delta_2",
                "delta": " world",
            },
            {
                "type": "response.reasoning_summary_text.done",
                "output_index": 0,
                "summary_index": 0,
                "item_id": "bad_text_done",
                "text": "Hello world",
            },
            {
                "type": "response.reasoning_summary_part.done",
                "output_index": 0,
                "summary_index": 0,
                "item_id": "bad_part_done",
                "part": {"type": "summary_text", "text": "Hello world"},
            },
        ]
        for chunk in summary_chunks:
            event = self._transform(config, chunk)
            assert event.item_id == "stable_rs_id"

    def test_reasoning_output_item_done_normalized_to_added_id(self):
        config = self._config()
        self._transform(
            config,
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"id": "stable_rs_id", "type": "reasoning"},
            },
        )
        event = self._transform(
            config,
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "id": "different_done_id",
                    "type": "reasoning",
                    "encrypted_content": "ENC",
                },
            },
        )
        assert event.item.id == "stable_rs_id"

    def test_interleaved_message_item_does_not_corrupt_mapping(self):
        config = self._config()
        self._transform(
            config,
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"id": "stable_rs_id", "type": "reasoning"},
            },
        )
        self._transform(
            config,
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"id": "msg_id", "type": "message"},
            },
        )
        event = self._transform(
            config,
            {
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "summary_index": 0,
                "item_id": "bad_delta",
                "delta": "x",
            },
        )
        assert event.item_id == "stable_rs_id"

    def test_event_without_registered_item_passes_through_unchanged(self):
        config = self._config()
        event = self._transform(
            config,
            {
                "type": "response.output_text.delta",
                "output_index": 0,
                "item_id": "msg_native_id",
                "delta": "hi",
            },
        )
        assert event.item_id == "msg_native_id"

    def test_message_text_events_normalized_to_output_item_added_id(self):
        config = self._config()
        self._transform(
            config,
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"id": "stable_msg_id", "type": "message"},
            },
        )
        for chunk in [
            {
                "type": "response.content_part.added",
                "output_index": 0,
                "content_index": 0,
                "item_id": "bad_cp_added",
                "part": {"type": "output_text", "text": ""},
            },
            {
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": 0,
                "item_id": "bad_text_delta",
                "delta": "Paris",
            },
            {
                "type": "response.output_text.done",
                "output_index": 0,
                "content_index": 0,
                "item_id": "bad_text_done",
                "text": "Paris",
            },
        ]:
            event = self._transform(config, chunk)
            assert event.item_id == "stable_msg_id"

    def test_event_without_output_index_passes_through_unchanged(self):
        config = self._config()
        event = self._transform(
            config,
            {
                "type": "response.completed",
                "response": {"id": "resp_1", "status": "completed", "output": []},
            },
        )
        assert event.type == "response.completed"

    def test_normalization_continues_after_a_terminal_event(self):
        config = self._config()
        self._transform(
            config,
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"id": "stable_rs_id", "type": "reasoning"},
            },
        )
        self._transform(
            config,
            {
                "type": "response.completed",
                "response": {"id": "resp_1", "status": "completed", "output": []},
            },
        )
        event = self._transform(
            config,
            {
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "summary_index": 0,
                "item_id": "bad_delta",
                "delta": "x",
            },
        )
        assert event.item_id == "stable_rs_id"


def test_validate_environment_uses_per_user_session_and_skips_authenticator():
    from litellm.llms.github_copilot.per_user_auth import GithubCopilotUserSession

    config = GithubCopilotResponsesAPIConfig()
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.side_effect = AssertionError("shared authenticator must not run")

    session = GithubCopilotUserSession(token="user-copilot-token", api_base="https://api.githubcopilot.com")
    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-5.4",
        litellm_params={"github_copilot_user_session": session},
    )
    assert headers["Authorization"] == "Bearer user-copilot-token"
    config.authenticator.get_api_key.assert_not_called()


def test_per_user_session_token_wins_over_caller_authorization():
    """extra_headers["Authorization"] (any casing) must never displace the per-user
    session token on the outgoing request."""
    from litellm.llms.github_copilot.per_user_auth import GithubCopilotUserSession

    config = GithubCopilotResponsesAPIConfig()
    config.authenticator = MagicMock()
    session = GithubCopilotUserSession(token="user-copilot-token", api_base="https://api.githubcopilot.com")
    headers = config.validate_environment(
        headers={"Authorization": "Bearer caller-token", "authorization": "Bearer caller-token-lower"},
        model="github_copilot/gpt-5.1",
        litellm_params={"github_copilot_user_session": session},
    )
    assert headers["Authorization"] == "Bearer user-copilot-token"
    assert "authorization" not in headers


def test_shared_mode_keeps_caller_authorization():
    """Pin: without a session, caller extra_headers still override the shared token."""
    config = GithubCopilotResponsesAPIConfig()
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "shared-api-key"
    headers = config.validate_environment(
        headers={"Authorization": "Bearer caller-token"},
        model="github_copilot/gpt-5.1",
        litellm_params={},
    )
    assert headers["Authorization"] == "Bearer caller-token"


def test_transform_response_carries_upstream_usage():
    config = GithubCopilotResponsesAPIConfig()
    raw = httpx.Response(
        200,
        json={
            "id": "resp_1",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "github_copilot/gpt-5.4",
            "output": [
                {
                    "type": "message",
                    "id": "m1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "hi", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 9, "output_tokens": 4, "total_tokens": 13},
        },
    )
    result = config.transform_response_api_response(
        model="github_copilot/gpt-5.4",
        raw_response=raw,
        logging_obj=MagicMock(),
    )
    assert result.usage is not None
    assert result.usage.input_tokens == 9
    assert result.usage.output_tokens == 4


_SESSION_TOKEN: Final = "user-copilot-token"
_SESSION_AUTHORIZATION: Final = f"Bearer {_SESSION_TOKEN}"
_CALLER_AUTHORIZATION: Final = " ".join(("Bearer", "caller-token"))
_STORED_RESPONSE: Final[dict[str, object]] = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "gpt-6-luna",
    "output": [],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}


def _upstream_authorization_values(call: Callable[..., object], caller_header_name: str) -> list[str]:
    """Every Authorization value the upstream receives when the caller sends its own bearer header."""
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.github_copilot.per_user_auth import GithubCopilotUserSession

    seen: Final[list[httpx.Request]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/input_items"):
            return httpx.Response(200, json={"object": "list", "data": [], "has_more": False})
        if request.method == "DELETE":
            return httpx.Response(200, json={"id": "resp_1", "object": "response", "deleted": True})
        return httpx.Response(200, json=_STORED_RESPONSE)

    call(
        extra_headers={caller_header_name: _CALLER_AUTHORIZATION},
        github_copilot_user_session=GithubCopilotUserSession(
            token=_SESSION_TOKEN, api_base="https://api.githubcopilot.com"
        ),
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
    )
    assert len(seen) == 1, seen
    return seen[0].headers.get_list("authorization")


@pytest.mark.parametrize("caller_header_name", ["Authorization", "authorization", "AUTHORIZATION"])
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda **kw: litellm.responses(model="github_copilot/gpt-6-luna", input="hi", **kw), id="create"),
        pytest.param(
            lambda **kw: litellm.compact_responses(model="github_copilot/gpt-6-luna", input="hi", **kw), id="compact"
        ),
        pytest.param(
            lambda **kw: litellm.get_responses(response_id="resp_1", custom_llm_provider="github_copilot", **kw),
            id="get",
        ),
        pytest.param(
            lambda **kw: litellm.delete_responses(response_id="resp_1", custom_llm_provider="github_copilot", **kw),
            id="delete",
        ),
        pytest.param(
            lambda **kw: litellm.cancel_responses(response_id="resp_1", custom_llm_provider="github_copilot", **kw),
            id="cancel",
        ),
        pytest.param(
            lambda **kw: litellm.list_input_items(response_id="resp_1", custom_llm_provider="github_copilot", **kw),
            id="list_input_items",
        ),
    ],
)
def test_caller_authorization_in_extra_headers_never_replaces_the_session_token_upstream(
    call: Callable[..., object], caller_header_name: str
) -> None:
    assert _upstream_authorization_values(call, caller_header_name) == [_SESSION_AUTHORIZATION]


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_header_name", ["Authorization", "authorization"])
async def test_async_create_keeps_the_session_token_over_caller_authorization(caller_header_name: str) -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.llms.github_copilot.per_user_auth import GithubCopilotUserSession

    seen: Final[list[httpx.Request]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_STORED_RESPONSE)

    await litellm.aresponses(
        model="github_copilot/gpt-6-luna",
        input="hi",
        extra_headers={caller_header_name: _CALLER_AUTHORIZATION},
        github_copilot_user_session=GithubCopilotUserSession(
            token=_SESSION_TOKEN, api_base="https://api.githubcopilot.com"
        ),
        client=AsyncHTTPHandler(transport=httpx.MockTransport(upstream)),
    )
    assert [request.headers.get_list("authorization") for request in seen] == [[_SESSION_AUTHORIZATION]]


def test_pinning_the_session_token_leaves_other_caller_header_values_untouched() -> None:
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.github_copilot.per_user_auth import GithubCopilotUserSession

    seen: Final[list[httpx.Request]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_STORED_RESPONSE)

    litellm.responses(
        model="github_copilot/gpt-6-luna",
        input="hi",
        extra_headers={"authorization": _CALLER_AUTHORIZATION, "x-caller-bytes": b"raw"},
        github_copilot_user_session=GithubCopilotUserSession(
            token=_SESSION_TOKEN, api_base="https://api.githubcopilot.com"
        ),
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(upstream))),
    )
    assert [(r.headers.get_list("authorization"), r.headers["x-caller-bytes"]) for r in seen] == [
        ([_SESSION_AUTHORIZATION], "raw")
    ]
