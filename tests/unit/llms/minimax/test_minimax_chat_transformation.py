"""
Unit tests for the MiniMax chat configuration.

These pin the behaviour of ``MinimaxChatConfig``, which extends ``OpenAIGPTConfig``
for MiniMax's OpenAI-compatible endpoint: the URL it assembles from ``api_base``,
the parameters it advertises, and the ``cache_control`` it keeps on messages.
"""

from unittest.mock import patch

import pytest

import litellm
from litellm.llms.minimax.chat.transformation import MinimaxChatConfig

INTERNATIONAL_ENDPOINT = "https://api.minimax.io/v1/chat/completions"


def _complete_url(api_base: str | None) -> str:
    return MinimaxChatConfig().get_complete_url(
        api_base=api_base,
        api_key=None,
        model="MiniMax-M2.1",
        optional_params={},
        litellm_params={},
    )


class TestMinimaxChatConfig:
    """Tests for the MiniMax chat transformation."""

    def test_get_complete_url_defaults_to_the_international_endpoint(self):
        assert _complete_url(None) == INTERNATIONAL_ENDPOINT

    @pytest.mark.parametrize(
        "api_base, expected",
        [
            ("https://api.minimax.io/v1", INTERNATIONAL_ENDPOINT),
            ("https://api.minimax.io/v1/", INTERNATIONAL_ENDPOINT),
            ("https://api.minimax.io", INTERNATIONAL_ENDPOINT),
            ("https://api.minimax.io/v1/chat/completions", INTERNATIONAL_ENDPOINT),
            (
                "https://api.minimaxi.com/v1",
                "https://api.minimaxi.com/v1/chat/completions",
            ),
        ],
    )
    def test_get_complete_url_normalises_api_base(self, api_base, expected):
        """A base that already carries the route is kept, a bare host gains `/v1`."""
        assert _complete_url(api_base) == expected

    def test_supported_params_include_reasoning_split(self):
        config = MinimaxChatConfig()

        assert "reasoning_split" in config.get_supported_openai_params("MiniMax-M2.1")

    def test_thinking_and_reasoning_effort_are_advertised_for_reasoning_models(self):
        config = MinimaxChatConfig()

        with patch.object(litellm, "supports_reasoning", return_value=True):
            supported_params = config.get_supported_openai_params("MiniMax-M2.1")

        assert "thinking" in supported_params
        assert "reasoning_effort" in supported_params

    def test_thinking_and_reasoning_effort_are_hidden_for_other_models(self):
        config = MinimaxChatConfig()

        with patch.object(litellm, "supports_reasoning", return_value=False):
            supported_params = config.get_supported_openai_params("MiniMax-M2.1")

        assert "thinking" not in supported_params
        assert "reasoning_effort" not in supported_params
        assert "reasoning_split" in supported_params

    def test_cache_control_is_preserved_on_messages_and_tools(self):
        """MiniMax supports cache_control, so the base class must not strip it."""
        config = MinimaxChatConfig()
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "hi",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        ]
        tools = [
            {
                "type": "function",
                "function": {"name": "f", "parameters": {"type": "object"}},
                "cache_control": {"type": "ephemeral"},
            }
        ]

        returned_messages, returned_tools = (
            config.remove_cache_control_flag_from_messages_and_tools(
                model="MiniMax-M2.1", messages=messages, tools=tools
            )
        )

        assert returned_messages == messages
        assert returned_tools == tools

    def test_api_base_reads_the_environment(self, monkeypatch):
        monkeypatch.setenv("MINIMAX_API_BASE", "https://api.minimaxi.com/v1")

        assert MinimaxChatConfig.get_api_base() == "https://api.minimaxi.com/v1"
