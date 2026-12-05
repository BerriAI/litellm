"""
Tests for litellm.acount_tokens() public API.
"""

import asyncio
import json
import os
from unittest.mock import AsyncMock, patch

import httpx
import respx

import litellm
from tests.unit.llms.anthropic_google_cloud.gateway import GOOGLE_TOKEN, MESSAGES_URL, PROJECT, WORKSPACE
from litellm.types.utils import TokenCountResponse


def test_acount_tokens_routes_to_openai():
    """Test that acount_tokens routes to OpenAI token counter for openai/ models."""
    with patch(
        "litellm.llms.openai.responses.count_tokens.token_counter.openai_count_tokens_handler.handle_count_tokens_request",
        new_callable=AsyncMock,
        return_value={"input_tokens": 15},
    ):
        result = asyncio.run(
            litellm.acount_tokens(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello, how are you?"}],
                api_key="sk-test-key",
            )
        )

        assert result.total_tokens == 15
        assert result.tokenizer_type == "openai_api"
        assert result.request_model == "openai/gpt-4o"


def test_acount_tokens_routes_to_anthropic():
    """Test that acount_tokens routes to Anthropic token counter for anthropic/ models."""
    with patch(
        "litellm.llms.anthropic.count_tokens.token_counter.anthropic_count_tokens_handler.handle_count_tokens_request",
        new_callable=AsyncMock,
        return_value={"input_tokens": 20},
    ):
        result = asyncio.run(
            litellm.acount_tokens(
                model="anthropic/claude-3-5-sonnet-20241022",
                messages=[{"role": "user", "content": "Hello Claude!"}],
                api_key="sk-ant-test-key",
            )
        )

        assert result.total_tokens == 20
        assert result.tokenizer_type == "anthropic_api"
        assert result.request_model == "anthropic/claude-3-5-sonnet-20241022"


def test_acount_tokens_fallback_to_local():
    """Test that unsupported providers fall back to local tiktoken counting."""
    result = asyncio.run(
        litellm.acount_tokens(
            model="together_ai/meta-llama/Llama-3-8b-chat-hf",
            messages=[{"role": "user", "content": "Hello"}],
        )
    )

    assert result.total_tokens > 0
    assert result.tokenizer_type == "local_tokenizer"


def test_acount_tokens_with_tools():
    """Test that tools are passed through to the token counter."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather info",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]

    with patch(
        "litellm.llms.openai.responses.count_tokens.token_counter.openai_count_tokens_handler.handle_count_tokens_request",
        new_callable=AsyncMock,
        return_value={"input_tokens": 30},
    ) as mock_handler:
        result = asyncio.run(
            litellm.acount_tokens(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "What's the weather?"}],
                tools=tools,
                api_key="sk-test-key",
            )
        )

        assert result.total_tokens == 30
        mock_handler.assert_called_once()
        call_kwargs = mock_handler.call_args
        assert list(call_kwargs.kwargs.get("tools") or ()) == tools


def test_acount_tokens_with_system():
    """Test that system messages are passed through."""
    with patch(
        "litellm.llms.openai.responses.count_tokens.token_counter.openai_count_tokens_handler.handle_count_tokens_request",
        new_callable=AsyncMock,
        return_value={"input_tokens": 25},
    ):
        result = asyncio.run(
            litellm.acount_tokens(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                system="You are a helpful assistant.",
                api_key="sk-test-key",
            )
        )

        assert result.total_tokens == 25


def test_acount_tokens_api_error_falls_back():
    """Test that API errors in token counting return error response."""
    from litellm.llms.openai.common_utils import OpenAIError

    with patch(
        "litellm.llms.openai.responses.count_tokens.token_counter.openai_count_tokens_handler.handle_count_tokens_request",
        new_callable=AsyncMock,
        side_effect=OpenAIError(status_code=401, message="Invalid API key"),
    ):
        result = asyncio.run(
            litellm.acount_tokens(
                model="openai/gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                api_key="sk-bad-key",
            )
        )

        # Should fall back to local tokenizer when provider API errors
        assert result.error is False
        assert result.tokenizer_type == "local_tokenizer"
        assert result.total_tokens > 0


def test_acount_tokens_no_api_key_falls_back(monkeypatch):
    """Test that missing API key falls back to local counting."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = asyncio.run(
        litellm.acount_tokens(
            model="openai/gpt-4o",
            messages=[{"role": "user", "content": "Hello"}],
        )
    )

    # Should fall back to local tokenizer since no API key
    assert result.total_tokens > 0
    assert result.tokenizer_type == "local_tokenizer"




def test_acount_tokens_counts_claude_on_google_cloud_on_the_workspace_count_endpoint(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("ANTHROPIC_GOOGLE_CLOUD_PROJECT", PROJECT)
    monkeypatch.setenv("ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID", WORKSPACE)
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_BASE_URL", raising=False)
    litellm.in_memory_llm_clients_cache.flush_cache()
    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{MESSAGES_URL}/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 381})
        )
        result = asyncio.run(
            litellm.acount_tokens(
                model="anthropic_google_cloud/claude-opus-5-5",
                messages=[{"role": "user", "content": "Hello Claude!"}],
                api_key=GOOGLE_TOKEN,
            )
        )

    assert (result.error, result.total_tokens, result.tokenizer_type) == (False, 381, "anthropic_api")
    assert route.calls.last.request.headers["authorization"] == f"Bearer {GOOGLE_TOKEN}"
    assert json.loads(route.calls.last.request.content)["messages"] == [{"role": "user", "content": "Hello Claude!"}]
