import copy
import itertools
import json
import logging
import os
import pathlib
import sys
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, cast
from unittest.mock import MagicMock, patch

import pytest
import respx
from httpx import Response
from openai.types.chat import ChatCompletionMessage
from pydantic import BaseModel, ConfigDict

import litellm
from litellm import Router
from litellm._logging import verbose_logger
from litellm.integrations.anthropic_cache_control_hook import (
    CARRY_UNMATCHED_MESSAGE_POINTS,
    EXTERNAL_BREAKPOINTS_STAMP,
    AnthropicCacheControlHook,
    configured_injection_points,
    developer_messages_for_a_prompt_caching_model,
    developer_messages_within_the_cache_limits,
    supports_openai_prompt_cache_breakpoint,
)
from litellm.litellm_core_utils.model_cost_table import publish
from litellm.litellm_core_utils.prompt_templates.factory import (
    _convert_to_bedrock_tool_call_invoke,
    convert_to_anthropic_tool_invoke,
)
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.chatgpt.common_utils import CHATGPT_DEVICE_CODE_URL
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.github_copilot.authenticator import DEFAULT_GITHUB_DEVICE_CODE_URL
from litellm.types.llms.openai import AllMessageValues, ChatCompletionAssistantToolCall
from litellm.types.utils import ChatCompletionMessageToolCall, LlmProviders, Message
from litellm.utils import ProviderConfigManager


@pytest.fixture(autouse=True)
def _no_openai_api_base_override(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "api_base", None)


def _rendered_log_message(call):
    message = str(call.args[0])
    values = call.args[1:]
    return message % values if values else message


@pytest.mark.asyncio
async def test_anthropic_cache_control_hook_system_message(monkeypatch: pytest.MonkeyPatch):
    # Use patch.dict to mock environment variables instead of setting them directly
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        # Mock response data
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Here is my analysis of the key terms and conditions...",
                }
            },
            "stopReason": "stop_sequence",
            "usage": {
                "inputTokens": 100,
                "outputTokens": 200,
                "totalTokens": 300,
                "cacheReadInputTokens": 100,
                "cacheWriteInputTokens": 200,
            },
        }
        mock_response.status_code = 200

        # Mock AsyncHTTPHandler.post method
        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            response = await litellm.acompletion(
                model="bedrock/anthropic.claude-3-5-haiku-20241022-v1:0",
                messages=[
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": "You are an AI assistant tasked with analyzing legal documents.",
                            },
                            {
                                "type": "text",
                                "text": "Here is the full text of a complex legal agreement",
                            },
                        ],
                    },
                    {
                        "role": "user",
                        "content": "what are the key terms and conditions in this agreement?",
                    },
                ],
                cache_control_injection_points=[
                    {
                        "location": "message",
                        "role": "system",
                    },
                ],
                client=client,
            )

            mock_post.assert_called_once()
            request_body = json.loads(mock_post.call_args.kwargs["data"])

            print("request_body: ", json.dumps(request_body, indent=4))

            # Verify that cache control was applied (Bedrock transforms it to a separate item)
            cache_control_count = sum(
                1 for item in request_body["system"] if isinstance(item, dict) and "cachePoint" in item
            )
            assert cache_control_count == 1, f"Expected exactly 1 cache control point, found {cache_control_count}"


@pytest.mark.asyncio
async def test_anthropic_cache_control_hook_user_message(monkeypatch: pytest.MonkeyPatch):
    # Use patch.dict to mock environment variables instead of setting them directly
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        # Mock response data
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Here is my analysis of the key terms and conditions...",
                }
            },
            "stopReason": "stop_sequence",
            "usage": {
                "inputTokens": 100,
                "outputTokens": 200,
                "totalTokens": 300,
                "cacheReadInputTokens": 100,
                "cacheWriteInputTokens": 200,
            },
        }
        mock_response.status_code = 200

        # Mock AsyncHTTPHandler.post method
        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            response = await litellm.acompletion(
                model="bedrock/anthropic.claude-3-5-haiku-20241022-v1:0",
                messages=[
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": "You are an AI assistant tasked with analyzing legal documents.",
                            },
                        ],
                    },
                    {
                        "role": "user",
                        "content": "what are the key terms and conditions in this agreement? <very_long_text>",
                    },
                ],
                cache_control_injection_points=[
                    {
                        "location": "message",
                        "role": "user",
                    },
                ],
                client=client,
            )

            mock_post.assert_called_once()
            request_body = json.loads(mock_post.call_args.kwargs["data"])

            print("request_body: ", json.dumps(request_body, indent=4))

            # Verify the request body
            assert request_body["messages"][1]["content"][1]["cachePoint"] == {"type": "default"}


@pytest.mark.asyncio
async def test_anthropic_cache_control_hook_negative_indices(monkeypatch: pytest.MonkeyPatch):
    """
    Test the bug fix for handling negative indices in cache control injection points.
    This test verifies that negative indices (-1, -2) are properly converted to positive indices
    and cache control is applied to the correct messages.
    """
    # Use patch.dict to mock environment variables instead of setting them directly
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        # Mock response data
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Here is my analysis of the key terms and conditions...",
                }
            },
            "stopReason": "stop_sequence",
            "usage": {
                "inputTokens": 100,
                "outputTokens": 200,
                "totalTokens": 300,
                "cacheReadInputTokens": 100,
                "cacheWriteInputTokens": 200,
            },
        }
        mock_response.status_code = 200

        # Mock AsyncHTTPHandler.post method
        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            # Test with multiple messages and negative indices
            response = await litellm.acompletion(
                model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an AI assistant tasked with analyzing legal documents.",
                    },
                    {
                        "role": "user",
                        "content": "Here is the first part of the document.",
                    },
                    {
                        "role": "assistant",
                        "content": "I understand. Please provide the document.",
                    },
                    {
                        "role": "user",
                        "content": "Here is the full legal document text that should be cached.",
                    },
                ],
                cache_control_injection_points=[
                    {
                        "location": "message",
                        "index": -1,  # Should target the last message (index 3)
                    },
                    {
                        "location": "message",
                        "index": -2,  # Should target the second-to-last message (index 2)
                    },
                ],
                client=client,
            )

            mock_post.assert_called_once()
            request_body = json.loads(mock_post.call_args.kwargs["data"])

            print("request_body: ", json.dumps(request_body, indent=4))

            # The input `messages` has 4 elements. After removing the system message,
            # the `request_body["messages"]` will have 3 elements (indices 0, 1, 2).

            # Verify the last message (input index -1 -> request index 2) has cache control
            last_message_content = request_body["messages"][2]["content"]
            assert isinstance(last_message_content, list), "Last message content should be a list"
            assert any("cachePoint" in item for item in last_message_content if isinstance(item, dict)), (
                "CachePoint missing in last message"
            )

            # Note: Based on debug output, the hook correctly applies cache control to both messages,
            # but the Bedrock API transformation appears to only preserve cache control for user messages,
            # not assistant messages. This is a limitation of the API transformation layer.
            #
            # The second-to-last message (assistant) gets cache_control from the hook but loses it
            # during API transformation. This test documents this behavior.
            second_last_message_content = request_body["messages"][1]["content"]
            assert isinstance(second_last_message_content, list), "Second-to-last message content should be a list"

            # Check if assistant message cache control is preserved (currently it's not)
            assistant_has_cache_control = any(
                "cachePoint" in item for item in second_last_message_content if isinstance(item, dict)
            )
            print(f"Assistant message has cache control in final request: {assistant_has_cache_control}")

            # Verify the first user message (request index 0) was NOT modified
            first_user_message_content = request_body["messages"][0]["content"]
            assert isinstance(first_user_message_content, list), "First user message content should be a list"
            assert not any("cachePoint" in item for item in first_user_message_content if isinstance(item, dict)), (
                "CachePoint unexpectedly found in first user message"
            )


@pytest.mark.asyncio
async def test_anthropic_cache_control_hook_out_of_bounds_logging(monkeypatch: pytest.MonkeyPatch):
    """
    Test that warning logs are generated when out-of-bounds indices are used.
    This verifies that the verbose_logger.warning is called with the correct message.
    """
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        # Mock response data
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Response",
                }
            },
            "stopReason": "stop_sequence",
            "usage": {
                "inputTokens": 50,
                "outputTokens": 100,
                "totalTokens": 150,
            },
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()

        # Mock the verbose_logger to capture warning calls
        with patch("litellm.integrations.anthropic_cache_control_hook.verbose_logger") as mock_logger:
            with patch.object(client, "post", return_value=mock_response) as mock_post:
                messages = [
                    {"role": "user", "content": "Message 1"},
                    {"role": "user", "content": "Message 2"},
                ]

                await litellm.acompletion(
                    model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                    messages=messages,
                    cache_control_injection_points=[{"location": "message", "index": 10}],  # Out of bounds index
                    client=client,
                )

                # Verify that warning was called with the expected message
                mock_logger.warning.assert_called_once()
                warning_call = _rendered_log_message(mock_logger.warning.call_args)

                # Check that the warning message contains the expected information
                assert "AnthropicCacheControlHook: Provided index 10 is out of bounds" in warning_call
                assert "message list of length 2" in warning_call
                assert "Targeted index was 10" in warning_call
                assert "Skipping cache control injection for this point" in warning_call


@pytest.mark.asyncio
async def test_anthropic_cache_control_hook_negative_out_of_bounds_logging(monkeypatch: pytest.MonkeyPatch):
    """
    Test that warning logs are generated for negative indices that are out of bounds.
    """
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        # Mock response data
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Response",
                }
            },
            "stopReason": "stop_sequence",
            "usage": {
                "inputTokens": 50,
                "outputTokens": 100,
                "totalTokens": 150,
            },
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()

        # Mock the verbose_logger to capture warning calls
        with patch("litellm.integrations.anthropic_cache_control_hook.verbose_logger") as mock_logger:
            with patch.object(client, "post", return_value=mock_response) as mock_post:
                messages = [
                    {"role": "user", "content": "Single message"},
                ]

                await litellm.acompletion(
                    model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                    messages=messages,
                    cache_control_injection_points=[
                        {
                            "location": "message",
                            "index": -5,
                        }  # Negative out of bounds index
                    ],
                    client=client,
                )

                # Verify that warning was called with the expected message
                mock_logger.warning.assert_called_once()
                warning_call = _rendered_log_message(mock_logger.warning.call_args)

                # Check that the warning message contains the original negative index
                assert "AnthropicCacheControlHook: Provided index -5 is out of bounds" in warning_call
                assert "message list of length 1" in warning_call
                assert "Targeted index was -4" in warning_call  # -5 + 1 = -4 (converted index)
                assert "Skipping cache control injection for this point" in warning_call


@pytest.mark.asyncio
async def test_anthropic_cache_control_hook_multiple_user_messages(monkeypatch: pytest.MonkeyPatch):
    """
    Test cache control injection on multiple user messages specifically.
    Note: Bedrock API combines consecutive user messages into a single message with multiple content blocks.
    """
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        # Mock response data
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Response",
                }
            },
            "stopReason": "stop_sequence",
            "usage": {
                "inputTokens": 100,
                "outputTokens": 200,
                "totalTokens": 300,
            },
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            # Test with multiple user messages and negative indices
            response = await litellm.acompletion(
                model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=[
                    {
                        "role": "user",
                        "content": "First user message.",
                    },
                    {
                        "role": "user",
                        "content": "Second user message.",
                    },
                    {
                        "role": "user",
                        "content": "Third user message that should be cached.",
                    },
                ],
                cache_control_injection_points=[
                    {
                        "location": "message",
                        "index": -1,  # Should target the last message (index 2)
                    },
                    {
                        "location": "message",
                        "index": -2,  # Should target the second-to-last message (index 1)
                    },
                ],
                client=client,
            )

            mock_post.assert_called_once()
            request_body = json.loads(mock_post.call_args.kwargs["data"])

            print(
                "Multiple user messages request_body: ",
                json.dumps(request_body, indent=4),
            )

            # Bedrock API combines consecutive user messages into a single message
            assert len(request_body["messages"]) == 1

            # The combined message should have multiple content blocks with cache control
            combined_message_content = request_body["messages"][0]["content"]
            assert isinstance(combined_message_content, list)

            # Count cache control points - should have 2 since both injection points were applied
            cache_control_count = sum(
                1 for item in combined_message_content if isinstance(item, dict) and "cachePoint" in item
            )
            assert cache_control_count == 2

            print(f"Found {cache_control_count} cache control points in the combined message")


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_index", [10, -10])
async def test_anthropic_cache_control_hook_out_of_bounds(bad_index, monkeypatch: pytest.MonkeyPatch):
    """
    Verify the hook does not raise an error and makes no changes
    when an out-of-bounds index is provided.
    """
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        # Mock response data
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Response",
                }
            },
            "stopReason": "stop_sequence",
            "usage": {
                "inputTokens": 50,
                "outputTokens": 100,
                "totalTokens": 150,
            },
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            messages = [
                {"role": "user", "content": "Message 1"},
                {"role": "user", "content": "Message 2"},
            ]

            await litellm.acompletion(
                model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=messages,
                cache_control_injection_points=[{"location": "message", "index": bad_index}],
                client=client,
            )

            mock_post.assert_called_once()
            request_body = json.loads(mock_post.call_args.kwargs["data"])

            # Assert that NO cache control was applied to any message
            for msg in request_body["messages"]:
                content = msg.get("content", [])
                if isinstance(content, list):
                    assert not any("cachePoint" in item for item in content if isinstance(item, dict))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message_list",
    [[{"role": "user", "content": "Single message"}]],  # Single message only - empty list will fail at API level
)
async def test_anthropic_cache_control_hook_single_message(message_list, monkeypatch: pytest.MonkeyPatch):
    """
    Verify the hook runs without error on very short message lists.
    """
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        # Mock response data
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Response",
                }
            },
            "stopReason": "stop_sequence",
            "usage": {
                "inputTokens": 50,
                "outputTokens": 100,
                "totalTokens": 150,
            },
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            await litellm.acompletion(
                model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=message_list,
                cache_control_injection_points=[{"location": "message", "index": -1}],
                client=client,
            )

            mock_post.assert_called_once()
            request_body = json.loads(mock_post.call_args.kwargs["data"])
            # For the single message, verify cache control was applied
            content = request_body["messages"][0]["content"]
            assert isinstance(content, list)
            assert any("cachePoint" in item for item in content if isinstance(item, dict))


@pytest.mark.asyncio
async def test_anthropic_cache_control_hook_empty_message_list(monkeypatch: pytest.MonkeyPatch):
    """
    Verify that empty message lists are handled appropriately (should fail at API level, not hook level).
    """
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=MagicMock()) as mock_post:
            # This should fail at the API level, not the hook level
            with pytest.raises(
                litellm.BadRequestError,
                match="bedrock requires at least one non-system message",
            ):
                await litellm.acompletion(
                    model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                    messages=[],
                    cache_control_injection_points=[{"location": "message", "index": -1}],
                    client=client,
                )


@pytest.mark.asyncio
async def test_anthropic_cache_control_hook_no_op(monkeypatch: pytest.MonkeyPatch):
    """
    Verify that if no injection points are specified, messages remain unmodified.
    """
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        # Mock response data
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Response",
                }
            },
            "stopReason": "stop_sequence",
            "usage": {
                "inputTokens": 50,
                "outputTokens": 100,
                "totalTokens": 150,
            },
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            messages = [
                {"role": "user", "content": "Message 1"},
                {"role": "user", "content": "Message 2"},
            ]

            await litellm.acompletion(
                model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=messages,
                # No cache_control_injection_points parameter
                client=client,
            )

            mock_post.assert_called_once()
            request_body = json.loads(mock_post.call_args.kwargs["data"])

            # Assert that NO cache control was applied
            for msg in request_body["messages"]:
                content = msg.get("content", [])
                if isinstance(content, list):
                    assert not any("cachePoint" in item for item in content if isinstance(item, dict))


@pytest.mark.asyncio
async def test_anthropic_cache_control_hook_multiple_content_items_last_only(monkeypatch: pytest.MonkeyPatch):
    """
    Test that cache_control is only applied to the last content item in a list, not all items.
    This verifies the fix for https://github.com/BerriAI/litellm/issues/15696
    """
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Response",
                }
            },
            "stopReason": "stop_sequence",
            "usage": {
                "inputTokens": 100,
                "outputTokens": 200,
                "totalTokens": 300,
            },
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            response = await litellm.acompletion(
                model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "First piece of context"},
                            {"type": "text", "text": "Second piece of context"},
                            {"type": "text", "text": "Third piece of context"},
                            {"type": "text", "text": "Fourth piece of context"},
                            {
                                "type": "text",
                                "text": "Fifth piece of context - should be cached",
                            },
                        ],
                    }
                ],
                cache_control_injection_points=[{"location": "message", "index": -1}],
                client=client,
            )

            mock_post.assert_called_once()
            request_body = json.loads(mock_post.call_args.kwargs["data"])

            print("Multi-content request_body: ", json.dumps(request_body, indent=4))

            message_content = request_body["messages"][0]["content"]
            assert isinstance(message_content, list)

            cache_control_count = sum(1 for item in message_content if isinstance(item, dict) and "cachePoint" in item)
            assert cache_control_count == 1, (
                f"Expected exactly 1 cache control point, found {cache_control_count}. This test verifies the fix for issue 15696 where cache_control was incorrectly applied to ALL content items."
            )


@pytest.mark.asyncio
async def test_anthropic_cache_control_hook_document_analysis_multiple_pages(monkeypatch: pytest.MonkeyPatch):
    """
    Test cache_control with multiple document pages to ensure only the last page gets cached.
    This simulates document analysis with 6 content blocks, verifying the fix for issue 15696.
    """
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Summary",
                }
            },
            "stopReason": "stop_sequence",
            "usage": {
                "inputTokens": 100,
                "outputTokens": 200,
                "totalTokens": 300,
            },
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            response = await litellm.acompletion(
                model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Summarize this document"},
                            {"type": "text", "text": "Page 1 content"},
                            {"type": "text", "text": "Page 2 content"},
                            {"type": "text", "text": "Page 3 content"},
                            {"type": "text", "text": "Page 4 content"},
                            {
                                "type": "text",
                                "text": "Page 5 content - final page to cache",
                            },
                        ],
                    }
                ],
                cache_control_injection_points=[{"location": "message", "role": "user"}],
                client=client,
            )

            mock_post.assert_called_once()
            request_body = json.loads(mock_post.call_args.kwargs["data"])

            print("Document analysis request_body: ", json.dumps(request_body, indent=4))

            message_content = request_body["messages"][0]["content"]
            assert isinstance(message_content, list)

            cache_control_count = sum(1 for item in message_content if isinstance(item, dict) and "cachePoint" in item)
            assert cache_control_count == 1, (
                f"Expected exactly 1 cache control point (last item only), found {cache_control_count}. Before fix, this would be 6 (one for each content item)."
            )


def test_gemini_cache_control_injection_points_detected():
    """
    Test that cache_control_injection_points work for Gemini models.

    Verifies the full flow:
    1. The hook injects cache_control markers on string-content messages
    2. is_cached_message() detects the injected markers (message-level cache_control)
    3. separate_cached_messages() correctly separates the messages

    Fixes GitHub issue #18519.
    """
    from litellm.llms.vertex_ai.context_caching.transformation import (
        separate_cached_messages,
    )
    from litellm.utils import is_cached_message

    hook = AnthropicCacheControlHook()

    # Simulate messages as they would appear for a Gemini call with string content
    messages: list[AllMessageValues] = [
        {
            "role": "system",
            "content": "You are a helpful assistant that analyzes legal documents.",
        },
        {
            "role": "user",
            "content": "What are the key terms?",
        },
    ]

    # Simulate what the hook does: inject cache_control on the system message
    injection_points = [{"location": "message", "role": "system"}]

    # Manually apply the hook's logic for the system message (string content case)
    # The hook sets message["cache_control"] = {"type": "ephemeral"} for string content
    hook._safe_insert_cache_control_in_message(
        message=messages[0],
        control={"type": "ephemeral"},
    )

    # Verify the hook injected message-level cache_control (string content path)
    assert messages[0].get("cache_control") == {"type": "ephemeral"}

    # Verify is_cached_message detects message-level cache_control
    assert is_cached_message(messages[0]) is True
    assert is_cached_message(messages[1]) is False

    # Verify separate_cached_messages correctly separates them
    cached, non_cached = separate_cached_messages(messages, lambda _: True)
    assert len(cached) == 1
    assert cached[0]["role"] == "system"
    assert len(non_cached) == 1
    assert non_cached[0]["role"] == "user"


def test_gemini_cache_control_injection_list_content_detected():
    """
    Test that cache_control_injection_points work for Gemini models
    when the message content is a list (not string).
    """
    from litellm.llms.vertex_ai.context_caching.transformation import (
        separate_cached_messages,
    )
    from litellm.utils import is_cached_message

    hook = AnthropicCacheControlHook()

    messages: list[AllMessageValues] = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "You are a helpful assistant."},
                {"type": "text", "text": "Analyze legal documents carefully."},
            ],
        },
        {
            "role": "user",
            "content": "What are the key terms?",
        },
    ]

    # Apply the hook's logic for list content - sets cache_control on last item
    hook._safe_insert_cache_control_in_message(
        message=messages[0],
        control={"type": "ephemeral"},
    )

    # Verify cache_control was set on the last content item
    assert messages[0]["content"][-1]["cache_control"] == {"type": "ephemeral"}

    # Verify is_cached_message detects content-item-level cache_control
    assert is_cached_message(messages[0]) is True
    assert is_cached_message(messages[1]) is False

    # Verify separate_cached_messages correctly separates them
    cached, non_cached = separate_cached_messages(messages, lambda _: True)
    assert len(cached) == 1
    assert len(non_cached) == 1


@pytest.mark.asyncio
async def test_anthropic_cache_control_hook_string_negative_index(monkeypatch: pytest.MonkeyPatch):
    """
    Test that string negative indices like "-1" are handled correctly.

    When cache_control_injection_points are stored in DB/config as JSON, indices
    like -1 become the string "-1". Previously, str.isdigit() returned False for
    "-1" so the cache control was silently skipped. This tests the fix.
    """
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-west-2",
        },
    ):
        anthropic_cache_control_hook = AnthropicCacheControlHook()
        monkeypatch.setattr(litellm, "callbacks", [anthropic_cache_control_hook])

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": "Response",
                }
            },
            "stopReason": "end_turn",
            "usage": {
                "inputTokens": 100,
                "outputTokens": 50,
                "totalTokens": 150,
            },
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            await litellm.acompletion(
                model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=[
                    {"role": "user", "content": "First message"},
                    {"role": "assistant", "content": "First response"},
                    {"role": "user", "content": "Second message"},
                ],
                # index is a string "-1" (as stored in DB/config JSON)
                cache_control_injection_points=[
                    {"location": "message", "index": "-1"},
                ],
                client=client,
            )

            mock_post.assert_called_once()
            request_body = json.loads(mock_post.call_args.kwargs["data"])

            # The last user message should have cache control applied
            last_message = request_body["messages"][-1]
            last_message_content = last_message["content"]
            assert isinstance(last_message_content, list), f"Expected list content, got {type(last_message_content)}"
            has_cache_point = any(isinstance(item, dict) and "cachePoint" in item for item in last_message_content)
            assert has_cache_point, (
                f"Expected cachePoint in last message content, got: {last_message_content}. "
                "String index '-1' was not parsed correctly (str.isdigit() returns False for negative strings)."
            )


def _count_cache_control(messages: list[AllMessageValues]) -> int:
    """Count cache_control breakpoints across messages (message + content level)."""
    count = 0
    for message in messages:
        if message.get("cache_control") is not None:
            count += 1
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("cache_control") is not None:
                    count += 1
    return count


def _count_tool_call_cache_controls(message: AllMessageValues) -> int:
    message_mapping: Final = cast(Mapping[str, object], message)
    tool_calls: Final = message_mapping.get("tool_calls")
    tool_call_values: Final = cast(list[object], tool_calls) if isinstance(tool_calls, list) else None
    return (
        sum(
            1
            for tool_call in tool_call_values
            if isinstance(tool_call, dict) and isinstance(tool_call.get("cache_control"), dict)
        )
        if tool_call_values is not None
        else 0
    )


def _marked_function_tool_calls() -> list[ChatCompletionAssistantToolCall]:
    return cast(
        list[ChatCompletionAssistantToolCall],
        [
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
                "cache_control": {"type": "ephemeral"},
            }
            for index in range(3)
        ],
    )


def _build_injection_points():
    return [
        {
            "location": "message",
            "role": "system",
            "control": {"type": "ephemeral", "ttl": "1h"},
        },
        {
            "location": "message",
            "index": -1,
            "control": {"type": "ephemeral", "ttl": "5m"},
        },
    ]


def test_cache_control_hook_counts_tool_call_cache_controls():
    message: Final[AllMessageValues] = {
        "role": "assistant",
        "content": None,
        "tool_calls": _marked_function_tool_calls(),
    }

    assert AnthropicCacheControlHook.count_request_cache_breakpoints([message]) == 3


def test_cache_control_hook_counts_tool_call_marks_except_server_tool_calls_the_client_did_not_answer():
    message: Final[AllMessageValues] = {
        "role": "assistant",
        "content": None,
        "tool_calls": cast(
            list[ChatCompletionAssistantToolCall],
            [
                {
                    "id": "nested",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": "{}",
                        "cache_control": {"type": "ephemeral"},
                    },
                },
                {
                    "id": "non_function",
                    "type": "custom",
                    "function": {"name": "lookup", "arguments": "{}"},
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "id": "prompt_breakpoint",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                    "prompt_cache_breakpoint": {"type": "ephemeral"},
                },
                {
                    "id": "srvtoolu_web_search",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "id": "srvtoolu_tool_result",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "id": "srvtoolu_unmatched",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        ),
        "provider_specific_fields": {
            "web_search_results": [{"tool_use_id": "srvtoolu_web_search"}],
            "tool_results": [{"tool_use_id": "srvtoolu_tool_result"}],
        },
    }

    assert AnthropicCacheControlHook.count_request_cache_breakpoints([message]) == 1


_SEARCH_ANSWER: Final = {"role": "tool", "tool_call_id": "srvtoolu_01Search", "content": "found get_weather"}
_GO_ON: Final = {"role": "user", "content": "Go on"}
_SYSTEM_NOTE: Final = {"role": "system", "content": "Answer in one sentence."}
_SEARCH_CALL: Final = {
    "id": "srvtoolu_01Search",
    "type": "function",
    "function": {"name": "tool_search_tool_bm25", "arguments": "{}"},
    "cache_control": {"type": "ephemeral"},
}
_UNRUN_WEB_SEARCH_CALL: Final = {
    "id": "srvtoolu_01Web",
    "type": "function",
    "function": {"name": "web_search", "arguments": "{}"},
    "cache_control": {"type": "ephemeral"},
}
_WEATHER_CALL: Final = {
    "id": "toolu_01Weather",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    "cache_control": {"type": "ephemeral"},
}


def _wire_cache_marks(messages: list[AllMessageValues], model: str = "claude-opus-5-5") -> int:
    request: Final = AnthropicConfig().transform_request(
        model=model,
        messages=copy.deepcopy(messages),
        optional_params={"max_tokens": 64},
        litellm_params={},
        headers={},
    )
    message_blocks: Final = itertools.chain.from_iterable(
        message["content"] for message in request["messages"] if isinstance(message["content"], list)
    )
    blocks: Final = itertools.chain(request.get("system") or (), message_blocks)
    return sum(1 for block in blocks if isinstance(block, dict) and "cache_control" in block)


def _replayed_search_call(*tool_calls: dict[str, object]) -> AllMessageValues:
    return cast(
        AllMessageValues,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": list(tool_calls),
            "provider_specific_fields": {
                "tool_results": [
                    {
                        "type": "tool_search_tool_result",
                        "tool_use_id": "srvtoolu_01Search",
                        "content": {"type": "tool_search_tool_search_result", "tool_references": []},
                    }
                ]
            },
        },
    )


@pytest.mark.parametrize(
    ("tool_calls", "follow_ups", "modify_params", "expected_breakpoints"),
    [
        pytest.param((_SEARCH_CALL,), (), False, 0, id="trailing_call_rebuilt_from_its_kept_result"),
        pytest.param((_SEARCH_CALL,), (), True, 1, id="trailing_call_replayed_with_the_modify_params_placeholder"),
        pytest.param((_SEARCH_CALL,), (_SEARCH_ANSWER,), False, 1, id="replayed_with_the_client_answer"),
        pytest.param(
            (_SEARCH_CALL,), (_SEARCH_ANSWER,), True, 1, id="replayed_with_the_client_answer_under_modify_params"
        ),
        pytest.param(
            (_SEARCH_CALL,), (_SEARCH_ANSWER, _GO_ON), False, 0, id="client_answer_replaced_by_the_kept_result"
        ),
        pytest.param((_SEARCH_CALL,), (_GO_ON,), True, 0, id="placeholder_replaced_by_the_kept_result"),
        pytest.param((_UNRUN_WEB_SEARCH_CALL,), (), False, 0, id="trailing_unrun_search_replayed_without_its_mark"),
        pytest.param((_UNRUN_WEB_SEARCH_CALL,), (_GO_ON,), False, 0, id="unrun_search_dropped_before_a_new_message"),
        pytest.param(
            (_SEARCH_CALL, _WEATHER_CALL),
            (_SEARCH_ANSWER,),
            True,
            1,
            id="client_answer_replaced_when_modify_params_answers_the_other_call",
        ),
        pytest.param(
            (_SEARCH_CALL,), (_SYSTEM_NOTE,), True, 0, id="placeholder_replaced_when_a_later_system_message_is_sent"
        ),
        pytest.param((_SEARCH_CALL,), (_SYSTEM_NOTE,), False, 0, id="trailing_call_rebuilt_before_a_system_message"),
    ],
)
@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-sonnet-4-6"])
def test_cache_control_hook_counts_a_server_tool_call_mark_only_when_anthropic_receives_it(
    monkeypatch: pytest.MonkeyPatch,
    tool_calls: tuple[dict[str, object], ...],
    follow_ups: tuple[AllMessageValues, ...],
    modify_params: bool,
    expected_breakpoints: int,
    model: str,
):
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    messages: Final = [
        cast(AllMessageValues, {"role": "user", "content": "Weather in Paris?"}),
        _replayed_search_call(*tool_calls),
        *follow_ups,
    ]

    census: Final = AnthropicCacheControlHook.count_request_cache_breakpoints(messages)

    assert (census, _wire_cache_marks(messages, model)) == (expected_breakpoints, expected_breakpoints)


@pytest.mark.parametrize(
    "after_the_call",
    [(_SEARCH_ANSWER, _SYSTEM_NOTE), (_SYSTEM_NOTE, _SEARCH_ANSWER)],
    ids=["system_message_after_the_answer", "system_message_before_the_answer"],
)
@pytest.mark.parametrize("modify_params", [False, True])
@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-sonnet-4-6"])
def test_cache_control_hook_never_counts_fewer_marks_than_anthropic_receives_after_a_system_message(
    monkeypatch: pytest.MonkeyPatch, modify_params: bool, model: str, after_the_call: tuple[dict[str, object], ...]
):
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    messages: Final = [
        cast(AllMessageValues, {"role": "system", "content": "You are a weather assistant."}),
        cast(AllMessageValues, {"role": "user", "content": "Weather in Paris?"}),
        _replayed_search_call(_SEARCH_CALL),
        *(cast(AllMessageValues, message) for message in after_the_call),
    ]

    census: Final = AnthropicCacheControlHook.count_request_cache_breakpoints(messages)

    assert census >= _wire_cache_marks(messages, model)


@pytest.mark.parametrize(
    ("hook_model", "wire_model"),
    [
        ("anthropic/claude-opus-5-5", "claude-opus-5-5"),
        ("anthropic/claude-sonnet-4-6", "claude-sonnet-4-6"),
        pytest.param("invoke/us.anthropic.claude-opus-5-5", "claude-opus-5-5", id="provider-left-out-of-the-params"),
        pytest.param("anthropic/my-claude-alias", "my-claude-alias", id="model-the-cost-map-does-not-know"),
        pytest.param(
            "anthropic/my-unreadable-claude-alias",
            "my-unreadable-claude-alias",
            id="cost-map-entry-the-lookup-cannot-read",
        ),
    ],
)
def test_cache_control_hook_fills_the_mark_budget_when_the_client_answers_one_of_two_marked_search_calls(
    monkeypatch: pytest.MonkeyPatch, hook_model: str, wire_model: str
):
    monkeypatch.setattr(litellm, "modify_params", True)
    monkeypatch.setitem(litellm.model_cost, "my-unreadable-claude-alias", [])
    marked_text: Final = {"type": "text", "text": "Context: a trip.", "cache_control": {"type": "ephemeral"}}
    two_kept_searches: Final = {
        "role": "assistant",
        "content": None,
        "tool_calls": [_SEARCH_CALL, {**_SEARCH_CALL, "id": "srvtoolu_02Search"}],
        "provider_specific_fields": {
            "tool_results": [
                {
                    "type": "tool_search_tool_result",
                    "tool_use_id": tool_use_id,
                    "content": {"type": "tool_search_tool_search_result", "tool_references": []},
                }
                for tool_use_id in ("srvtoolu_01Search", "srvtoolu_02Search")
            ]
        },
    }
    messages: Final = [
        {"role": "system", "content": "You are a weather assistant."},
        {"role": "user", "content": [marked_text, {**marked_text, "text": "Find a weather tool."}]},
        two_kept_searches,
        _SEARCH_ANSWER,
        _SYSTEM_NOTE,
    ]

    _, processed, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
        model=hook_model,
        messages=cast(list[AllMessageValues], messages),
        non_default_params={
            "cache_control_injection_points": [
                {"location": "message", "role": "system"},
                {"location": "message", "index": -1},
            ]
        },
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    assert _wire_cache_marks(processed, wire_model) == 4


def _marks_in(value: object) -> int:
    if isinstance(value, Mapping):
        mapping: Final = cast(Mapping[str, object], value)
        own_mark: Final = int("cache_control" in mapping or "cachePoint" in mapping)
        return own_mark + sum(_marks_in(item) for item in mapping.values())
    if isinstance(value, list):
        return sum(_marks_in(item) for item in cast(list[object], value))
    return 0


def _marks_the_route_sends(model: str, custom_llm_provider: str | None, messages: list[AllMessageValues]) -> int:
    served_model, provider, _, _ = (
        (model, custom_llm_provider, None, None) if custom_llm_provider else litellm.get_llm_provider(model=model)
    )
    route_config: Final = ProviderConfigManager.get_provider_chat_config(
        model=served_model, provider=LlmProviders(provider)
    )
    assert route_config is not None
    weather_tool: Final = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
    return _marks_in(
        route_config.transform_request(
            model=served_model,
            messages=copy.deepcopy(messages),
            optional_params={"max_tokens": 64, "tools": [weather_tool]},
            litellm_params={},
            headers={},
        )
    )


_SECOND_SEARCH_CALL: Final = {**_SEARCH_CALL, "id": "srvtoolu_02Search"}


_CLIENT_MARKED_CONVERSATION: Final = (
    {
        "role": "system",
        "content": [{"type": "text", "text": "Handbook", "prompt_cache_breakpoint": {"mode": "explicit"}}],
    },
    {"role": "user", "content": [{"type": "text", "text": "First", "prompt_cache_breakpoint": {"mode": "explicit"}}]},
    {"role": "assistant", "content": "First answer"},
    {"role": "user", "content": "Second"},
)


def _hook_result(
    model: str, points: tuple[Mapping[str, object], ...] = ({"location": "message", "index": -1},), **params: object
) -> tuple[list[AllMessageValues], Mapping[str, object]]:
    _, processed, returned_params = AnthropicCacheControlHook().get_chat_completion_prompt(
        model=model,
        messages=cast(list[AllMessageValues], copy.deepcopy(list(_CLIENT_MARKED_CONVERSATION))),
        non_default_params={"cache_control_injection_points": list(points), **params},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )
    return processed, returned_params


def _hook_output(
    model: str, points: tuple[Mapping[str, object], ...] = ({"location": "message", "index": -1},), **params: object
) -> list[AllMessageValues]:
    return _hook_result(model, points, **params)[0]


def test_cache_control_injection_points_replace_client_prompt_cache_breakpoints_on_claude():
    request: Final = AnthropicConfig().transform_request(
        model="claude-sonnet-5-5",
        messages=_hook_output("anthropic/claude-sonnet-5-5"),
        optional_params={"max_tokens": 64},
        litellm_params={},
        headers={},
    )

    assert _marks_in(request["system"]) == 0
    assert [_marks_in(message) for message in request["messages"]] == [0, 0, 1]
    assert "prompt_cache_breakpoint" not in json.dumps(request)


@pytest.mark.parametrize(
    "sibling_model_infos",
    [
        pytest.param((), id="one-deployment"),
        pytest.param(
            ({"supports_bedrock_converse_cache_point": True, "base_model": "anthropic.claude-unmapped-v1:0"},),
            id="beside-a-deployment-of-the-same-profile-with-a-base-model",
        ),
    ],
)
@pytest.mark.parametrize("route", ["bedrock", "bedrock/converse"])
def test_cache_control_injection_points_replace_client_prompt_cache_breakpoints_on_a_flagged_bedrock_profile(
    local_model_cost_map, sibling_model_infos: tuple[Mapping[str, object], ...], route: str
):
    from litellm import Router

    model: Final = f"{route}/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/claude-flagged"
    Router(
        model_list=[
            {
                "model_name": f"claude-profile-{position}",
                "litellm_params": {"model": model, "aws_region_name": "us-east-1"},
                "model_info": model_info,
            }
            for position, model_info in enumerate(
                ({"supports_bedrock_converse_cache_point": True}, *sibling_model_infos)
            )
        ]
    )
    processed, params = _hook_result(model)

    assert "prompt_cache_breakpoint" not in json.dumps(processed)
    assert "prompt_cache_options" not in params
    assert [_marks_in(message) for message in processed] == [0, 0, 0, 1]


def test_tool_config_injection_point_leaves_client_prompt_cache_breakpoints_on_claude():
    processed: Final = _hook_output("anthropic/claude-sonnet-5-5", points=({"location": "tool_config"},))

    assert [message["content"] for message in processed[:2]] == [
        message["content"] for message in _CLIENT_MARKED_CONVERSATION[:2]
    ]


@pytest.mark.parametrize(
    ("model", "params"),
    [
        pytest.param("openai/gpt-5.6", {"api_base": "https://gateway.example.com/v1"}, id="reads-them"),
        pytest.param("openai/gpt-4o", {}, id="openai-model-that-predates-them"),
        pytest.param("hosted_vllm/qwen3", {"api_base": "http://vllm.example.com/v1"}, id="self-hosted"),
        pytest.param(
            "azure_ai/qa-unflagged-gpt", {"api_base": "https://qa.services.ai.azure.com/models"}, id="foundry"
        ),
    ],
)
def test_cache_control_injection_points_keep_client_prompt_cache_breakpoints_on_a_route_that_does_not_translate_them(
    model: str, params: Mapping[str, object]
):
    processed: Final = _hook_output(model, **params)

    assert [message["content"] for message in processed[:2]] == [
        message["content"] for message in _CLIENT_MARKED_CONVERSATION[:2]
    ]


@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        ("anthropic/claude-sonnet-4-6", None),
        ("bedrock/invoke/us.anthropic.claude-opus-5-5", None),
        ("vertex_ai/claude-opus-5-5@default", None),
        ("databricks/databricks-claude-sonnet-4-6", None),
        pytest.param("databricks-claude-sonnet-4-6", "databricks", id="provider-passed-beside-a-bare-model"),
        ("openrouter/anthropic/claude-sonnet-4.6", None),
        ("bedrock/converse/us.anthropic.claude-sonnet-4-6", None),
        pytest.param("claude-sonnet-4.6", "github_copilot", id="copilot-with-no-stored-login"),
    ],
)
@pytest.mark.parametrize(
    ("tool_calls", "follow_ups"),
    [
        pytest.param(
            (_SEARCH_CALL, _SECOND_SEARCH_CALL),
            (_SEARCH_ANSWER, {**_SEARCH_ANSWER, "tool_call_id": "srvtoolu_02Search"}, _SYSTEM_NOTE),
            id="both-search-calls-answered-before-a-system-message",
        ),
        pytest.param(
            (_SEARCH_CALL, _WEATHER_CALL), (_SEARCH_ANSWER,), id="function-call-left-for-modify-params-to-answer"
        ),
    ],
)
def test_cache_control_hook_fills_the_mark_budget_every_claude_route_sends_after_marked_search_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    model: str,
    custom_llm_provider: str | None,
    tool_calls: tuple[dict[str, object], ...],
    follow_ups: tuple[dict[str, object], ...],
):
    monkeypatch.setattr(litellm, "modify_params", True)
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_COPILOT_DEVICE_CODE_URL", "http://127.0.0.1:9/login/device/code")
    marked_text: Final = {"type": "text", "text": "Context: a trip.", "cache_control": {"type": "ephemeral"}}
    kept_searches: Final = {
        "role": "assistant",
        "content": None,
        "tool_calls": list(tool_calls),
        "provider_specific_fields": {
            "tool_results": [
                {
                    "type": "tool_search_tool_result",
                    "tool_use_id": tool_call["id"],
                    "content": {"type": "tool_search_tool_search_result", "tool_references": []},
                }
                for tool_call in tool_calls
                if str(tool_call["id"]).startswith("srvtoolu_")
            ]
        },
    }
    messages: Final = cast(
        list[AllMessageValues],
        [
            {"role": "system", "content": "You are a weather assistant."},
            {"role": "user", "content": [marked_text, {**marked_text, "text": "Find a weather tool."}]},
            kept_searches,
            *follow_ups,
        ],
    )
    params: Final[dict[str, object]] = {
        "cache_control_injection_points": [
            {"location": "message", "role": "system"},
            {"location": "message", "index": -1},
        ]
    }
    AnthropicCacheControlHook.maybe_seed_default_injection_points(params, messages, model, custom_llm_provider)

    _, processed, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
        model=model,
        messages=messages,
        non_default_params=params,
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    assert _marks_the_route_sends(model, custom_llm_provider, processed) == 4


@pytest.mark.parametrize("tool_call_type", ["function", "custom", None])
@pytest.mark.parametrize(
    "mark",
    [{"type": "ephemeral"}, {}, "ephemeral", "", 7, ["ephemeral"], "x" * 5000, None],
    ids=["dict", "empty_dict", "string", "empty_string", "int", "list", "5kb_string", "none"],
)
def test_tool_call_census_matches_the_breakpoints_providers_send(mark: object, tool_call_type: str | None):
    tool_call: Final[dict[str, object]] = {
        "id": "call_0",
        "function": {"name": "lookup", "arguments": "{}"},
        "cache_control": mark,
        **({"type": tool_call_type} if tool_call_type is not None else {}),
    }
    message: Final = cast(AllMessageValues, {"role": "assistant", "content": None, "tool_calls": [tool_call]})
    bedrock_cache_points: Final = sum(
        1
        for block in _convert_to_bedrock_tool_call_invoke(
            [tool_call], model="anthropic.claude-sonnet-4-5-20250929-v1:0"
        )
        if "cachePoint" in block
    )
    anthropic_marks: Final = sum(
        1 for block in convert_to_anthropic_tool_invoke([tool_call]) if block.get("cache_control") is not None
    )

    census: Final = AnthropicCacheControlHook.count_request_cache_breakpoints([message])

    assert census == bedrock_cache_points
    assert census >= anthropic_marks
    assert census == (0 if mark is None else 1)


def test_cache_control_hook_caps_customer_tool_call_marks_before_injection():
    hook = AnthropicCacheControlHook()
    messages: Final[list[AllMessageValues]] = [
        {"role": "system", "content": "Follow the tool instructions."},
        {
            "role": "user",
            "content": [{"type": "text", "text": "Look up three values.", "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "assistant", "content": None, "tool_calls": _marked_function_tool_calls()},
        {"role": "tool", "tool_call_id": "call_0", "content": "first"},
        {"role": "tool", "tool_call_id": "call_1", "content": "second"},
        {"role": "tool", "tool_call_id": "call_2", "content": "third"},
        {"role": "user", "content": "Summarize the values."},
    ]

    _, processed, _ = hook.get_chat_completion_prompt(
        model="bedrock/us.anthropic.claude-opus-4-6-v1:0",
        messages=messages,
        non_default_params={"cache_control_injection_points": _build_injection_points()},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    forwarded_mark_count: Final = _count_cache_control(processed) + sum(
        _count_tool_call_cache_controls(message) for message in processed
    )
    assert forwarded_mark_count <= 4
    assert AnthropicCacheControlHook.count_request_cache_breakpoints(processed) == forwarded_mark_count


def test_cache_control_hook_counts_pydantic_message_tool_call_marks():
    tool_call: Final = ChatCompletionMessageToolCall(
        id="call_1",
        type="function",
        function={"name": "lookup", "arguments": "{}"},
        cache_control={"type": "ephemeral"},
    )
    message: Final = Message(role="assistant", content=None, tool_calls=[tool_call])

    assert AnthropicCacheControlHook.count_request_cache_breakpoints(cast(list[AllMessageValues], [message])) == 1


def test_cache_control_injection_preserves_pydantic_tool_call_marks():
    tool_call: Final = ChatCompletionMessageToolCall(
        id="call_lookup",
        type="function",
        function={"name": "lookup", "arguments": "{}"},
        cache_control={"type": "ephemeral"},
    )
    assistant: Final = Message(role="assistant", content=None, tool_calls=[tool_call])
    messages: Final = [
        {"role": "user", "content": "Look up a value."},
        assistant,
        {"role": "tool", "tool_call_id": tool_call.id, "content": "42"},
    ]

    _, processed, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
        model="anthropic/claude-sonnet-5-5",
        messages=cast(list[AllMessageValues], messages),
        non_default_params={"cache_control_injection_points": [{"location": "message", "role": "user"}]},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    assert _count_cache_control(processed) == 1
    assert _count_tool_call_cache_controls(processed[1]) == 1
    assert AnthropicCacheControlHook.count_request_cache_breakpoints(processed) == 2


def test_injection_skips_assistant_whose_tool_call_carries_a_longer_ttl_mark():
    hook: Final = AnthropicCacheControlHook()
    tool_call_ttl: Final = {"type": "ephemeral", "ttl": "1h"}
    messages: Final[list[AllMessageValues]] = [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": "Let me look that up.",
            "tool_calls": [
                {
                    "id": "toolu_01A",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    "cache_control": tool_call_ttl,
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_01A", "content": "18C and sunny"},
    ]

    _, processed, _ = hook.get_chat_completion_prompt(
        model="anthropic/claude-haiku-4-5",
        messages=messages,
        non_default_params={"cache_control_injection_points": [{"location": "message", "role": "assistant"}]},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    assistant_message: Final = processed[1]
    assistant_tool_calls: Final = assistant_message.get("tool_calls")
    assert assistant_message.get("cache_control") is None
    assert assistant_message.get("content") == "Let me look that up."
    assert isinstance(assistant_tool_calls, list)
    assert assistant_tool_calls[0].get("cache_control") == tool_call_ttl
    assert AnthropicCacheControlHook.count_request_cache_breakpoints(processed) == 1


def test_cache_control_hook_caps_at_four_blocks_with_client_cache_control():
    """Regression for LIT-3667 / Anthropic 'A maximum of 4 blocks ... Found 5'.

    A Hermes-style request already carries 4 client cache_control breakpoints on
    its system messages. With both auto-inject points configured the hook must
    NOT add a 5th breakpoint, and must NOT overwrite the client's existing
    breakpoints (TTL must be preserved).
    """
    hook = AnthropicCacheControlHook()

    messages: list[AllMessageValues] = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": f"System block {i}",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
        }
        for i in range(4)
    ]
    messages.append({"role": "user", "content": "hello"})

    _, processed, _ = hook.get_chat_completion_prompt(
        model="bedrock/us.anthropic.claude-opus-4-6-v1:0",
        messages=messages,
        non_default_params={"cache_control_injection_points": _build_injection_points()},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    assert _count_cache_control(processed) == 4, "Hook must cap cache_control at Anthropic's limit of 4 blocks"

    # Client TTL on system blocks must be preserved (not overwritten by config).
    for i in range(4):
        assert processed[i]["content"][-1]["cache_control"] == {
            "type": "ephemeral",
            "ttl": "1h",
        }

    # The last (user) message must not receive a 5th breakpoint.
    user_message = processed[-1]
    assert user_message.get("cache_control") is None
    user_content = user_message.get("content")
    if isinstance(user_content, list):
        assert all(block.get("cache_control") is None for block in user_content if isinstance(block, dict))


def test_cache_control_hook_caps_at_four_blocks_without_client_cache_control():
    """Four plain system messages + role:system + index:-1 must stay at 4 blocks.

    role:system fills all four slots, so the index:-1 point is skipped.
    """
    hook = AnthropicCacheControlHook()

    messages: list[AllMessageValues] = [{"role": "system", "content": f"System {i}"} for i in range(4)]
    messages.append({"role": "user", "content": "hello"})

    _, processed, _ = hook.get_chat_completion_prompt(
        model="bedrock/us.anthropic.claude-opus-4-6-v1:0",
        messages=messages,
        non_default_params={"cache_control_injection_points": _build_injection_points()},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    assert _count_cache_control(processed) == 4
    # All four system messages cached; user message skipped (limit reached).
    assert all(processed[i].get("cache_control") is not None for i in range(4))
    assert processed[-1].get("cache_control") is None


def test_cache_control_hook_does_not_overwrite_existing_cache_control():
    """If a targeted message already has client cache_control, do not inject."""
    hook = AnthropicCacheControlHook()

    messages: list[AllMessageValues] = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Cached by client",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
        },
        {"role": "user", "content": "hello"},
    ]

    _, processed, _ = hook.get_chat_completion_prompt(
        model="bedrock/us.anthropic.claude-opus-4-6-v1:0",
        messages=messages,
        # Target the already-cached system message with a different TTL.
        non_default_params={
            "cache_control_injection_points": [
                {
                    "location": "message",
                    "index": 0,
                    "control": {"type": "ephemeral", "ttl": "5m"},
                }
            ]
        },
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    # Client's 1h TTL must be preserved, not replaced by the config's 5m.
    assert processed[0]["content"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }
    assert _count_cache_control(processed) == 1


@pytest.mark.parametrize(
    "content, marked_parts",
    [
        ([{"type": "text", "text": "Checking."}, {"type": "redacted_thinking", "data": "abc"}], [0]),
        ([{"type": "redacted_thinking", "data": "abc"}], []),
        ([{"type": "thinking", "thinking": "hm", "signature": "s"}], []),
        ([{"type": "text", "text": "Checking."}, "not a content block"], [0]),
    ],
    ids=[
        "text-before-trailing-redacted-thinking",
        "redacted-thinking-only",
        "signed-thinking-only",
        "text-before-a-string",
    ],
)
def test_assistant_injection_never_marks_a_thinking_part(content: list[dict[str, str] | str], marked_parts: list[int]):
    """Claude 400s a cache_control on a thinking or redacted_thinking block, and Bedrock Converse 400s a cache
    point after reasoning, so the breakpoint goes on the last part that can carry one."""
    messages: Final[list[AllMessageValues]] = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": copy.deepcopy(content)},
        {"role": "user", "content": "again"},
    ]

    _, processed, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
        model="anthropic/claude-sonnet-4-6",
        messages=messages,
        non_default_params={"cache_control_injection_points": [{"location": "message", "role": "assistant"}]},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    assert [index for index, part in enumerate(processed[1]["content"]) if "cache_control" in part] == marked_parts


@pytest.mark.asyncio
async def test_cache_control_hook_bedrock_payload_caps_cachepoints_at_four(monkeypatch: pytest.MonkeyPatch):
    """End-to-end: outgoing Bedrock payload must not exceed 4 cachePoint blocks.

    Reproduces the customer report where 4 client cache_control system blocks
    plus auto-inject produced 5 cachePoint blocks and Bedrock returned 400.
    """
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-east-1",
        },
    ):
        monkeypatch.setattr(litellm, "callbacks", [AnthropicCacheControlHook()])

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {"message": {"role": "assistant", "content": "ok"}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 100, "outputTokens": 4, "totalTokens": 104},
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            messages = [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": f"System block {i}",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        }
                    ],
                }
                for i in range(4)
            ]
            messages.append({"role": "user", "content": "hello"})

            await litellm.acompletion(
                model="bedrock/us.anthropic.claude-opus-4-6-v1:0",
                messages=messages,
                max_tokens=32,
                cache_control_injection_points=_build_injection_points(),
                client=client,
            )

            request_body = json.loads(mock_post.call_args.kwargs["data"])

            cache_points = sum(
                1 for block in request_body.get("system", []) if isinstance(block, dict) and "cachePoint" in block
            )
            for msg in request_body.get("messages", []):
                content = msg.get("content", [])
                if isinstance(content, list):
                    cache_points += sum(1 for block in content if isinstance(block, dict) and "cachePoint" in block)

            assert cache_points <= 4, (
                f"Bedrock payload exceeded Anthropic's 4 cache_control block limit: "
                f"found {cache_points} cachePoint blocks"
            )


def test_cache_control_hook_reserves_slot_for_tool_config_point():
    """A tool_config injection point consumes one of the 4 slots downstream.

    With role:system targeting 4 system messages plus a tool_config point, the
    hook must inject at most 3 message-level blocks so the tool_config cachePoint
    appended by the Bedrock transform keeps the total at 4, not 5.
    """
    hook = AnthropicCacheControlHook()

    messages: list[AllMessageValues] = [{"role": "system", "content": f"System {i}"} for i in range(4)]
    messages.append({"role": "user", "content": "hello"})

    _, processed, non_default_params = hook.get_chat_completion_prompt(
        model="bedrock/us.anthropic.claude-opus-4-6-v1:0",
        messages=messages,
        non_default_params={
            "cache_control_injection_points": [
                {
                    "location": "message",
                    "role": "system",
                    "control": {"type": "ephemeral", "ttl": "1h"},
                },
                {"location": "tool_config"},
            ]
        },
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    assert _count_cache_control(processed) == 3
    assert non_default_params["cache_control_injection_points"] == [{"location": "tool_config"}]


@pytest.mark.asyncio
async def test_cache_control_hook_bedrock_payload_caps_with_tool_config_point(monkeypatch: pytest.MonkeyPatch):
    """End-to-end: message + tool_config injection must not exceed 4 cachePoints."""
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-east-1",
        },
    ):
        monkeypatch.setattr(litellm, "callbacks", [AnthropicCacheControlHook()])

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {"message": {"role": "assistant", "content": "ok"}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 100, "outputTokens": 4, "totalTokens": 104},
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            messages = [{"role": "system", "content": f"System block {i}"} for i in range(4)]
            messages.append({"role": "user", "content": "What is the weather?"})

            await litellm.acompletion(
                model="bedrock/us.anthropic.claude-opus-4-6-v1:0",
                messages=messages,
                max_tokens=32,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather for a location",
                            "parameters": {
                                "type": "object",
                                "properties": {"location": {"type": "string"}},
                                "required": ["location"],
                            },
                        },
                    }
                ],
                cache_control_injection_points=[
                    {
                        "location": "message",
                        "role": "system",
                        "control": {"type": "ephemeral", "ttl": "1h"},
                    },
                    {"location": "tool_config"},
                ],
                client=client,
            )

            request_body = _ConverseBody.model_validate_json(mock_post.call_args.kwargs["data"])
            cache_points = _count_converse_cache_points(request_body)

            assert cache_points <= 4, (
                f"Bedrock payload exceeded Anthropic's 4 cache_control block limit "
                f"when mixing message and tool_config injection: found {cache_points}"
            )


class _ConverseMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    content: tuple[dict[str, object], ...] = ()


class _ConverseToolConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    tools: tuple[dict[str, object], ...] = ()


class _ConverseBody(BaseModel):
    model_config = ConfigDict(frozen=True)

    system: tuple[dict[str, object], ...] = ()
    messages: tuple[_ConverseMessage, ...] = ()
    toolConfig: _ConverseToolConfig = _ConverseToolConfig()


def _count_converse_cache_points(request_body: _ConverseBody) -> int:
    blocks: Final = (
        *request_body.system,
        *(block for message in request_body.messages for block in message.content),
        *request_body.toolConfig.tools,
    )
    return sum(1 for block in blocks if "cachePoint" in block)


@pytest.mark.asyncio
async def test_cache_control_hook_bedrock_tool_config_point_stands_down_when_client_marks_fill_the_cap(
    monkeypatch: pytest.MonkeyPatch,
):
    with patch.dict(
        os.environ,
        {
            "AWS_ACCESS_KEY_ID": "fake_access_key_id",
            "AWS_SECRET_ACCESS_KEY": "fake_secret_access_key",
            "AWS_REGION_NAME": "us-east-1",
        },
    ):
        monkeypatch.setattr(litellm, "callbacks", [AnthropicCacheControlHook()])

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "output": {"message": {"role": "assistant", "content": "ok"}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 100, "outputTokens": 4, "totalTokens": 104},
        }
        mock_response.status_code = 200

        client = AsyncHTTPHandler()
        with patch.object(client, "post", return_value=mock_response) as mock_post:
            marked = {"type": "ephemeral"}
            messages = [
                {"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": marked}]},
                *(
                    {"role": "user", "content": [{"type": "text", "text": f"turn {i}", "cache_control": marked}]}
                    for i in range(3)
                ),
                {"role": "user", "content": "What is the weather?"},
            ]

            await litellm.acompletion(
                model="bedrock/us.anthropic.claude-opus-4-6-v1:0",
                messages=messages,
                max_tokens=32,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather for a location",
                            "parameters": {
                                "type": "object",
                                "properties": {"location": {"type": "string"}},
                                "required": ["location"],
                            },
                        },
                    }
                ],
                cache_control_injection_points=[{"location": "tool_config"}],
                client=client,
            )

            request_body = _ConverseBody.model_validate_json(mock_post.call_args.kwargs["data"])

            assert _count_converse_cache_points(request_body) == 4
            assert not any("cachePoint" in tool for tool in request_body.toolConfig.tools)


class TestApplyToAnthropicMessagesRequest:
    """Tests for apply_to_anthropic_messages_request (v1/messages cache control)."""

    def test_system_string_injection(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
        system = "You are helpful"
        injection_points = [{"location": "message", "role": "system"}]

        result_msgs, result_sys, remaining = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=system,
            injection_points=injection_points,
        )

        assert result_sys == [{"type": "text", "text": "You are helpful", "cache_control": {"type": "ephemeral"}}]
        assert result_msgs == messages
        assert remaining == []

    def test_system_list_injection(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
        system = [
            {"type": "text", "text": "Part 1"},
            {"type": "text", "text": "Part 2"},
        ]
        injection_points = [{"location": "message", "role": "system"}]

        _, result_sys, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=system,
            injection_points=injection_points,
        )

        assert result_sys[0] == {"type": "text", "text": "Part 1"}
        assert result_sys[1] == {"type": "text", "text": "Part 2", "cache_control": {"type": "ephemeral"}}

    def test_user_message_injection_by_role(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "First"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Response"}]},
            {"role": "user", "content": [{"type": "text", "text": "Second"}]},
        ]
        injection_points = [{"location": "message", "role": "user"}]

        result_msgs, _, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=None,
            injection_points=injection_points,
        )

        assert result_msgs[0]["content"][-1].get("cache_control") == {"type": "ephemeral"}
        assert result_msgs[2]["content"][-1].get("cache_control") == {"type": "ephemeral"}
        assert result_msgs[1]["content"][-1].get("cache_control") is None

    def test_message_injection_by_index(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "First"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Response"}]},
            {"role": "user", "content": [{"type": "text", "text": "Second"}]},
        ]
        injection_points = [{"location": "message", "index": -1}]

        result_msgs, _, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=None,
            injection_points=injection_points,
        )

        assert result_msgs[2]["content"][-1].get("cache_control") == {"type": "ephemeral"}
        assert result_msgs[0]["content"][-1].get("cache_control") is None
        assert result_msgs[1]["content"][-1].get("cache_control") is None

    def test_mixed_system_and_message_injection(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
            {"role": "user", "content": [{"type": "text", "text": "Question"}]},
        ]
        system = "System prompt"
        injection_points = [
            {"location": "message", "role": "system"},
            {"location": "message", "index": -1},
        ]

        result_msgs, result_sys, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=system,
            injection_points=injection_points,
        )

        assert result_sys[0]["cache_control"] == {"type": "ephemeral"}
        assert result_msgs[2]["content"][-1].get("cache_control") == {"type": "ephemeral"}

    def test_respects_max_4_blocks(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": f"Msg {i}"}]} for i in range(6)]
        system = "System"
        injection_points = [
            {"location": "message", "role": "system"},
            {"location": "message", "role": "user"},
        ]

        result_msgs, result_sys, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=system,
            injection_points=injection_points,
        )

        sys_blocks = sum(1 for b in (result_sys or []) if isinstance(b, dict) and b.get("cache_control") is not None)
        total_blocks = sys_blocks + sum(AnthropicCacheControlHook._count_cache_control_blocks(m) for m in result_msgs)
        assert total_blocks <= 4

    def test_tool_config_points_forwarded_as_remaining(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
        injection_points = [
            {"location": "message", "role": "user"},
            {"location": "tool_config"},
        ]

        _, _, remaining = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=None,
            injection_points=injection_points,
        )

        assert remaining == [{"location": "tool_config"}]

    def test_no_injection_points_returns_unchanged(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
        system = "System"

        result_msgs, result_sys, remaining = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=system,
            injection_points=[],
        )

        assert result_msgs == messages
        assert result_sys == system
        assert remaining == []

    def test_does_not_mutate_input(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
        system = [{"type": "text", "text": "System"}]
        injection_points = [{"location": "message", "role": "system"}]

        original_system = copy.deepcopy(system)
        original_messages = copy.deepcopy(messages)

        AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=system,
            injection_points=injection_points,
        )

        assert messages == original_messages
        assert system == original_system

    def test_system_none_with_system_point_skipped(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
        injection_points = [{"location": "message", "role": "system"}]

        result_msgs, result_sys, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=None,
            injection_points=injection_points,
        )

        assert result_sys is None

    def test_existing_cache_control_counted_toward_limit(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "A", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [{"type": "text", "text": "B", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": [{"type": "text", "text": "C", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": [{"type": "text", "text": "D"}]},
            {"role": "user", "content": [{"type": "text", "text": "E"}]},
        ]
        system = "System"
        injection_points = [
            {"location": "message", "role": "system"},
            {"location": "message", "index": 3},
            {"location": "message", "index": 4},
        ]

        result_msgs, result_sys, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system=system,
            injection_points=injection_points,
        )

        sys_blocks = sum(1 for b in (result_sys or []) if isinstance(b, dict) and b.get("cache_control") is not None)
        total_blocks = sys_blocks + sum(AnthropicCacheControlHook._count_cache_control_blocks(m) for m in result_msgs)
        assert total_blocks <= 4


class TestEnableAnthropicPromptCaching:
    """Auto-injected default breakpoints via litellm.enable_anthropic_prompt_caching."""

    MESSAGES: list[AllMessageValues] = [
        {"role": "system", "content": "a long system prompt"},
        {"role": "user", "content": "first turn"},
        {"role": "assistant", "content": "a reply"},
        {"role": "user", "content": "latest turn"},
    ]

    def _points(self, model="claude-sonnet-4-5", provider="anthropic", messages=None, system=None, tools=None):
        return AnthropicCacheControlHook.get_default_injection_points(
            messages=copy.deepcopy(self.MESSAGES) if messages is None else messages,
            system=system,
            model=model,
            custom_llm_provider=provider,
            tools=tools,
        )

    def test_disabled_by_default(self):
        assert litellm.enable_anthropic_prompt_caching is False
        assert self._points() == []

    def test_injects_system_and_trailing_turn(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        assert self._points() == [
            {"location": "message", "role": "system", "index": None, "control": {"type": "ephemeral"}},
            {"location": "message", "role": None, "index": -1, "control": {"type": "ephemeral"}},
        ]

    def test_bedrock_claude_is_injected(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        points = self._points(model="us.anthropic.claude-sonnet-4-5-20250929-v1:0", provider="bedrock")
        assert [p["index"] for p in points] == [None, -1]

    @pytest.mark.parametrize("model, provider", [("gpt-4o", "openai")])
    def test_non_anthropic_providers_never_injected(self, monkeypatch, model, provider):
        """These report supports_prompt_caching=True but never consume cache_control markers."""
        from litellm.utils import supports_prompt_caching

        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        assert supports_prompt_caching(model=model, custom_llm_provider=provider) is True
        assert self._points(model=model, provider=provider) == []

    @pytest.mark.parametrize("family", ["haiku-4-5", "sonnet-5", "opus-5", "fable-5", "fable-5-1"])
    @pytest.mark.parametrize(
        "provider, template",
        [("anthropic", "{}"), ("vertex_ai", "{}"), ("azure_ai", "{}"), ("bedrock", "us.anthropic.{}-v1:0")],
    )
    @pytest.mark.parametrize("infer_provider", [False, True])
    @pytest.mark.parametrize("supported", [False, True])
    def test_claude_transport_defaults(
        self, monkeypatch, local_model_cost_map, family, provider, template, infer_provider, supported
    ):
        from litellm.utils import supports_prompt_caching

        model = template.format(f"claude-{family}")
        qualified = f"{provider}/{model}"
        entry = {"litellm_provider": provider, "mode": "chat", "supports_prompt_caching": supported}
        monkeypatch.setitem(litellm.model_cost, model, entry)
        monkeypatch.setitem(litellm.model_cost, qualified, entry)
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", False)
        target = qualified if infer_provider else model
        resolved_provider = None if infer_provider else provider
        assert supports_prompt_caching(model=target, custom_llm_provider=resolved_provider) is supported
        points = AnthropicCacheControlHook.get_default_injection_points(
            messages=copy.deepcopy(self.MESSAGES),
            system=None,
            model=target,
            custom_llm_provider=resolved_provider,
            enable_prompt_caching=True,
        )
        assert [point["index"] for point in points] == ([None, -1] if supported else [])
        affinity_messages = AnthropicCacheControlHook.messages_with_default_injections(
            copy.deepcopy(self.MESSAGES),
            models=[qualified],
            enable_prompt_caching=True,
        )
        assert sum(AnthropicCacheControlHook._count_cache_control_blocks(m) for m in affinity_messages) == (
            2 if supported else 0
        )

    @pytest.mark.parametrize(
        "provider, model",
        [
            ("bedrock", "us.openai.gpt-6-astra"),
            ("bedrock", "amazon.nova-pro-v1:0"),
            ("bedrock", "us.xai.grok-4.6"),
            ("bedrock", "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/opaque"),
            ("vertex_ai", "gemini-3.8-flash"),
            ("azure_ai", "gpt-6-astra"),
            ("anthropic", "unknown-model"),
        ],
    )
    def test_non_claude_caching_capability_does_not_enable_defaults(
        self, monkeypatch, local_model_cost_map, provider, model
    ):
        from litellm.utils import supports_prompt_caching

        qualified = f"{provider}/{model}"
        entry = {"litellm_provider": provider, "mode": "chat", "supports_prompt_caching": True}
        monkeypatch.setitem(litellm.model_cost, model, entry)
        monkeypatch.setitem(litellm.model_cost, qualified, entry)
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        assert supports_prompt_caching(model=model, custom_llm_provider=provider)
        assert self._points(model=model, provider=provider) == []
        assert self._points(model=qualified, provider=None) == []
        assert AnthropicCacheControlHook.messages_with_default_injections(self.MESSAGES, [qualified]) == self.MESSAGES

    @pytest.mark.parametrize(
        ("model_info", "expected_indexes"),
        [
            pytest.param({"base_model": "anthropic.claude-qa-cached"}, [None, -1], id="claude-base-model-that-caches"),
            pytest.param(
                {"base_model": "anthropic.claude-qa-uncached", "supports_prompt_caching": True},
                [None, -1],
                id="claude-base-model-declared-caching",
            ),
            pytest.param({"base_model": "anthropic.claude-qa-uncached"}, [], id="claude-base-model-without-caching"),
            pytest.param(
                {"base_model": "anthropic.claude-qa-cached", "supports_prompt_caching": False},
                [],
                id="claude-base-model-declared-not-caching",
            ),
            pytest.param({"base_model": "amazon.nova-qa-cached"}, [], id="non-claude-base-model"),
            pytest.param({"supports_prompt_caching": True}, [], id="no-base-model"),
        ],
    )
    @pytest.mark.parametrize("infer_provider", [False, True])
    def test_bedrock_application_inference_profile_is_identified_by_its_base_model(
        self, monkeypatch, local_model_cost_map, model_info, expected_indexes, infer_provider
    ):
        for name, cached in (
            ("anthropic.claude-qa-cached", True),
            ("anthropic.claude-qa-uncached", False),
            ("amazon.nova-qa-cached", True),
        ):
            monkeypatch.setitem(
                litellm.model_cost,
                name,
                {"litellm_provider": "bedrock", "mode": "chat", "supports_prompt_caching": cached},
            )
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        profile = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/opaque"

        points = AnthropicCacheControlHook.get_default_injection_points(
            messages=copy.deepcopy(self.MESSAGES),
            system=None,
            model=f"bedrock/{profile}" if infer_provider else profile,
            custom_llm_provider=None if infer_provider else "bedrock",
            model_info=model_info,
        )

        assert [point["index"] for point in points] == expected_indexes, points

    @pytest.mark.parametrize("provider", ["anthropic", "vertex_ai", "azure_ai"])
    def test_base_model_does_not_turn_on_auto_caching_outside_bedrock(self, monkeypatch, local_model_cost_map, provider):
        monkeypatch.setitem(
            litellm.model_cost,
            "claude-qa-cached",
            {"litellm_provider": provider, "mode": "chat", "supports_prompt_caching": True},
        )
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)

        points = AnthropicCacheControlHook.get_default_injection_points(
            messages=copy.deepcopy(self.MESSAGES),
            system=None,
            model="opaque-deployment",
            custom_llm_provider=provider,
            model_info={"base_model": "claude-qa-cached"},
        )

        assert points == []

    @pytest.mark.parametrize("provider", ["vertex_ai", "azure_ai"])
    @pytest.mark.parametrize("client_control", ["none", "message", "system", "tool", "function", "top_level"])
    @pytest.mark.parametrize("envelope", ["request", "extra_body"])
    @pytest.mark.parametrize("configured", [False, True])
    def test_new_transports_preserve_client_controls(
        self, monkeypatch, local_model_cost_map, provider, client_control, envelope, configured
    ):
        from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import VertexAIAnthropicConfig

        model = "claude-sonnet-5"
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        monkeypatch.setitem(
            litellm.model_cost,
            f"{provider}/{model}",
            {
                **litellm.model_cost[f"{provider}/{model}"],
                "supports_prompt_caching": True,
            },
        )
        control = {"type": "ephemeral"}
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "question",
                        **({"cache_control": control} if client_control == "message" else {}),
                    }
                ],
            }
        ]
        system = [
            {
                "type": "text",
                "text": "stable context",
                **({"cache_control": control} if client_control == "system" else {}),
            }
        ]
        tools = [
            {
                "name": "lookup",
                "description": "Lookup",
                "input_schema": {"type": "object", "properties": {}},
                **({"cache_control": control} if client_control == "tool" else {}),
            }
        ]
        if client_control == "function":
            tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}, "cache_control": control}}]
        kwargs = {
            "metadata": {},
            "model_info": {"id": "selected-deployment"},
            **({"cache_control": control} if client_control == "top_level" else {}),
        }
        if envelope == "extra_body":
            kwargs["extra_body"] = {"messages": messages, "system": system, "tools": tools}
            if "cache_control" in kwargs:
                kwargs["extra_body"]["cache_control"] = kwargs.pop("cache_control")
            messages, system, tools = [{"role": "user", "content": "question"}], "stable context", []
        if configured:
            kwargs["cache_control_injection_points"] = [
                {"location": "message", "role": "system", "index": None, "control": control},
                {"location": "message", "role": None, "index": -1, "control": control},
            ]
        seeded = copy.deepcopy(kwargs)
        original = copy.deepcopy((messages, system, tools))
        result_messages, result_system = AnthropicCacheControlHook.maybe_inject_cache_control(
            messages,
            system,
            kwargs,
            model,
            provider,
            tools=tools,
        )
        if client_control != "none" and not configured:
            assert (result_messages, result_system, tools) == original
            assert kwargs["metadata"] == {}
        else:
            assert kwargs["metadata"]["litellm_gateway_injected_cache"] == "selected-deployment"
            assert sum(AnthropicCacheControlHook._count_cache_control_blocks(m) for m in result_messages) == 1
            assert result_system[0]["cache_control"] == control
            assert result_messages[-1]["content"][-1]["cache_control"] == control
            assert tools == original[2]
            assert (result_messages == original[0]) == (envelope == "request" and client_control == "message")
            assert (result_system == original[1]) == (envelope == "request" and client_control == "system")
            if provider == "vertex_ai":
                wire = VertexAIAnthropicConfig().transform_request(
                    model=model,
                    messages=[{"role": "system", "content": result_system}, *result_messages],
                    optional_params={"max_tokens": 8},
                    litellm_params={},
                    headers={},
                )
                assert wire["system"][0]["cache_control"] == control
                assert wire["messages"][-1]["content"][-1]["cache_control"] == control
        affinity = AnthropicCacheControlHook.messages_with_default_injections(
            [{"role": "system", "content": original[1]}, *original[0]],
            [f"{provider}/{model}"],
            tools=tools,
            request_kwargs=seeded,
        )
        if client_control != "none":
            assert affinity == [{"role": "system", "content": original[1]}, *original[0]]
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            seeded,
            [{"role": "system", "content": original[1]}, *original[0]],
            model,
            provider,
            tools=tools,
        )
        assert bool(seeded.get("cache_control_injection_points")) == (client_control == "none" or configured)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize(
        "model, target, client_control, expected",
        [
            ("vertex_ai/claude-sonnet-5", "bedrock/amazon.nova-pro-v1:0", False, 0),
            ("azure_ai/gpt-6-astra", "azure_ai/claude-sonnet-5", False, 2),
            ("azure_ai/claude-sonnet-5", None, False, 2),
            ("azure_ai/claude-sonnet-5", None, True, 1),
            ("azure_ai/model_router/claude-replacement", None, False, 2),
        ],
    )
    async def test_public_completion_cache_ownership(
        self, monkeypatch, local_model_cost_map, asynchronous, model, target, client_control, expected
    ):
        import httpx

        from litellm.llms.custom_httpx.http_handler import HTTPHandler

        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        monkeypatch.setattr(litellm, "model_alias_map", {model: target} if target else {})
        for qualified in (model, target):
            if qualified:
                provider = qualified.split("/")[0]
                entry = {"litellm_provider": provider, "mode": "chat", "supports_prompt_caching": True}
                monkeypatch.setitem(litellm.model_cost, qualified, entry)
                monkeypatch.setitem(litellm.model_cost, qualified.split("/", 1)[-1], entry)
        sent = []

        def respond(request):
            sent.append(json.loads(request.content))
            return httpx.Response(
                200,
                request=request,
                json={
                    "id": "msg-test",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                    "stopReason": "end_turn",
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 1,
                        "inputTokens": 10,
                        "outputTokens": 1,
                        "totalTokens": 11,
                    },
                },
            )

        control = {"type": "ephemeral", "ttl": "1h"}
        messages = [{"role": "system", "content": "stable context"}, {"role": "user", "content": "question"}]
        metadata = {}
        kwargs = {
            "model": model,
            "messages": copy.deepcopy(messages),
            "max_tokens": 32,
            "num_retries": 0,
            "litellm_metadata": metadata,
            "api_base": "https://rig.services.ai.azure.com/anthropic",
            "api_key": "synthetic-test-key",
            "aws_access_key_id": "synthetic",
            "aws_secret_access_key": "synthetic",
            "aws_region_name": "us-east-1",
            **({"extra_body": {"cache_control": control}} if client_control else {}),
        }
        if asynchronous:
            handler = AsyncHTTPHandler()
            await handler.client.aclose()
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                handler.client = client
                response = await litellm.acompletion(**kwargs, client=handler)
        else:
            with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                response = litellm.completion(**kwargs, client=HTTPHandler(client=client))
        assert response.choices[0].message.content == "ok"
        assert len(sent) == 1
        assert ("litellm_gateway_injected_cache" in metadata) == (expected == 2)
        serialized = json.dumps(sent[0])
        assert serialized.count('"cache_control"') + serialized.count('"cachePoint"') == expected
        if client_control:
            assert sent[0]["cache_control"] == control
        affinity = AnthropicCacheControlHook.messages_with_default_injections(messages, [model], request_kwargs=kwargs)
        assert AnthropicCacheControlHook.count_request_cache_breakpoints(affinity) == (2 if expected == 2 else 0)

    def test_databricks_claude_not_injected_despite_caching_support(self, monkeypatch, local_model_cost_map):
        from litellm.utils import supports_prompt_caching

        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        model = "databricks/databricks-claude-sonnet-4-5"
        assert supports_prompt_caching(model=model, custom_llm_provider="databricks") is True
        assert self._points(model=model, provider="databricks") == []

    def test_model_without_caching_support_not_injected(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        assert self._points(model="anthropic.claude-3-5-sonnet-20240620-v1:0", provider="bedrock") == []

    @pytest.mark.parametrize("model", ["us.xai.grok-4.6", "global.xai.grok-4.6"])
    def test_bedrock_grok_not_injected(self, monkeypatch, local_model_cost_map, model):
        """Bedrock supports only implicit prompt caching for Grok: explicit cachePoint
        breakpoints make it reject the whole request ("You invoked an unsupported model
        or your request did not allow prompt caching"), so supports_prompt_caching stays
        false, while implicit cache hits still bill at the cache-read rate."""
        from litellm.utils import supports_prompt_caching

        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        assert supports_prompt_caching(model=model, custom_llm_provider="bedrock") is False
        assert self._points(model=model, provider="bedrock") == []
        entry = litellm.model_cost[model]
        assert 0 < entry["cache_read_input_token_cost"] < entry["input_cost_per_token"]

    def test_stands_down_when_client_sent_cache_control(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "latest turn"},
        ]
        assert self._points(messages=messages) == []

    def test_stands_down_when_system_block_has_cache_control(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        system = [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}]
        assert self._points(messages=[{"role": "user", "content": "hi"}], system=system) == []

    @staticmethod
    def _tools(count: int, cached: bool) -> list[dict]:
        tool: dict = {"type": "function", "function": {"name": "t", "description": "d", "parameters": {}}}
        if cached:
            tool["cache_control"] = {"type": "ephemeral"}
        return [{**tool, "function": {**tool["function"], "name": f"t{i}"}} for i in range(count)]

    def test_stands_down_when_only_tools_carry_cache_control(self, monkeypatch):
        """Caching just the tool definitions is a normal client pattern, and those
        breakpoints count toward the provider's four-block limit. Three of them plus
        our two would be five, which Anthropic rejects outright."""
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        assert self._points(tools=self._tools(3, cached=True)) == []

    def test_injects_when_tools_carry_no_cache_control(self, monkeypatch):
        """Tools alone must not suppress injection; only client-marked ones do."""
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        assert [p["index"] for p in self._points(tools=self._tools(3, cached=False))] == [None, -1]

    @pytest.mark.parametrize("tools", [None, []])
    def test_absent_tools_do_not_suppress_injection(self, monkeypatch, tools):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        assert [p["index"] for p in self._points(tools=tools)] == [None, -1]

    def test_stands_down_when_tool_function_carries_cache_control(self, monkeypatch):
        """OpenAI-shaped tools nest cache_control under ``function``; the Anthropic
        chat transform honors that location, so the stand-down must see it too."""
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        tools = [
            {"type": "function", "function": {"name": "t", "parameters": {}, "cache_control": {"type": "ephemeral"}}}
        ]
        assert self._points(tools=tools) == []

    def test_seed_stands_down_when_only_tools_carry_cache_control(self, monkeypatch):
        """Same guard on the /chat/completions seeding path."""
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        params: dict = {}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(self.MESSAGES),
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
            tools=self._tools(3, cached=True),
        )
        assert "cache_control_injection_points" not in params

    def test_v1_messages_stands_down_when_only_tools_carry_cache_control(self, monkeypatch):
        """Same guard on the /v1/messages path, where tools reach the hook directly."""
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        result_msgs, result_sys = AnthropicCacheControlHook.maybe_inject_cache_control(
            copy.deepcopy(messages),
            "sys",
            {},
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
            tools=self._tools(3, cached=True),
        )
        assert result_sys == "sys"
        assert result_msgs == messages

    @pytest.mark.parametrize(
        "tool_call_controls",
        [
            pytest.param(({"type": "ephemeral"},) * 3, id="three_5m_marks_would_exceed_the_cap"),
            pytest.param(({"type": "ephemeral", "ttl": "1h"},), id="1h_mark_would_follow_a_5m_default"),
        ],
    )
    def test_seed_stands_down_when_only_assistant_tool_calls_carry_cache_control(self, tool_call_controls):
        tool_calls: Final = [
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
                "cache_control": control,
            }
            for index, control in enumerate(tool_call_controls)
        ]
        messages: Final = [
            {"role": "system", "content": "a long system prompt"},
            {"role": "user", "content": "weather in three cities"},
            {"role": "assistant", "content": "Checking.", "tool_calls": tool_calls},
            *({"role": "tool", "tool_call_id": call["id"], "content": "sunny"} for call in tool_calls),
            {"role": "user", "content": "summarize"},
        ]
        params: Final[dict] = {}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=cast(list[AllMessageValues], messages),
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
            enable_prompt_caching=True,
        )
        assert "cache_control_injection_points" not in params

    def test_default_ttl_is_anthropics_five_minute_cache(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        assert all(p["control"] == {"type": "ephemeral"} for p in self._points())

    @pytest.mark.parametrize("ttl", ["5m", "1h"])
    def test_ttl_override_applied(self, monkeypatch, ttl):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        monkeypatch.setattr(litellm, "anthropic_prompt_caching_ttl", ttl)
        assert all(p["control"] == {"type": "ephemeral", "ttl": ttl} for p in self._points())

    def test_seed_does_not_override_configured_points(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        configured = [{"location": "message", "role": "user", "index": 0}]
        params = {"cache_control_injection_points": configured}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(self.MESSAGES),
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )
        assert params["cache_control_injection_points"] is configured

    def test_seed_adds_defaults_when_enabled(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        params: dict = {}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(self.MESSAGES),
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )
        assert [p["index"] for p in params["cache_control_injection_points"]] == [None, -1]

    def test_seed_is_noop_when_disabled(self):
        params: dict = {}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(self.MESSAGES),
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )
        assert params == {}

    def test_v1_messages_applies_defaults_end_to_end(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "first"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "reply"}]},
            {"role": "user", "content": [{"type": "text", "text": "latest"}]},
        ]
        result_msgs, result_sys = AnthropicCacheControlHook.maybe_inject_cache_control(
            messages,
            "a system prompt",
            {},
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )

        assert result_sys == [{"type": "text", "text": "a system prompt", "cache_control": {"type": "ephemeral"}}]
        assert result_msgs[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in result_msgs[0]["content"][-1]

    def test_messages_with_default_injections_leaves_the_caller_list_untouched(self, monkeypatch):
        """
        Routing calls this on the live request's own message list to derive the affinity key, before
        the request is sent. Marking in place would leak litellm's breakpoints into the caller's
        messages, where the real injection pass later reads them back as client-supplied ones.
        """
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        messages = copy.deepcopy(self.MESSAGES)
        before = copy.deepcopy(messages)

        injected = AnthropicCacheControlHook.messages_with_default_injections(
            messages=messages, models=("claude-sonnet-4-5",)
        )

        assert injected != messages
        assert messages == before


class TestClaudeCodeOneShotAutoCaching:
    BILLING_TEXT = "x-anthropic-billing-header: cc_version=2.1.263; cc_entrypoint=cli; cc_is_subagent=true;"
    BILLING_SYSTEM = [{"type": "text", "text": BILLING_TEXT}]
    MESSAGES = [{"role": "user", "content": [{"type": "text", "text": "unique fetched document"}]}]

    @staticmethod
    def _kwargs(configured=None):
        kwargs = {
            "litellm_metadata": {},
            "proxy_server_request": {
                "headers": {
                    "user-agent": "claude-cli/2.1.263 (external, cli)",
                    "x-app": "cli-bg",
                }
            },
        }
        if configured is not None:
            kwargs["cache_control_injection_points"] = configured
        return kwargs

    @pytest.mark.parametrize(
        "system",
        [
            BILLING_TEXT,
            BILLING_SYSTEM,
            [*BILLING_SYSTEM, {"type": "text", "text": "  "}],
            [
                *BILLING_SYSTEM,
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.263; cc_entrypoint=cli;"},
            ],
        ],
        ids=["string", "text_block", "whitespace_block", "multiple_billing_blocks"],
    )
    @pytest.mark.parametrize("tools", [None, []], ids=["absent_tools", "empty_tools"])
    def test_skips_defaults_and_attribution_for_one_shot_subagent(self, monkeypatch, system, tools):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        messages = copy.deepcopy(self.MESSAGES)
        kwargs = self._kwargs()

        result_messages, result_system = AnthropicCacheControlHook.maybe_inject_cache_control(
            messages,
            copy.deepcopy(system),
            kwargs,
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
            tools=tools,
        )

        assert result_messages == self.MESSAGES
        assert result_system == system
        assert "litellm_gateway_injected_cache" not in kwargs["litellm_metadata"]

    def test_user_agent_header_lookup_is_case_insensitive(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        kwargs = self._kwargs()
        user_agent = kwargs["proxy_server_request"]["headers"].pop("user-agent")
        kwargs["proxy_server_request"]["headers"]["User-Agent"] = user_agent

        result_messages, result_system = AnthropicCacheControlHook.maybe_inject_cache_control(
            copy.deepcopy(self.MESSAGES),
            copy.deepcopy(self.BILLING_SYSTEM),
            kwargs,
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )

        assert result_messages == self.MESSAGES
        assert result_system == self.BILLING_SYSTEM

    def test_router_affinity_skips_string_billing_system(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        messages = copy.deepcopy(self.MESSAGES)
        kwargs = self._kwargs()
        kwargs["system"] = self.BILLING_TEXT

        result = AnthropicCacheControlHook.messages_with_default_injections(
            messages=messages,
            models=("claude-sonnet-4-5",),
            request_kwargs=kwargs,
        )

        assert result == messages

    @pytest.mark.parametrize(
        "headers,system",
        [
            ("not-a-mapping", BILLING_SYSTEM),
            (
                {"user-agent": "claude-cli/2.1.263 (external, cli)"},
                [{"type": "text", "text": "x-anthropic-billing-header: malformed"}],
            ),
            ({"user-agent": "claude-cli/2.1.263 (external, cli)"}, None),
            ({"user-agent": "claude-cli/2.1.263 (external, cli)"}, ["not-a-mapping"]),
            (
                {"user-agent": "claude-cli/2.1.263 (external, cli)"},
                [{"type": "image", "text": BILLING_TEXT}],
            ),
        ],
        ids=["malformed_headers", "malformed_billing", "missing_system", "malformed_block", "non_text_block"],
    )
    def test_malformed_untrusted_context_keeps_defaults(self, monkeypatch, headers, system):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)

        points = AnthropicCacheControlHook.get_default_injection_points(
            messages=copy.deepcopy(self.MESSAGES),
            system=copy.deepcopy(system),
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
            request_kwargs={"proxy_server_request": {"headers": headers}},
        )

        assert len(points) == 2

    def test_message_without_role_keeps_defaults(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)

        points = AnthropicCacheControlHook.get_default_injection_points(
            messages=[{"content": "missing role"}],
            system=copy.deepcopy(self.BILLING_SYSTEM),
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
            request_kwargs=self._kwargs(),
        )

        assert len(points) == 2

    @pytest.mark.parametrize(
        "messages,system,tools",
        [
            (
                MESSAGES,
                BILLING_SYSTEM,
                [{"name": "WebFetch", "description": "fetch", "input_schema": {"type": "object"}}],
            ),
            (MESSAGES, [*BILLING_SYSTEM, {"type": "text", "text": "Explore the repository"}], None),
            (
                [
                    {"role": "user", "content": "first turn"},
                    {"role": "assistant", "content": "reply"},
                    *MESSAGES,
                ],
                BILLING_SYSTEM,
                None,
            ),
        ],
        ids=["tools", "real_system", "history"],
    )
    def test_keeps_defaults_for_reusable_subagents(self, monkeypatch, messages, system, tools):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        kwargs = self._kwargs()

        result_messages, result_system = AnthropicCacheControlHook.maybe_inject_cache_control(
            copy.deepcopy(messages),
            copy.deepcopy(system),
            kwargs,
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
            tools=copy.deepcopy(tools),
        )

        assert AnthropicCacheControlHook.count_request_cache_breakpoints(result_messages, result_system) == 2
        assert kwargs["litellm_metadata"]["litellm_gateway_injected_cache"] == ""

    @pytest.mark.parametrize(
        "user_agent,system",
        [
            ("anthropic-sdk-python/0.75.0", BILLING_SYSTEM),
            (
                "claude-cli/2.1.263 (external, cli)",
                [
                    {
                        "type": "text",
                        "text": f"{BILLING_TEXT}\nadditional system instructions",
                    }
                ],
            ),
            (
                "claude-cli/2.1.263 (external, cli)",
                [
                    {
                        "type": "text",
                        "text": "x-anthropic-billing-header: cc_version=2.1.263; cc_is_subagent=false;",
                    }
                ],
            ),
        ],
        ids=["different_client", "appended_instructions", "not_a_subagent"],
    )
    def test_ambiguous_or_unmatched_signals_fail_open(self, monkeypatch, user_agent, system):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        kwargs = self._kwargs()
        kwargs["proxy_server_request"]["headers"]["user-agent"] = user_agent

        result_messages, result_system = AnthropicCacheControlHook.maybe_inject_cache_control(
            copy.deepcopy(self.MESSAGES),
            copy.deepcopy(system),
            kwargs,
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )

        assert AnthropicCacheControlHook.count_request_cache_breakpoints(result_messages, result_system) == 2

    def test_explicit_injection_points_remain_authoritative(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        kwargs = self._kwargs([{"location": "message", "role": "user"}])

        result_messages, _ = AnthropicCacheControlHook.maybe_inject_cache_control(
            copy.deepcopy(self.MESSAGES),
            copy.deepcopy(self.BILLING_SYSTEM),
            kwargs,
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )

        assert result_messages[0]["content"][-1]["cache_control"] == {"type": "ephemeral"}


class TestPerKeyEnablePromptCaching:
    """Per-request enable_prompt_caching override (stamped from key metadata) with the global flag off."""

    MESSAGES: list[AllMessageValues] = [
        {"role": "system", "content": "a long system prompt"},
        {"role": "user", "content": "latest turn"},
    ]

    def _points(self, enable_prompt_caching, model="claude-sonnet-4-5", provider="anthropic", messages=None):
        return AnthropicCacheControlHook.get_default_injection_points(
            messages=copy.deepcopy(self.MESSAGES) if messages is None else messages,
            system=None,
            model=model,
            custom_llm_provider=provider,
            enable_prompt_caching=enable_prompt_caching,
        )

    def test_true_injects_with_global_flag_off(self):
        assert litellm.enable_anthropic_prompt_caching is False
        assert self._points(True) == [
            {"location": "message", "role": "system", "index": None, "control": {"type": "ephemeral"}},
            {"location": "message", "role": None, "index": -1, "control": {"type": "ephemeral"}},
        ]

    @pytest.mark.parametrize("enable_prompt_caching", [False, None])
    def test_false_and_none_fall_back_to_global_flag(self, enable_prompt_caching):
        assert self._points(enable_prompt_caching) == []

    def test_false_does_not_suppress_global_flag(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        assert [p["index"] for p in self._points(False)] == [None, -1]

    def test_provider_gate_still_applies(self):
        assert self._points(True, model="gpt-4o", provider="openai") == []

    def test_unsupported_model_gate_still_applies(self):
        assert self._points(True, model="anthropic.claude-3-5-sonnet-20240620-v1:0", provider="bedrock") == []

    def test_client_markers_still_win(self):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "latest turn"},
        ]
        assert self._points(True, messages=messages) == []

    def test_seed_injects_with_global_flag_off(self):
        params: dict = {}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(self.MESSAGES),
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
            enable_prompt_caching=True,
        )
        assert [p["index"] for p in params["cache_control_injection_points"]] == [None, -1]

    def test_v1_messages_injects_and_pops_flag_from_kwargs(self):
        kwargs: dict = {"enable_prompt_caching": True}
        result_msgs, result_sys = AnthropicCacheControlHook.maybe_inject_cache_control(
            [{"role": "user", "content": [{"type": "text", "text": "latest"}]}],
            "a system prompt",
            kwargs,
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )
        assert result_sys == [{"type": "text", "text": "a system prompt", "cache_control": {"type": "ephemeral"}}]
        assert result_msgs[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
        assert "enable_prompt_caching" not in kwargs

    def test_v1_messages_pops_flag_even_when_noop(self):
        kwargs: dict = {"enable_prompt_caching": True}
        AnthropicCacheControlHook.maybe_inject_cache_control(
            [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            None,
            kwargs,
            model="gpt-4o",
            custom_llm_provider="openai",
        )
        assert "enable_prompt_caching" not in kwargs

    def test_v1_messages_is_noop_when_disabled(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        result_msgs, result_sys = AnthropicCacheControlHook.maybe_inject_cache_control(
            messages,
            "sys",
            {},
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )

        assert result_sys == "sys"
        assert result_msgs == messages


class TestConfiguredInjectionPointsSurviveClientMarks:
    CONFIGURED = [{"location": "message", "role": "system"}]
    TAIL_POINT = [{"location": "message", "index": -1}]
    TOOL_CONFIG_POINT = [{"location": "tool_config"}]
    EPHEMERAL = {"type": "ephemeral"}

    CLEAN_MESSAGES: list[AllMessageValues] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]

    MARKED_MESSAGES: list[AllMessageValues] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]},
    ]

    V1_MESSAGES = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]

    MARKED_TOOL_TOP_LEVEL = {
        "type": "function",
        "function": {"name": "t", "parameters": {}},
        "cache_control": {"type": "ephemeral"},
    }
    MARKED_TOOL_NESTED = {
        "type": "function",
        "function": {"name": "t", "parameters": {}, "cache_control": {"type": "ephemeral"}},
    }
    UNMARKED_TOOL = {"type": "function", "function": {"name": "t", "parameters": {}}}
    MARKED_V1_TOOL = {"name": "t", "input_schema": {}, "cache_control": {"type": "ephemeral"}}
    UNMARKED_V1_TOOL = {"name": "t", "input_schema": {}}
    MARKED_SYSTEM = [{"type": "text", "text": "sys", "cache_control": EPHEMERAL}]
    MARKED_TOOL_SEARCH_REGEX = {
        "type": "tool_search_tool_regex_20251119",
        "name": "tool_search",
        "cache_control": {"type": "ephemeral"},
    }
    MARKED_TOOL_SEARCH_BM25 = {
        "type": "tool_search_tool_bm25_20251119",
        "name": "tool_search",
        "cache_control": {"type": "ephemeral"},
    }

    @staticmethod
    def _marked_user_turns(count: int) -> list[AllMessageValues]:
        return [
            {"role": "user", "content": [{"type": "text", "text": f"turn {i}", "cache_control": {"type": "ephemeral"}}]}
            for i in range(count)
        ]

    def _seed(self, params, messages, tools=None):
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=messages,
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
            tools=tools,
        )

    def _chat(self, params: dict[str, object], messages: list[AllMessageValues]) -> list[AllMessageValues]:
        _, processed, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
            model="claude-sonnet-4-5",
            messages=messages,
            non_default_params=params,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        return processed

    def _inject(self, messages, kwargs, system="sys", tools=None):
        return AnthropicCacheControlHook.maybe_inject_cache_control(
            messages,
            system,
            kwargs,
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
            tools=tools,
        )

    def test_chat_tail_point_applies_when_client_marked_the_system_block(self):
        messages: list[AllMessageValues] = [
            {"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "history"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "question"},
        ]
        params = {"cache_control_injection_points": copy.deepcopy(self.TAIL_POINT)}
        self._seed(params, messages)
        processed = self._chat(params, messages)
        assert processed[0] == messages[0]
        assert processed[-1] == {"role": "user", "content": "question", "cache_control": self.EPHEMERAL}
        assert _count_cache_control(processed) == 2

    def test_chat_configured_points_apply_when_messages_carry_cache_control(self):
        params = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED)}
        self._seed(params, copy.deepcopy(self.MARKED_MESSAGES))
        processed = self._chat(params, copy.deepcopy(self.MARKED_MESSAGES))
        assert processed[0] == {"role": "system", "content": "sys", "cache_control": self.EPHEMERAL}
        assert processed[1] == self.MARKED_MESSAGES[1]

    @pytest.mark.parametrize(
        "tool", [MARKED_TOOL_TOP_LEVEL, MARKED_TOOL_NESTED], ids=["top_level", "nested_in_function"]
    )
    def test_chat_configured_points_apply_when_tools_carry_cache_control(self, tool):
        params = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED)}
        self._seed(params, copy.deepcopy(self.CLEAN_MESSAGES), tools=[tool])
        processed = self._chat(params, copy.deepcopy(self.CLEAN_MESSAGES))
        assert processed[0] == {"role": "system", "content": "sys", "cache_control": self.EPHEMERAL}

    @pytest.mark.parametrize(
        "tool,injected",
        [(MARKED_TOOL_TOP_LEVEL, 0), (MARKED_TOOL_NESTED, 0), (UNMARKED_TOOL, 1)],
        ids=["marked_top_level", "marked_nested_in_function", "unmarked"],
    )
    def test_chat_cap_counts_client_marked_tools(self, tool, injected):
        messages = [{"role": "system", "content": "sys"}, *self._marked_user_turns(3)]
        params = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED)}
        self._seed(params, copy.deepcopy(messages), tools=[tool])
        processed = self._chat(params, copy.deepcopy(messages))
        assert _count_cache_control(processed) == 3 + injected

    @pytest.mark.parametrize("tool", [MARKED_TOOL_SEARCH_REGEX, MARKED_TOOL_SEARCH_BM25], ids=["regex", "bm25"])
    def test_chat_cap_ignores_marked_tool_search_tools(self, tool):
        messages = [{"role": "system", "content": "sys"}, *self._marked_user_turns(3)]
        params = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED)}
        self._seed(params, copy.deepcopy(messages), tools=[tool])
        processed = self._chat(params, copy.deepcopy(messages))
        assert _count_cache_control(processed) == 4

    @pytest.mark.parametrize("marked_turns,forwarded", [(3, ["tool_config"]), (4, [])], ids=["slot_left", "cap_full"])
    def test_chat_forwards_tool_config_point_only_while_a_slot_is_left(self, marked_turns, forwarded):
        messages = [{"role": "system", "content": "sys"}, *self._marked_user_turns(marked_turns)]
        params = {"cache_control_injection_points": copy.deepcopy(self.TOOL_CONFIG_POINT)}
        self._seed(params, copy.deepcopy(messages), tools=[self.UNMARKED_TOOL])
        self._chat(params, copy.deepcopy(messages))
        assert [p["location"] for p in params.get("cache_control_injection_points", [])] == forwarded

    @pytest.mark.parametrize("marked_turns,forwarded", [(3, ["tool_config"]), (4, [])], ids=["slot_left", "cap_full"])
    def test_v1_messages_forwards_tool_config_point_only_while_a_slot_is_left(self, marked_turns, forwarded):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.TOOL_CONFIG_POINT)}
        self._inject(self._marked_user_turns(marked_turns), kwargs, tools=[self.UNMARKED_V1_TOOL])
        assert [p["location"] for p in kwargs.get("cache_control_injection_points", [])] == forwarded

    @pytest.mark.parametrize("marked_turns,injected", [(2, 1), (3, 0)])
    def test_chat_root_cache_control_reserves_a_slot(self, marked_turns, injected):
        messages = [{"role": "system", "content": "sys"}, *self._marked_user_turns(marked_turns)]
        root_cache_control = {"type": "ephemeral"}
        params = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED), "cache_control": root_cache_control}
        self._seed(params, copy.deepcopy(messages))
        processed = self._chat(params, copy.deepcopy(messages))
        assert _count_cache_control(processed) == marked_turns + injected
        assert params["cache_control"] is root_cache_control

    def test_configured_points_kept_when_request_is_unmarked(self):
        configured = copy.deepcopy(self.CONFIGURED)
        params = {"cache_control_injection_points": configured}
        self._seed(params, copy.deepcopy(self.CLEAN_MESSAGES))
        assert params["cache_control_injection_points"] is configured

    def test_chat_reentry_over_injected_messages_adds_no_duplicate_marks(self):
        points = [{"location": "message", "role": "system"}, {"location": "tool_config"}]
        first_params = {"cache_control_injection_points": copy.deepcopy(points)}
        self._seed(first_params, copy.deepcopy(self.MARKED_MESSAGES))
        first = self._chat(first_params, copy.deepcopy(self.MARKED_MESSAGES))
        assert _count_cache_control(first) == 2
        assert first_params["cache_control_injection_points"] == [{"location": "tool_config"}]

        second_params = {"cache_control_injection_points": copy.deepcopy(points)}
        self._seed(second_params, copy.deepcopy(first))
        second = self._chat(second_params, copy.deepcopy(first))
        assert second == first
        assert second_params["cache_control_injection_points"] == [{"location": "tool_config"}]

    def test_v1_messages_configured_point_applies_when_content_block_marked(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]}
        ]
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED)}
        result_msgs, result_sys = self._inject(copy.deepcopy(messages), kwargs)
        assert result_msgs == messages
        assert result_sys == [{"type": "text", "text": "sys", "cache_control": self.EPHEMERAL}]
        assert "cache_control_injection_points" not in kwargs

    def test_v1_messages_tail_point_applies_when_system_block_marked(self):
        system = [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}]
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.TAIL_POINT)}
        result_msgs, result_sys = self._inject(copy.deepcopy(self.V1_MESSAGES), kwargs, system=system)
        assert result_msgs == [
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": self.EPHEMERAL}]}
        ]
        assert result_sys == system

    def test_v1_messages_configured_point_applies_when_tools_marked(self):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED)}
        result_msgs, result_sys = self._inject(copy.deepcopy(self.V1_MESSAGES), kwargs, tools=[self.MARKED_V1_TOOL])
        assert result_msgs == self.V1_MESSAGES
        assert result_sys == [{"type": "text", "text": "sys", "cache_control": self.EPHEMERAL}]

    @pytest.mark.parametrize(
        "tool,expected_system",
        [
            (MARKED_V1_TOOL, "sys"),
            (MARKED_TOOL_SEARCH_REGEX, "sys"),
            (MARKED_TOOL_SEARCH_BM25, "sys"),
            (UNMARKED_V1_TOOL, [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]),
        ],
        ids=["marked", "marked_tool_search_regex", "marked_tool_search_bm25", "unmarked"],
    )
    def test_v1_messages_cap_counts_client_marked_tools(self, tool, expected_system):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED)}
        _, result_sys = self._inject(self._marked_user_turns(3), kwargs, tools=[tool])
        assert result_sys == expected_system

    def test_v1_messages_configured_points_apply_when_unmarked(self):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED)}
        _, result_sys = self._inject(copy.deepcopy(self.V1_MESSAGES), kwargs)
        assert result_sys == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]

    @pytest.mark.parametrize(
        "extra_body,injected",
        [
            ({"tools": [MARKED_TOOL_TOP_LEVEL]}, 0),
            ({"cache_control": {"type": "ephemeral"}}, 0),
            ({"tools": [UNMARKED_TOOL]}, 1),
        ],
        ids=["marked_tool", "root_cache_control", "unmarked_tool"],
    )
    def test_chat_cap_counts_client_marks_sent_through_extra_body(self, extra_body, injected):
        messages = [{"role": "system", "content": "sys"}, *self._marked_user_turns(3)]
        params = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED), "extra_body": extra_body}
        self._seed(params, copy.deepcopy(messages))
        processed = self._chat(params, copy.deepcopy(messages))
        assert _count_cache_control(processed) == 3 + injected

    @pytest.mark.parametrize(
        "extra_body,expected_system",
        [
            ({"cache_control": {"type": "ephemeral"}}, "sys"),
            ({"tools": [MARKED_V1_TOOL]}, "sys"),
            ({"tools": [UNMARKED_V1_TOOL]}, [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]),
        ],
        ids=["root_cache_control", "marked_tool", "unmarked_tool"],
    )
    def test_v1_messages_cap_counts_client_marks_sent_through_extra_body(self, extra_body, expected_system):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED), "extra_body": extra_body}
        _, result_sys = self._inject(self._marked_user_turns(3), kwargs)
        assert result_sys == expected_system

    @pytest.mark.parametrize(
        "params,tools,marked_turns,injected",
        [
            ({"extra_body": {"tools": [MARKED_TOOL_TOP_LEVEL]}}, [MARKED_TOOL_TOP_LEVEL], 2, 1),
            ({"extra_body": {"tools": [UNMARKED_TOOL]}}, [MARKED_TOOL_TOP_LEVEL], 3, 1),
            ({"extra_body": {"tools": [MARKED_TOOL_TOP_LEVEL]}}, [UNMARKED_TOOL], 3, 0),
            ({"extra_body": {"cache_control": EPHEMERAL}, "cache_control": EPHEMERAL}, None, 2, 1),
        ],
        ids=["same_marked_tool_both_ways", "extra_body_unmarks", "extra_body_marks", "root_cache_control_both_ways"],
    )
    def test_chat_cap_counts_extra_body_fields_in_place_of_the_direct_ones(self, params, tools, marked_turns, injected):
        messages = [{"role": "system", "content": "sys"}, *self._marked_user_turns(marked_turns)]
        params = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED), **copy.deepcopy(params)}
        self._seed(params, copy.deepcopy(messages), tools=tools)
        processed = self._chat(params, copy.deepcopy(messages))
        assert _count_cache_control(processed) == marked_turns + injected

    @pytest.mark.parametrize(
        "kwargs,tools,marked_turns,expected_system",
        [
            ({"extra_body": {"tools": [MARKED_V1_TOOL]}}, [MARKED_V1_TOOL], 2, MARKED_SYSTEM),
            ({"extra_body": {"tools": [UNMARKED_V1_TOOL]}}, [MARKED_V1_TOOL], 3, "sys"),
            ({"extra_body": {"tools": [MARKED_V1_TOOL]}}, [UNMARKED_V1_TOOL], 3, "sys"),
            ({"extra_body": {"cache_control": EPHEMERAL}, "cache_control": EPHEMERAL}, None, 2, MARKED_SYSTEM),
        ],
        ids=["same_marked_tool_both_ways", "extra_body_unmarks", "extra_body_marks", "root_cache_control_both_ways"],
    )
    def test_v1_messages_cap_reserves_for_the_larger_of_direct_and_extra_body_marks(
        self, kwargs, tools, marked_turns, expected_system
    ):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.CONFIGURED), **copy.deepcopy(kwargs)}
        _, result_sys = self._inject(self._marked_user_turns(marked_turns), kwargs, tools=tools)
        assert result_sys == expected_system

    def test_v1_messages_automatic_defaults_stand_down_for_root_cache_control(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        root_cache_control = {"type": "ephemeral"}
        kwargs = {"cache_control": root_cache_control, "litellm_metadata": {}}

        result_messages, result_system = self._inject(copy.deepcopy(self.V1_MESSAGES), kwargs)

        assert result_messages == self.V1_MESSAGES
        assert result_system == "sys"
        assert kwargs["cache_control"] is root_cache_control
        assert "litellm_gateway_injected_cache" not in kwargs["litellm_metadata"]

    @pytest.mark.parametrize(
        "tools,kwargs,injected",
        [
            ([MARKED_V1_TOOL], {"extra_body": {"tools": [UNMARKED_V1_TOOL]}}, False),
            (None, {"cache_control": EPHEMERAL, "extra_body": {"cache_control": None}}, False),
            ([UNMARKED_V1_TOOL], {"extra_body": {"tools": [UNMARKED_V1_TOOL]}}, True),
        ],
        ids=["extra_body_unmarks_direct_tool", "extra_body_nulls_root_cache_control", "no_client_mark_anywhere"],
    )
    def test_v1_messages_automatic_defaults_stand_down_for_a_direct_mark_extra_body_hides(
        self, monkeypatch, tools, kwargs, injected
    ):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        request_kwargs = {**copy.deepcopy(kwargs), "litellm_metadata": {}}

        result_messages, result_system = self._inject(
            copy.deepcopy(self.V1_MESSAGES), request_kwargs, tools=copy.deepcopy(tools)
        )

        assert AnthropicCacheControlHook.count_request_cache_breakpoints(result_messages, result_system) == (
            2 if injected else 0
        )
        assert ("litellm_gateway_injected_cache" in request_kwargs["litellm_metadata"]) is injected

    def test_chat_automatic_defaults_apply_when_extra_body_drops_the_only_client_mark(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        params = {"extra_body": {"tools": [self.UNMARKED_TOOL]}}

        self._seed(params, copy.deepcopy(self.CLEAN_MESSAGES), tools=[self.MARKED_TOOL_TOP_LEVEL])
        affinity = AnthropicCacheControlHook.messages_with_default_injections(
            copy.deepcopy(self.CLEAN_MESSAGES),
            ["claude-sonnet-4-5"],
            tools=[self.MARKED_TOOL_TOP_LEVEL],
            request_kwargs=params,
        )

        assert [p["index"] for p in params["cache_control_injection_points"]] == [None, -1]
        assert AnthropicCacheControlHook.count_request_cache_breakpoints(affinity) == 2

    @pytest.mark.parametrize(
        "marked_turns,expected_system",
        [(2, [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]), (3, "sys")],
    )
    def test_v1_messages_configured_points_apply_with_root_cache_control_reserving_a_slot(
        self, marked_turns, expected_system
    ):
        root_cache_control = {"type": "ephemeral"}
        kwargs = {
            "cache_control": root_cache_control,
            "cache_control_injection_points": copy.deepcopy(self.CONFIGURED),
        }
        _, result_system = self._inject(self._marked_user_turns(marked_turns), kwargs)
        assert result_system == expected_system
        assert kwargs["cache_control"] is root_cache_control

    def test_v1_messages_reentry_flow_preserves_tool_config_remainder(self):
        points = [{"location": "message", "role": "system"}, {"location": "tool_config"}]
        kwargs = {"cache_control_injection_points": copy.deepcopy(points)}
        msgs1, sys1 = self._inject(copy.deepcopy(self.V1_MESSAGES), kwargs)
        assert sys1[0]["cache_control"] == {"type": "ephemeral"}
        expected_remainder = [{"location": "tool_config"}]
        assert kwargs["cache_control_injection_points"] == expected_remainder

        msgs2, sys2 = self._inject(msgs1, kwargs, system=sys1)
        assert kwargs["cache_control_injection_points"] == expected_remainder
        assert msgs2 == msgs1
        assert sys2 == sys1


def _contains_key(value, key) -> bool:
    if isinstance(value, dict):
        return key in value or any(_contains_key(v, key) for v in value.values())
    if isinstance(value, list):
        return any(_contains_key(v, key) for v in value)
    return False


class TestOpenAIPromptCacheBreakpoint:
    """OpenAI GPT-5.6+ targets get content-block `prompt_cache_breakpoint` markers and a
    request-level `prompt_cache_options` instead of Anthropic `cache_control` (#37509)."""

    EXPLICIT = {"mode": "explicit"}
    SYSTEM_POINT = [{"location": "message", "role": "system"}]

    @staticmethod
    def _inject(messages, system, kwargs, model="openai/gpt-5.6", custom_llm_provider=None):
        return AnthropicCacheControlHook.maybe_inject_cache_control(
            copy.deepcopy(messages),
            copy.deepcopy(system),
            kwargs,
            model=model,
            custom_llm_provider=custom_llm_provider,
        )

    @staticmethod
    def _chat(messages, params, model="openai/gpt-5.6"):
        return AnthropicCacheControlHook().get_chat_completion_prompt(
            model=model,
            messages=copy.deepcopy(messages),
            non_default_params=params,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )

    @pytest.mark.parametrize(
        "model,expected",
        [
            ("gpt-5.6", True),
            ("openai/gpt-5.6", True),
            ("gpt-5.6-sol", True),
            ("gpt-5.6-luna", True),
            ("gpt-5.7", True),
            ("gpt-5.6o", True),
            ("gpt-5.10", True),
            ("gpt-5.06", True),
            ("gpt-6", True),
            ("GPT-5.6", True),
            ("gpt-5.5", False),
            ("gpt-5", False),
            ("gpt-5-chat-latest", False),
            ("gpt-4.1", False),
            ("gpt-5-6-sol", True),
            ("gpt-6-1", True),
            ("gpt-5-4-mini", False),
            ("gpt-5-32k", False),
            ("gpt-5-6b", False),
            ("gpt-5-06", False),
            ("gpt-5-2026-03-01", False),
            ("gpt-4-1106-preview", False),
            ("o3", False),
            ("claude-sonnet-4-5", False),
        ],
    )
    def test_model_support_truth_table(self, model, expected):
        assert supports_openai_prompt_cache_breakpoint(model) is expected

    @pytest.mark.parametrize(
        "model,provider,expected",
        [
            ("openai/gpt-5.6", None, True),
            ("gpt-5.6", None, True),
            ("gpt-5.6", "openai", True),
            ("gpt-5.6", "azure", False),
            ("azure/gpt-5.6", None, False),
            ("openai/gpt-4.1", None, False),
            ("anthropic/claude-sonnet-4-5", None, False),
            ("no-provider-can-route-this-model", None, False),
            (None, "openai", False),
        ],
    )
    def test_dialect_resolution(self, model, provider, expected):
        assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(model, provider) is expected

    def test_count_covers_both_marker_kinds(self):
        message = {
            "role": "user",
            "cache_control": {"type": "ephemeral"},
            "content": [
                {"type": "text", "text": "a", "prompt_cache_breakpoint": self.EXPLICIT},
                {"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "c"},
            ],
        }
        assert AnthropicCacheControlHook._count_cache_control_blocks(message) == 3

    def test_v1_messages_string_system_gets_block_breakpoint(self):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        messages, system = self._inject([{"role": "user", "content": "hi"}], "sys", kwargs)
        assert system == [{"type": "text", "text": "sys", "prompt_cache_breakpoint": self.EXPLICIT}]
        assert messages == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        assert kwargs == {"prompt_cache_options": {"mode": "implicit"}}
        assert not _contains_key(system, "cache_control")

    def test_v1_messages_list_system_marks_last_block_only(self):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        system = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
        _, result_system = self._inject([{"role": "user", "content": "hi"}], system, kwargs)
        assert result_system == [
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b", "prompt_cache_breakpoint": self.EXPLICIT},
        ]
        assert kwargs["prompt_cache_options"] == {"mode": "implicit"}

    def test_v1_messages_targets_by_role(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "reply"}]},
            {"role": "user", "content": "last"},
        ]
        kwargs = {"cache_control_injection_points": [{"location": "message", "role": "user"}]}
        result, _ = self._inject(messages, None, kwargs)
        assert result[0]["content"] == [
            {"type": "text", "text": "first"},
            {"type": "text", "text": "second", "prompt_cache_breakpoint": self.EXPLICIT},
        ]
        assert result[1] == messages[1]
        assert result[2]["content"] == [{"type": "text", "text": "last", "prompt_cache_breakpoint": self.EXPLICIT}]
        assert kwargs["prompt_cache_options"] == {"mode": "implicit"}

    def test_v1_messages_targets_by_index(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "first"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "reply"}]},
            {"role": "user", "content": [{"type": "text", "text": "last"}]},
        ]
        kwargs = {"cache_control_injection_points": [{"location": "message", "index": -1}]}
        result, _ = self._inject(messages, None, kwargs)
        assert result[:2] == messages[:2]
        assert result[2]["content"] == [{"type": "text", "text": "last", "prompt_cache_breakpoint": self.EXPLICIT}]

    def test_v1_messages_control_field_is_ignored(self):
        ttl_control = {"type": "ephemeral", "ttl": "1h"}
        kwargs = {
            "cache_control_injection_points": [
                {"location": "message", "role": "system", "control": ttl_control},
                {"location": "message", "index": -1, "control": ttl_control},
            ]
        }
        messages, system = self._inject([{"role": "user", "content": "hi"}], "sys", kwargs)
        assert system[0]["prompt_cache_breakpoint"] == self.EXPLICIT
        assert messages[0]["content"][-1]["prompt_cache_breakpoint"] == self.EXPLICIT
        assert not _contains_key(system, "cache_control")
        assert not _contains_key(messages, "cache_control")

    @pytest.mark.parametrize("mode", ["explicit", "implicit"])
    def test_v1_messages_keeps_caller_prompt_cache_options(self, mode):
        caller_options = {"mode": mode, "ttl": "30m"}
        kwargs = {
            "cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT),
            "prompt_cache_options": dict(caller_options),
        }
        _, system = self._inject([{"role": "user", "content": "hi"}], "sys", kwargs)
        assert system[0]["prompt_cache_breakpoint"] == self.EXPLICIT
        assert kwargs["prompt_cache_options"] == caller_options

    def test_v1_messages_and_chat_paths_default_to_the_same_implicit_mode(self):
        messages_kwargs = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        self._inject([{"role": "user", "content": "hi"}], "sys", messages_kwargs)
        _, _, chat_params = self._chat(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)},
        )
        assert messages_kwargs["prompt_cache_options"] == chat_params["prompt_cache_options"] == {"mode": "implicit"}

    def test_v1_messages_no_prompt_cache_options_when_nothing_injected(self):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        messages, system = self._inject([{"role": "user", "content": "hi"}], None, kwargs)
        assert system is None
        assert "prompt_cache_options" not in kwargs
        assert not _contains_key(messages, "prompt_cache_breakpoint")

    def test_v1_messages_anthropic_target_unchanged(self):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        _, system = self._inject(
            [{"role": "user", "content": "hi"}],
            "sys",
            kwargs,
            model="anthropic/claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )
        assert system == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
        assert kwargs == {}

    def test_v1_messages_older_openai_model_keeps_cache_control(self):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        _, system = self._inject([{"role": "user", "content": "hi"}], "sys", kwargs, model="openai/gpt-4.1")
        assert system == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
        assert kwargs == {}

    def test_v1_messages_configured_points_apply_beside_client_content_breakpoint(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "hi", "prompt_cache_breakpoint": self.EXPLICIT}]}
        ]
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        result, system = self._inject(messages, "sys", kwargs)
        assert result == messages
        assert system == [{"type": "text", "text": "sys", "prompt_cache_breakpoint": self.EXPLICIT}]
        assert kwargs == {"prompt_cache_options": {"mode": "implicit"}}

    def test_v1_messages_tail_point_applies_beside_client_system_breakpoint(self):
        system = [{"type": "text", "text": "sys", "prompt_cache_breakpoint": self.EXPLICIT}]
        messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        kwargs = {"cache_control_injection_points": [{"location": "message", "index": -1}]}
        result, result_system = self._inject(messages, system, kwargs)
        assert result == [
            {"role": "user", "content": [{"type": "text", "text": "hi", "prompt_cache_breakpoint": self.EXPLICIT}]}
        ]
        assert result_system == system
        assert kwargs == {"prompt_cache_options": {"mode": "implicit"}}

    def test_chat_system_string_wrapped_with_block_breakpoint(self):
        params = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        _, processed, returned = self._chat(messages, params)
        assert processed[0] == {
            "role": "system",
            "content": [{"type": "text", "text": "sys", "prompt_cache_breakpoint": self.EXPLICIT}],
        }
        assert processed[1] == {"role": "user", "content": "hi"}
        assert returned is params
        assert returned == {"prompt_cache_options": {"mode": "implicit"}}

    def test_chat_list_content_marks_last_block(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                ],
            }
        ]
        params = {"cache_control_injection_points": [{"location": "message", "index": -1}]}
        _, processed, _ = self._chat(messages, params)
        assert processed[0]["content"] == [
            {"type": "text", "text": "look"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/a.png"},
                "prompt_cache_breakpoint": self.EXPLICIT,
            },
        ]
        assert params["prompt_cache_options"] == {"mode": "implicit"}

    def test_chat_unprefixed_model_resolves_to_openai(self):
        params = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        _, processed, _ = self._chat([{"role": "system", "content": "sys"}], params, model="gpt-5.6")
        assert processed[0]["content"] == [{"type": "text", "text": "sys", "prompt_cache_breakpoint": self.EXPLICIT}]
        assert params["prompt_cache_options"] == {"mode": "implicit"}

    @pytest.mark.parametrize("mode", ["explicit", "implicit"])
    def test_chat_keeps_caller_prompt_cache_options(self, mode):
        params = {
            "cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT),
            "prompt_cache_options": {"mode": mode, "ttl": "24h"},
        }
        self._chat([{"role": "system", "content": "sys"}], params)
        assert params["prompt_cache_options"] == {"mode": mode, "ttl": "24h"}

    def test_chat_no_prompt_cache_options_when_nothing_injected(self):
        params = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        messages = [{"role": "user", "content": "hi"}]
        _, processed, _ = self._chat(messages, params)
        assert processed == messages
        assert params == {}

    @pytest.mark.parametrize("model", ["openai/gpt-4.1", "anthropic/claude-sonnet-4-5"])
    def test_chat_other_targets_keep_message_level_cache_control(self, model):
        params = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        _, processed, _ = self._chat([{"role": "system", "content": "sys"}], params, model=model)
        assert processed[0] == {"role": "system", "content": "sys", "cache_control": {"type": "ephemeral"}}
        assert params == {}

    def test_chat_seeded_points_apply_beside_client_breakpoint(self):
        params = {"cache_control_injection_points": copy.deepcopy(self.SYSTEM_POINT)}
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "hi", "prompt_cache_breakpoint": self.EXPLICIT}]},
        ]
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=messages,
            model="openai/gpt-5.6",
            custom_llm_provider="openai",
        )
        assert params["cache_control_injection_points"] == [
            {"location": "message", "role": "system", "_litellm_openai_dialect": True}
        ]
        _, processed, _ = self._chat(messages, params)
        assert processed[0]["content"] == [{"type": "text", "text": "sys", "prompt_cache_breakpoint": self.EXPLICIT}]
        assert processed[1] == messages[1]
        assert params["prompt_cache_options"] == {"mode": "implicit"}

    def test_cap_counts_client_breakpoints_of_both_kinds(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "a", "prompt_cache_breakpoint": self.EXPLICIT}]},
            {"role": "user", "content": [{"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": [{"type": "text", "text": "c", "prompt_cache_breakpoint": self.EXPLICIT}]},
            {"role": "user", "content": "d"},
            {"role": "user", "content": "e"},
        ]
        result = AnthropicCacheControlHook._apply_message_injections(
            points=[{"location": "message", "role": "user"}],
            messages=copy.deepcopy(messages),
            max_blocks=4,
            openai_dialect=True,
        )
        assert result[:3] == messages[:3]
        assert result[3]["content"] == [{"type": "text", "text": "d", "prompt_cache_breakpoint": self.EXPLICIT}]
        assert result[4] == {"role": "user", "content": "e"}


class TestOpenAIPromptCacheBreakpointPlacementRules:
    """OpenAI dialect only marks blocks OpenAI (and the /v1/messages bridges) can carry (#37509)."""

    EXPLICIT = {"mode": "explicit"}

    def _chat(self, messages, points, model="openai/gpt-5.6"):
        params = {"cache_control_injection_points": copy.deepcopy(points)}
        _, out, params = AnthropicCacheControlHook().get_chat_completion_prompt(
            model=model,
            messages=copy.deepcopy(messages),
            non_default_params=params,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        return out, params

    def test_assistant_message_is_never_marked_on_chat_path(self):
        messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        out, params = self._chat(messages, [{"location": "message", "role": "assistant"}])
        assert out == messages
        assert "prompt_cache_options" not in params

    def test_tool_message_text_is_marked_on_chat_path(self):
        messages = [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "w", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
        ]
        out, params = self._chat(messages, [{"location": "message", "index": -1}])
        assert out[2]["content"] == [{"type": "text", "text": "sunny", "prompt_cache_breakpoint": self.EXPLICIT}]
        assert params["prompt_cache_options"] == {"mode": "implicit"}

    def test_tool_result_only_turn_is_skipped_on_v1_messages(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "w", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "sunny"}]},
        ]
        kwargs = {"cache_control_injection_points": [{"location": "message", "index": -1}]}
        out, system = AnthropicCacheControlHook.maybe_inject_cache_control(
            copy.deepcopy(messages), None, kwargs, model="openai/gpt-5.6"
        )
        assert out == messages
        assert system is None
        assert "prompt_cache_options" not in kwargs

    def test_assistant_turn_is_skipped_on_v1_messages(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "q"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "a"}]},
        ]
        kwargs = {"cache_control_injection_points": [{"location": "message", "role": "assistant"}]}
        out, _ = AnthropicCacheControlHook.maybe_inject_cache_control(
            copy.deepcopy(messages), None, kwargs, model="openai/gpt-5.6"
        )
        assert out == messages
        assert "prompt_cache_options" not in kwargs

    def test_text_after_tool_result_is_marked(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "sunny"},
                    {"type": "text", "text": "thanks"},
                ],
            }
        ]
        kwargs = {"cache_control_injection_points": [{"location": "message", "index": -1}]}
        out, _ = AnthropicCacheControlHook.maybe_inject_cache_control(messages, None, kwargs, model="openai/gpt-5.6")
        assert out[0]["content"] == [
            {"type": "tool_result", "tool_use_id": "t1", "content": "sunny"},
            {"type": "text", "text": "thanks", "prompt_cache_breakpoint": self.EXPLICIT},
        ]
        assert kwargs["prompt_cache_options"] == {"mode": "implicit"}

    def test_marker_walks_back_to_last_eligible_block(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "read this"},
                    {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "doc"}},
                ],
            }
        ]
        kwargs = {"cache_control_injection_points": [{"location": "message", "index": -1}]}
        out, _ = AnthropicCacheControlHook.maybe_inject_cache_control(messages, None, kwargs, model="openai/gpt-5.6")
        assert out[0]["content"][0] == {"type": "text", "text": "read this", "prompt_cache_breakpoint": self.EXPLICIT}
        assert "prompt_cache_breakpoint" not in out[0]["content"][1]

    def test_skipped_block_does_not_consume_a_slot(self):
        messages = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": "r"}]}] + [
            {"role": "user", "content": [{"type": "text", "text": f"m{i}"}]} for i in range(4)
        ]
        kwargs = {"cache_control_injection_points": [{"location": "message", "role": "user"}]}
        out, _ = AnthropicCacheControlHook.maybe_inject_cache_control(messages, None, kwargs, model="openai/gpt-5.6")
        assert "prompt_cache_breakpoint" not in out[0]["content"][0]
        assert all(msg["content"][0]["prompt_cache_breakpoint"] == self.EXPLICIT for msg in out[1:])


class TestChatPathProviderStamp:
    """The chat path learns the dialect decision (provider, api_base, opt-in) through the seeded points (#37509)."""

    POINTS = [{"location": "message", "role": "system"}]
    MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    ANTHROPIC_STYLE = {"role": "system", "content": "sys", "cache_control": {"type": "ephemeral"}}
    OPENAI_STYLE = [{"type": "text", "text": "sys", "prompt_cache_breakpoint": {"mode": "explicit"}}]
    CUSTOM_API_BASE = "http://127.0.0.1:9/v1"

    def _seed_and_run(self, model, custom_llm_provider, api_base=None, prompt_cache_options=None):
        params = {"cache_control_injection_points": copy.deepcopy(self.POINTS)}
        if prompt_cache_options is not None:
            params["prompt_cache_options"] = prompt_cache_options
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(self.MESSAGES),
            model=model,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
        )
        return self._run(params, model)

    def _run(self, params, model):
        _, out, params = AnthropicCacheControlHook().get_chat_completion_prompt(
            model=model,
            messages=copy.deepcopy(self.MESSAGES),
            non_default_params=params,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        return out, params

    def test_openai_compatible_provider_keeps_anthropic_style_markers(self):
        out, params = self._seed_and_run("gpt-5.6", "hosted_vllm")
        assert out[0] == {"role": "system", "content": "sys", "cache_control": {"type": "ephemeral"}}
        assert "prompt_cache_options" not in params

    def test_explicit_openai_provider_uses_openai_dialect(self):
        out, params = self._seed_and_run("gpt-5.6", "openai")
        assert out[0]["content"] == [{"type": "text", "text": "sys", "prompt_cache_breakpoint": {"mode": "explicit"}}]
        assert params["prompt_cache_options"] == {"mode": "implicit"}

    def test_bare_gpt_model_without_provider_resolves_to_openai(self):
        out, params = self._seed_and_run("gpt-5.6", None)
        assert out[0]["content"] == [{"type": "text", "text": "sys", "prompt_cache_breakpoint": {"mode": "explicit"}}]
        assert params["prompt_cache_options"] == {"mode": "implicit"}

    def test_points_keep_identity_for_models_below_gpt_5_6(self):
        points = copy.deepcopy(self.POINTS)
        params = {"cache_control_injection_points": points}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(self.MESSAGES),
            model="anthropic/claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )
        assert params["cache_control_injection_points"] is points

    def test_provider_lookup_skipped_for_models_below_gpt_5_6(self):
        from unittest.mock import patch

        with patch.object(AnthropicCacheControlHook, "_resolve_provider") as resolve:
            assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint("gpt-4.1", None) is False
            assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint("my-custom-model", None) is False
        resolve.assert_not_called()

    def test_litellm_proxy_target_keeps_anthropic_style_markers(self):
        out, params = self._seed_and_run("litellm_proxy/gpt-5.6", None)
        assert out[0] == self.ANTHROPIC_STYLE
        assert "prompt_cache_options" not in params

    def test_custom_api_base_keeps_anthropic_style_markers(self):
        out, params = self._seed_and_run("gpt-5.6", None, api_base=self.CUSTOM_API_BASE)
        assert out[0] == self.ANTHROPIC_STYLE
        assert "prompt_cache_options" not in params

    def test_custom_api_base_opts_in_through_prompt_cache_options(self):
        out, params = self._seed_and_run(
            "gpt-5.6", None, api_base=self.CUSTOM_API_BASE, prompt_cache_options={"mode": "explicit"}
        )
        assert out[0]["content"] == self.OPENAI_STYLE
        assert params["prompt_cache_options"] == {"mode": "explicit"}

    def test_regional_openai_api_base_uses_openai_dialect(self):
        out, params = self._seed_and_run("gpt-5.6", None, api_base="https://eu.api.openai.com/v1")
        assert out[0]["content"] == self.OPENAI_STYLE
        assert params["prompt_cache_options"] == {"mode": "implicit"}

    @pytest.mark.parametrize("env_var", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
    def test_env_api_base_override_keeps_anthropic_style_markers(self, monkeypatch, env_var):
        monkeypatch.setenv(env_var, self.CUSTOM_API_BASE)
        out, params = self._seed_and_run("gpt-5.6", None)
        assert out[0] == self.ANTHROPIC_STYLE
        assert "prompt_cache_options" not in params

    def test_global_litellm_api_base_keeps_anthropic_style_markers(self, monkeypatch):
        monkeypatch.setattr(litellm, "api_base", self.CUSTOM_API_BASE)
        out, params = self._seed_and_run("gpt-5.6", None)
        assert out[0] == self.ANTHROPIC_STYLE
        assert "prompt_cache_options" not in params

    def test_request_api_base_wins_over_env_override(self, monkeypatch):
        monkeypatch.setenv("OPENAI_BASE_URL", self.CUSTOM_API_BASE)
        out, params = self._seed_and_run("gpt-5.6", None, api_base="https://api.openai.com/v1")
        assert out[0]["content"] == self.OPENAI_STYLE
        assert params["prompt_cache_options"] == {"mode": "implicit"}

    @pytest.mark.parametrize(
        "api_base,expected",
        [(None, True), ("http://127.0.0.1:9/v1", False), ("https://eu.api.openai.com/v1", True)],
    )
    def test_seed_stamps_the_dialect_decision(self, api_base, expected):
        params = {"cache_control_injection_points": copy.deepcopy(self.POINTS)}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(self.MESSAGES),
            model="gpt-5.6",
            custom_llm_provider=None,
            api_base=api_base,
        )
        assert params["cache_control_injection_points"][0]["_litellm_openai_dialect"] is expected

    def test_stamp_is_authoritative_over_request_params(self):
        points = [{**self.POINTS[0], "_litellm_openai_dialect": False}]
        out, params = self._run({"cache_control_injection_points": points, "custom_llm_provider": "openai"}, "gpt-5.6")
        assert out[0] == self.ANTHROPIC_STYLE
        assert "prompt_cache_options" not in params

    def test_unstamped_points_read_api_base_from_request_params(self):
        params = {"cache_control_injection_points": copy.deepcopy(self.POINTS), "api_base": self.CUSTOM_API_BASE}
        out, params = self._run(params, "gpt-5.6")
        assert out[0] == self.ANTHROPIC_STYLE
        assert "prompt_cache_options" not in params

    def test_unstamped_points_read_prompt_cache_options_from_request_params(self):
        params = {
            "cache_control_injection_points": copy.deepcopy(self.POINTS),
            "api_base": self.CUSTOM_API_BASE,
            "prompt_cache_options": {"mode": "explicit"},
        }
        out, params = self._run(params, "gpt-5.6")
        assert out[0]["content"] == self.OPENAI_STYLE
        assert params["prompt_cache_options"] == {"mode": "explicit"}


class TestChatPathResolvesTheDeploymentProvider:
    MODEL = "azure_ai/gpt-6-astra"
    AMBIENT_API_BASE = "https://other-deployment.openai.azure.com"
    FOUNDRY_API_BASE = "https://foundry.services.ai.azure.com"
    UPSTREAM_PROXY_API_BASE = "https://upstream-proxy.example.com"
    POINTS = [{"location": "message", "role": "system"}]
    MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]

    def _pin_ambient_api_base(self, monkeypatch: pytest.MonkeyPatch, pinned: bool) -> None:
        if pinned:
            monkeypatch.setenv("AZURE_AI_API_BASE", self.AMBIENT_API_BASE)
        else:
            monkeypatch.delenv("AZURE_AI_API_BASE", raising=False)

    def _chat(
        self, custom_llm_provider: str | None, api_base: str, model: str = MODEL
    ) -> tuple[list[AllMessageValues], dict[str, object]]:
        seeded: Final[dict[str, object]] = {"cache_control_injection_points": copy.deepcopy(self.POINTS)}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=seeded,
            messages=copy.deepcopy(self.MESSAGES),
            model=model,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
        )
        _, out, params = AnthropicCacheControlHook().get_chat_completion_prompt(
            model=model,
            messages=copy.deepcopy(self.MESSAGES),
            non_default_params=seeded,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        return out, params

    def test_chat_path_stamps_the_breakpoint_on_a_foundry_deployment_while_the_ambient_base_is_azure_openai(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._pin_ambient_api_base(monkeypatch, True)
        messages, params = self._chat(None, self.FOUNDRY_API_BASE)
        assert (messages, params) == self._chat("azure_ai", self.FOUNDRY_API_BASE)
        assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == 1
        assert ("prompt_cache_options" in params) == supports_openai_prompt_cache_breakpoint(self.MODEL, "azure_ai")

    @pytest.mark.parametrize("pinned", [True, False])
    @pytest.mark.parametrize(
        "api_base",
        [FOUNDRY_API_BASE, "https://resource.cognitiveservices.azure.com", "https://resource.openai.azure.com"],
    )
    def test_chat_path_marks_the_deployment_like_the_provider_its_api_base_dispatches_to(
        self, monkeypatch: pytest.MonkeyPatch, api_base: str, pinned: bool
    ) -> None:
        self._pin_ambient_api_base(monkeypatch, pinned)
        dispatched_provider: Final = litellm.get_llm_provider(model=self.MODEL, api_base=api_base)[1]
        assert self._chat(None, api_base) == self._chat(dispatched_provider, api_base)

    @pytest.mark.parametrize("model", [MODEL, "bedrock_mantle/openai.gpt-5.6-sol"])
    @pytest.mark.parametrize("set_globally", ["env", "module"])
    def test_chat_path_marks_the_deployment_like_litellm_proxy_when_calls_route_to_one(
        self, monkeypatch: pytest.MonkeyPatch, model: str, set_globally: str
    ) -> None:
        self._pin_ambient_api_base(monkeypatch, False)
        if set_globally == "env":
            monkeypatch.setenv("USE_LITELLM_PROXY", "True")
        else:
            monkeypatch.setattr(litellm, "use_litellm_proxy", True)
        assert self._chat(None, self.UPSTREAM_PROXY_API_BASE, model) == self._chat(
            "litellm_proxy", self.UPSTREAM_PROXY_API_BASE, model
        )


class TestClientBreakpointsCountedOnce:
    def test_client_message_breakpoints_are_not_double_counted(self):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "m0", "cache_control": {"type": "ephemeral"}}]}
        ] + [{"role": "user", "content": [{"type": "text", "text": f"m{i}"}]} for i in range(1, 4)]
        out, system, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            messages=messages,
            system="sys",
            injection_points=[
                {"location": "message", "role": "system"},
                {"location": "message", "index": -1},
                {"location": "message", "index": -2},
                {"location": "message", "index": -3},
            ],
        )
        marked = [msg["content"][0].get("cache_control") is not None for msg in out]
        assert marked == [True, False, True, True]
        assert system[0]["cache_control"] == {"type": "ephemeral"}


class TestResponsesInputPartsEligible:
    """Responses API input parts can carry prompt_cache_breakpoint on GPT-5.6+ (#37509)."""

    EXPLICIT = {"mode": "explicit"}

    def _chat(self, messages, points, model="openai/gpt-5.6"):
        params = {"cache_control_injection_points": copy.deepcopy(points)}
        _, out, params = AnthropicCacheControlHook().get_chat_completion_prompt(
            model=model,
            messages=copy.deepcopy(messages),
            non_default_params=params,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        return out, params

    def test_marker_lands_on_last_input_text_part(self):
        messages = [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "first"}, {"type": "input_text", "text": "second"}],
            }
        ]
        out, params = self._chat(messages, [{"location": "message", "index": -1}])
        assert out[0]["content"][0] == {"type": "input_text", "text": "first"}
        assert out[0]["content"][1] == {
            "type": "input_text",
            "text": "second",
            "prompt_cache_breakpoint": self.EXPLICIT,
        }
        assert params["prompt_cache_options"] == {"mode": "implicit"}

    @pytest.mark.parametrize(
        "part",
        [
            {"type": "input_image", "image_url": "https://example.com/a.png"},
            {"type": "input_file", "file_id": "file_1"},
        ],
    )
    def test_input_image_and_input_file_parts_are_eligible(self, part):
        out, params = self._chat([{"role": "user", "content": [part]}], [{"location": "message", "index": -1}])
        assert out[0]["content"][0] == {**part, "prompt_cache_breakpoint": self.EXPLICIT}
        assert params["prompt_cache_options"] == {"mode": "implicit"}


class TestMessagesPathApiBaseGate:
    """/v1/messages only speaks the OpenAI dialect when the request really targets api.openai.com (#37509)."""

    EXPLICIT = {"mode": "explicit"}
    USER_POINT = [{"location": "message", "role": "user"}]
    MESSAGES = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    CUSTOM_API_BASE = "http://127.0.0.1:9/v1"
    CACHE_CONTROL_BLOCK = {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}
    BREAKPOINT_BLOCK = {"type": "text", "text": "hi", "prompt_cache_breakpoint": {"mode": "explicit"}}

    def _inject(self, model, api_base=None, prompt_cache_options=None, custom_llm_provider=None):
        kwargs = {"cache_control_injection_points": copy.deepcopy(self.USER_POINT)}
        if prompt_cache_options is not None:
            kwargs["prompt_cache_options"] = prompt_cache_options
        out, _ = AnthropicCacheControlHook.maybe_inject_cache_control(
            copy.deepcopy(self.MESSAGES),
            None,
            kwargs,
            model=model,
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
        )
        return out[0]["content"][0], kwargs

    def test_litellm_proxy_target_keeps_cache_control(self):
        block, kwargs = self._inject("gpt-5.6", api_base=self.CUSTOM_API_BASE, custom_llm_provider="litellm_proxy")
        assert block == self.CACHE_CONTROL_BLOCK
        assert "prompt_cache_options" not in kwargs

    def test_custom_api_base_keeps_cache_control(self):
        block, kwargs = self._inject("gpt-5.6", api_base=self.CUSTOM_API_BASE)
        assert block == self.CACHE_CONTROL_BLOCK
        assert "prompt_cache_options" not in kwargs

    def test_custom_api_base_opts_in_through_prompt_cache_options(self):
        block, kwargs = self._inject("gpt-5.6", api_base=self.CUSTOM_API_BASE, prompt_cache_options=self.EXPLICIT)
        assert block == self.BREAKPOINT_BLOCK
        assert kwargs["prompt_cache_options"] == self.EXPLICIT

    def test_regional_openai_api_base_uses_openai_dialect(self):
        block, kwargs = self._inject("gpt-5.6", api_base="https://eu.api.openai.com/v1")
        assert block == self.BREAKPOINT_BLOCK
        assert kwargs["prompt_cache_options"] == {"mode": "implicit"}

    def test_default_api_base_uses_openai_dialect(self):
        block, kwargs = self._inject("openai/gpt-5.6")
        assert block == self.BREAKPOINT_BLOCK
        assert kwargs["prompt_cache_options"] == {"mode": "implicit"}


class TestToolConfigSlotInOpenAIDialect:
    """OpenAI has no tool_config cache block, so the dialect does not hold a slot for one (#37509)."""

    EXPLICIT = {"mode": "explicit"}
    MESSAGES = [{"role": "user", "content": [{"type": "text", "text": f"m{i}"}]} for i in range(4)]
    POINTS = [{"location": "message", "index": i} for i in range(4)] + [{"location": "tool_config"}]

    def test_chat_path_marks_all_four_messages(self):
        params = {"cache_control_injection_points": copy.deepcopy(self.POINTS)}
        _, out, params = AnthropicCacheControlHook().get_chat_completion_prompt(
            model="openai/gpt-5.6",
            messages=copy.deepcopy(self.MESSAGES),
            non_default_params=params,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        assert [msg["content"][0].get("prompt_cache_breakpoint") for msg in out] == [self.EXPLICIT] * 4
        assert params["prompt_cache_options"] == {"mode": "implicit"}

    def test_messages_path_marks_all_four_messages(self):
        out, _, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            copy.deepcopy(self.MESSAGES), None, copy.deepcopy(self.POINTS), openai_dialect=True
        )
        assert [msg["content"][0].get("prompt_cache_breakpoint") for msg in out] == [self.EXPLICIT] * 4

    def test_anthropic_dialect_still_reserves_the_tool_config_slot(self):
        out, _, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
            copy.deepcopy(self.MESSAGES), None, copy.deepcopy(self.POINTS)
        )
        assert sum(msg["content"][0].get("cache_control") is not None for msg in out) == 3


class TestPromptCacheBreakpointCapability:
    """Eligibility comes from the model map's supports_prompt_cache_breakpoint flag when the entry carries one,
    with the GPT version rule for unlisted models and for entries the published map has not flagged yet (#37509)."""

    @pytest.fixture(autouse=True)
    def _bundled_model_map(self, monkeypatch):
        bundled = os.path.join(os.path.dirname(litellm.__file__), "model_prices_and_context_window_backup.json")
        with open(bundled) as handle:
            monkeypatch.setattr(litellm, "model_cost", json.load(handle))
        publish(litellm.model_cost)
        yield
        publish(litellm.model_cost)

    def test_listed_model_uses_the_model_map_flag(self, monkeypatch):
        flagged = {**litellm.model_cost["gpt-4.1"], "supports_prompt_cache_breakpoint": True}
        monkeypatch.setitem(litellm.model_cost, "gpt-4.1", flagged)
        assert supports_openai_prompt_cache_breakpoint("gpt-4.1") is True

    def test_listed_gpt_5_6_without_the_flag_falls_back_to_the_version_rule(self, monkeypatch):
        unflagged = {k: v for k, v in litellm.model_cost["gpt-5.6"].items() if k != "supports_prompt_cache_breakpoint"}
        monkeypatch.setitem(litellm.model_cost, "gpt-5.6", unflagged)
        assert supports_openai_prompt_cache_breakpoint("gpt-5.6") is True
        assert supports_openai_prompt_cache_breakpoint("openai/gpt-5.6") is True

    def test_listed_model_flagged_false_is_not_eligible(self, monkeypatch):
        monkeypatch.setitem(
            litellm.model_cost, "gpt-5.6", {**litellm.model_cost["gpt-5.6"], "supports_prompt_cache_breakpoint": False}
        )
        assert supports_openai_prompt_cache_breakpoint("gpt-5.6") is False

    @pytest.mark.parametrize("model", ["gpt-4.1", "gpt-5.6"])
    @pytest.mark.parametrize("flag", ["true", 1, "false", 0])
    def test_listed_model_with_an_odd_typed_flag_is_not_eligible(self, monkeypatch, model, flag):
        monkeypatch.setitem(
            litellm.model_cost, model, {**litellm.model_cost[model], "supports_prompt_cache_breakpoint": flag}
        )
        assert supports_openai_prompt_cache_breakpoint(model) is False

    def test_published_map_without_the_flag_still_injects_on_gpt_5_6(self, monkeypatch):
        unflagged = {k: v for k, v in litellm.model_cost["gpt-5.6"].items() if k != "supports_prompt_cache_breakpoint"}
        monkeypatch.setitem(litellm.model_cost, "gpt-5.6", unflagged)
        points = [{"location": "message", "role": "system"}]

        _, chat_messages, chat_params = AnthropicCacheControlHook().get_chat_completion_prompt(
            model="openai/gpt-5.6",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            non_default_params={"cache_control_injection_points": copy.deepcopy(points)},
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        assert chat_messages[0]["content"] == [
            {"type": "text", "text": "sys", "prompt_cache_breakpoint": {"mode": "explicit"}}
        ]
        assert chat_params["prompt_cache_options"] == {"mode": "implicit"}

        kwargs = {"cache_control_injection_points": copy.deepcopy(points)}
        _, system = AnthropicCacheControlHook.maybe_inject_cache_control(
            [{"role": "user", "content": "hi"}], "sys", kwargs, model="gpt-5.6", custom_llm_provider="openai"
        )
        assert system == [{"type": "text", "text": "sys", "prompt_cache_breakpoint": {"mode": "explicit"}}]
        assert kwargs == {"prompt_cache_options": {"mode": "implicit"}}

    @pytest.mark.parametrize("model,expected", [("gpt-5.6-2026-01-01", True), ("gpt-5.5-preview-unlisted", False)])
    def test_unlisted_model_falls_back_to_the_version_rule(self, model, expected):
        assert model not in litellm.model_cost
        assert supports_openai_prompt_cache_breakpoint(model) is expected

    def test_a_null_prompt_cache_options_takes_the_implicit_default_on_both_paths(self):
        points = [{"location": "message", "role": "system"}]

        _, _, chat_params = AnthropicCacheControlHook().get_chat_completion_prompt(
            model="openai/gpt-5.6",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            non_default_params={"cache_control_injection_points": copy.deepcopy(points), "prompt_cache_options": None},
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        assert chat_params["prompt_cache_options"] == {"mode": "implicit"}

        kwargs = {"cache_control_injection_points": copy.deepcopy(points), "prompt_cache_options": None}
        AnthropicCacheControlHook.maybe_inject_cache_control(
            [{"role": "user", "content": "hi"}], "sys", kwargs, model="gpt-5.6", custom_llm_provider="openai"
        )
        assert kwargs["prompt_cache_options"] == {"mode": "implicit"}


class TestHostedOpenAIDialectFlag:
    """#38666: an OpenAI-shaped model served by another provider can opt in through its own
    model-map entry, instead of being excluded by the openai-only provider check."""

    MANTLE_MODEL = "bedrock_mantle/openai.gpt-5.6-sol"

    def _register(self, monkeypatch, key, provider, flag=True, **extra):
        entry = {"litellm_provider": provider, "mode": "chat", **extra}
        if flag is not None:
            entry["supports_prompt_cache_breakpoint"] = flag
        monkeypatch.setitem(litellm.model_cost, key, entry)

    def test_flagged_non_openai_deployment_is_eligible(self, monkeypatch):
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle")
        assert (
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(self.MANTLE_MODEL, "bedrock_mantle")
            is True
        )

    def test_bedrock_api_base_does_not_veto_the_explicit_flag(self, monkeypatch):
        """The api_base check exists to sniff for api.openai.com, which a Bedrock host never is."""
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle")
        assert (
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
                self.MANTLE_MODEL,
                "bedrock_mantle",
                api_base="https://bedrock-runtime.us-east-1.amazonaws.com",
            )
            is True
        )

    def test_flag_set_false_keeps_the_deployment_ineligible(self, monkeypatch):
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle", flag=False)
        assert (
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(self.MANTLE_MODEL, "bedrock_mantle")
            is False
        )

    @pytest.mark.parametrize("flag", ["true", 1, "false", 0])
    def test_an_odd_typed_flag_keeps_the_deployment_ineligible(self, monkeypatch, flag):
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle", flag=flag)
        assert (
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(self.MANTLE_MODEL, "bedrock_mantle")
            is False
        )

    def test_unflagged_non_openai_deployment_stays_ineligible(self, monkeypatch):
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle", flag=None)
        assert (
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(self.MANTLE_MODEL, "bedrock_mantle")
            is False
        )

    def test_entry_provider_must_match_the_request_provider(self, monkeypatch):
        """A flagged entry does not license a different provider serving the same model string."""
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle")
        assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(self.MANTLE_MODEL, "azure") is False

    def test_openai_entries_still_go_through_the_api_base_check(self, monkeypatch):
        """gpt-5.6 is flagged and openai-provided, so it must not bypass the host gate."""
        assert litellm.model_cost["gpt-5.6"]["supports_prompt_cache_breakpoint"] is True
        assert litellm.model_cost["gpt-5.6"]["litellm_provider"] == "openai"
        assert (
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
                "gpt-5.6", "openai", api_base="https://some-compatible-host.example.com"
            )
            is False
        )

    def test_azure_hosted_gpt_5_6_remains_ineligible(self):
        """Regression guard: the openai entry's flag must not leak to another provider."""
        assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint("gpt-5.6", "azure") is False
        assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint("azure/gpt-5.6", None) is False

    REGIONAL_MODEL = "bedrock_mantle/us-east-1/openai.gpt-5.6-sol"

    def test_region_prefixed_deployment_reads_its_region_free_entry(self, monkeypatch):
        """``bedrock_mantle/<region>/<model>`` is a documented routing form the map keys without the region."""
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle")
        assert (
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(self.REGIONAL_MODEL, "bedrock_mantle")
            is True
        )
        assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(self.REGIONAL_MODEL, None) is True

    def test_region_prefixed_deployment_honors_a_flag_set_false(self, monkeypatch):
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle", flag=False)
        assert (
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(self.REGIONAL_MODEL, "bedrock_mantle")
            is False
        )

    def test_region_prefixed_entry_outranks_the_region_free_one(self, monkeypatch):
        """A row keyed with the region states that deployment's own dialect; GovCloud rows carry no flag."""
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle")
        gov_model = "bedrock_mantle/us-gov-west-1/openai.gpt-5.6-sol"
        self._register(monkeypatch, gov_model, "bedrock_mantle", flag=None)
        assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(gov_model, "bedrock_mantle") is False

    def test_region_free_entry_does_not_license_another_provider(self, monkeypatch):
        """The candidate keys are built for the request's provider, so a flagged Mantle row stays Mantle's."""
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle")
        assert (
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint("us-east-1/openai.gpt-5.6-sol", "azure")
            is False
        )

    def test_unmapped_deployment_name_stays_ineligible(self):
        assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint("azure/my-deployment", None) is False
        assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint("my-deployment", "azure") is False

    def test_bare_name_colliding_with_an_openai_row_reads_its_own_provider_entry(self, monkeypatch):
        """The Responses layer hands the hook a bare deployment name plus its provider. The openai row keyed by
        that bare name neither answers for the deployment nor stops the lookup of the provider's own entry."""
        self._register(monkeypatch, "gpt-collide", "openai")
        self._register(monkeypatch, "azure_ai/gpt-collide", "azure_ai")
        assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint("gpt-collide", "azure_ai") is True

    def test_bare_name_colliding_with_an_openai_row_stays_ineligible_without_its_own_flag(self, monkeypatch):
        self._register(monkeypatch, "gpt-collide", "openai")
        self._register(monkeypatch, "azure_ai/gpt-collide", "azure_ai", flag=None)
        assert AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint("gpt-collide", "azure_ai") is False

    def test_the_support_check_reads_the_served_providers_row_for_a_provider_stripped_name(self, monkeypatch):
        """The chat-to-Responses bridge holds the provider-stripped deployment name and the provider that
        serves it, which has no row and no ``gpt-`` version of its own."""
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle")
        assert supports_openai_prompt_cache_breakpoint("openai.gpt-5.6-sol") is False
        assert supports_openai_prompt_cache_breakpoint("openai.gpt-5.6-sol", "bedrock_mantle") is True
        assert supports_openai_prompt_cache_breakpoint("us-east-1/openai.gpt-5.6-sol", "bedrock_mantle") is True

    def test_the_support_check_honors_the_served_providers_opt_out_over_the_version_rule(self, monkeypatch):
        self._register(monkeypatch, "bedrock_mantle/gpt-6-luna", "bedrock_mantle", flag=False)
        assert supports_openai_prompt_cache_breakpoint("gpt-6-luna") is True
        assert supports_openai_prompt_cache_breakpoint("gpt-6-luna", "bedrock_mantle") is False

    def test_the_support_check_ignores_a_served_provider_without_a_row_of_its_own(self, monkeypatch):
        self._register(monkeypatch, self.MANTLE_MODEL, "bedrock_mantle")
        assert supports_openai_prompt_cache_breakpoint("openai.gpt-5.6-sol", "azure") is False
        assert supports_openai_prompt_cache_breakpoint("gpt-5.6", "azure") is True


class TestBedrockMantleGptShipsTheOpenAIDialect:
    """The shipped cost map flags Bedrock Mantle's GPT-5.6 and newer OpenAI rows, so a configured injection point
    on one of them reaches the wire as prompt_cache_breakpoint instead of an Anthropic cache_control the Mantle
    bridge strips (verified live against bedrock-mantle.us-east-1 on 2026-10-07: cache_write_tokens then
    cached_tokens on the repeat call)."""

    MANTLE_MODEL = "bedrock_mantle/openai.gpt-5.6-sol"

    @pytest.fixture(autouse=True)
    def _bundled_model_map(self, monkeypatch):
        bundled = os.path.join(os.path.dirname(litellm.__file__), "model_prices_and_context_window_backup.json")
        with open(bundled) as handle:
            monkeypatch.setattr(litellm, "model_cost", json.load(handle))
        publish(litellm.model_cost)
        yield
        publish(litellm.model_cost)

    def test_shipped_entry_makes_the_deployment_eligible(self):
        assert supports_openai_prompt_cache_breakpoint(self.MANTLE_MODEL) is True
        assert (
            AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(self.MANTLE_MODEL, "bedrock_mantle")
            is True
        )

    def test_every_flagged_mantle_row_is_an_openai_gpt_5_6_or_newer_model(self):
        flagged = {
            key
            for key, entry in litellm.model_cost.items()
            if key.startswith("bedrock_mantle/") and entry.get("supports_prompt_cache_breakpoint") is True
        }
        assert self.MANTLE_MODEL in flagged
        for key in flagged:
            bare = key.rsplit("/", 1)[-1].removeprefix("openai.")
            assert supports_openai_prompt_cache_breakpoint(bare) is True, key

    def test_seeding_stamps_the_openai_dialect_for_a_configured_point(self):
        non_default_params = {"cache_control_injection_points": [{"location": "message", "role": "system"}]}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=non_default_params,
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            model=self.MANTLE_MODEL,
            custom_llm_provider=None,
        )
        assert non_default_params["cache_control_injection_points"][0]["_litellm_openai_dialect"] is True

    def test_configured_point_emits_the_openai_marker_and_default_options(self):
        _, messages, params = AnthropicCacheControlHook().get_chat_completion_prompt(
            model=self.MANTLE_MODEL,
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            non_default_params={"cache_control_injection_points": [{"location": "message", "role": "system"}]},
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        assert messages[0]["content"] == [
            {"type": "text", "text": "sys", "prompt_cache_breakpoint": {"mode": "explicit"}}
        ]
        assert params["prompt_cache_options"] == {"mode": "implicit"}
        assert AnthropicCacheControlHook.count_request_cache_breakpoints(messages) == 1

    def test_region_prefixed_deployment_emits_the_openai_marker(self):
        """The region-prefixed routing form documented for Mantle lands on the same shipped row."""
        _, messages, params = AnthropicCacheControlHook().get_chat_completion_prompt(
            model="bedrock_mantle/us-east-1/openai.gpt-5.6-sol",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            non_default_params={"cache_control_injection_points": [{"location": "message", "role": "system"}]},
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        assert messages[0]["content"] == [
            {"type": "text", "text": "sys", "prompt_cache_breakpoint": {"mode": "explicit"}}
        ]
        assert params["prompt_cache_options"] == {"mode": "implicit"}

    BARE_MODEL = "openai.gpt-5.6-sol"
    POINTS = [{"location": "message", "role": "system"}]
    MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    MARKED_SYSTEM = [{"type": "text", "text": "sys", "prompt_cache_breakpoint": {"mode": "explicit"}}]

    def test_a_bare_deployment_name_with_its_provider_is_stamped_on_the_openai_dialect(self):
        """A deployment written as ``model: openai.gpt-5.6-sol`` plus ``custom_llm_provider: bedrock_mantle``
        has no row of its own and no openai row of the same name, so only the provider-keyed row can
        answer; the stamp must read it the way the dialect resolution does."""
        stamped = AnthropicCacheControlHook._stamped_with_dialect(
            copy.deepcopy(self.POINTS), self.BARE_MODEL, "bedrock_mantle", None, None
        )
        assert stamped[0]["_litellm_openai_dialect"] is True

    def test_a_bare_deployment_name_without_its_provider_keeps_its_points_and_costs_no_lookup(self):
        points = copy.deepcopy(self.POINTS)
        with patch.object(AnthropicCacheControlHook, "_resolve_provider") as resolve:
            assert AnthropicCacheControlHook._stamped_with_dialect(points, self.BARE_MODEL, None, None, None) is points
        resolve.assert_not_called()

    def test_the_chat_seed_carries_the_resolved_provider_for_a_bare_deployment_name(self):
        params: dict = {"cache_control_injection_points": copy.deepcopy(self.POINTS)}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(self.MESSAGES),
            model=self.BARE_MODEL,
            custom_llm_provider="bedrock_mantle",
        )
        _, messages, out = AnthropicCacheControlHook().get_chat_completion_prompt(
            model=self.BARE_MODEL,
            messages=copy.deepcopy(self.MESSAGES),
            non_default_params=params,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        assert messages[0]["content"] == self.MARKED_SYSTEM
        assert out["prompt_cache_options"] == {"mode": "implicit"}

    def test_the_responses_stamp_carries_the_resolved_provider_for_a_bare_deployment_name(self):
        from litellm.responses.main import _stamp_injection_points_for_the_hook

        kwargs: dict = {"cache_control_injection_points": copy.deepcopy(self.POINTS)}
        _stamp_injection_points_for_the_hook(kwargs, self.BARE_MODEL, "bedrock_mantle", None, None)
        _, messages, out = AnthropicCacheControlHook().get_chat_completion_prompt(
            model=self.BARE_MODEL,
            messages=copy.deepcopy(self.MESSAGES),
            non_default_params=kwargs,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        assert messages[0]["content"] == self.MARKED_SYSTEM
        assert out["prompt_cache_options"] == {"mode": "implicit"}


class TestResponsesLayerReservesMarksOutsideTheProvisionalMessages:
    """The Responses layer's hook pass sees only the role-bearing input items, while the bridge
    forwards a function_call or function_call_output mark onto the tool call or tool message it
    builds, so the pass reserves those marks before placing an ordinal point and the bridge's
    pass, which sees them in its own messages, replaces the reservation with its own count."""

    MODEL = "claude-sonnet-4-6"
    MARK = {"type": "ephemeral"}

    @classmethod
    def _items(cls, marked_calls: int) -> list[dict]:
        calls = [
            {
                "type": "function_call",
                "call_id": f"call_{index}",
                "name": "weather",
                "arguments": "{}",
                "cache_control": cls.MARK,
            }
            for index in range(marked_calls)
        ]
        outputs = [
            {"type": "function_call_output", "call_id": f"call_{index}", "output": "sunny"}
            for index in range(marked_calls)
        ]
        return [
            {"role": "user", "content": "ask", "cache_control": cls.MARK},
            *calls,
            *outputs,
            {"role": "user", "content": "next"},
        ]

    @classmethod
    def _tools(cls, marked_tools: int) -> list[dict[str, object]]:
        return [
            {"type": "function", "name": f"tool_{index}", "parameters": {}, "cache_control": cls.MARK}
            for index in range(marked_tools)
        ]

    def _marks_on_the_last_message_after_the_responses_pass(
        self, marked_calls: int, marked_tools: int = 0, other_items: tuple[dict[str, object], ...] = ()
    ) -> int:
        from litellm.responses.main import _stamp_injection_points_for_the_hook
        from litellm.responses.utils import ResponsesAPIRequestUtils

        *earlier, last = self._items(marked_calls)
        items = [*earlier, *other_items, last]
        kwargs: dict = {
            "cache_control_injection_points": [{"location": "message", "index": -1}],
            CARRY_UNMATCHED_MESSAGE_POINTS: True,
        }
        _stamp_injection_points_for_the_hook(kwargs, self.MODEL, "anthropic", items, self._tools(marked_tools))
        _, messages, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
            model=self.MODEL,
            messages=ResponsesAPIRequestUtils.responses_input_to_chat_messages(items),
            non_default_params=kwargs,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        return AnthropicCacheControlHook._count_cache_control_blocks(messages[-1])

    def test_function_call_marks_filling_the_cap_leave_the_ordinal_point_unplaced(self):
        assert self._marks_on_the_last_message_after_the_responses_pass(marked_calls=3) == 0

    def test_function_call_marks_under_the_cap_leave_the_ordinal_point_its_slot(self):
        assert self._marks_on_the_last_message_after_the_responses_pass(marked_calls=2) == 1

    def test_function_tool_marks_filling_the_cap_leave_the_ordinal_point_unplaced(self):
        assert self._marks_on_the_last_message_after_the_responses_pass(marked_calls=1, marked_tools=2) == 0

    def test_function_tool_marks_under_the_cap_leave_the_ordinal_point_its_slot(self):
        assert self._marks_on_the_last_message_after_the_responses_pass(marked_calls=1, marked_tools=1) == 1

    def test_marked_reasoning_items_leave_the_ordinal_point_its_slot(self):
        reasoning = tuple(
            {
                "type": "reasoning",
                "id": f"rs_{index}",
                "summary": [{"type": "summary_text", "text": "checked the weather"}],
                "cache_control": self.MARK,
            }
            for index in range(3)
        )
        assert self._marks_on_the_last_message_after_the_responses_pass(marked_calls=0, other_items=reasoning) == 1

    def test_a_marked_tool_of_another_type_is_not_reserved(self):
        from litellm.responses.main import _cache_control_marks_outside_the_provisional_messages

        tools = [{"type": "web_search", "cache_control": self.MARK}, *self._tools(1)]
        assert _cache_control_marks_outside_the_provisional_messages(self._items(1), tools) == 2

    def test_sdk_typed_output_items_are_skipped_by_the_reserve(self):
        from openai.types.responses import ResponseFunctionToolCall

        from litellm.responses.main import _cache_control_marks_outside_the_provisional_messages

        items = [
            *self._items(1),
            ResponseFunctionToolCall(type="function_call", call_id="call_typed", name="weather", arguments="{}"),
        ]
        assert _cache_control_marks_outside_the_provisional_messages(items, None) == 1

    def test_sdk_typed_tools_are_skipped_by_the_reserve(self):
        from openai.types.responses import FunctionTool

        from litellm.responses.main import _cache_control_marks_outside_the_provisional_messages

        tools = [*self._tools(1), FunctionTool(type="function", name="typed", parameters={}, strict=False)]
        assert _cache_control_marks_outside_the_provisional_messages(self._items(1), tools) == 2

    def test_the_chat_pass_replaces_the_count_the_responses_layer_stamped(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "ask", "cache_control": self.MARK},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "weather", "arguments": "{}"},
                        "cache_control": self.MARK,
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": "sunny"},
            {"role": "user", "content": "next"},
        ]
        params: dict = {
            "cache_control_injection_points": [{"location": "message", "role": "system", EXTERNAL_BREAKPOINTS_STAMP: 3}]
        }
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(messages),
            model=self.MODEL,
            custom_llm_provider="anthropic",
        )
        _, out, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
            model=self.MODEL,
            messages=copy.deepcopy(messages),
            non_default_params=params,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        assert AnthropicCacheControlHook._count_cache_control_blocks(out[0]) == 1


class TestRecordGatewayInjection:
    """The injection marker spend accounting gates prompt-caching savings on."""

    KEY = "litellm_gateway_injected_cache"
    DEPLOYMENT = "dep-abc"

    def test_records_only_an_actual_injection(self):
        """A zero delta is hook re-entry and a negative one is a prompt manager replacing
        the messages; neither is litellm adding a breakpoint."""
        kwargs: dict = {"metadata": {}, "model_info": {"id": self.DEPLOYMENT}}
        AnthropicCacheControlHook.record_gateway_injection(kwargs, 0)
        AnthropicCacheControlHook.record_gateway_injection(kwargs, -3)
        assert kwargs["metadata"] == {}
        AnthropicCacheControlHook.record_gateway_injection(kwargs, 2)
        assert kwargs["metadata"][self.KEY] == self.DEPLOYMENT

    def test_a_point_this_pass_did_not_place_is_not_claimed(self):
        """A tool_config point is placed by the Bedrock converse transform, and only when
        the request carries tools, so its presence here says nothing about whether a
        breakpoint reaches the wire. Claiming it credited litellm on request shapes that
        inject nothing, and under-crediting Bedrock tool caching is the fail-closed half.
        """
        kwargs: dict = {"metadata": {}, "model_info": {"id": self.DEPLOYMENT}}
        AnthropicCacheControlHook.record_gateway_injection(kwargs, 0)
        assert kwargs["metadata"] == {}

    @pytest.mark.parametrize("kwargs", [{}, {"metadata": None}, {"metadata": "not-a-dict"}])
    def test_never_introduces_a_metadata_key(self, kwargs):
        """Stamping must not add a key to a dict the caller splats as ``**kwargs``.

        ``aresponses`` takes ``metadata`` as an explicit parameter and forwards the rest
        of the request as ``**kwargs``, so a bucket created here arrives twice and the
        call dies with "got multiple values for keyword argument 'metadata'". Only the
        proxy reads this marker and it always seeds the bucket first, so a request
        without one has nothing to record.
        """
        before = dict(kwargs)
        AnthropicCacheControlHook.record_gateway_injection(kwargs, 3)
        assert kwargs == before

    def test_a_later_pass_cannot_unset_an_earlier_injection(self):
        kwargs: dict = {"litellm_metadata": {"user_api_key": "k"}, "model_info": {"id": self.DEPLOYMENT}}
        AnthropicCacheControlHook.record_gateway_injection(kwargs, 2)
        AnthropicCacheControlHook.record_gateway_injection(kwargs, 0)
        assert kwargs["litellm_metadata"][self.KEY] == self.DEPLOYMENT

    def test_an_every_deployment_mark_survives_a_later_per_deployment_stamp(self):
        """A per-leg stamp like the Bedrock converse tool_config one describes one leg of
        a payload every leg sends, so narrowing an every-deployment mark to that leg's
        deployment would uncredit whichever leg gets billed after a failover."""
        kwargs: dict = {"litellm_metadata": {self.KEY: ""}, "model_info": {"id": self.DEPLOYMENT}}
        AnthropicCacheControlHook.record_gateway_injection(kwargs, 1)
        assert kwargs["litellm_metadata"][self.KEY] == ""

    def test_a_pre_choice_pass_stamps_the_sentinel_over_a_provisional_deployment(self):
        """The router's prompt-management factory stamps a provisional deployment's
        model_info into kwargs before the prompt pass runs, and any other deployment can
        end up billed, so the pass declares every-deployment scope explicitly."""
        kwargs: dict = {"litellm_metadata": {}, "model_info": {"id": self.DEPLOYMENT}}
        AnthropicCacheControlHook.record_gateway_injection(kwargs, 1, injected_for_every_deployment=True)
        assert kwargs["litellm_metadata"][self.KEY] == ""

    def test_a_per_deployment_mark_still_follows_the_latest_leg(self):
        kwargs: dict = {"litellm_metadata": {self.KEY: "dep-old"}, "model_info": {"id": self.DEPLOYMENT}}
        AnthropicCacheControlHook.record_gateway_injection(kwargs, 1)
        assert kwargs["litellm_metadata"][self.KEY] == self.DEPLOYMENT

    def test_v1_messages_auto_injection_stamps_the_marker(self, monkeypatch):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        kwargs: dict = {"litellm_metadata": {}, "model_info": {"id": self.DEPLOYMENT}}
        result_msgs, result_sys = AnthropicCacheControlHook.maybe_inject_cache_control(
            [{"role": "user", "content": "latest turn"}],
            "a long system prompt",
            kwargs,
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )
        assert kwargs["litellm_metadata"][self.KEY] == self.DEPLOYMENT

    def test_v1_messages_stand_down_leaves_no_marker(self, monkeypatch):
        """Client-supplied cache_control means the gateway did nothing to credit."""
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        kwargs: dict = {"litellm_metadata": {}}
        AnthropicCacheControlHook.maybe_inject_cache_control(
            [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
                },
                {"role": "user", "content": "latest turn"},
            ],
            None,
            kwargs,
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )
        assert self.KEY not in kwargs["litellm_metadata"]

    def test_v1_messages_reentry_keeps_the_marker(self, monkeypatch):
        """A second pass over already-injected messages computes a zero delta, which must
        leave the first pass's mark standing rather than reading as no injection."""
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        kwargs: dict = {"litellm_metadata": {}, "model_info": {"id": self.DEPLOYMENT}}
        messages = [{"role": "user", "content": "latest turn"}]
        first_msgs, first_sys = AnthropicCacheControlHook.maybe_inject_cache_control(
            messages, "a long system prompt", kwargs, model="claude-sonnet-4-5", custom_llm_provider="anthropic"
        )
        AnthropicCacheControlHook.maybe_inject_cache_control(
            first_msgs, first_sys, kwargs, model="claude-sonnet-4-5", custom_llm_provider="anthropic"
        )
        assert kwargs["litellm_metadata"][self.KEY] == self.DEPLOYMENT

    def test_configured_points_skipping_a_marked_target_record_nothing(self):
        kwargs: dict = {
            "litellm_metadata": {},
            "cache_control_injection_points": [{"location": "message", "role": "system", "index": None}],
        }
        AnthropicCacheControlHook.maybe_inject_cache_control(
            [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}],
                },
                {"role": "user", "content": "hi"},
            ],
            None,
            kwargs,
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )
        assert self.KEY not in kwargs["litellm_metadata"]


class TestMalformedInjectionPointsAreIgnored:
    """A ``cache_control_injection_points`` value that is not a list of points (a string, an int, a bare
    dict, a list of strings) raised inside the hook and turned every request to that deployment into a 500.
    Every entry point now reads it as no configured points, the way ``null`` already read."""

    SHAPES = ("system", 5, {"location": "message", "role": "system"}, ["system"], None)
    MIXED = ["system", {"location": "message", "role": "system"}, 3]
    MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]

    @pytest.mark.parametrize("value", SHAPES)
    def test_reads_as_no_points(self, value):
        assert configured_injection_points(value) == ()

    def test_keeps_the_point_entries_of_a_mixed_list(self):
        assert configured_injection_points(self.MIXED) == ({"location": "message", "role": "system"},)

    def test_the_point_beside_junk_entries_survives_the_chat_seed_on_an_unstamped_deployment(self):
        params: dict = {"cache_control_injection_points": copy.deepcopy(self.MIXED)}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(self.MESSAGES),
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )
        _, processed, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
            model="claude-sonnet-4-5",
            messages=copy.deepcopy(self.MESSAGES),
            non_default_params=params,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        assert processed[0] == {"role": "system", "content": "sys", "cache_control": {"type": "ephemeral"}}

    @pytest.mark.parametrize("value", SHAPES)
    def test_chat_prompt_hook_leaves_the_request_untouched(self, value):
        _, processed, params = AnthropicCacheControlHook().get_chat_completion_prompt(
            model="openai/gpt-5.6",
            messages=copy.deepcopy(self.MESSAGES),
            non_default_params={"cache_control_injection_points": copy.deepcopy(value)},
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        assert processed == self.MESSAGES
        assert "cache_control_injection_points" not in params
        assert "prompt_cache_options" not in params

    @pytest.mark.parametrize("value", SHAPES)
    def test_chat_seeding_falls_through_to_the_defaults(self, monkeypatch, value):
        monkeypatch.setattr(litellm, "enable_anthropic_prompt_caching", True)
        params: dict = {"cache_control_injection_points": copy.deepcopy(value)}
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            non_default_params=params,
            messages=copy.deepcopy(self.MESSAGES),
            model="claude-sonnet-4-5",
            custom_llm_provider="anthropic",
        )
        seeded = params["cache_control_injection_points"]
        assert seeded and all(isinstance(point, dict) and "location" in point for point in seeded)

    @pytest.mark.parametrize("value", SHAPES)
    def test_messages_path_leaves_the_request_untouched(self, value):
        kwargs: dict = {"cache_control_injection_points": copy.deepcopy(value)}
        messages, system = AnthropicCacheControlHook.maybe_inject_cache_control(
            [{"role": "user", "content": "hi"}], "sys", kwargs, model="gpt-5.6", custom_llm_provider="openai"
        )
        assert (messages, system) == ([{"role": "user", "content": "hi"}], "sys")
        assert "cache_control_injection_points" not in kwargs
        assert "prompt_cache_options" not in kwargs

    @pytest.mark.parametrize("value", SHAPES)
    def test_responses_dialect_stamp_leaves_the_request_untouched(self, value):
        from litellm.responses.main import _stamp_injection_points_for_the_hook

        kwargs: dict = {"cache_control_injection_points": copy.deepcopy(value)}
        _stamp_injection_points_for_the_hook(kwargs, "gpt-5.6", "openai", None, None)
        assert kwargs == {"cache_control_injection_points": value}


def test_capping_thousands_of_marks_on_one_tool_result_counts_the_request_a_logarithmic_number_of_times():
    def marked_parts(prefix: str, count: int) -> list[dict]:
        return [
            {"type": "text", "text": f"{prefix} {index}", "prompt_cache_breakpoint": {"mode": "explicit"}}
            for index in range(count)
        ]

    messages: Final = [
        {"role": "user", "content": marked_parts("part", 4)},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": marked_parts("result", 2000)},
    ]
    sent_breakpoints: Final = MagicMock(side_effect=AnthropicCacheControlHook.count_converse_cache_points)

    capped: Final = AnthropicCacheControlHook.prompt_cache_breakpoints_as_capped_cache_control(
        cast(list[AllMessageValues], messages), True, sent_breakpoints, lambda: 0
    )

    assert [part.get("cache_control") for part in capped[0]["content"]] == [{"type": "ephemeral"}] * 3 + [None]
    assert ["cache_control" in part for part in capped[2]["content"]] == [False] * 1997 + [True] * 3
    assert sent_breakpoints.call_count < 3 * 20


def test_cache_control_hook_leaves_the_duplicate_tool_result_warning_to_the_request_builder(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(litellm, "modify_params", True)
    weather_answer: Final = {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"}
    messages: Final = [
        cast(AllMessageValues, {"role": "user", "content": "Weather in Paris?"}),
        cast(AllMessageValues, {"role": "assistant", "content": None, "tool_calls": [_SEARCH_CALL, _WEATHER_CALL]}),
        cast(AllMessageValues, _SEARCH_ANSWER),
        cast(AllMessageValues, weather_answer),
        cast(AllMessageValues, weather_answer),
    ]
    monkeypatch.setattr(verbose_logger, "propagate", True)
    caplog.set_level(logging.WARNING, logger=verbose_logger.name)

    census: Final = AnthropicCacheControlHook.count_request_cache_breakpoints(messages)
    warnings_from_the_hook: Final = len(caplog.records)
    wire_marks: Final = _wire_cache_marks(messages)

    assert (census, wire_marks) == (2, 2)
    assert (warnings_from_the_hook, len(caplog.records)) == (0, 1)


@pytest.mark.parametrize(
    "stray_message",
    [
        pytest.param("junk", id="string"),
        pytest.param(None, id="null"),
        pytest.param(ChatCompletionMessage(role="assistant", content="Checking the weather"), id="openai_sdk_message"),
    ],
)
def test_cache_control_hook_counts_marked_tool_calls_next_to_a_message_it_cannot_pair(
    monkeypatch: pytest.MonkeyPatch, stray_message: object
):
    monkeypatch.setattr(litellm, "modify_params", True)
    messages: Final = [
        stray_message,
        {"role": "assistant", "content": None, "tool_calls": [_SEARCH_CALL, _WEATHER_CALL]},
        _SEARCH_ANSWER,
        {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
    ]

    census: Final = AnthropicCacheControlHook.count_request_cache_breakpoints(messages)
    envelope_census: Final = AnthropicCacheControlHook.count_external_cache_breakpoints(
        None, request_kwargs={"extra_body": {"messages": messages}}
    )

    assert (census, envelope_census) == (2, 2)


@pytest.mark.parametrize("modify_params", [False, True])
@pytest.mark.parametrize(
    "malformed",
    [
        pytest.param(
            {"role": "assistant", "content": None, "tool_calls": [{**_WEATHER_CALL, "id": {"id": "toolu_02"}}]},
            id="tool_call_id_is_a_dict",
        ),
        pytest.param(
            {"role": "assistant", "content": None, "tool_calls": [{**_WEATHER_CALL, "id": ["toolu_02"]}]},
            id="tool_call_id_is_a_list",
        ),
        pytest.param({"role": "tool", "tool_call_id": {"id": "toolu_02"}, "content": "18C"}, id="answer_id_is_a_dict"),
        pytest.param({"role": ["assistant"], "content": "Checking"}, id="role_is_a_list"),
    ],
)
def test_cache_control_hook_injects_next_to_a_malformed_message_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, modify_params: bool, malformed: dict[str, object]
):
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    messages: Final = [
        {"role": "system", "content": "You are a weather assistant."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [_SEARCH_CALL]},
        _SEARCH_ANSWER,
        malformed,
        _SYSTEM_NOTE,
    ]

    _, processed, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
        model="anthropic/claude-opus-5-5",
        messages=cast(list[AllMessageValues], messages),
        non_default_params={"cache_control_injection_points": [{"location": "message", "role": "system"}]},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    assert [message.get("cache_control") for message in processed if message.get("role") == "system"] == [
        {"type": "ephemeral"},
        {"type": "ephemeral"},
    ]


def test_system_injection_point_filling_the_cap_without_a_developer_message_logs_no_limit_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(verbose_logger, "propagate", True)
    caplog.set_level(logging.WARNING, logger=verbose_logger.name)
    messages: Final = [
        {"role": "system", "content": "You are a weather assistant."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "18C and sunny."},
        {"role": "user", "content": "And tomorrow?"},
    ]

    _, processed, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
        model="anthropic/claude-opus-5-5",
        messages=cast(list[AllMessageValues], messages),
        non_default_params={
            "cache_control_injection_points": [
                {"location": "message", "role": "system"},
                {"location": "message", "index": -1},
                {"location": "message", "index": -2},
                {"location": "message", "index": -3},
            ]
        },
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )

    assert _wire_cache_marks(processed) == 4
    assert [record.getMessage() for record in caplog.records if "provider limit" in record.getMessage()] == []


@pytest.mark.parametrize(
    ("custom_llm_provider", "device_code_url"),
    [
        pytest.param("github_copilot", DEFAULT_GITHUB_DEVICE_CODE_URL, id="github_copilot"),
        pytest.param("chatgpt", CHATGPT_DEVICE_CODE_URL, id="chatgpt"),
    ],
)
def test_system_injection_point_on_a_developer_prompt_starts_no_provider_sign_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, custom_llm_provider: str, device_code_url: str
):
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path))
    monkeypatch.delenv("GITHUB_COPILOT_DEVICE_CODE_URL", raising=False)

    def prompt_mark(role: str) -> object:
        _, processed, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
            model="gpt-6.1-sol",
            messages=cast(
                list[AllMessageValues],
                [{"role": role, "content": "Answer in French."}, {"role": "user", "content": "Hi"}],
            ),
            non_default_params={
                "custom_llm_provider": custom_llm_provider,
                "cache_control_injection_points": [{"location": "message", "role": "system"}],
            },
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )
        return processed[0].get("cache_control")

    with respx.mock(assert_all_called=False) as router:
        device_code: Final = router.route(url=device_code_url).mock(return_value=Response(500))
        marks: Final = (prompt_mark("system"), prompt_mark("developer"))

    assert device_code.called is False
    assert marks == ({"type": "ephemeral"}, {"type": "ephemeral"})


@pytest.mark.parametrize(
    ("custom_llm_provider", "model"),
    [
        pytest.param("huggingface", "meta-llama/Llama-3.3-70B-Instruct", id="huggingface"),
        pytest.param("lemonade", "Qwen3-8B-GGUF", id="lemonade"),
    ],
)
def test_developer_prompt_caching_check_answers_without_a_model_lookup(custom_llm_provider: str, model: str):
    developer: Final = {"role": "developer", "content": "Answer in French."}
    question: Final = {"role": "user", "content": "Hi"}
    params: Final[dict[str, object]] = {"cache_control_injection_points": [{"location": "message", "role": "system"}]}

    with respx.mock(assert_all_called=False) as router:
        lookups: Final = router.route().mock(return_value=Response(500))
        checked: Final = developer_messages_for_a_prompt_caching_model(
            cast(list[AllMessageValues], [{**developer, "cache_control": {"type": "ephemeral"}}, question]),
            model=model,
            custom_llm_provider=custom_llm_provider,
            model_info=None,
            base_model=None,
        )
        AnthropicCacheControlHook.maybe_seed_default_injection_points(
            params, cast(list[AllMessageValues], [dict(developer), dict(question)]), model, custom_llm_provider
        )
        _, injected, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
            model=model,
            messages=cast(list[AllMessageValues], [dict(developer), dict(question)]),
            non_default_params=params,
            prompt_id=None,
            prompt_variables=None,
            dynamic_callback_params={},
        )

    assert lookups.called is False
    assert list(checked) == [developer, question]
    assert injected == [developer, question]


_SHARED_FOUNDRY_MODEL: Final = "azure_ai/qa-shared-gpt-deployment"
_SIBLING_BREAKPOINT_FLAGS: Final = MappingProxyType(
    {
        "opted-in": MappingProxyType({"supports_prompt_cache_breakpoint": True}),
        "opted-out": MappingProxyType({"supports_prompt_cache_breakpoint": False}),
    }
)
_FOUNDRY_CHAT_ROUTE: Final = (
    "/models/chat/completions",
    MappingProxyType(
        {
            "id": "chatcmpl-azure-ai",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "qa-shared-gpt-deployment",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
        }
    ),
)
_FOUNDRY_RESPONSES_ROUTE: Final = (
    "/openai/v1/responses",
    MappingProxyType(
        {
            "id": "resp_azure_ai",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "qa-shared-gpt-deployment",
            "output": [
                {
                    "type": "message",
                    "id": "msg_azure_ai",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                }
            ],
        }
    ),
)


def _foundry_siblings_sharing_one_model_string(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    registration_order: tuple[str, ...],
    upstream: tuple[str, Mapping[str, object]],
) -> tuple[Router, Mapping[str, respx.Route]]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    path, reply = upstream
    routes: Final = MappingProxyType(
        {
            host: respx_mock.post(host=f"{host}.services.ai.azure.com", path=path).mock(
                return_value=Response(200, json=dict(reply))
            )
            for host in registration_order
        }
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": host,
                "litellm_params": {
                    "model": _SHARED_FOUNDRY_MODEL,
                    "api_base": f"https://{host}.services.ai.azure.com/models",
                    "api_key": "azure-ai-test-key",
                    "cache_control_injection_points": [{"location": "message", "role": "system"}],
                },
                "model_info": {"id": f"{host}-id", **_SIBLING_BREAKPOINT_FLAGS.get(host, {})},
            }
            for host in registration_order
        ],
        num_retries=0,
    )
    return router, routes


async def _send_unmarked_system_prompt(router: Router, host: str, entrypoint: str) -> None:
    chat_messages: Final = [{"role": "system", "content": "stable"}, {"role": "user", "content": "hi"}]
    match entrypoint:
        case "completion":
            router.completion(model=host, messages=chat_messages)
        case "acompletion":
            await router.acompletion(model=host, messages=chat_messages)
        case "aanthropic_messages":
            await router.aanthropic_messages(
                model=host, system="stable", messages=[{"role": "user", "content": "hi"}], max_tokens=16
            )
        case "aresponses":
            await router.aresponses(model=host, input=chat_messages)


@pytest.mark.parametrize(
    ("entrypoint", "upstream"),
    [
        ("completion", _FOUNDRY_CHAT_ROUTE),
        ("acompletion", _FOUNDRY_CHAT_ROUTE),
        ("aanthropic_messages", _FOUNDRY_CHAT_ROUTE),
        ("aresponses", _FOUNDRY_RESPONSES_ROUTE),
    ],
    ids=["completion", "acompletion", "aanthropic_messages", "aresponses"],
)
@pytest.mark.parametrize(
    "registration_order", [("opted-in", "opted-out", "unflagged"), ("unflagged", "opted-out", "opted-in")]
)
async def test_foundry_deployment_reads_only_its_own_prompt_cache_flag_not_a_siblings_sharing_its_model_string(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    registration_order: tuple[str, ...],
    entrypoint: str,
    upstream: tuple[str, Mapping[str, object]],
) -> None:
    router, routes = _foundry_siblings_sharing_one_model_string(respx_mock, monkeypatch, registration_order, upstream)

    for host in registration_order:
        await _send_unmarked_system_prompt(router, host, entrypoint)

    def sent_prompt_caching(host: str) -> tuple[object, bool]:
        body: Final = routes[host].calls.last.request.content
        return json.loads(body).get("prompt_cache_options"), b"prompt_cache_breakpoint" in body

    assert {host: sent_prompt_caching(host) for host in registration_order} == {
        "opted-in": ({"mode": "implicit"}, True),
        "opted-out": (None, False),
        "unflagged": (None, False),
    }


@pytest.mark.parametrize(
    ("model", "sibling_flag", "expected"),
    [("qa-openai-shared", True, False), ("gpt-99.0-qa-shared", False, True)],
    ids=["sibling-opt-in-does-not-turn-it-on", "sibling-opt-out-does-not-turn-it-off"],
)
def test_openai_deployment_reads_the_catalog_not_a_siblings_flag_on_the_shared_key(
    monkeypatch: pytest.MonkeyPatch, model: str, sibling_flag: bool, expected: bool
) -> None:
    sibling_entry: Final = {
        "litellm_provider": "openai",
        "mode": "chat",
        "supports_prompt_cache_breakpoint": sibling_flag,
    }
    monkeypatch.setitem(litellm.model_cost, model, sibling_entry)

    assert (
        AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            model, "openai", "https://api.openai.com/v1", model_info={"id": "flagless-deployment"}
        )
        is expected
    )


@pytest.mark.parametrize(
    ("model", "declared", "api_base", "expected"),
    [
        ("qa-openai-shared", True, "https://api.openai.com/v1", True),
        ("qa-openai-shared", True, "https://compatible-host.example.com/v1", False),
        ("gpt-99.0-qa-shared", False, "https://api.openai.com/v1", False),
    ],
    ids=["opt-in-on-openai", "opt-in-on-a-compatible-host-stays-off", "opt-out-beats-the-version-rule"],
)
def test_openai_deployment_declared_flag_answers_support_while_the_host_still_decides(
    model: str, declared: bool, api_base: str, expected: bool
) -> None:
    assert (
        AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            model, "openai", api_base, model_info={"supports_prompt_cache_breakpoint": declared}
        )
        is expected
    )


_OPENAI_BREAKPOINT_FLAG_DECLARATIONS: Final = [
    pytest.param({"supports_openai_prompt_cache_breakpoint": True}, True, id="dedicated-opt-in"),
    pytest.param({"supports_prompt_cache_breakpoint": True}, True, id="deprecated-alias-opt-in"),
    pytest.param(
        {"supports_openai_prompt_cache_breakpoint": True, "supports_prompt_cache_breakpoint": False},
        True,
        id="dedicated-opt-in-beats-alias-opt-out",
    ),
    pytest.param(
        {"supports_openai_prompt_cache_breakpoint": False, "supports_prompt_cache_breakpoint": True},
        False,
        id="dedicated-opt-out-beats-alias-opt-in",
    ),
    pytest.param(
        {"supports_openai_prompt_cache_breakpoint": None, "supports_prompt_cache_breakpoint": True},
        True,
        id="null-dedicated-falls-back-to-alias",
    ),
    pytest.param({"supports_bedrock_converse_cache_point": True}, False, id="bedrock-flag-is-not-an-openai-opt-in"),
]


@pytest.mark.parametrize(("model_info", "expected"), _OPENAI_BREAKPOINT_FLAG_DECLARATIONS)
def test_a_deployments_dedicated_openai_breakpoint_flag_wins_over_its_deprecated_alias(
    model_info: Mapping[str, object], expected: bool
) -> None:
    assert (
        AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            "qa-openai-shared", "openai", "https://api.openai.com/v1", model_info=model_info
        )
        is expected
    )


@pytest.mark.parametrize(("entry", "expected"), _OPENAI_BREAKPOINT_FLAG_DECLARATIONS)
def test_a_catalog_entrys_dedicated_openai_breakpoint_flag_wins_over_its_deprecated_alias(
    entry: Mapping[str, object], expected: bool
) -> None:
    litellm.register_model({"qa-catalog-flagged-model": {"litellm_provider": "openai", "mode": "chat", **entry}})

    assert supports_openai_prompt_cache_breakpoint("qa-catalog-flagged-model", "openai", {"id": "plain-id"}) is expected


@pytest.mark.parametrize(
    "registration_order", [("opted-in", "opted-out", "unflagged"), ("unflagged", "opted-out", "opted-in")]
)
async def test_foundry_responses_drop_params_keeps_a_client_breakpoint_by_the_deployments_own_flag(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, registration_order: tuple[str, ...]
) -> None:
    router, routes = _foundry_siblings_sharing_one_model_string(
        respx_mock, monkeypatch, registration_order, _FOUNDRY_RESPONSES_ROUTE
    )
    client_marked_system_prompt: Final = {
        "role": "system",
        "content": [{"type": "input_text", "text": "stable", "prompt_cache_breakpoint": {"mode": "explicit"}}],
    }

    for host in registration_order:
        await router.aresponses(
            model=host, input=[client_marked_system_prompt, {"role": "user", "content": "hi"}], drop_params=True
        )

    assert {
        host: b"prompt_cache_breakpoint" in routes[host].calls.last.request.content for host in registration_order
    } == {
        "opted-in": True,
        "opted-out": False,
        "unflagged": True,
    }


@pytest.mark.parametrize(
    ("entrypoint", "part_type", "reply"),
    [("acompletion", "text", _FOUNDRY_CHAT_ROUTE[1]), ("aresponses", "input_text", _FOUNDRY_RESPONSES_ROUTE[1])],
    ids=["chat", "responses"],
)
@pytest.mark.parametrize("registration_order", [("opted-in", "unflagged"), ("unflagged", "opted-in")])
async def test_azure_drop_params_keeps_a_client_breakpoint_by_the_deployments_own_flag_not_a_siblings(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    registration_order: tuple[str, ...],
    entrypoint: str,
    part_type: str,
    reply: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    routes: Final = MappingProxyType(
        {
            host: respx_mock.post(host=f"{host}.openai.azure.com").mock(return_value=Response(200, json=dict(reply)))
            for host in registration_order
        }
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": host,
                "litellm_params": {
                    "model": "azure/gpt-4.1-qa-shared",
                    "api_base": f"https://{host}.openai.azure.com",
                    "api_key": "azure-test-key",
                    "api_version": "2025-04-01-preview",
                },
                "model_info": {"id": f"{host}-id", **_SIBLING_BREAKPOINT_FLAGS.get(host, {})},
            }
            for host in registration_order
        ],
        num_retries=0,
    )
    marked_system_prompt: Final = {
        "role": "system",
        "content": [{"type": part_type, "text": "stable", "prompt_cache_breakpoint": {"mode": "explicit"}}],
    }
    request: Final = [marked_system_prompt, {"role": "user", "content": "hi"}]

    for host in registration_order:
        match entrypoint:
            case "acompletion":
                await router.acompletion(model=host, messages=request, drop_params=True)
            case "aresponses":
                await router.aresponses(model=host, input=request, drop_params=True)

    assert {
        host: b"prompt_cache_breakpoint" in routes[host].calls.last.request.content for host in registration_order
    } == {"opted-in": True, "unflagged": False}


@pytest.mark.parametrize("registration_order", [("opted-in", "unflagged"), ("unflagged", "opted-in")])
async def test_openai_messages_bridge_sends_a_breakpoint_by_the_deployments_own_flag_not_a_siblings(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, registration_order: tuple[str, ...]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _, reply = _FOUNDRY_RESPONSES_ROUTE
    responses_route: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=Response(200, json=dict(reply))
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "openai/qa-shared-gpt-deployment", "api_key": "openai-test-key"},
                "model_info": {"id": f"{name}-id", **_SIBLING_BREAKPOINT_FLAGS.get(name, {})},
            }
            for name in registration_order
        ],
        num_retries=0,
    )

    async def sends_a_breakpoint(name: str) -> bool:
        await router.aanthropic_messages(
            model=name,
            system=[{"type": "text", "text": "stable", "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
        )
        return b"prompt_cache_breakpoint" in responses_route.calls.last.request.content

    assert {name: await sends_a_breakpoint(name) for name in registration_order} == {
        "opted-in": True,
        "unflagged": False,
    }


_OPENAI_ROUTES: Final = MappingProxyType(
    {
        "acompletion": ("https://api.openai.com/v1/chat/completions", _FOUNDRY_CHAT_ROUTE[1]),
        "aresponses": ("https://api.openai.com/v1/responses", _FOUNDRY_RESPONSES_ROUTE[1]),
        "aanthropic_messages": ("https://api.openai.com/v1/responses", _FOUNDRY_RESPONSES_ROUTE[1]),
    }
)


def _openai_route(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, entrypoint: str) -> respx.Route:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    url, reply = _OPENAI_ROUTES[entrypoint]
    return respx_mock.post(url).mock(return_value=Response(200, json=dict(reply)))


@pytest.mark.parametrize("flag", ["supports_prompt_cache_breakpoint", "supports_openai_prompt_cache_breakpoint"])
@pytest.mark.parametrize("declared", [True, False])
async def test_a_wildcard_deployments_prompt_cache_flag_leaves_each_matched_model_to_the_catalog(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, declared: bool, flag: str
) -> None:
    chat: Final = _openai_route(respx_mock, monkeypatch, "acompletion")
    router: Final = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {
                    "model": "openai/*",
                    "api_key": "openai-test-key",
                    "cache_control_injection_points": [{"location": "message", "role": "system"}],
                },
                "model_info": {"id": "wildcard-id", flag: declared},
            }
        ],
        num_retries=0,
    )

    async def sends_prompt_cache_options(model: str) -> bool:
        await _send_unmarked_system_prompt(router, model, "acompletion")
        return b"prompt_cache_options" in chat.calls.last.request.content

    assert {
        model: await sends_prompt_cache_options(model) for model in ("openai/gpt-4.1-qa", "openai/gpt-99.0-qa")
    } == {
        "openai/gpt-4.1-qa": False,
        "openai/gpt-99.0-qa": True,
    }


async def test_an_azure_ai_wildcard_deployments_breakpoint_flag_still_speaks_for_each_matched_model(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    path, reply = _FOUNDRY_CHAT_ROUTE
    chat: Final = respx_mock.post(host="qa-wildcard.services.ai.azure.com", path=path).mock(
        return_value=Response(200, json=dict(reply))
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "azure_ai/*",
                "litellm_params": {
                    "model": "azure_ai/*",
                    "api_base": "https://qa-wildcard.services.ai.azure.com/models",
                    "api_key": "azure-ai-test-key",
                    "cache_control_injection_points": [{"location": "message", "role": "system"}],
                },
                "model_info": {"id": "wildcard-id", "supports_prompt_cache_breakpoint": True},
            }
        ],
        num_retries=0,
    )

    await _send_unmarked_system_prompt(router, "azure_ai/qa-unlisted-alias", "acompletion")

    body: Final = chat.calls.last.request.content
    assert (json.loads(body).get("prompt_cache_options"), b"prompt_cache_breakpoint" in body) == (
        {"mode": "implicit"},
        True,
    )


@pytest.mark.parametrize("entrypoint", ["acompletion", "aresponses", "aanthropic_messages"])
@pytest.mark.parametrize("declared_in", ["litellm_params", "model_info"])
async def test_a_base_model_that_takes_breakpoints_leaves_an_openai_deployments_request_as_it_was(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, entrypoint: str, declared_in: str
) -> None:
    upstream: Final = _openai_route(respx_mock, monkeypatch, entrypoint)

    def deployment(name: str, base_model: Mapping[str, str]) -> dict[str, object]:
        return {
            "model_name": name,
            "litellm_params": {
                "model": "openai/gpt-4.1-qa",
                "api_key": "openai-test-key",
                "cache_control_injection_points": [{"location": "message", "role": "system"}],
                **(base_model if declared_in == "litellm_params" else {}),
            },
            "model_info": {"id": f"{name}-id", **(base_model if declared_in == "model_info" else {})},
        }

    router: Final = Router(
        model_list=[deployment("plain", {}), deployment("priced-as-breakpoint-model", {"base_model": "gpt-99.0-qa"})],
        num_retries=0,
    )

    async def sent_body(name: str) -> object:
        await _send_unmarked_system_prompt(router, name, entrypoint)
        return json.loads(upstream.calls.last.request.content)

    assert await sent_body("priced-as-breakpoint-model") == await sent_body("plain")


def test_a_routed_call_honors_a_register_model_breakpoint_opt_out_made_under_the_provider_prefixed_name() -> None:
    from litellm.utils import catalog_with_runtime_registrations

    model: Final = next(
        key
        for key, entry in catalog_with_runtime_registrations().items()
        if entry.get("litellm_provider") == "openai" and entry.get("supports_prompt_cache_breakpoint") is True
    )
    litellm.register_model({f"openai/{model}": {"supports_prompt_cache_breakpoint": False}})

    assert supports_openai_prompt_cache_breakpoint(model, "openai", {"id": "plain-id"}) is False


_APPLICATION_INFERENCE_PROFILE: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/qa"


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "expected"),
    [
        ("us.anthropic.claude-sonnet-5-5", "bedrock", False),
        ("converse/us.anthropic.claude-sonnet-5-5", "bedrock", False),
        ("invoke/us.anthropic.claude-sonnet-5-5", "bedrock", False),
        ("converse_like/us.anthropic.claude-sonnet-5-5", "bedrock", False),
        ("openai/gpt-oss-120b", "bedrock", False),
        ("moonshotai.kimi-k3", "bedrock", False),
        (_APPLICATION_INFERENCE_PROFILE, "bedrock", False),
        ("claude-sonnet-5-5", "anthropic", False),
        ("claude-sonnet-5-5", "azure_ai", False),
        ("claude-sonnet-5-5", "vertex_ai", False),
        ("gemini-3-pro", "gemini", False),
        ("qa-custom-model", "qa-custom-handler", False),
        ("qa-shared-gpt-deployment", "azure_ai", True),
        ("my-custom-deployment", "azure", True),
        ("qa-mantle-model", "bedrock_mantle", True),
        ("anthropic/qa-gateway-claude", "openrouter", False),
        ("qa-downstream-claude", "litellm_proxy", False),
        ("qa-self-hosted-model", "hosted_vllm", False),
    ],
)
def test_a_declared_breakpoint_flag_picks_openais_dialect_only_where_the_request_goes_out_openai_shaped(
    model: str, custom_llm_provider: str, expected: bool
) -> None:
    assert (
        AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            model, custom_llm_provider, model_info={"supports_prompt_cache_breakpoint": True}
        )
        is expected
    )


def test_a_gateway_deployment_declaring_the_flag_picks_openais_dialect_for_a_model_the_cost_map_lists_there() -> None:
    litellm.register_model({"openrouter/qa-listed-gpt": {"litellm_provider": "openrouter", "mode": "chat"}})

    assert [
        AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            model, "openrouter", model_info={"supports_prompt_cache_breakpoint": True}
        )
        for model in ("qa-listed-gpt", "qa-unlisted-gpt")
    ] == [True, False]


def test_a_gateway_deployment_declaring_the_flag_picks_openais_dialect_when_its_model_info_lists_that_provider() -> (
    None
):
    assert [
        AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            "qa-self-hosted-gpt",
            "hosted_vllm",
            model_info={"supports_prompt_cache_breakpoint": True, "litellm_provider": listed_provider},
        )
        for listed_provider in ("hosted_vllm", "openrouter")
    ] == [True, False]


def test_a_custom_handler_provider_declaring_the_flag_keeps_the_anthropic_mark() -> None:
    litellm.register_model({"qa-custom-handler/qa-model": {"litellm_provider": "qa-custom-handler", "mode": "chat"}})

    assert (
        AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            "qa-model", "qa-custom-handler", model_info={"supports_prompt_cache_breakpoint": True}
        )
        is False
    )


def test_a_routed_deployment_without_its_own_flag_reads_a_register_model_opt_in_but_not_a_siblings() -> None:
    litellm.register_model(
        {"azure_ai/qa-registered-gpt": {"litellm_provider": "azure_ai", "supports_prompt_cache_breakpoint": True}}
    )
    Router(
        model_list=[
            {
                "model_name": "qa-opted-in-sibling",
                "litellm_params": {"model": "azure_ai/qa-sibling-gpt", "api_base": "https://qa.services.ai.azure.com"},
                "model_info": {"id": "qa-opted-in-sibling-id", "supports_prompt_cache_breakpoint": True},
            }
        ]
    )

    assert [
        AnthropicCacheControlHook.targets_openai_prompt_cache_breakpoint(
            model, "azure_ai", model_info={"id": "qa-flagless-id"}
        )
        for model in ("qa-registered-gpt", "qa-sibling-gpt")
    ] == [True, False]


@pytest.mark.parametrize(
    ("entrypoint", "injection_points"),
    [
        ("completion", [{"location": "message", "role": "system"}]),
        ("acompletion", [{"location": "message", "role": "system"}]),
        ("aresponses", [{"location": "message", "role": "system"}]),
        ("aresponses-client-marked", None),
    ],
)
async def test_an_azure_custom_deployment_declaring_the_breakpoint_flag_gets_openais_breakpoint(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    injection_points: list[dict[str, str]] | None,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    azure: Final = respx_mock.post(host="qa-azure.openai.azure.com").mock(
        side_effect=lambda request: Response(
            200,
            json=dict(
                _FOUNDRY_RESPONSES_ROUTE[1] if request.url.path.endswith("/responses") else _FOUNDRY_CHAT_ROUTE[1]
            ),
        )
    )
    deployment_params: Final = {
        "model": "azure/my-custom-deployment",
        "api_base": "https://qa-azure.openai.azure.com",
        "api_key": "azure-test-key",
        "api_version": "2025-04-01-preview",
    }
    router: Final = Router(
        model_list=[
            {
                "model_name": "custom-azure",
                "litellm_params": (
                    deployment_params
                    if injection_points is None
                    else {**deployment_params, "cache_control_injection_points": injection_points}
                ),
                "model_info": {"id": "custom-azure-id", "supports_prompt_cache_breakpoint": True},
            }
        ],
        num_retries=0,
    )
    client_marked_system_prompt: Final = {
        "role": "system",
        "content": [{"type": "input_text", "text": "stable", "cache_control": {"type": "ephemeral"}}],
    }

    match entrypoint:
        case "aresponses-client-marked":
            await router.aresponses(
                model="custom-azure", input=[client_marked_system_prompt, {"role": "user", "content": "hi"}]
            )
        case _:
            await _send_unmarked_system_prompt(router, "custom-azure", entrypoint)

    body: Final = azure.calls.last.request.content
    assert (b"prompt_cache_breakpoint" in body, b"cache_control" in body) == (True, False)


_BEDROCK_CONVERSE_REPLY: Final = MappingProxyType(
    {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
    }
)


@pytest.mark.parametrize(
    ("entrypoint", "expected_system"),
    [
        ("completion", [{"text": "stable"}, {"cachePoint": {"type": "default"}}]),
        ("acompletion", [{"text": "stable"}, {"cachePoint": {"type": "default"}}]),
    ],
)
async def test_a_bedrock_claude_deployment_declaring_the_breakpoint_flag_keeps_bedrocks_own_cache_marks(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, entrypoint: str, expected_system: list[object]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    bedrock: Final = respx_mock.post(host="bedrock-runtime.us-east-1.amazonaws.com").mock(
        return_value=Response(200, json=dict(_BEDROCK_CONVERSE_REPLY))
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-on-bedrock",
                "litellm_params": {
                    "model": "bedrock/us.anthropic.claude-sonnet-5-5",
                    "aws_access_key_id": "bedrock-test-key",
                    "aws_secret_access_key": "bedrock-test-secret",
                    "aws_region_name": "us-east-1",
                    "cache_control_injection_points": [{"location": "message", "role": "system"}],
                },
                "model_info": {"id": "claude-on-bedrock-id", "supports_prompt_cache_breakpoint": True},
            }
        ],
        num_retries=0,
    )

    await _send_unmarked_system_prompt(router, "claude-on-bedrock", entrypoint)

    body: Final = bedrock.calls.last.request.content
    assert (json.loads(body)["system"], b"prompt_cache" in body) == (expected_system, False)


def _search_conversation_with(follow_up: dict[str, object]) -> list[AllMessageValues]:
    return [
        cast(AllMessageValues, {"role": "user", "content": "Weather in Paris?"}),
        _replayed_search_call(_SEARCH_CALL),
        cast(AllMessageValues, follow_up),
        cast(AllMessageValues, _GO_ON),
    ]


def _cache_marks_after_injection(messages: list[AllMessageValues]) -> tuple[int, tuple[int, ...]]:
    _, processed, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
        model="anthropic/claude-opus-5-5",
        messages=messages,
        non_default_params={"cache_control_injection_points": [{"location": "message", "role": "user"}]},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )
    return (
        AnthropicCacheControlHook.count_request_cache_breakpoints(messages),
        tuple(_marks_in(message) for message in processed),
    )


@pytest.mark.parametrize(
    ("malformed", "well_formed"),
    [
        pytest.param(
            {**_SEARCH_ANSWER, "tool_call_id": {"id": "srvtoolu_01Search"}},
            {**_SEARCH_ANSWER, "tool_call_id": "toolu_01Unrelated"},
            id="object_tool_call_id",
        ),
        pytest.param(
            {**_SEARCH_ANSWER, "tool_call_id": ["srvtoolu_01Search"]},
            {**_SEARCH_ANSWER, "tool_call_id": "toolu_01Unrelated"},
            id="list_tool_call_id",
        ),
    ],
)
def test_cache_control_hook_reads_a_non_string_answer_id_as_answering_no_tool_call(
    malformed: dict[str, object], well_formed: dict[str, object]
):
    assert _cache_marks_after_injection(_search_conversation_with(malformed)) == _cache_marks_after_injection(
        _search_conversation_with(well_formed)
    )


_DEVELOPER_PREFIX: Final = (
    "Policy handbook rule 8.3: record every backup decision in the tracker within 4 business days."
)
_CLAUDE_ON_CONVERSE: Final = "bedrock/converse/us.anthropic.claude-haiku-5-5"
_OFFLINE_AWS_CREDENTIALS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
        "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
        "aws_region_name": "us-east-1",
    }
)
_CONVERSE_REPLY: Final = MappingProxyType(
    {
        "output": {"message": {"role": "assistant", "content": [{"text": "Rule 8.3."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 30, "outputTokens": 4, "totalTokens": 34},
    }
)


def _converse_route(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(host="bedrock-runtime.us-east-1.amazonaws.com").mock(
        return_value=Response(200, json=dict(_CONVERSE_REPLY))
    )


def _sent_converse_body(route: respx.Route) -> _ConverseBody:
    return _ConverseBody.model_validate_json(route.calls.last.request.content)


@pytest.mark.parametrize(
    "developer_content",
    [
        pytest.param(_DEVELOPER_PREFIX, id="string_content"),
        pytest.param([{"type": "text", "text": _DEVELOPER_PREFIX}], id="text_parts"),
    ],
)
def test_system_injection_point_caches_a_developer_prompt_on_bedrock_converse(
    developer_content: str | list[dict[str, str]], respx_mock: respx.MockRouter
) -> None:
    route: Final = _converse_route(respx_mock)

    litellm.completion(
        model=_CLAUDE_ON_CONVERSE,
        messages=[
            {"role": "developer", "content": developer_content},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        **_OFFLINE_AWS_CREDENTIALS,
    )

    sent: Final = _sent_converse_body(route)
    assert sent.system == ({"text": _DEVELOPER_PREFIX}, {"cachePoint": {"type": "default"}})
    assert _count_converse_cache_points(sent) == 1


def test_auto_prompt_caching_caches_a_developer_prompt_on_bedrock_converse(
    respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    route: Final = _converse_route(respx_mock)

    litellm.completion(
        model=_CLAUDE_ON_CONVERSE,
        messages=[
            {"role": "developer", "content": _DEVELOPER_PREFIX},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        enable_prompt_caching=True,
        **_OFFLINE_AWS_CREDENTIALS,
    )

    assert _sent_converse_body(route).system == ({"text": _DEVELOPER_PREFIX}, {"cachePoint": {"type": "default"}})


@pytest.mark.parametrize(
    "developer_content",
    [
        pytest.param(_DEVELOPER_PREFIX, id="string_content"),
        pytest.param([{"type": "input_text", "text": _DEVELOPER_PREFIX}], id="input_text_parts"),
    ],
)
def test_system_injection_point_caches_a_developer_input_item_on_the_responses_route(
    developer_content: str | list[dict[str, str]], respx_mock: respx.MockRouter
) -> None:
    route: Final = _converse_route(respx_mock)

    litellm.responses(
        model=_CLAUDE_ON_CONVERSE,
        input=[
            {"role": "developer", "content": developer_content},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        store=False,
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        **_OFFLINE_AWS_CREDENTIALS,
    )

    sent: Final = _sent_converse_body(route)
    assert sent.system == ({"text": _DEVELOPER_PREFIX}, {"cachePoint": {"type": "default"}})
    assert _count_converse_cache_points(sent) == 1


def test_system_injection_point_caches_both_a_system_and_a_developer_prompt(respx_mock: respx.MockRouter) -> None:
    route: Final = _converse_route(respx_mock)

    litellm.completion(
        model=_CLAUDE_ON_CONVERSE,
        messages=[
            {"role": "system", "content": "You answer policy questions."},
            {"role": "developer", "content": _DEVELOPER_PREFIX},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        **_OFFLINE_AWS_CREDENTIALS,
    )

    assert _sent_converse_body(route).system == (
        {"text": "You answer policy questions."},
        {"cachePoint": {"type": "default"}},
        {"text": _DEVELOPER_PREFIX},
        {"cachePoint": {"type": "default"}},
    )


def test_developer_prompts_only_take_the_breakpoints_configured_points_leave_over(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = _converse_route(respx_mock)

    litellm.completion(
        model=_CLAUDE_ON_CONVERSE,
        messages=[
            {"role": "system", "content": "You answer policy questions."},
            *({"role": "developer", "content": f"{_DEVELOPER_PREFIX} Note {note}."} for note in range(3)),
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        cache_control_injection_points=[
            {"location": "message", "role": "system"},
            {"location": "message", "index": -1},
        ],
        **_OFFLINE_AWS_CREDENTIALS,
    )

    sent: Final = _sent_converse_body(route)
    assert sent.messages[-1].content[-1] == {"cachePoint": {"type": "default"}}
    assert _count_converse_cache_points(sent) == 4


_WEATHER_TOOL: Final = MappingProxyType(
    {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
)
_ONE_HOUR: Final = MappingProxyType({"type": "ephemeral", "ttl": "1h"})


@pytest.mark.parametrize(
    ("question_mark", "tool_mark", "other_points", "point_control", "caches_the_developer_prompt"),
    [
        pytest.param({"type": "ephemeral"}, None, (), None, True, id="same_ttl"),
        pytest.param(dict(_ONE_HOUR), None, (), None, False, id="one_hour_question_after_the_prompt"),
        pytest.param(
            None,
            {"type": "ephemeral", "ttl": "5m"},
            (),
            dict(_ONE_HOUR),
            False,
            id="one_hour_prompt_after_a_five_minute_tool",
        ),
        pytest.param(
            None,
            None,
            ({"location": "tool_config"},),
            dict(_ONE_HOUR),
            False,
            id="one_hour_prompt_after_the_tool_config_point",
        ),
    ],
)
def test_system_injection_point_leaves_a_developer_prompt_unmarked_when_its_mark_would_mix_ttls(
    question_mark: dict[str, str] | None,
    tool_mark: dict[str, str] | None,
    other_points: tuple[dict[str, str], ...],
    point_control: dict[str, str] | None,
    caches_the_developer_prompt: bool,
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = _converse_route(respx_mock)
    question_part: Final = {"type": "text", "text": "Which rule covers backups?"}

    litellm.completion(
        model=_CLAUDE_ON_CONVERSE,
        messages=[
            {"role": "developer", "content": [{"type": "text", "text": _DEVELOPER_PREFIX}]},
            {
                "role": "user",
                "content": [
                    question_part if question_mark is None else {**question_part, "cache_control": question_mark}
                ],
            },
        ],
        tools=[dict(_WEATHER_TOOL) if tool_mark is None else {**_WEATHER_TOOL, "cache_control": tool_mark}],
        cache_control_injection_points=[
            *other_points,
            {"location": "message", "role": "system", "control": point_control},
        ],
        **_OFFLINE_AWS_CREDENTIALS,
    )

    assert _sent_converse_body(route).system == (
        ({"text": _DEVELOPER_PREFIX}, {"cachePoint": {"type": "default"}})
        if caches_the_developer_prompt
        else ({"text": _DEVELOPER_PREFIX},)
    )



_TOOL_WITH_A_CACHE_CONTROL_ARGUMENT: Final = MappingProxyType(
    {
        "type": "function",
        "function": {
            "name": "set_cache_policy",
            "parameters": {"type": "object", "properties": {"cache_control": {"type": "string"}}},
        },
    }
)


@pytest.mark.parametrize(
    ("developer_mark", "points"),
    [
        pytest.param(dict(_ONE_HOUR), None, id="client_mark"),
        pytest.param(
            None, [{"location": "message", "role": "system", "control": dict(_ONE_HOUR)}], id="injection_point"
        ),
    ],
)
def test_one_hour_developer_prompt_stays_cached_beside_a_tool_argument_named_cache_control(
    developer_mark: dict[str, str] | None,
    points: list[dict[str, object]] | None,
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = _converse_route(respx_mock)
    developer: Final = {"role": "developer", "content": _DEVELOPER_PREFIX}

    litellm.completion(
        model=_CLAUDE_ON_CONVERSE,
        messages=[
            developer if developer_mark is None else {**developer, "cache_control": developer_mark},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        tools=[dict(_TOOL_WITH_A_CACHE_CONTROL_ARGUMENT)],
        cache_control_injection_points=points,
        **_OFFLINE_AWS_CREDENTIALS,
    )

    assert _sent_converse_body(route).system == (
        {"text": _DEVELOPER_PREFIX},
        {"cachePoint": {"type": "default", "ttl": "1h"}},
    )


_FIVE_MINUTES: Final = MappingProxyType({"type": "ephemeral", "ttl": "5m"})
_FIVE_MINUTE_TOOL: Final = MappingProxyType({**_WEATHER_TOOL, "cache_control": dict(_FIVE_MINUTES)})


@pytest.mark.parametrize(
    ("outside_fields", "keeps_the_mark"),
    [
        pytest.param(
            {"tools": [dict(_TOOL_WITH_A_CACHE_CONTROL_ARGUMENT)]}, True, id="tool_argument_named_cache_control"
        ),
        pytest.param(
            {
                "tools": [
                    {**_WEATHER_TOOL, "function": {**_WEATHER_TOOL["function"], "cache_control": dict(_FIVE_MINUTES)}}
                ]
            },
            False,
            id="mark_under_the_tool_function",
        ),
        pytest.param({"cache_control": dict(_FIVE_MINUTES)}, False, id="top_level_mark"),
        pytest.param({"extra_body": {"cache_control": dict(_FIVE_MINUTES)}}, False, id="envelope_top_level_mark"),
        pytest.param(
            {"tools": [dict(_WEATHER_TOOL)], "extra_body": {"tools": [dict(_FIVE_MINUTE_TOOL)]}},
            False,
            id="envelope_tool_mark",
        ),
        pytest.param(
            {"tools": [dict(_FIVE_MINUTE_TOOL)], "extra_body": {"tools": [dict(_WEATHER_TOOL)]}},
            True,
            id="tool_mark_the_envelope_replaces",
        ),
    ],
)
def test_one_hour_developer_mark_follows_the_ttls_of_the_marks_sent_outside_the_messages(
    outside_fields: dict[str, object], keeps_the_mark: bool
) -> None:
    developer: Final = {"role": "developer", "content": _DEVELOPER_PREFIX}
    question: Final = {"role": "user", "content": "Which rule covers backups?"}
    marked_developer: Final = {**developer, "cache_control": dict(_ONE_HOUR)}

    kept: Final = developer_messages_within_the_cache_limits(
        cast(list[AllMessageValues], [marked_developer, question]), MappingProxyType(outside_fields)
    )

    assert list(kept) == [marked_developer if keeps_the_mark else developer, question]


def _server_search_replaying(results_field: str) -> dict[str, object]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "srvtoolu_backup_rules",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "backup rules"}'},
            }
        ],
        "provider_specific_fields": {
            results_field: [
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_backup_rules",
                    "content": [],
                    "cache_control": dict(_ONE_HOUR),
                }
            ]
        },
    }


@pytest.mark.parametrize(
    ("earlier_turns", "outside_fields"),
    [
        pytest.param([_server_search_replaying("web_search_results")], {}, id="replayed_web_search_result"),
        pytest.param([_server_search_replaying("tool_results")], {}, id="replayed_server_tool_result"),
        pytest.param(
            [],
            {
                "extra_body": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Which rule covers backups?", "cache_control": dict(_ONE_HOUR)}
                            ],
                        }
                    ]
                }
            },
            id="envelope_messages",
        ),
    ],
)
def test_five_minute_developer_mark_is_dropped_before_a_one_hour_mark_the_provider_receives(
    earlier_turns: list[dict[str, object]], outside_fields: dict[str, object]
) -> None:
    developer: Final = {"role": "developer", "content": _DEVELOPER_PREFIX}
    turns: Final = [*earlier_turns, {"role": "user", "content": "Which rule covers backups?"}]

    kept: Final = developer_messages_within_the_cache_limits(
        cast(list[AllMessageValues], [{**developer, "cache_control": dict(_FIVE_MINUTES)}, *turns]),
        MappingProxyType(outside_fields),
    )

    assert list(kept) == [developer, *turns]


def test_system_injection_point_marks_a_developer_prompt_for_openai_prompt_cache_breakpoints(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "chatcmpl-developer-prefix",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-5.6",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Rule 8.3."}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34},
            },
        )
    )

    litellm.completion(
        model="gpt-5.6",
        messages=[
            {"role": "developer", "content": _DEVELOPER_PREFIX},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        api_key="<API_KEY>",
    )

    assert json.loads(route.calls.last.request.content)["messages"] == [
        {
            "role": "system",
            "content": [{"type": "text", "text": _DEVELOPER_PREFIX, "prompt_cache_breakpoint": {"mode": "explicit"}}],
        },
        {"role": "user", "content": "Which rule covers backups?"},
    ]


_GEMINI_HOST: Final = "generativelanguage.googleapis.com"
_GEMINI_REPLY: Final = MappingProxyType(
    {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": "Rule 8.3."}]}, "finishReason": "STOP", "index": 0}
        ],
        "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 4, "totalTokenCount": 34},
    }
)


@pytest.mark.parametrize(
    ("prompt_role", "opens_a_context_cache"),
    [pytest.param("system", True, id="system_prompt"), pytest.param("developer", False, id="developer_prompt")],
)
def test_system_injection_point_leaves_a_gemini_developer_prompt_out_of_context_caching(
    prompt_role: str, opens_a_context_cache: bool, respx_mock: respx.MockRouter
) -> None:
    respx_mock.get(host=_GEMINI_HOST, path__regex=r"/cachedContents$").mock(
        return_value=Response(200, json={"cachedContents": []})
    )
    create_cache: Final = respx_mock.post(host=_GEMINI_HOST, path__regex=r"/cachedContents$").mock(
        return_value=Response(
            200, json={"name": "cachedContents/developer-prefix", "usageMetadata": {"totalTokenCount": 9000}}
        )
    )
    respx_mock.post(host=_GEMINI_HOST, path__regex=r":generateContent$").mock(
        return_value=Response(200, json=dict(_GEMINI_REPLY))
    )

    litellm.completion(
        model="gemini/gemini-3.8-flash",
        messages=[
            {"role": prompt_role, "content": " ".join(itertools.repeat(_DEVELOPER_PREFIX, 600))},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        api_key="offline-gemini-key",
    )

    assert create_cache.called is opens_a_context_cache


_LONG_DEVELOPER_PREFIX: Final = " ".join(itertools.repeat(_DEVELOPER_PREFIX, 600))
_VERTEX_ENDPOINT_HOST: Final = "us-central1-aiplatform.googleapis.com"


def test_system_injection_point_leaves_a_developer_prompt_on_a_gemini_tuned_vertex_endpoint_uncached(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from google.oauth2.credentials import Credentials

    from litellm.main import vertex_chat_completion

    monkeypatch.setitem(
        vertex_chat_completion._credentials_project_mapping,
        ("offline-vertex-credentials", "offline-project"),
        (Credentials(token="offline-vertex-token"), "offline-project"),
    )
    respx_mock.get(host=_VERTEX_ENDPOINT_HOST, path__regex=r"/cachedContents$").mock(
        return_value=Response(200, json={"cachedContents": []})
    )
    create_cache: Final = respx_mock.post(host=_VERTEX_ENDPOINT_HOST, path__regex=r"/cachedContents$").mock(
        return_value=Response(
            200, json={"name": "cachedContents/developer-prefix", "usageMetadata": {"totalTokenCount": 9000}}
        )
    )
    respx_mock.post(host=_VERTEX_ENDPOINT_HOST, path__regex=r":generateContent$").mock(
        return_value=Response(200, json=dict(_GEMINI_REPLY))
    )

    litellm.completion(
        model="vertex_ai/4965075652664360960",
        base_model="gemini-3.8-flash",
        messages=[
            {"role": "developer", "content": _LONG_DEVELOPER_PREFIX},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        vertex_project="offline-project",
        vertex_location="us-central1",
        vertex_credentials="offline-vertex-credentials",
        max_retries=0,
    )

    assert not create_cache.called


def test_system_injection_point_caches_a_developer_prompt_on_vertex_claude(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from google.oauth2.credentials import Credentials

    from litellm.main import vertex_partner_models_chat_completion

    monkeypatch.setitem(
        vertex_partner_models_chat_completion._credentials_project_mapping,
        ("offline-vertex-credentials", "offline-project"),
        (Credentials(token="offline-vertex-token"), "offline-project"),
    )
    route: Final = respx_mock.post(host="us-east5-aiplatform.googleapis.com", path__regex=r":rawPredict$").mock(
        return_value=Response(
            200,
            json={
                "id": "msg_developer_prefix",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "Rule 8.3."}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 30, "output_tokens": 4},
            },
        )
    )

    litellm.completion(
        model="vertex_ai/claude-haiku-5-5",
        messages=[
            {"role": "developer", "content": _DEVELOPER_PREFIX},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        vertex_project="offline-project",
        vertex_location="us-east5",
        vertex_credentials="offline-vertex-credentials",
        max_retries=0,
    )

    assert json.loads(route.calls.last.request.content)["system"] == [
        {"type": "text", "text": _DEVELOPER_PREFIX, "cache_control": {"type": "ephemeral"}}
    ]


_GATEWAY_URL: Final = "https://gateway.invalid/chat/completions"


@pytest.mark.parametrize(
    ("model", "url", "deployment_fields"),
    [
        pytest.param(
            "openrouter/google/gemini-3.8-flash",
            "https://openrouter.ai/api/v1/chat/completions",
            {},
            id="openrouter",
        ),
        pytest.param("litellm_proxy/gemini-3.8-flash", _GATEWAY_URL, {}, id="litellm_proxy"),
        pytest.param(
            "litellm_proxy/team-assistant",
            _GATEWAY_URL,
            {"base_model": "gemini/gemini-3.8-flash"},
            id="gateway_alias_base_model",
        ),
        pytest.param(
            "litellm_proxy/team-assistant",
            _GATEWAY_URL,
            {"model_info": {"base_model": "gemini/gemini-3.8-flash"}},
            id="gateway_alias_model_info_base_model",
        ),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["completion", "acompletion"])
@pytest.mark.asyncio
async def test_system_injection_point_leaves_a_developer_prompt_for_a_routed_gemini_model_unmarked(
    model: str,
    url: str,
    deployment_fields: dict[str, object],
    asynchronous: bool,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(url).mock(
        return_value=Response(
            200,
            json={
                "id": "chatcmpl-developer-prefix",
                "object": "chat.completion",
                "created": 0,
                "model": "gemini-3.8-flash",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Rule 8.3."}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34},
            },
        )
    )

    request: Final = {
        "model": model,
        "messages": [
            {"role": "developer", "content": _DEVELOPER_PREFIX},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        "cache_control_injection_points": [{"location": "message", "role": "system"}],
        "api_key": "offline-key",
        "api_base": url.removesuffix("/chat/completions"),
        **deployment_fields,
    }
    if asynchronous:
        await litellm.acompletion(**request)
    else:
        litellm.completion(**request)

    assert "cache_control" not in route.calls.last.request.content.decode()


def test_system_injection_point_marks_a_developer_prompt_for_a_gemini_row_the_cost_map_lists_on_openrouter(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.register_model(
        {
            "openrouter/google/gemini-qa-listed": {
                "litellm_provider": "openrouter",
                "mode": "chat",
                "supports_prompt_caching": True,
            }
        }
    )
    route: Final = respx_mock.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "chatcmpl-developer-prefix",
                "object": "chat.completion",
                "created": 0,
                "model": "google/gemini-qa-listed",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Rule 8.3."}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34},
            },
        )
    )

    litellm.completion(
        model="openrouter/google/gemini-qa-listed",
        messages=[
            {"role": "developer", "content": _DEVELOPER_PREFIX},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        cache_control_injection_points=[{"location": "message", "role": "system"}],
        api_key="<API_KEY>",
    )

    assert json.loads(route.calls.last.request.content)["messages"][0] == {
        "role": "system",
        "content": [{"type": "text", "text": _DEVELOPER_PREFIX, "cache_control": {"type": "ephemeral"}}],
    }


@pytest.mark.parametrize(
    "deployment_fields",
    [
        pytest.param({"base_model": "anthropic/claude-haiku-5-5"}, id="base_model"),
        pytest.param({"model_info": {"base_model": "anthropic/claude-haiku-5-5"}}, id="model_info_base_model"),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["completion", "acompletion"])
@pytest.mark.asyncio
async def test_system_injection_point_marks_a_developer_prompt_for_a_gateway_alias_with_a_claude_base_model(
    deployment_fields: dict[str, object],
    asynchronous: bool,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(_GATEWAY_URL).mock(
        return_value=Response(
            200,
            json={
                "id": "chatcmpl-developer-prefix",
                "object": "chat.completion",
                "created": 0,
                "model": "claude-haiku-5-5",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Rule 8.3."}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34},
            },
        )
    )

    request: Final = {
        "model": "litellm_proxy/team-assistant",
        "messages": [
            {"role": "developer", "content": _DEVELOPER_PREFIX},
            {"role": "user", "content": "Which rule covers backups?"},
        ],
        "cache_control_injection_points": [{"location": "message", "role": "system"}],
        "api_key": "offline-key",
        "api_base": _GATEWAY_URL.removesuffix("/chat/completions"),
        **deployment_fields,
    }
    if asynchronous:
        await litellm.acompletion(**request)
    else:
        litellm.completion(**request)

    assert json.loads(route.calls.last.request.content)["messages"][0] == {
        "role": "system",
        "content": _DEVELOPER_PREFIX,
        "cache_control": {"type": "ephemeral"},
    }


def test_cache_control_as_prompt_cache_breakpoints_leaves_unmarked_parts_with_non_string_keys_alone() -> None:
    unmarked_part: Final = {"type": "text", "text": "Context", 1: "ignored"}
    message: Final = cast(
        AllMessageValues,
        {
            "role": "user",
            "content": [
                unmarked_part,
                {"type": "text", "text": "Stable prefix", "cache_control": {"type": "ephemeral"}},
            ],
        },
    )  # cast-ok: a chat caller passing a Python dict may use keys JSON cannot carry

    renamed: Final = AnthropicCacheControlHook.cache_control_as_prompt_cache_breakpoints(message)

    assert renamed["content"] == [
        unmarked_part,
        {"type": "text", "text": "Stable prefix", "prompt_cache_breakpoint": {"mode": "explicit"}},
    ]
