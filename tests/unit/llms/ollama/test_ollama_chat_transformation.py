import asyncio
import inspect
import itertools
import logging
import os
import sys
import traceback
from datetime import datetime, timezone
from typing import Final, cast

import httpx
import pytest
import respx
from pydantic import BaseModel

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../.."))
)

from litellm.llms.ollama.chat.transformation import (
    OllamaChatConfig,
    OllamaChatCompletionResponseIterator,
)

from litellm.types.llms.openai import AllMessageValues
from litellm.utils import get_llm_provider, get_optional_params

import json
from unittest.mock import ANY, MagicMock, patch

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    Choices,
    EmbeddingResponse,
    Message,
    ModelResponse,
    ModelResponseStream,
)
from unittest import mock


class TestEvent(BaseModel):
    name: str
    value: int


class TestOllamaChatConfigResponseFormat:
    def test_get_optional_params_with_pydantic_model(self):
        optional_params = get_optional_params(
            model="ollama_chat/test-model",
            response_format=TestEvent,
            custom_llm_provider="ollama_chat",
        )
        print(f"optional_params: {optional_params}")

        assert "format" in optional_params
        transformed_format = optional_params["format"]

        expected_schema_structure = TestEvent.model_json_schema()
        transformed_format.pop("additionalProperties")

        assert (
            transformed_format == expected_schema_structure
        ), f"Transformed schema does not match expected. Got: {transformed_format}, Expected: {expected_schema_structure}"

    def test_map_openai_params_with_dict_json_schema(self):
        config = OllamaChatConfig()

        direct_schema = TestEvent.model_json_schema()
        response_format_dict = {
            "type": "json_schema",
            "json_schema": {"schema": direct_schema},
        }

        non_default_params = {"response_format": response_format_dict}

        optional_params = get_optional_params(
            model="ollama_chat/test-model",
            response_format=response_format_dict,
            custom_llm_provider="ollama_chat",
        )

        assert "format" in optional_params
        assert (
            optional_params["format"] == direct_schema
        ), f"Schema from dict did not pass through correctly. Got: {optional_params['format']}, Expected: {direct_schema}"

    def test_map_openai_params_with_json_object(self):
        optional_params = get_optional_params(
            model="ollama_chat/test-model",
            response_format={"type": "json_object"},
            custom_llm_provider="ollama_chat",
        )

        assert "format" in optional_params
        assert (
            optional_params["format"] == "json"
        ), f"Expected 'json' for type 'json_object', got: {optional_params['format']}"

    def test_transform_request_loads_config_parameters(self):
        """Test that transform_request loads config parameters without overriding existing optional_params"""
        # Set config parameters on the class

        litellm.OllamaChatConfig(num_ctx=8000, temperature=0.0)

        try:
            config = OllamaChatConfig()

            # Initial optional_params with existing temperature (should not be overridden)
            optional_params = {"temperature": 0.3}

            # Transform request
            result = config.transform_request(
                model="llama2",
                messages=[{"role": "user", "content": "Hello"}],
                optional_params=optional_params,
                litellm_params={},
                headers={},
            )

            # Verify config values were loaded but existing optional_params were preserved
            assert result["options"]["temperature"] == 0.3  # Should keep existing value
            assert result["options"]["num_ctx"] == 8000  # Should load from config

        finally:
            # Clean up class attributes
            delattr(litellm.OllamaChatConfig, "num_ctx")
            delattr(litellm.OllamaChatConfig, "temperature")

    def test_transform_request_content_list_to_string(self):
        """Test that content list is properly converted to string in transform_request"""
        config = OllamaChatConfig()

        # Test message with content as list containing text
        messages = cast(
            list[AllMessageValues],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hello "},
                        {"type": "text", "text": "world!"},
                    ],
                }
            ],
        )

        result = config.transform_request(
            model="llama2",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        # Verify content was converted to string
        assert len(result["messages"]) == 1
        assert result["messages"][0]["content"] == "Hello world!"
        assert result["messages"][0]["role"] == "user"

    def test_transform_request_content_string_passthrough(self):
        """Test that string content passes through unchanged in transform_request"""
        config = OllamaChatConfig()

        # Test message with content as string
        messages = cast(
            list[AllMessageValues], [{"role": "user", "content": "Hello world!"}]
        )

        result = config.transform_request(
            model="llama2",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        # Verify string content passes through
        assert len(result["messages"]) == 1
        assert result["messages"][0]["content"] == "Hello world!"
        assert result["messages"][0]["role"] == "user"

    def test_transform_request_empty_content_list(self):
        """Test handling of empty content list in transform_request"""
        config = OllamaChatConfig()

        # Test message with empty content list
        messages = cast(list[AllMessageValues], [{"role": "user", "content": []}])

        result = config.transform_request(
            model="llama2",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        # Verify empty content becomes empty string
        assert len(result["messages"]) == 1
        assert result["messages"][0]["content"] == ""
        assert result["messages"][0]["role"] == "user"

    def test_transform_request_image_extraction(self):
        """Test that images are properly extracted from messages in transform_request"""
        config = OllamaChatConfig()

        # Test message with images in content list
        messages = cast(
            list[AllMessageValues],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What's in this image?"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQ..."
                            },
                        },
                    ],
                }
            ],
        )

        result = config.transform_request(
            model="llama2",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        # Verify text content was extracted
        assert len(result["messages"]) == 1
        assert result["messages"][0]["content"] == "What's in this image?"
        assert result["messages"][0]["role"] == "user"

        # Verify image was extracted to images list
        assert "images" in result["messages"][0]
        assert len(result["messages"][0]["images"]) == 1
        # Ollama expects pure base64 data without the data URL prefix
        assert result["messages"][0]["images"][0] == "/9j/4AAQSkZJRgABAQAAAQ..."

    def test_transform_request_multiple_images_extraction(self):
        """Test extraction of multiple images from a single message"""
        config = OllamaChatConfig()

        # Test message with multiple images
        messages = cast(
            list[AllMessageValues],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compare these images:"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,image1data..."
                            },
                        },
                        {"type": "text", "text": " and "},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,image2data..."},
                        },
                    ],
                }
            ],
        )

        result = config.transform_request(
            model="llama2",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        # Verify text content was combined
        assert result["messages"][0]["content"] == "Compare these images: and "

        # Verify both images were extracted
        assert "images" in result["messages"][0]
        assert len(result["messages"][0]["images"]) == 2
        # Ollama expects pure base64 data without the data URL prefix
        assert result["messages"][0]["images"][0] == "image1data..."
        assert result["messages"][0]["images"][1] == "image2data..."

    def test_transform_request_image_url_as_string(self):
        """Test handling of image_url as direct string (edge case)"""
        config = OllamaChatConfig()

        # Test message with image_url as string (edge case from extract_images_from_message)
        messages = cast(
            list[AllMessageValues],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Check this:"},
                        {
                            "type": "image_url",
                            "image_url": "https://example.com/image.jpg",
                        },
                    ],
                }
            ],
        )

        result = config.transform_request(
            model="llama2",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        # Verify image URL was extracted
        assert "images" in result["messages"][0]
        assert len(result["messages"][0]["images"]) == 1
        assert result["messages"][0]["images"][0] == "https://example.com/image.jpg"

    def test_transform_request_no_images_no_images_key(self):
        """Test that messages without images don't have images key"""
        config = OllamaChatConfig()

        # Test message with no images
        messages = cast(
            list[AllMessageValues],
            [{"role": "user", "content": [{"type": "text", "text": "Just text here"}]}],
        )

        result = config.transform_request(
            model="llama2",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        # Verify no images key when no images present
        assert result["messages"][0]["content"] == "Just text here"
        # Since extract_images_from_message returns empty list [] when no images found,
        # and the code checks "if images is not None", an empty list will still be set
        assert "images" in result["messages"][0]
        assert result["messages"][0]["images"] == []


class TestOllamaChatPenaltyParams:
    @pytest.mark.parametrize(
        "sampling_params",
        [
            {"frequency_penalty": 0},
            {"frequency_penalty": 0.5},
            {"presence_penalty": 0},
            {"presence_penalty": 0.5},
            {"frequency_penalty": 0.5, "presence_penalty": 0.2, "repeat_penalty": 1.3},
        ],
    )
    def test_penalties_reach_ollama_under_their_own_names(self, sampling_params: dict[str, float]):
        optional_params: Final = get_optional_params(
            model="test-model",
            custom_llm_provider="ollama_chat",
            **sampling_params,
        )
        request: Final = OllamaChatConfig().transform_request(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        assert request["options"] == sampling_params


class TestOllamaToolCalling:
    """Tests for Ollama tool calling fixes.

    Issue: https://github.com/BerriAI/litellm/issues/18922
    """

    def test_tools_passed_directly_without_capability_check(self):
        """Test that tools are passed directly to Ollama without model capability checks.

        Previously, the code called litellm.get_model_info() which could fail
        when Ollama runs on a remote server, causing a broken fallback.
        Now tools are passed directly - Ollama 0.4+ handles capability detection.
        """
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

        optional_params = get_optional_params(
            model="ollama_chat/qwen3:14b",
            tools=tools,
            custom_llm_provider="ollama_chat",
        )

        # Tools should be passed through directly
        assert "tools" in optional_params
        assert optional_params["tools"] == tools
        # Should NOT trigger the broken fallback
        assert "functions_unsupported_model" not in optional_params
        assert (
            "format" not in optional_params or optional_params.get("format") != "json"
        )

    def test_finish_reason_tool_calls_non_streaming(self):
        """Test that finish_reason is set to 'tool_calls' when tool_calls present.

        Previously, finish_reason was hardcoded to 'stop' even when tool_calls
        were in the response, causing clients to ignore the tool calls.
        """
        import json
        from unittest.mock import MagicMock

        from litellm.types.utils import Choices, Message, ModelResponse

        config = OllamaChatConfig()

        # Simulated Ollama response with tool_calls
        ollama_response = {
            "model": "qwen3:14b",
            "created_at": "2025-01-11T00:00:00.000000Z",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": {"location": "Tokyo"},
                        }
                    }
                ],
            },
            "done": True,
            "prompt_eval_count": 100,
            "eval_count": 50,
        }

        mock_response = MagicMock()
        mock_response.json.return_value = ollama_response
        mock_response.text = json.dumps(ollama_response)

        mock_logging = MagicMock()

        model_response = ModelResponse()
        model_response.choices = [Choices(message=Message(content=""), index=0)]

        result = config.transform_response(
            model="qwen3:14b",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=mock_logging,
            request_data={},
            messages=[{"role": "user", "content": "Weather?"}],
            optional_params={},
            litellm_params={},
            encoding=None,
            api_key=None,
            json_mode=False,
        )

        # finish_reason should be "tool_calls", not "stop"
        assert result.choices[0].finish_reason == "tool_calls"
        assert result.choices[0].message.tool_calls is not None

    def test_finish_reason_stop_when_no_tool_calls(self):
        """Test that finish_reason remains 'stop' when no tool_calls present."""
        config = OllamaChatConfig()

        # Simulated Ollama response without tool_calls
        ollama_response = {
            "model": "qwen3:14b",
            "created_at": "2025-01-11T00:00:00.000000Z",
            "message": {
                "role": "assistant",
                "content": "Hello! How can I help you?",
            },
            "done": True,
            "prompt_eval_count": 100,
            "eval_count": 50,
        }

        mock_response = MagicMock()
        mock_response.json.return_value = ollama_response
        mock_response.text = json.dumps(ollama_response)

        mock_logging = MagicMock()

        model_response = ModelResponse()
        model_response.choices = [Choices(message=Message(content=""), index=0)]

        result = config.transform_response(
            model="qwen3:14b",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=mock_logging,
            request_data={},
            messages=[{"role": "user", "content": "Hello"}],
            optional_params={},
            litellm_params={},
            encoding=None,
            api_key=None,
            json_mode=False,
        )

        # finish_reason should be "stop" (default behavior)
        assert result.choices[0].finish_reason == "stop"
        assert result.choices[0].message.tool_calls is None


class TestOllamaFinishReasonLength:
    """Tests for done_reason 'length' → finish_reason 'length' mapping.

    Ollama returns done_reason='length' when a response is truncated by num_predict
    (max_tokens). Previously finish_reason was hardcoded to 'stop', hiding truncation.
    The Anthropic pass-through adapter then maps OpenAI 'length' → 'max_tokens'.
    """

    def test_finish_reason_length_non_streaming(self):
        """Non-streaming: done_reason='length' must propagate as finish_reason='length'."""
        config = OllamaChatConfig()

        ollama_response = {
            "model": "qwen3:2b",
            "created_at": "2025-01-11T00:00:00.000000Z",
            "message": {
                "role": "assistant",
                "content": "A neural network learns through",
            },
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": 20,
            "eval_count": 20,
        }

        mock_response = MagicMock()
        mock_response.json.return_value = ollama_response
        mock_response.text = json.dumps(ollama_response)

        mock_logging = MagicMock()

        model_response = ModelResponse()
        model_response.choices = [Choices(message=Message(content=""), index=0)]

        result = config.transform_response(
            model="qwen3:2b",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=mock_logging,
            request_data={},
            messages=[{"role": "user", "content": "Explain neural networks."}],
            optional_params={},
            litellm_params={},
            encoding=None,
            api_key=None,
            json_mode=False,
        )

        assert (
            result.choices[0].finish_reason == "length"
        ), f"Expected 'length' when done_reason='length', got '{result.choices[0].finish_reason}'"

    def test_finish_reason_stop_non_streaming(self):
        """Non-streaming: done_reason='stop' (natural finish) must stay 'stop'."""
        config = OllamaChatConfig()

        ollama_response = {
            "model": "qwen3:2b",
            "created_at": "2025-01-11T00:00:00.000000Z",
            "message": {"role": "assistant", "content": "2 + 2 = 4."},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 8,
        }

        mock_response = MagicMock()
        mock_response.json.return_value = ollama_response
        mock_response.text = json.dumps(ollama_response)

        mock_logging = MagicMock()

        model_response = ModelResponse()
        model_response.choices = [Choices(message=Message(content=""), index=0)]

        result = config.transform_response(
            model="qwen3:2b",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=mock_logging,
            request_data={},
            messages=[{"role": "user", "content": "What is 2+2?"}],
            optional_params={},
            litellm_params={},
            encoding=None,
            api_key=None,
            json_mode=False,
        )

        assert (
            result.choices[0].finish_reason == "stop"
        ), f"Expected 'stop' for natural finish, got '{result.choices[0].finish_reason}'"

    def test_finish_reason_length_streaming(self):
        """Streaming: done_reason='length' in final chunk must produce finish_reason='length'."""
        iterator = OllamaChatCompletionResponseIterator(
            streaming_response=iter([]),
            sync_stream=True,
        )

        done_chunk = {
            "model": "qwen3:2b",
            "message": {
                "role": "assistant",
                "content": "A neural network learns through",
            },
            "done": True,
            "done_reason": "length",
        }

        result = iterator.chunk_parser(done_chunk)

        assert (
            result.choices[0].finish_reason == "length"
        ), f"Expected 'length' when done_reason='length', got '{result.choices[0].finish_reason}'"

    def test_finish_reason_stop_streaming(self):
        """Streaming: done_reason='stop' in final chunk must produce finish_reason='stop'."""
        iterator = OllamaChatCompletionResponseIterator(
            streaming_response=iter([]),
            sync_stream=True,
        )

        done_chunk = {
            "model": "qwen3:2b",
            "message": {"role": "assistant", "content": "2 + 2 = 4."},
            "done": True,
            "done_reason": "stop",
        }

        result = iterator.chunk_parser(done_chunk)

        assert (
            result.choices[0].finish_reason == "stop"
        ), f"Expected 'stop' for natural finish, got '{result.choices[0].finish_reason}'"

    def test_finish_reason_tool_calls_streamed_before_done_chunk(self):
        """Streaming: tool_calls arriving mid-stream (not on the done chunk) must
        still produce finish_reason='tool_calls' on the final chunk.

        Regression test for https://github.com/BerriAI/litellm/issues/34692:
        Ollama emits tool_calls in an earlier chunk and the done chunk carries
        none, which left finish_reason at 'stop' and made the Anthropic
        /v1/messages bridge emit stop_reason 'end_turn' instead of 'tool_use'.
        """
        iterator = OllamaChatCompletionResponseIterator(
            streaming_response=iter([]),
            sync_stream=True,
        )

        tool_chunk = {
            "model": "qwen3:8b",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_weather", "arguments": {"city": "San Francisco"}}}
                ],
            },
            "done": False,
        }
        done_chunk = {
            "model": "qwen3:8b",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
        }

        tool_result = iterator.chunk_parser(tool_chunk)
        assert tool_result.choices[0].delta.tool_calls is not None

        done_result = iterator.chunk_parser(done_chunk)
        assert (
            done_result.choices[0].finish_reason == "tool_calls"
        ), f"Expected 'tool_calls' when tool_calls were streamed earlier, got '{done_result.choices[0].finish_reason}'"


class TestOllamaReasoningContentStreaming:
    """Test that reasoning_content is properly extracted from all thinking chunks."""

    def test_multiple_thinking_chunks_all_returned_as_reasoning_content(self):
        """
        Test that more than 2 consecutive thinking chunks are all returned as reasoning_content.

        Previously, the code had a bug where finished_reasoning_content was set to True
        after just 2 chunks with 'thinking', causing subsequent thinking content to be lost.
        """
        iterator = OllamaChatCompletionResponseIterator(
            streaming_response=iter([]),  # Not used in chunk_parser
            sync_stream=True,
        )

        # Simulate 5 consecutive chunks with 'thinking' content
        thinking_chunks = [
            {
                "model": "deepseek-r1",
                "message": {"role": "assistant", "thinking": f"Thinking chunk {i}"},
                "done": False,
            }
            for i in range(1, 6)
        ]

        # Process all thinking chunks
        reasoning_contents = []
        for chunk in thinking_chunks:
            result = iterator.chunk_parser(chunk)
            rc = result.choices[0].delta.reasoning_content
            reasoning_contents.append(rc)

        # ALL chunks should have reasoning_content, not just the first 2
        assert len(reasoning_contents) == 5
        assert reasoning_contents[0] == "Thinking chunk 1"
        assert reasoning_contents[1] == "Thinking chunk 2"
        assert reasoning_contents[2] == "Thinking chunk 3"  # This was previously None
        assert reasoning_contents[3] == "Thinking chunk 4"  # This was previously None
        assert reasoning_contents[4] == "Thinking chunk 5"  # This was previously None

        # Verify none of them are None
        for i, rc in enumerate(reasoning_contents):
            assert rc is not None, f"Chunk {i+1} reasoning_content should not be None"

    def test_thinking_to_content_transition(self):
        """
        Test that transition from thinking to regular content works correctly.
        """
        iterator = OllamaChatCompletionResponseIterator(
            streaming_response=iter([]),
            sync_stream=True,
        )

        # First: thinking chunks
        thinking_chunk = {
            "model": "deepseek-r1",
            "message": {"role": "assistant", "thinking": "Let me think about this..."},
            "done": False,
        }
        result1 = iterator.chunk_parser(thinking_chunk)
        assert (
            result1.choices[0].delta.reasoning_content == "Let me think about this..."
        )
        assert result1.choices[0].delta.content is None

        # Then: regular content chunk
        content_chunk = {
            "model": "deepseek-r1",
            "message": {"role": "assistant", "content": "Here is my answer."},
            "done": False,
        }
        result2 = iterator.chunk_parser(content_chunk)
        assert result2.choices[0].delta.content == "Here is my answer."
        # reasoning_content is not set when there's no thinking in the chunk
        assert getattr(result2.choices[0].delta, "reasoning_content", None) is None

    def test_thinking_and_content_in_same_chunk(self):
        """
        Test that a chunk containing both thinking and content preserves both fields.
        """
        iterator = OllamaChatCompletionResponseIterator(
            streaming_response=iter([]),
            sync_stream=True,
        )

        chunk = {
            "model": "deepseek-r1",
            "message": {
                "role": "assistant",
                "thinking": "Let me reason first.",
                "content": "Final answer.",
            },
            "done": False,
        }

        result = iterator.chunk_parser(chunk)

        assert result.choices[0].delta.reasoning_content == "Let me reason first."
        assert result.choices[0].delta.content == "Final answer."

    def test_streaming_chunks_ignore_inactive_empty_reasoning_fields(self):
        """
        Test that Ollama chunks with inactive empty fields stay in the active delta.
        """
        iterator = OllamaChatCompletionResponseIterator(
            streaming_response=iter([]),
            sync_stream=True,
        )

        chunk = {
            "model": "deepseek-r1",
            "message": {
                "role": "assistant",
                "thinking": "Let me reason first.",
                "content": "",
            },
            "done": False,
        }

        result = iterator.chunk_parser(chunk)

        assert result.choices[0].delta.reasoning_content == "Let me reason first."
        assert result.choices[0].delta.content is None
        assert iterator.finished_reasoning_content is False

        content_chunk = {
            "model": "deepseek-r1",
            "message": {
                "role": "assistant",
                "thinking": "",
                "content": "Final answer.",
            },
            "done": False,
        }

        result = iterator.chunk_parser(content_chunk)

        assert getattr(result.choices[0].delta, "reasoning_content", None) is None
        assert result.choices[0].delta.content == "Final answer."
        assert iterator.finished_reasoning_content is True

    def test_think_tags_in_content(self):
        """
        Test that <think> tags embedded in content are properly parsed.
        """
        iterator = OllamaChatCompletionResponseIterator(
            streaming_response=iter([]),
            sync_stream=True,
        )

        # Content with <think> tag
        chunk1 = {
            "model": "deepseek-r1",
            "message": {
                "role": "assistant",
                "content": "<think>I need to analyze this",
            },
            "done": False,
        }
        result1 = iterator.chunk_parser(chunk1)
        assert result1.choices[0].delta.reasoning_content == "I need to analyze this"
        assert result1.choices[0].delta.content is None

        # Content with </think> tag (end of thinking)
        chunk2 = {
            "model": "deepseek-r1",
            "message": {"role": "assistant", "content": "</think>The answer is 42."},
            "done": False,
        }
        result2 = iterator.chunk_parser(chunk2)
        assert result2.choices[0].delta.content == "The answer is 42."
        # reasoning_content is not set when it's regular content
        assert getattr(result2.choices[0].delta, "reasoning_content", None) is None

    def test_done_chunk_with_thinking(self):
        """
        Test that the final chunk with done=True and thinking content works.
        """
        iterator = OllamaChatCompletionResponseIterator(
            streaming_response=iter([]),
            sync_stream=True,
        )

        # Final chunk with thinking
        done_chunk = {
            "model": "deepseek-r1",
            "message": {"role": "assistant", "thinking": "Final thought"},
            "done": True,
            "done_reason": "stop",
        }
        result = iterator.chunk_parser(done_chunk)
        assert result.choices[0].delta.reasoning_content == "Final thought"
        assert result.choices[0].finish_reason == "stop"


class TestOllamaToolCallTransformation:
    @pytest.mark.parametrize("stream", [False, True])
    def test_transform_request_keeps_parallel_call_ids_paired_with_results(self, stream: bool):
        config: Final = OllamaChatConfig()
        messages: Final = cast(
            list[AllMessageValues],
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_first",
                            "type": "function",
                            "function": {
                                "name": "read_fixture",
                                "arguments": '{"path": "first.txt"}',
                            },
                        },
                        {
                            "id": "call_second",
                            "type": "function",
                            "function": {
                                "name": "read_fixture",
                                "arguments": '{"path": "second.txt"}',
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_second",
                    "content": "second result",
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_first",
                    "content": "first result",
                },
            ],
        )

        result: Final = config.transform_request(
            model="ollama_chat/test-model",
            messages=messages,
            optional_params={"stream": stream},
            litellm_params={},
            headers={},
        )

        assert result["messages"][0]["tool_calls"] == [
            {
                "id": "call_first",
                "function": {"name": "read_fixture", "arguments": {"path": "first.txt"}},
            },
            {
                "id": "call_second",
                "function": {"name": "read_fixture", "arguments": {"path": "second.txt"}},
            },
        ]
        assert [message.get("tool_call_id") for message in result["messages"][1:]] == [
            "call_second",
            "call_first",
        ]

    def test_transform_request_does_not_invent_an_id_for_an_unidentified_call(self):
        config: Final = OllamaChatConfig()
        messages: Final = cast(
            list[AllMessageValues],
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": None,
                            "type": "function",
                            "function": {"name": "read_fixture", "arguments": "{}"},
                        }
                    ],
                }
            ],
        )

        result: Final = config.transform_request(
            model="ollama_chat/test-model",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        assert result["messages"][0]["tool_calls"] == [{"function": {"name": "read_fixture", "arguments": {}}}]

    def test_transform_request_preserves_tool_calls(self):
        """
        tool_calls on assistant messages must survive transform_request.
        Previously the translated OllamaToolCall list was built but never
        copied into the outgoing OllamaChatCompletionMessage, so Ollama
        received {role: assistant, content: ''} with no tool_calls and
        the model re-issued the same call on every turn.
        Regression: https://github.com/BerriAI/litellm/issues/26094
        """
        config = OllamaChatConfig()
        messages = cast(
            list[AllMessageValues],
            [
                {"role": "user", "content": "What's the weather in SF?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_abc123",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location": "San Francisco, CA"}',
                            },
                        }
                    ],
                },
            ],
        )

        result = config.transform_request(
            model="gemma4:27b",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        assistant_msg = result["messages"][1]
        assert "tool_calls" in assistant_msg, "tool_calls must be forwarded to Ollama"
        assert len(assistant_msg["tool_calls"]) == 1
        tc = assistant_msg["tool_calls"][0]
        assert tc["function"]["name"] == "get_weather"
        assert tc["function"]["arguments"] == {"location": "San Francisco, CA"}

    def test_transform_request_forwards_tool_call_id(self):
        """
        tool_call_id on role:tool messages must be forwarded so Ollama can
        resolve the tool name from the conversation history.
        Regression: https://github.com/BerriAI/litellm/issues/26094
        """
        config = OllamaChatConfig()
        messages = cast(
            list[AllMessageValues],
            [
                {"role": "user", "content": "What's the weather in SF?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_abc123",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location": "San Francisco, CA"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_abc123",
                    "content": "Sunny, 72°F",
                },
            ],
        )

        result = config.transform_request(
            model="gemma4:27b",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

        tool_msg = result["messages"][2]
        assert tool_msg["role"] == "tool"
        assert tool_msg["content"] == "Sunny, 72°F"
        assert "tool_call_id" in tool_msg, "tool_call_id must be forwarded to Ollama"
        assert tool_msg["tool_call_id"] == "call_abc123"

    @staticmethod
    def _replayed_history(arguments: object) -> list[AllMessageValues]:
        return cast(
            list[AllMessageValues],
            [
                {"role": "user", "content": "Read a.rs and b.rs"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_abc123",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": arguments},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_abc123", "content": "fn main() {}"},
            ],
        )

    @pytest.mark.parametrize(
        ("arguments", "expected"),
        [
            ("", {}),
            (None, {}),
            ("null", {}),
            ('{"path": "a.rs"', {"path": "a.rs"}),
            ('{"path": "a.rs", "limit": 2}', {"path": "a.rs", "limit": 2}),
            ({"path": "a.rs"}, {"path": "a.rs"}),
        ],
        ids=["empty", "null", "null_string", "truncated", "non_string_value", "object"],
    )
    def test_replayed_tool_call_arguments_are_forwarded_as_an_object(self, arguments: object, expected: object):
        result: Final = OllamaChatConfig().transform_request(
            model="qwen3:8b",
            messages=self._replayed_history(arguments),
            optional_params={},
            litellm_params={},
            headers={},
        )

        assert result["messages"][1]["tool_calls"] == [
            {"id": "call_abc123", "function": {"name": "read_file", "arguments": expected}}
        ]

    def test_replayed_glued_tool_call_is_split_into_calls_that_each_have_a_tool_result(self):
        result: Final = OllamaChatConfig().transform_request(
            model="qwen3:8b",
            messages=self._replayed_history('{"path": "a.rs"}{"path": "b.rs"}'),
            optional_params={},
            litellm_params={},
            headers={},
        )

        tool_calls: Final = result["messages"][1]["tool_calls"]
        call_ids: Final = [tool_call["id"] for tool_call in tool_calls]
        assert [tool_call["function"] for tool_call in tool_calls] == [
            {"name": "read_file", "arguments": {"path": "a.rs"}},
            {"name": "read_file", "arguments": {"path": "b.rs"}},
        ]
        assert call_ids[0] == "call_abc123"
        assert len(set(call_ids)) == 2
        assert [
            (message["role"], message["tool_call_id"], message["content"]) for message in result["messages"][2:]
        ] == [("tool", call_id, "fn main() {}") for call_id in call_ids]

    @pytest.mark.parametrize(
        ("arguments", "expected"),
        [('{"path": "a.rs"}{"path": "a.rs"}', {"path": "a.rs"}), ('{"path": "a}{b.rs"}', {"path": "a}{b.rs"})],
        ids=["repeated_object", "braces_inside_a_string"],
    )
    def test_replayed_tool_call_holding_one_distinct_object_stays_one_call(self, arguments: str, expected: object):
        result: Final = OllamaChatConfig().transform_request(
            model="qwen3:8b",
            messages=self._replayed_history(arguments),
            optional_params={},
            litellm_params={},
            headers={},
        )

        assert result["messages"][1]["tool_calls"] == [
            {"id": "call_abc123", "function": {"name": "read_file", "arguments": expected}}
        ]
        assert [message["tool_call_id"] for message in result["messages"][2:]] == ["call_abc123"]

    def test_replayed_glued_tool_call_outside_an_assistant_turn_answers_400(self):
        glued_call: Final = {
            "id": "call_abc123",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.rs"}{"path": "b.rs"}'},
        }
        messages: Final = cast(
            list[AllMessageValues], [{"role": "user", "content": "Read a.rs and b.rs", "tool_calls": [glued_call]}]
        )

        with pytest.raises(litellm.BadRequestError) as exc_info:
            litellm.completion(model="ollama_chat/qwen3:8b", messages=messages, api_base="http://127.0.0.1:9")

        assert exc_info.value.status_code == 400
        assert "call_abc123" in str(exc_info.value)

    @pytest.mark.parametrize("role", ["assistant", "user"])
    def test_replayed_glued_tool_call_without_an_id_answers_400(self, role: str):
        glued_call: Final = {
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.rs"}{"path": "b.rs"}'},
        }
        messages: Final = cast(
            list[AllMessageValues], [{"role": role, "content": "Read a.rs and b.rs", "tool_calls": [glued_call]}]
        )

        with pytest.raises(litellm.BadRequestError) as exc_info:
            litellm.completion(model="ollama_chat/qwen3:8b", messages=messages, api_base="http://127.0.0.1:9")

        assert exc_info.value.status_code == 400

    @pytest.mark.parametrize(
        ("arguments", "expected"),
        [('{"path": "a.rs"}{"path": "a.rs"}', {"path": "a.rs"}), ("{}{}", {})],
        ids=["repeated_object", "repeated_empty_object"],
    )
    def test_replayed_tool_call_without_an_id_holding_one_distinct_object_stays_one_call(
        self, arguments: str, expected: object
    ):
        messages: Final = cast(
            list[AllMessageValues],
            [
                {"role": "user", "content": "Read a.rs"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": arguments}}],
                },
            ],
        )

        result: Final = OllamaChatConfig().transform_request(
            model="qwen3:8b", messages=messages, optional_params={}, litellm_params={}, headers={}
        )

        assert [tool_call["function"] for tool_call in result["messages"][1]["tool_calls"]] == [
            {"name": "read_file", "arguments": expected}
        ]

    def test_replayed_tool_result_is_copied_only_within_its_own_assistant_turn(self):
        def assistant_turn(arguments: str) -> dict[str, object]:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_abc123", "type": "function", "function": {"name": "exec", "arguments": arguments}}
                ],
            }

        messages: Final = cast(
            list[AllMessageValues],
            [
                {"role": "user", "content": "List the files"},
                assistant_turn('{"cmd": "ls"}'),
                {"role": "tool", "tool_call_id": "call_abc123", "content": "a.rs"},
                {"role": "user", "content": "Run ls and pwd"},
                assistant_turn('{"cmd": "ls"}{"cmd": "pwd"}'),
                {"role": "tool", "tool_call_id": "call_abc123", "content": "b.rs"},
            ],
        )

        result: Final = OllamaChatConfig().transform_request(
            model="qwen3:8b", messages=messages, optional_params={}, litellm_params={}, headers={}
        )

        split_call_ids: Final = [tool_call["id"] for tool_call in result["messages"][4]["tool_calls"]]
        assert len(set(split_call_ids)) == 2
        assert [
            (message["tool_call_id"], message["content"]) for message in result["messages"] if message["role"] == "tool"
        ] == [("call_abc123", "a.rs"), *((call_id, "b.rs") for call_id in split_call_ids)]

    def test_replayed_tool_result_whose_id_is_not_a_string_is_forwarded_unchanged(self):
        messages: Final = cast(
            list[AllMessageValues],
            [
                *self._replayed_history('{"path": "a.rs"}')[:2],
                {"role": "tool", "tool_call_id": ["call_abc123"], "content": "fn main() {}"},
            ],
        )

        result: Final = OllamaChatConfig().transform_request(
            model="qwen3:8b", messages=messages, optional_params={}, litellm_params={}, headers={}
        )

        assert [message.get("tool_call_id") for message in result["messages"]] == [None, None, ["call_abc123"]]

    def test_replayed_glued_tool_call_whose_id_is_not_a_string_answers_400(self):
        glued_call: Final = {
            "id": ["call_abc123"],
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.rs"}{"path": "b.rs"}'},
        }
        messages: Final = cast(
            list[AllMessageValues], [{"role": "assistant", "content": "", "tool_calls": [glued_call]}]
        )

        with pytest.raises(litellm.BadRequestError) as exc_info:
            litellm.completion(model="ollama_chat/qwen3:8b", messages=messages, api_base="http://127.0.0.1:9")

        assert exc_info.value.status_code == 400

    @pytest.mark.parametrize(
        "arguments",
        [
            '{"path": "a.rs"}{"path": "b.rs"} trailing',
            '{"path": "a.rs"}["b.rs"]',
            "".join(f'{{"path": "{n}.rs"}}' for n in range(9)),
            '["a.rs", "b.rs"]',
            '[["path", "a.rs"]]',
            "[]",
        ],
        ids=["glued_then_garbage", "glued_array", "glued_past_the_cap", "array", "pairs", "empty_array"],
    )
    def test_replayed_tool_call_arguments_that_are_not_an_object_answer_400_without_echoing_them(
        self, arguments: str
    ):
        with pytest.raises(litellm.BadRequestError) as exc_info:
            litellm.completion(
                model="ollama_chat/qwen3:8b",
                messages=self._replayed_history(arguments),
                api_base="http://127.0.0.1:9",
            )

        assert exc_info.value.status_code == 400
        assert "call_abc123" in str(exc_info.value)
        assert "a.rs" not in "".join(traceback.format_exception(exc_info.value))


class TestOllamaStreamingParallelToolCallIndex:
    """Regression for https://github.com/BerriAI/litellm/issues/33678.

    Ollama streams each parallel tool call in its own chunk without an OpenAI-style top-level
    index. Every delta used to carry index 0, so index-accumulating clients appended the
    arguments of every later call onto the first one.
    """

    @staticmethod
    def _tool_call(index: int, command: str) -> dict[str, object]:
        return {
            "id": f"call_{index}",
            "function": {"index": index, "name": "bash", "arguments": {"command": command}},
        }

    @staticmethod
    def _chunk(*tool_calls: dict[str, object]) -> dict[str, object]:
        return {
            "model": "qwen3:8b",
            "message": {"role": "assistant", "content": "", "tool_calls": list(tool_calls)},
            "done": False,
        }

    @staticmethod
    def _parsed_tool_calls(
        iterator: OllamaChatCompletionResponseIterator, *chunks: dict[str, object]
    ) -> tuple[ChatCompletionDeltaToolCall, ...]:
        return tuple(
            itertools.chain.from_iterable(
                iterator.chunk_parser(chunk).choices[0].delta.tool_calls or () for chunk in chunks
            )
        )

    def test_tool_calls_in_separate_chunks_get_distinct_sequential_indices(self):
        iterator: Final = OllamaChatCompletionResponseIterator(streaming_response=iter([]), sync_stream=True)
        chunks: Final = [
            self._chunk(self._tool_call(index, command))
            for index, command in enumerate(("date", "uname -a", "whoami"))
        ]

        tool_calls: Final = self._parsed_tool_calls(iterator, *chunks)

        assert [tool_call.index for tool_call in tool_calls] == [0, 1, 2]
        assert [json.loads(tool_call.function.arguments) for tool_call in tool_calls] == [
            {"command": "date"},
            {"command": "uname -a"},
            {"command": "whoami"},
        ]

    def test_index_counter_continues_across_chunks(self):
        iterator: Final = OllamaChatCompletionResponseIterator(streaming_response=iter([]), sync_stream=True)
        chunks: Final = [
            self._chunk(self._tool_call(0, "date"), self._tool_call(1, "uname -a")),
            self._chunk(self._tool_call(2, "whoami")),
        ]

        tool_calls: Final = self._parsed_tool_calls(iterator, *chunks)

        assert [tool_call.index for tool_call in tool_calls] == [0, 1, 2]


class TestOllamaStreamingUsage:
    @staticmethod
    def _parse(chunk: dict) -> ModelResponseStream:
        iterator = OllamaChatCompletionResponseIterator(streaming_response=iter([]), sync_stream=True)
        return iterator.chunk_parser(chunk)

    def test_done_chunk_reports_the_counts_ollama_sent(self):
        result = self._parse(
            {
                "model": "qwen3:0.6b",
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 100,
                "eval_count": 50,
            }
        )

        assert result.usage is not None
        assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.total_tokens) == (100, 50, 150)

    def test_done_chunk_without_counts_reports_no_usage_instead_of_zeros(self):
        result = self._parse(
            {
                "model": "qwen3:0.6b",
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "stop",
            }
        )

        assert result.usage is None

    def test_chunk_before_done_reports_no_usage(self):
        result = self._parse(
            {
                "model": "qwen3:0.6b",
                "message": {"role": "assistant", "content": "Hi"},
                "done": False,
            }
        )

        assert result.usage is None


def test_get_ollama_params():
    try:
        converted_params = get_optional_params(
            custom_llm_provider="ollama",
            model="llama2",
            max_tokens=20,
            temperature=0.5,
            stream=True,
        )
        expected_params = {
            "num_predict": 20,
            "stream": True,
            "temperature": 0.5,
        }
        print("Converted params", converted_params)
        for key in expected_params.keys():
            assert (
                expected_params[key] == converted_params[key]
            ), f"{converted_params} != {expected_params}"
    except Exception as e:
        pytest.fail(f"Error occurred: {e}")


def test_get_ollama_model():
    try:
        model, custom_llm_provider, _, _ = get_llm_provider("ollama/code-llama-22")
        print("Model", "custom_llm_provider", model, custom_llm_provider)
        assert custom_llm_provider == "ollama", f"{custom_llm_provider} != ollama"
        assert model == "code-llama-22", f"{model} != code-llama-22"
    except Exception as e:
        pytest.fail(f"Error occurred: {e}")


def test_ollama_json_mode():
    # assert that format: json gets passed as is to ollama
    try:
        converted_params = get_optional_params(
            custom_llm_provider="ollama", model="llama2", format="json", temperature=0.5
        )
        print("Converted params", converted_params)
        assert converted_params == {
            "temperature": 0.5,
            "format": "json",
            "stream": False,
        }, f"{converted_params} != {'temperature': 0.5, 'format': 'json', 'stream': False}"
    except Exception as e:
        pytest.fail(f"Error occurred: {e}")


mock_ollama_embedding_response = EmbeddingResponse(model="ollama/nomic-embed-text")


@mock.patch(
    "litellm.llms.ollama.completion.handler.ollama_embeddings",
    return_value=mock_ollama_embedding_response,
)
def test_ollama_embeddings(mock_embeddings):
    # assert that ollama_embeddings is called with the right parameters
    try:
        embeddings = litellm.embedding(
            model="ollama/nomic-embed-text", input=["hello world"]
        )
        print(embeddings)
        mock_embeddings.assert_called_once_with(
            api_base="http://localhost:11434",
            model="nomic-embed-text",
            prompts=["hello world"],
            optional_params=mock.ANY,
            logging_obj=mock.ANY,
            model_response=mock.ANY,
            encoding=mock.ANY,
            api_key=None,
            headers={},
            timeout=600,
        )
    except Exception as e:
        pytest.fail(f"Error occurred: {e}")


@mock.patch(
    "litellm.llms.ollama.completion.handler.ollama_aembeddings",
    return_value=mock_ollama_embedding_response,
)
def test_ollama_aembeddings(mock_aembeddings):
    # assert that ollama_aembeddings is called with the right parameters
    try:
        embeddings = asyncio.run(
            litellm.aembedding(model="ollama/nomic-embed-text", input=["hello world"])
        )
        print(embeddings)
        mock_aembeddings.assert_called_once_with(
            api_base="http://localhost:11434",
            model="nomic-embed-text",
            prompts=["hello world"],
            optional_params=mock.ANY,
            logging_obj=mock.ANY,
            model_response=mock.ANY,
            encoding=mock.ANY,
            api_key=None,
            headers={},
            timeout=600,
        )
    except Exception as e:
        pytest.fail(f"Error occurred: {e}")


@pytest.mark.parametrize(
    "api_base",
    [
        "http://gateway.example.com/ollama",
        "http://gateway.example.com/ollama/",
        "http://gateway.example.com/ollama/api/chat/",
    ],
)
def test_get_complete_url_ignores_a_trailing_slash_on_api_base(api_base: str):
    assert (
        OllamaChatConfig().get_complete_url(
            api_base=api_base, api_key=None, model="llama3", optional_params={}, litellm_params={}
        )
        == "http://gateway.example.com/ollama/api/chat"
    )


_DEEPWIKI_MCP_TOOL: Final = {
    "type": "mcp",
    "server_label": "deepwiki",
    "server_url": "https://mcp.deepwiki.com/mcp",
    "require_approval": "never",
}
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
}


def _ollama_chat_route(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post("http://ollama.test:11434/api/chat").respond(
        json={
            "model": "qwen3:0.6b",
            "message": {"role": "assistant", "content": "Sunny"},
            "done": True,
            "prompt_eval_count": 5,
            "eval_count": 3,
        }
    )


def test_ollama_chat_answers_400_for_a_hosted_mcp_tool_it_cannot_run(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _ollama_chat_route(respx_mock)

    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        litellm.completion(
            model="ollama_chat/qwen3:0.6b",
            messages=[{"role": "user", "content": "weather in Paris?"}],
            tools=[_DEEPWIKI_MCP_TOOL, _WEATHER_TOOL],
            api_base="http://ollama.test:11434",
        )

    assert raised.value.status_code == 400
    assert "qwen3:0.6b on ollama_chat cannot run the hosted MCP tool `deepwiki`" in str(raised.value)
    assert not route.called


@pytest.mark.parametrize(
    ("tools", "sent_tools"),
    [([_DEEPWIKI_MCP_TOOL, _WEATHER_TOOL], [_WEATHER_TOOL]), ([_DEEPWIKI_MCP_TOOL], None)],
    ids=["beside-a-function", "alone"],
)
def test_ollama_chat_drop_params_sends_only_the_tools_ollama_can_call(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tools: list[object], sent_tools: object
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _ollama_chat_route(respx_mock)

    response: Final = litellm.completion(
        model="ollama_chat/qwen3:0.6b",
        messages=[{"role": "user", "content": "weather in Paris?"}],
        tools=tools,
        api_base="http://ollama.test:11434",
        drop_params=True,
    )

    assert json.loads(route.calls.last.request.content).get("tools") == sent_tools
    assert response.choices[0].message.content == "Sunny"


_VOICEMAIL: Final = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What does the audio say?"},
            {
                "type": "input_audio",
                "input_audio": {"data": "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA=", "format": "wav"},
            },
        ],
    }
]


def test_ollama_chat_answers_400_for_audio_it_cannot_send(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _ollama_chat_route(respx_mock)

    with pytest.raises(litellm.BadRequestError, match="remove input_audio from the message"):
        litellm.completion(model="ollama_chat/qwen3:0.6b", messages=_VOICEMAIL, api_base="http://ollama.test:11434")

    assert not route.called


def test_ollama_chat_estimates_prompt_tokens_without_the_audio_it_dropped(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    respx_mock.post("http://ollama.test:11434/api/chat").respond(
        json={"model": "qwen3:0.6b", "message": {"role": "assistant", "content": "Sunny"}, "done": True, "eval_count": 3}
    )

    response: Final = litellm.completion(
        model="ollama_chat/qwen3:0.6b", messages=_VOICEMAIL, api_base="http://ollama.test:11434", drop_params=True
    )

    text_turn: Final = [{"role": "user", "content": [_VOICEMAIL[0]["content"][0]]}]
    assert response.usage.prompt_tokens == litellm.token_counter(messages=text_turn)


def test_ollama_chat_drop_params_sends_the_text_without_the_audio(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _ollama_chat_route(respx_mock)

    response: Final = litellm.completion(
        model="ollama_chat/qwen3:0.6b", messages=_VOICEMAIL, api_base="http://ollama.test:11434", drop_params=True
    )

    assert json.loads(route.calls.last.request.content)["messages"] == [
        {"role": "user", "content": "What does the audio say?", "images": []}
    ]
    assert response.choices[0].message.content == "Sunny"


def _warnings_naming(caplog: pytest.LogCaptureFixture, param: str) -> tuple[str, ...]:
    return tuple(
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and f"Dropping {param}=" in r.getMessage()
    )


@pytest.mark.parametrize("effort", ("minimal", "xhigh"))
def test_reasoning_effort_mapped_to_think_off_warns_once(effort: str, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        result: Final = OllamaChatConfig().map_openai_params(
            non_default_params={"reasoning_effort": effort}, optional_params={}, model="qwen3", drop_params=False
        )

    warnings: Final = _warnings_naming(caplog, "reasoning_effort")
    assert result["think"] is False
    assert len(warnings) == 1
    assert f"reasoning_effort={effort!r}" in warnings[0]
    assert "qwen3" in warnings[0]


@pytest.mark.parametrize("effort, think", (("none", False), ("low", True), ("high", True)))
def test_reasoning_effort_with_a_matching_think_value_does_not_warn(
    effort: str, think: bool, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        result: Final = OllamaChatConfig().map_openai_params(
            non_default_params={"reasoning_effort": effort}, optional_params={}, model="qwen3", drop_params=False
        )

    assert result["think"] is think
    assert _warnings_naming(caplog, "reasoning_effort") == ()


def _transform_json_format_function_call(content: object) -> ModelResponse:
    return OllamaChatConfig().transform_response(
        model="llama3.2",
        raw_response=httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "message": {"role": "assistant", "content": content},
                "done": True,
                "prompt_eval_count": 12,
                "eval_count": 8,
            },
        ),
        model_response=ModelResponse(),
        logging_obj=Logging(
            model="llama3.2",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            stream=False,
            call_type="completion",
            start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
            litellm_call_id="ollama-json-function-call",
            function_id="ollama-json-function-call",
        ),
        request_data={"format": "json"},
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        optional_params={},
        litellm_params={"function_name": "lookup_weather"},
        encoding=None,
    )


@pytest.mark.parametrize(
    ("content", "name", "arguments"),
    [
        pytest.param(
            '{"name": "get_weather", "arguments": {"city": "Paris"}}', "get_weather", {"city": "Paris"}, id="named-call"
        ),
        pytest.param('{"city": "Paris"}', "lookup_weather", {"city": "Paris"}, id="bare-arguments"),
    ],
)
def test_json_format_response_for_a_function_call_becomes_a_tool_call(
    content: str, name: str, arguments: dict[str, object]
) -> None:
    response: Final = _transform_json_format_function_call(content)

    choice: Final = response.choices[0]
    tool_call: Final = choice.message.tool_calls[0]
    assert (choice.finish_reason, choice.message.content) == ("tool_calls", None)
    assert (tool_call.function.name, json.loads(tool_call.function.arguments)) == (name, arguments)


def test_json_format_function_call_response_without_text_content_raises_type_error() -> None:
    with pytest.raises(TypeError):
        _transform_json_format_function_call(None)


_OLLAMA_LOGPROBS: Final = [
    {
        "token": "Hi",
        "logprob": -0.5,
        "bytes": [72, 105],
        "top_logprobs": [
            {"token": "Hi", "logprob": -0.5, "bytes": [72, 105]},
            {"token": "Hello", "logprob": -1.25, "bytes": [72, 101, 108, 108, 111]},
        ],
    },
    {"token": "!", "logprob": -0.125, "bytes": [33]},
]


def _logprobs_summary(logprobs: object) -> list[tuple[str, float, list[int] | None, list[tuple[str, float]]]]:
    content: Final = cast(litellm.types.utils.ChoiceLogprobs, logprobs).content
    assert content is not None
    return [(t.token, t.logprob, t.bytes, [(x.token, x.logprob) for x in t.top_logprobs]) for t in content]


_EXPECTED_LOGPROBS: Final = [
    ("Hi", -0.5, [72, 105], [("Hi", -0.5), ("Hello", -1.25)]),
    ("!", -0.125, [33], []),
]


def test_ollama_chat_sends_logprobs_and_top_logprobs_as_top_level_request_fields(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _ollama_chat_route(respx_mock)

    litellm.completion(
        model="ollama_chat/qwen3:0.6b",
        messages=[{"role": "user", "content": "Say hi"}],
        api_base="http://ollama.test:11434",
        logprobs=True,
        top_logprobs=2,
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert (body["logprobs"], body["top_logprobs"]) == (True, 2)
    assert "logprobs" not in body["options"]
    assert "top_logprobs" not in body["options"]


def test_ollama_chat_without_logprobs_sends_none_and_returns_none(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _ollama_chat_route(respx_mock)

    response: Final = litellm.completion(
        model="ollama_chat/qwen3:0.6b",
        messages=[{"role": "user", "content": "Say hi"}],
        api_base="http://ollama.test:11434",
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert "logprobs" not in body and "top_logprobs" not in body
    assert getattr(response.choices[0], "logprobs", None) is None


@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
def test_ollama_chat_returns_ollama_logprobs_in_openai_format(respx_mock: respx.MockRouter, stream: bool) -> None:
    final: Final = {"model": "qwen3:0.6b", "done": True, "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 2}
    if stream:
        first, second = _OLLAMA_LOGPROBS
        ndjson = "\n".join(
            json.dumps(chunk)
            for chunk in (
                {"model": "qwen3:0.6b", "message": {"role": "assistant", "content": "Hi"}, "done": False}
                | {"logprobs": [first]},
                {"model": "qwen3:0.6b", "message": {"role": "assistant", "content": "!"}, "done": False}
                | {"logprobs": [second]},
                final | {"message": {"role": "assistant", "content": ""}},
            )
        )
        respx_mock.post("http://ollama.test:11434/api/chat").respond(content=ndjson)
    else:
        respx_mock.post("http://ollama.test:11434/api/chat").respond(
            json=final | {"message": {"role": "assistant", "content": "Hi!"}, "logprobs": _OLLAMA_LOGPROBS}
        )

    response: Final = litellm.completion(
        model="ollama_chat/qwen3:0.6b",
        messages=[{"role": "user", "content": "Say hi"}],
        api_base="http://ollama.test:11434",
        logprobs=True,
        top_logprobs=2,
        stream=stream,
    )

    if stream:
        chunks: Final = list(response)
        per_chunk: Final = [
            _logprobs_summary(c.choices[0].logprobs) for c in chunks if getattr(c.choices[0], "logprobs", None)
        ]
        assert [entry for summary in per_chunk for entry in summary] == _EXPECTED_LOGPROBS
    else:
        assert _logprobs_summary(response.choices[0].logprobs) == _EXPECTED_LOGPROBS


@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
@pytest.mark.parametrize("logprobs_field", [{"logprobs": []}, {}], ids=["empty-list", "absent"])
def test_ollama_chat_without_token_logprobs_in_the_reply_returns_no_logprobs(
    respx_mock: respx.MockRouter, stream: bool, logprobs_field: dict[str, list[object]]
) -> None:
    final: Final = {"model": "qwen3:0.6b", "done": True, "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 2}
    message: Final = {"role": "assistant", "content": "Hi!"}
    if stream:
        ndjson = "\n".join(
            json.dumps(chunk)
            for chunk in (
                {"model": "qwen3:0.6b", "message": message, "done": False} | logprobs_field,
                final | {"message": {"role": "assistant", "content": ""}} | logprobs_field,
            )
        )
        respx_mock.post("http://ollama.test:11434/api/chat").respond(content=ndjson)
    else:
        respx_mock.post("http://ollama.test:11434/api/chat").respond(json=final | {"message": message} | logprobs_field)

    response: Final = litellm.completion(
        model="ollama_chat/qwen3:0.6b",
        messages=[{"role": "user", "content": "Say hi"}],
        api_base="http://ollama.test:11434",
        logprobs=True,
        stream=stream,
    )

    choices: Final = [c.choices[0] for c in response] if stream else [response.choices[0]]
    assert all(getattr(choice, "logprobs", None) is None for choice in choices)


def test_ollama_chat_stream_raises_the_error_ollama_sent_in_a_chunk(respx_mock: respx.MockRouter) -> None:
    ollama_error: Final = "error parsing tool call: invalid character ']' after object key:value pair"
    stream_lines: Final = [
        {"model": "qwen3:0.6b", "message": {"role": "assistant", "content": "Checking"}, "done": False},
        {"error": ollama_error},
    ]
    respx_mock.post("http://ollama.test:11434/api/chat").respond(
        content="".join(json.dumps(line) + "\n" for line in stream_lines),
        headers={"Content-Type": "application/x-ndjson"},
    )
    stream: Final = litellm.completion(
        model="ollama_chat/qwen3:0.6b",
        messages=[{"role": "user", "content": "weather in Paris?"}],
        api_base="http://ollama.test:11434",
        stream=True,
        num_retries=0,
    )
    received: Final = []

    with pytest.raises(litellm.exceptions.MidStreamFallbackError) as raised:
        received.extend(chunk.choices[0].delta.content for chunk in stream)

    assert received == ["Checking"]
    assert isinstance(raised.value.original_exception, litellm.InternalServerError)
    assert raised.value.status_code == 500
    assert ollama_error in str(raised.value)
    assert "KeyError" not in str(raised.value)


@pytest.mark.parametrize("stream", [False, True])
def test_ollama_chat_prices_cached_prompt_tokens_at_the_cached_rate(respx_mock: respx.MockRouter, stream: bool) -> None:
    done: Final = {
        "model": "glm-5.4",
        "message": {"role": "assistant", "content": "Driving nails."},
        "done": True,
        "prompt_eval_count": 6349,
        "prompt_eval_cached_count": 6336,
        "eval_count": 25,
    }
    respx_mock.post("http://ollama.test:11434/api/chat").respond(
        content=json.dumps(done) + "\n", headers={"Content-Type": "application/x-ndjson"}
    )
    response: Final = litellm.completion(
        model="ollama_chat/glm-5.4",
        messages=[{"role": "user", "content": "What is a hammer for?"}],
        api_base="http://ollama.test:11434",
        stream=stream,
    )
    completed: Final = litellm.stream_chunk_builder(list(response)) if stream else response
    rates: Final = litellm.model_cost["ollama_chat/glm-5.4"]

    assert completed.usage.prompt_tokens == 6349
    assert completed.usage.prompt_tokens_details.cached_tokens == 6336
    assert litellm.completion_cost(completion_response=completed) == pytest.approx(
        13 * rates["input_cost_per_token"]
        + 6336 * rates["cache_read_input_token_cost"]
        + 25 * rates["output_cost_per_token"]
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("prompt_eval_count", "reported", "expected"), [(100, 900, 100), (100, True, None), (0, 900, None)]
)
def test_ollama_chat_never_reports_more_cached_prompt_tokens_than_prompt_tokens(
    respx_mock: respx.MockRouter, stream: bool, prompt_eval_count: int, reported: object, expected: int | None
) -> None:
    done: Final = {
        "model": "glm-5.4",
        "message": {"role": "assistant", "content": "Driving nails."},
        "done": True,
        "prompt_eval_count": prompt_eval_count,
        "prompt_eval_cached_count": reported,
        "eval_count": 10,
    }
    respx_mock.post("http://ollama.test:11434/api/chat").respond(
        content=json.dumps(done) + "\n", headers={"Content-Type": "application/x-ndjson"}
    )
    response: Final = litellm.completion(
        model="ollama_chat/glm-5.4",
        messages=[{"role": "user", "content": "What is a hammer for?"}],
        api_base="http://ollama.test:11434",
        stream=stream,
    )
    completed: Final = litellm.stream_chunk_builder(list(response)) if stream else response
    details: Final = completed.usage.prompt_tokens_details

    assert completed.usage.prompt_tokens == prompt_eval_count
    assert (details.cached_tokens if details is not None else None) == expected
