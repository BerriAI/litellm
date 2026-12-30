import base64
import functools
import io
import itertools
import json
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

import litellm
from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.caching.caching import Cache
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.ollama.completion.transformation import (
    OllamaConfig,
    OllamaTextCompletionResponseIterator,
)
from litellm.types.caching import LiteLLMCacheType
from litellm.types.utils import Choices, Message, ModelResponse, ModelResponseStream, StreamingChoices


class TestOllamaConfig:
    def test_transform_response_standard(self):
        # Initialize config
        config = OllamaConfig()

        # Create mock response
        raw_response = MagicMock()
        raw_response.json.return_value = {
            "response": "Hello, I am an AI assistant",
            "prompt_eval_count": 10,
            "eval_count": 5,
        }

        # Create properly structured model response object
        model_response = ModelResponse(
            id="test_id",
            choices=[{"message": Message(content="")}],
        )

        # Create mock encoding
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2, 3]  # Return dummy token IDs

        # Transform response
        result = config.transform_response(
            model="llama2",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=mock_encoding,
        )

        # Verify response
        assert result.choices[0]["message"].content == "Hello, I am an AI assistant"
        assert result.choices[0]["finish_reason"] == "stop"
        assert result.model == "ollama/llama2"
        assert result.created is not None
        # Access usage properly
        assert result["usage"]["prompt_tokens"] == 10
        assert result["usage"]["completion_tokens"] == 5
        assert result["usage"]["total_tokens"] == 15

    @patch("uuid.uuid4")
    def test_transform_response_json_function_call(self, mock_uuid4):
        # Setup mock UUID
        mock_uuid4.return_value = "test-uuid"

        # Initialize config
        config = OllamaConfig()

        # Create mock response with JSON function call format
        raw_response = MagicMock()
        raw_response.json.return_value = {
            "response": json.dumps({"name": "get_weather", "arguments": {"location": "San Francisco"}})
        }

        # Create properly structured model response object
        model_response = ModelResponse(
            id="test_id",
            choices=[{"message": Message(content="")}],
        )

        # Create mock encoding
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2, 3]  # Return dummy token IDs

        # Transform response
        result = config.transform_response(
            model="llama2",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={"format": "json"},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=mock_encoding,
        )

        # Verify result has tool_calls
        assert result.choices[0]["message"].content is None
        assert result.choices[0]["finish_reason"] == "tool_calls"
        assert len(result.choices[0]["message"].tool_calls) == 1
        assert result.choices[0]["message"].tool_calls[0]["id"].startswith("call_")
        assert result.choices[0]["message"].tool_calls[0]["function"]["name"] == "get_weather"
        assert json.loads(result.choices[0]["message"].tool_calls[0]["function"]["arguments"]) == {
            "location": "San Francisco"
        }
        # No usage assertions here as we don't need to test them in every case

    def test_transform_response_json_function_call_in_code_fence(self):
        raw_response: Final = MagicMock()
        raw_response.json.return_value = {
            "response": '```json\n{"name": "read", "arguments": {"filePath": "calc.py"}}\n```'
        }

        result: Final = OllamaConfig().transform_response(
            model="gemma4:31b",
            raw_response=raw_response,
            model_response=ModelResponse(choices=[{"message": Message(content="")}]),
            logging_obj=MagicMock(),
            request_data={"format": "json"},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=MagicMock(),
        )

        tool_call: Final = result.choices[0].message.tool_calls[0]
        assert (result.choices[0].finish_reason, tool_call.function.name) == ("tool_calls", "read")
        assert json.loads(tool_call.function.arguments) == {"filePath": "calc.py"}

    def test_transform_response_regular_json(self):
        # Initialize config
        config = OllamaConfig()

        # Create mock response with regular JSON (not function call)
        raw_response = MagicMock()
        raw_response.json.return_value = {
            "response": json.dumps({"result": "success", "data": {"temperature": 72, "unit": "F"}})
        }

        # Create properly structured model response object
        model_response = ModelResponse(
            id="test_id",
            choices=[{"message": Message(content="")}],
        )

        # Create mock encoding
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2, 3]  # Return dummy token IDs

        # Transform response
        result = config.transform_response(
            model="llama2",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={"format": "json"},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=mock_encoding,
        )

        # Verify result has JSON content
        expected_content = json.dumps({"result": "success", "data": {"temperature": 72, "unit": "F"}})
        assert result.choices[0]["message"].content == expected_content
        assert result.choices[0]["finish_reason"] == "stop"
        # No usage assertions here as we don't need to test them in every case

    def test_transform_response_with_thinking_tags(self):
        """Test that responses with <think>...</think> tags parse reasoning content correctly."""
        # Initialize config
        config = OllamaConfig()

        # Create mock response with thinking tags
        raw_response = MagicMock()
        raw_response.json.return_value = {
            "response": "<think>I need to think about this problem step by step</think>Here is my answer",
            "prompt_eval_count": 15,
            "eval_count": 8,
        }

        # Create properly structured model response object
        model_response = ModelResponse(
            id="test_id",
            choices=[{"message": Message(content="")}],
        )

        # Create mock encoding
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2, 3]

        # Transform response
        result = config.transform_response(
            model="llama2",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=mock_encoding,
        )

        # Verify reasoning content is extracted
        assert result.choices[0]["message"].reasoning_content == "I need to think about this problem step by step"
        assert result.choices[0]["message"].content == "Here is my answer"
        assert result.choices[0]["finish_reason"] == "stop"

    def test_transform_response_with_thinking_tags_alternative(self):
        """Test that responses with <thinking>...</thinking> tags parse reasoning content correctly."""
        # Initialize config
        config = OllamaConfig()

        # Create mock response with thinking tags (alternative format)
        raw_response = MagicMock()
        raw_response.json.return_value = {
            "response": "<thinking>Let me analyze this carefully</thinking>The solution is X",
        }

        # Create properly structured model response object
        model_response = ModelResponse(
            id="test_id",
            choices=[{"message": Message(content="")}],
        )

        # Create mock encoding
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2, 3]

        # Transform response
        result = config.transform_response(
            model="llama2",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=mock_encoding,
        )

        # Verify reasoning content is extracted
        assert result.choices[0]["message"].reasoning_content == "Let me analyze this carefully"
        assert result.choices[0]["message"].content == "The solution is X"
        assert result.choices[0]["finish_reason"] == "stop"

    def test_transform_response_with_multiline_thinking_tags(self):
        """Test that responses with multiline thinking content work correctly."""
        # Initialize config
        config = OllamaConfig()

        # Create mock response with multiline thinking content
        raw_response = MagicMock()
        raw_response.json.return_value = {
            "response": "<think>\nThis is a complex problem.\nI need to break it down:\n1. First step\n2. Second step\n</think>Based on my analysis, the answer is Y",
        }

        # Create properly structured model response object
        model_response = ModelResponse(
            id="test_id",
            choices=[{"message": Message(content="")}],
        )

        # Create mock encoding
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2, 3]

        # Transform response
        result = config.transform_response(
            model="llama2",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=mock_encoding,
        )

        # Verify multiline reasoning content is extracted
        expected_reasoning = "\nThis is a complex problem.\nI need to break it down:\n1. First step\n2. Second step\n"
        assert result.choices[0]["message"].reasoning_content == expected_reasoning
        assert result.choices[0]["message"].content == "Based on my analysis, the answer is Y"
        assert result.choices[0]["finish_reason"] == "stop"

    def test_transform_response_thinking_only(self):
        """Test response with only thinking content and no additional content."""
        # Initialize config
        config = OllamaConfig()

        # Create mock response with only thinking content
        raw_response = MagicMock()
        raw_response.json.return_value = {
            "response": "<think>Just internal thoughts, no response</think>",
        }

        # Create properly structured model response object
        model_response = ModelResponse(
            id="test_id",
            choices=[{"message": Message(content="")}],
        )

        # Create mock encoding
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2, 3]

        # Transform response
        result = config.transform_response(
            model="llama2",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=mock_encoding,
        )

        # Verify reasoning content is extracted and content is empty
        assert result.choices[0]["message"].reasoning_content == "Just internal thoughts, no response"
        assert result.choices[0]["message"].content == ""
        assert result.choices[0]["finish_reason"] == "stop"

    def test_transform_response_json_mode_with_thinking_tags(self):
        """Test JSON mode with thinking tags - should handle as text when JSON parsing fails."""
        # Initialize config
        config = OllamaConfig()

        # Create mock response with thinking tags in JSON mode
        raw_response = MagicMock()
        raw_response.json.return_value = {
            "response": "<think>Planning my JSON response</think>This is not valid JSON",
        }

        # Create properly structured model response object
        model_response = ModelResponse(
            id="test_id",
            choices=[{"message": Message(content="")}],
        )

        # Create mock encoding
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2, 3]

        # Transform response
        result = config.transform_response(
            model="llama2",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={"format": "json"},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=mock_encoding,
        )

        # Verify reasoning content is extracted even in JSON mode when JSON parsing fails
        assert result.choices[0]["message"].reasoning_content == "Planning my JSON response"
        assert result.choices[0]["message"].content == "This is not valid JSON"
        assert result.choices[0]["finish_reason"] == "stop"

    def test_transform_response_no_thinking_tags(self):
        """Test that responses without thinking tags work normally."""
        # Initialize config
        config = OllamaConfig()

        # Create mock response without thinking tags
        raw_response = MagicMock()
        raw_response.json.return_value = {
            "response": "Regular response without any thinking tags",
        }

        # Create properly structured model response object
        model_response = ModelResponse(
            id="test_id",
            choices=[{"message": Message(content="")}],
        )

        # Create mock encoding
        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2, 3]

        # Transform response
        result = config.transform_response(
            model="llama2",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=MagicMock(),
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=mock_encoding,
        )

        # Verify no reasoning content is extracted
        assert result.choices[0]["message"].reasoning_content is None
        assert result.choices[0]["message"].content == "Regular response without any thinking tags"
        assert result.choices[0]["finish_reason"] == "stop"

    def _transform(
        self, response_json: dict[str, object], request_data: dict[str, object] | None = None
    ) -> ModelResponse:
        config = OllamaConfig()

        raw_response = MagicMock()
        raw_response.json.return_value = response_json

        mock_encoding = MagicMock()
        mock_encoding.encode.return_value = [1, 2, 3]

        return config.transform_response(
            model="gpt-oss:120b",
            raw_response=raw_response,
            model_response=ModelResponse(
                id="test_id",
                choices=[{"message": Message(content="")}],
            ),
            logging_obj=MagicMock(),
            request_data=request_data or {},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=mock_encoding,
        )

    def test_transform_response_with_thinking_field(self):
        """`/api/generate` returns reasoning in a top-level `thinking` field, which must
        reach `reasoning_content` instead of being dropped."""
        result = self._transform(
            {
                "response": "OK",
                "thinking": 'We need to reply with exactly "OK".',
                "prompt_eval_count": 15,
                "eval_count": 8,
            }
        )

        assert result.choices[0]["message"].reasoning_content == 'We need to reply with exactly "OK".'
        assert result.choices[0]["message"].content == "OK"
        assert result.choices[0]["finish_reason"] == "stop"

    def test_transform_response_with_thinking_field_and_empty_response(self):
        """A model that spends its whole turn reasoning leaves `response` empty; the
        reasoning still has to be surfaced rather than billed and discarded."""
        result = self._transform(
            {
                "response": "",
                "thinking": "Entire turn went into reasoning.",
                "eval_count": 96,
            }
        )

        assert result.choices[0]["message"].reasoning_content == "Entire turn went into reasoning."
        assert result.choices[0]["message"].content == ""

    def test_transform_response_thinking_field_wins_over_inline_tags(self):
        """When both shapes are present the field wins, matching the `ollama_chat` transport."""
        result = self._transform(
            {
                "response": "<think>inline</think>Answer",
                "thinking": "from field",
            }
        )

        assert result.choices[0]["message"].reasoning_content == "from field"
        assert result.choices[0]["message"].content == "<think>inline</think>Answer"

    def test_transform_response_json_mode_non_json_text_with_thinking_field(self):
        """JSON mode falls back to text handling when the payload is not JSON, so the
        `thinking` field has to be picked up on that path too."""
        result = self._transform(
            {
                "response": "not valid json",
                "thinking": "reasoning in json mode",
            },
            request_data={"format": "json"},
        )

        assert result.choices[0]["message"].reasoning_content == "reasoning in json mode"
        assert result.choices[0]["message"].content == "not valid json"

    def test_transform_response_empty_thinking_field_falls_back_to_tags(self):
        """An empty `thinking` field must not mask inline `<think>` tags."""
        result = self._transform(
            {
                "response": "<think>inline reasoning</think>Answer",
                "thinking": "",
            }
        )

        assert result.choices[0]["message"].reasoning_content == "inline reasoning"
        assert result.choices[0]["message"].content == "Answer"

    def test_transform_response_json_mode_valid_json_keeps_thinking_field(self):
        """A valid JSON `response` is returned as content, and the reasoning that came
        with it must not be dropped."""
        result = self._transform(
            {
                "response": '{"answer": 42}',
                "thinking": "reasoned before answering in json",
            },
            request_data={"format": "json"},
        )

        assert result.choices[0]["message"].content == '{"answer": 42}'
        assert result.choices[0]["message"].reasoning_content == "reasoned before answering in json"
        assert result.choices[0]["finish_reason"] == "stop"

    def test_transform_response_json_mode_function_call_keeps_thinking_field(self):
        """A JSON `response` shaped like a function call becomes a tool call, and the
        reasoning behind the call must survive alongside it."""
        result = self._transform(
            {
                "response": '{"name": "get_weather", "arguments": {"city": "Paris"}}',
                "thinking": "the user wants weather, so call the tool",
            },
            request_data={"format": "json"},
        )

        message = result.choices[0]["message"]
        assert message.tool_calls is not None
        assert message.tool_calls[0].function.name == "get_weather"
        assert message.reasoning_content == "the user wants weather, so call the tool"
        assert result.choices[0]["finish_reason"] == "tool_calls"

    def test_transform_response_json_mode_empty_response_keeps_thinking_field(self):
        """In JSON mode a model that spends its whole turn reasoning leaves `response`
        empty; the reasoning must still come back instead of a blank message."""
        result = self._transform(
            {
                "response": "",
                "thinking": "all of the tokens went into reasoning",
            },
            request_data={"format": "json"},
        )

        assert result.choices[0]["message"].content == ""
        assert result.choices[0]["message"].reasoning_content == "all of the tokens went into reasoning"

    def test_transform_response_null_response_keeps_content_null(self):
        """Ollama sends `response: null` when the reply carries no text; that stays null
        rather than becoming an empty string, while `thinking` is still surfaced."""
        result = self._transform({"response": None, "thinking": "reasoning only"})

        assert result.choices[0]["message"].content is None
        assert result.choices[0]["message"].reasoning_content == "reasoning only"

    def test_transform_response_malformed_reasoning_fields_do_not_crash(self):
        """A reply whose `response` and `thinking` are not strings must still produce a
        response instead of raising, with no reasoning invented."""
        result = self._transform({"response": 5, "thinking": ["not", "a", "string"]})

        assert result.choices[0]["message"].reasoning_content is None
        assert result.choices[0]["message"].content == ""
        assert result.choices[0]["finish_reason"] == "stop"


class TestOllamaTextCompletionResponseIterator:
    def test_every_chunk_of_one_stream_carries_the_same_response_id(self):
        iterator: Final = OllamaTextCompletionResponseIterator(
            streaming_response=iter([]), sync_stream=True, json_mode=False
        )
        ollama_chunks: Final = (
            {"model": "qwen3:0.6b", "created_at": "2026-10-07T00:00:00Z", "response": "", "done": False},
            {
                "model": "qwen3:0.6b",
                "created_at": "2026-10-07T00:00:00Z",
                "response": "",
                "thinking": "Hm",
                "done": False,
            },
            {"model": "qwen3:0.6b", "created_at": "2026-10-07T00:00:00Z", "response": "Hel", "done": False},
            {"model": "qwen3:0.6b", "created_at": "2026-10-07T00:00:00Z", "response": "lo", "done": False},
        )

        results: Final = tuple(iterator.chunk_parser(chunk) for chunk in ollama_chunks)

        ids: Final = {result.id for result in results if isinstance(result, ModelResponseStream)}
        assert len(results) == len(ollama_chunks) and len(ids) == 1, ids
        assert next(iter(ids)).startswith("chatcmpl-")
        other: Final = OllamaTextCompletionResponseIterator(
            streaming_response=iter([]), sync_stream=True, json_mode=False
        )
        other_result: Final = other.chunk_parser(ollama_chunks[2])
        assert isinstance(other_result, ModelResponseStream) and other_result.id not in ids

    def test_chunk_parser_with_thinking_field(self):
        """Test that chunks with 'thinking' field and empty 'response' are handled correctly."""
        iterator = OllamaTextCompletionResponseIterator(streaming_response=iter([]), sync_stream=True, json_mode=False)

        # Test chunk with thinking field - this is the problematic case from the issue
        chunk_with_thinking = {
            "model": "gpt-oss:20b",
            "created_at": "2025-08-06T14:34:31.5276077Z",
            "response": "",
            "thinking": "User",
            "done": False,
        }

        result = iterator.chunk_parser(chunk_with_thinking)

        # Should return a ModelResponseStream with reasoning content
        assert isinstance(result, ModelResponseStream)
        assert result.choices and result.choices[0].delta is not None
        assert getattr(result.choices[0].delta, "reasoning_content") == "User"

    def test_chunk_parser_normal_response(self):
        """Test that normal response chunks still work."""
        iterator = OllamaTextCompletionResponseIterator(streaming_response=iter([]), sync_stream=True, json_mode=False)

        # Test normal chunk with response
        normal_chunk = {
            "model": "llama2",
            "created_at": "2025-08-06T14:34:31.5276077Z",
            "response": "Hello world",
            "done": False,
        }

        result = iterator.chunk_parser(normal_chunk)

        # Updated to handle ModelResponseStream return type
        assert isinstance(result, ModelResponseStream)
        assert result.choices and result.choices[0].delta is not None
        assert result.choices[0].delta.content == "Hello world"
        assert getattr(result.choices[0].delta, "reasoning_content", None) is None

    def test_chunk_parser_empty_response_without_thinking(self):
        """Test that empty response chunks without thinking still work."""
        iterator = OllamaTextCompletionResponseIterator(streaming_response=iter([]), sync_stream=True, json_mode=False)

        # Test empty response chunk without thinking
        empty_response_chunk = {
            "model": "qwen3:4b",
            "created_at": "2025-10-16T11:27:14.82881Z",
            "response": "",
            "done": False,
        }

        result = iterator.chunk_parser(empty_response_chunk)

        # Updated to handle ModelResponseStream return type
        assert isinstance(result, ModelResponseStream)
        assert result.choices and result.choices[0].delta is not None
        assert result.choices[0].delta.content == None
        assert getattr(result.choices[0].delta, "reasoning_content", None) == ""

    def test_chunk_parser_done_chunk(self):
        """Test that done chunks work correctly."""
        iterator = OllamaTextCompletionResponseIterator(streaming_response=iter([]), sync_stream=True, json_mode=False)

        # Test done chunk
        done_chunk = {
            "model": "llama2",
            "created_at": "2025-08-06T14:34:31.5276077Z",
            "response": "",
            "done": True,
            "prompt_eval_count": 10,
            "eval_count": 5,
        }

        result = iterator.chunk_parser(done_chunk)

        assert result["text"] == ""
        assert result["is_finished"] is True
        assert result["finish_reason"] == "stop"
        assert result["usage"] is not None
        assert result["usage"]["prompt_tokens"] == 10
        assert result["usage"]["completion_tokens"] == 5
        assert result["usage"]["total_tokens"] == 15

    @pytest.mark.parametrize(
        ("response_chunks", "expected_text", "expected_tool_name", "expected_finish_reason"),
        [
            (
                ['{"name": "write_file", ', '"arguments": {"path": "hello.py"}}'],
                "",
                "write_file",
                "tool_calls",
            ),
            (
                ["```", "json", "\n", '{"name": "write_file", "arguments": {"path": "hello.py"}}', "\n```"],
                "",
                "write_file",
                "tool_calls",
            ),
            (['{"answer": ', "42}"], '{"answer": 42}', None, "stop"),
            (["{not json"], "{not json", None, "stop"),
        ],
    )
    def test_chunk_parser_turns_streamed_json_function_call_into_tool_call(
        self,
        response_chunks: list[str],
        expected_text: str,
        expected_tool_name: str | None,
        expected_finish_reason: str,
    ):
        iterator: Final = OllamaTextCompletionResponseIterator(
            streaming_response=iter([]), sync_stream=True, json_mode=False
        )

        streamed: Final = [iterator.chunk_parser({"response": text, "done": False}) for text in response_chunks]
        done: Final = iterator.chunk_parser({"response": "", "done": True, "prompt_eval_count": 3, "eval_count": 2})

        assert [chunk.choices[0].delta.content for chunk in streamed] == [None] * len(response_chunks)
        assert done["text"] == expected_text
        assert done["finish_reason"] == expected_finish_reason
        assert done["usage"]["total_tokens"] == 5
        tool_use: Final = done.get("tool_use")
        assert (tool_use["function"]["name"] if tool_use else None) == expected_tool_name
        if tool_use:
            assert json.loads(tool_use["function"]["arguments"]) == {"path": "hello.py"}

    def test_chunk_parser_streams_text_that_only_later_contains_braces(self):
        iterator: Final = OllamaTextCompletionResponseIterator(
            streaming_response=iter([]), sync_stream=True, json_mode=False
        )

        first: Final = iterator.chunk_parser({"response": "Here is code: ", "done": False})
        second: Final = iterator.chunk_parser({"response": '{"a": 1}', "done": False})
        done: Final = iterator.chunk_parser({"response": "", "done": True})

        assert (first.choices[0].delta.content, second.choices[0].delta.content) == ("Here is code: ", '{"a": 1}')
        assert (done["text"], done["finish_reason"], done.get("tool_use")) == ("", "stop", None)

    def test_chunk_parser_releases_held_code_fence_that_is_not_json(self):
        iterator: Final = OllamaTextCompletionResponseIterator(
            streaming_response=iter([]), sync_stream=True, json_mode=False
        )

        contents: Final = [
            iterator.chunk_parser({"response": text, "done": False}).choices[0].delta.content
            for text in ("```", "python\n", "print(1)")
        ]

        assert contents == [None, "```python\n", "print(1)"]


async def test_ollama_async_completion_inlines_remote_images_off_the_event_loop(async_only_image_fetch):
    image_url = f"https://img.example/{uuid.uuid4()}.png"
    captured = {}

    def handle(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "llava",
                "response": "Green",
                "done": True,
                "prompt_eval_count": 1,
                "eval_count": 1,
            },
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response = await litellm.acompletion(
        model="ollama/llava",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What colour is this?"},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        api_base="http://ollama.example:11434",
        client=client,
    )

    assert response.choices[0].message.content == "Green"
    assert async_only_image_fetch.fetched == [image_url]
    assert captured["body"]["images"] == [async_only_image_fetch.base64_png]


def _image_base64(image_format: str) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "green").save(buffer, image_format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _transform_image_request(image_base64: str, mime_subtype: str) -> dict:
    return OllamaConfig().transform_request(
        model="llava",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What colour is this?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/{mime_subtype};base64,{image_base64}"},
                    },
                ],
            }
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )


@pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
def test_transform_request_sends_png_and_jpeg_images_without_pillow(
    image_format: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_base64 = _image_base64(image_format)
    monkeypatch.setitem(sys.modules, "PIL", None)

    data = _transform_image_request(image_base64, image_format.lower())

    assert data["images"] == [image_base64]


@pytest.mark.parametrize("image_format", ["GIF", "WEBP", "BMP"])
def test_transform_request_sends_other_image_formats_as_received_without_pillow(
    image_format: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_base64: Final = _image_base64(image_format)
    monkeypatch.setitem(sys.modules, "PIL", None)

    data: Final = _transform_image_request(image_base64, image_format.lower())

    assert data["images"] == [image_base64]


def test_transform_request_reencodes_other_image_formats_as_jpeg() -> None:
    from PIL import Image

    data = _transform_image_request(_image_base64("GIF"), "gif")

    (encoded,) = data["images"]
    assert Image.open(io.BytesIO(base64.b64decode(encoded))).format == "JPEG"


@pytest.mark.parametrize(
    "payload",
    [base64.b64encode(b"not an image").decode("utf-8"), "abc"],
    ids=["decodable_but_not_an_image", "invalid_base64"],
)
def test_transform_request_leaves_unreadable_images_untouched(payload: str) -> None:
    data = _transform_image_request(payload, "png")

    assert data["images"] == [payload]


async def _complete_in_json_mode(response_text: str) -> ModelResponse:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "llama3", "response": response_text, "done": True})

    return await litellm.acompletion(
        model="ollama/llama3",
        messages=[{"role": "user", "content": "hi"}],
        api_base="http://ollama.example:11434",
        format="json",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
    )


@pytest.mark.parametrize(
    ("response_text", "expected_content"),
    [
        ('[{"name": "f", "arguments": {}}]', '[{"name": "f", "arguments": {}}]'),
        ('["name", "arguments"]', '["name", "arguments"]'),
        ('"name arguments"', '"name arguments"'),
        ('{"name": "f"}', '{"name": "f"}'),
        ('{"b": 1,"a": 2}', '{"b": 1, "a": 2}'),
        ("1.50", "1.5"),
        ("true", "true"),
        ("null", "null"),
    ],
    ids=["list_of_calls", "list_of_key_names", "text_with_key_names", "name_only", "object", "number", "bool", "null"],
)
async def test_ollama_json_mode_completion_reserializes_json_that_is_not_a_function_call(
    response_text: str, expected_content: str
) -> None:
    response = await _complete_in_json_mode(response_text)

    assert response.choices[0].message.content == expected_content
    assert response.choices[0].message.tool_calls is None
    assert response.choices[0].finish_reason == "stop"


@pytest.mark.parametrize(
    ("arguments_json", "expected_arguments"),
    [('{"city":"Paris"}', '{"city": "Paris"}'), ("[1,2]", "[1, 2]"), ('"{}"', '"{}"'), ("null", "null")],
    ids=["object", "list", "text", "null"],
)
async def test_ollama_json_mode_completion_turns_a_name_and_arguments_object_into_a_tool_call(
    arguments_json: str, expected_arguments: str
) -> None:
    response = await _complete_in_json_mode(f'{{"name": "get_weather", "arguments": {arguments_json}}}')

    (tool_call,) = response.choices[0].message.tool_calls
    assert (tool_call.function.name, tool_call.function.arguments) == ("get_weather", expected_arguments)
    assert response.choices[0].message.content is None
    assert response.choices[0].finish_reason == "tool_calls"


def test_ollama_vision_model_sends_the_image_beside_the_user_prompt(respx_mock: respx.MockRouter) -> None:
    image_base64: Final = _image_base64("PNG")
    route: Final = respx_mock.post("http://ollama.test:11434/api/generate").respond(
        json={
            "model": "llama3.2-vision:11b",
            "response": "A white square",
            "done": True,
            "prompt_eval_count": 5,
            "eval_count": 3,
        }
    )

    response: Final = litellm.completion(
        model="ollama/llama3.2-vision:11b",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Whats in this image?"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                ],
            }
        ],
        api_base="http://ollama.test:11434",
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["model"] == "llama3.2-vision:11b"
    assert body["images"] == [image_base64]
    assert body["prompt"] == "### User:\nWhats in this image?\n\n"
    assert response.choices[0].message.content == "A white square"


@pytest.mark.parametrize(
    "api_base",
    [
        "http://gateway.example.com/ollama",
        "http://gateway.example.com/ollama/",
        "http://gateway.example.com/ollama/api/generate/",
    ],
)
def test_get_complete_url_ignores_a_trailing_slash_on_api_base(api_base: str):
    assert (
        OllamaConfig().get_complete_url(
            api_base=api_base, api_key=None, model="llama3", optional_params={}, litellm_params={}
        )
        == "http://gateway.example.com/ollama/api/generate"
    )


@pytest.mark.parametrize(
    "sampling_params",
    [
        {"frequency_penalty": 0},
        {"presence_penalty": 0},
        {"presence_penalty": 0.5},
        {"frequency_penalty": 0.5, "presence_penalty": 0.2, "repeat_penalty": 1.3},
    ],
)
def test_penalties_reach_ollama_generate_under_their_own_names(sampling_params: dict[str, float]):
    optional_params: Final = litellm.utils.get_optional_params(
        model="test-model",
        custom_llm_provider="ollama",
        **sampling_params,
    )
    request: Final = OllamaConfig().transform_request(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request["options"] == sampling_params


_DEEPWIKI_MCP_TOOL: Final = {
    "type": "mcp",
    "server_label": "deepwiki",
    "server_url": "https://mcp.deepwiki.com/mcp",
    "require_approval": "never",
}
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


def _ollama_generate_route(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post("http://ollama.test:11434/api/generate").respond(
        json={"model": "llama3.2", "response": "Sunny", "done": True, "prompt_eval_count": 5, "eval_count": 3}
    )


def test_ollama_answers_400_for_a_hosted_mcp_tool_instead_of_pasting_it_into_the_prompt(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "add_function_to_prompt", False)
    route: Final = _ollama_generate_route(respx_mock)

    with pytest.raises(litellm.UnsupportedParamsError) as raised:
        litellm.completion(
            model="ollama/llama3.2",
            messages=[{"role": "user", "content": "weather in Paris?"}],
            tools=[_DEEPWIKI_MCP_TOOL, _WEATHER_TOOL],
            api_base="http://ollama.test:11434",
        )

    assert raised.value.status_code == 400
    assert "cannot run the hosted MCP tool `deepwiki`" in str(raised.value)
    assert not route.called


@pytest.mark.parametrize(
    ("tools", "prompt_names_weather"),
    [([_DEEPWIKI_MCP_TOOL, _WEATHER_TOOL], True), ([_DEEPWIKI_MCP_TOOL], False)],
    ids=["beside-a-function", "alone"],
)
def test_ollama_drop_params_keeps_a_hosted_mcp_tool_out_of_the_prompt(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tools: list[object], prompt_names_weather: bool
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "add_function_to_prompt", False)
    route: Final = _ollama_generate_route(respx_mock)

    litellm.completion(
        model="ollama/llama3.2",
        messages=[{"role": "user", "content": "weather in Paris?"}],
        tools=tools,
        api_base="http://ollama.test:11434",
        drop_params=True,
    )

    body: Final = json.loads(route.calls.last.request.content)
    prompt: Final = body["prompt"]
    assert (body.get("format") == "json") is prompt_names_weather
    assert "deepwiki" not in prompt
    assert ("get_weather" in prompt) is prompt_names_weather
    assert prompt.startswith("### User:\nweather in Paris?")
    assert prompt_names_weather or prompt == "### User:\nweather in Paris?\n\n"


_USER_TURN: Final = {"role": "user", "content": "weather in Paris and Rome?"}
_CALL_TURN: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
    ],
}
_RESULT_TURN: Final = {"role": "tool", "tool_call_id": "call_1", "content": "22.50 degrees"}
_RESULT_HISTORY: Final = (_USER_TURN, _CALL_TURN, _RESULT_TURN)
_LATER_HISTORY: Final = (
    *_RESULT_HISTORY,
    {"role": "assistant", "content": "It is 22.50 degrees."},
    {"role": "user", "content": "thanks"},
)
_ANSWER_SCHEMA: Final = {"type": "object", "properties": {"answer": {"type": "string"}}}
_WEATHER_CALL: Final = '{"name": "get_weather", "arguments": {"city": "Rome"}}'


class _Outcome(NamedTuple):
    content: str
    reasoning: str
    calls: tuple[tuple[str | None, object], ...]
    finish_reason: str | None


def _outcome(choice: Choices | StreamingChoices) -> _Outcome:
    said: Final = choice.message if isinstance(choice, Choices) else choice.delta
    return _Outcome(
        content=said.content or "",
        reasoning=getattr(said, "reasoning_content", None) or "",
        calls=tuple(
            (call.function.name, json.loads(call.function.arguments or "null")) for call in said.tool_calls or ()
        ),
        finish_reason=choice.finish_reason,
    )


def _joined(parts: Sequence[_Outcome]) -> _Outcome:
    return _Outcome(
        content="".join(part.content for part in parts),
        reasoning="".join(part.reasoning for part in parts),
        calls=tuple(itertools.chain.from_iterable(part.calls for part in parts)),
        finish_reason=next((part.finish_reason for part in reversed(parts) if part.finish_reason), None),
    )


def _generate_lines(reply: str) -> bytes:
    pieces: Final = tuple({"response": reply[start : start + 5], "done": False} for start in range(0, len(reply), 5))
    done: Final = {"response": "", "done": True, "prompt_eval_count": 5, "eval_count": 3}
    return b"".join(json.dumps({"model": "llama3.2", **line}).encode() + b"\n" for line in (*pieces, done))


def _generate_reply_to(request: httpx.Request, reply: str) -> httpx.Response:
    if json.loads(request.content)["stream"]:
        return httpx.Response(200, content=_generate_lines(reply))
    return httpx.Response(
        200,
        json={"model": "llama3.2", "response": reply, "done": True, "prompt_eval_count": 5, "eval_count": 3},
    )


_CALL_MODES: Final = pytest.mark.parametrize("mode", ["sync", "async", "stream", "async_stream"])


async def _ask_ollama(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    reply: str,
    messages: Sequence[Mapping[str, object]] = _RESULT_HISTORY,
    **params: object,
) -> tuple[dict[str, object], _Outcome]:
    monkeypatch.setattr(litellm, "add_function_to_prompt", False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("http://ollama.test:11434/api/generate").mock(
        side_effect=lambda request: _generate_reply_to(request, reply)
    )
    request: Final = {
        "model": "ollama/llama3.2",
        "messages": list(messages),
        "api_base": "http://ollama.test:11434",
        **params,
    }
    match mode:
        case "sync":
            replies = [litellm.completion(**request)]
        case "async":
            replies = [await litellm.acompletion(**request, client=AsyncHTTPHandler())]
        case "stream":
            replies = list(litellm.completion(**request, stream=True))
        case _:
            stream: Final = await litellm.acompletion(**request, client=AsyncHTTPHandler(), stream=True)
            replies = [chunk async for chunk in stream]
    outcome: Final = _joined([_outcome(part.choices[0]) for part in replies if part.choices])
    return json.loads(route.calls.last.request.content), outcome


@_CALL_MODES
@pytest.mark.parametrize(
    ("messages", "params"),
    [
        ((_USER_TURN,), {"tools": [_WEATHER_TOOL]}),
        (_RESULT_HISTORY, {"tools": [_WEATHER_TOOL]}),
        (_LATER_HISTORY, {"tools": [_WEATHER_TOOL]}),
        (_RESULT_HISTORY, {"tools": [_WEATHER_TOOL], "tool_choice": "auto"}),
        (_RESULT_HISTORY, {"tools": [_WEATHER_TOOL], "tool_choice": "none"}),
        (_RESULT_HISTORY, {"tools": [_WEATHER_TOOL], "response_format": {"type": "text"}}),
        (_RESULT_HISTORY, {"functions": [_WEATHER_TOOL["function"]]}),
    ],
    ids=["first_turn", "tool_result", "later_turn", "auto", "none", "text_format", "legacy_functions"],
)
async def test_ollama_json_answer_to_a_prompted_tool_request_reaches_the_caller_as_plain_text(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    messages: Sequence[Mapping[str, object]],
    params: Mapping[str, object],
) -> None:
    body, outcome = await _ask_ollama(
        respx_mock,
        monkeypatch,
        mode,
        '{"reply_to_user": "It is \\"22.50\\u00b0\\"."}',
        messages,
        temperature=0.2,
        **params,
    )

    assert outcome == _Outcome(content='It is "22.50°".', reasoning="", calls=(), finish_reason="stop")
    assert '{"reply_to_user": ' in str(body["prompt"])
    assert body["format"] == "json"
    assert body["options"] == {"temperature": 0.2}


@_CALL_MODES
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"tools": [_WEATHER_TOOL], "tool_choice": "required"},
        {"tools": [_WEATHER_TOOL], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}},
        {"tools": [_WEATHER_TOOL], "response_format": {"type": "json_object"}},
        {
            "tools": [_WEATHER_TOOL],
            "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": _ANSWER_SCHEMA}},
        },
        {"tools": [_WEATHER_TOOL], "format": "json"},
        {"tools": [_WEATHER_TOOL], "extra_body": {"format": _ANSWER_SCHEMA}},
        {"json_mode": True},
        {"tools": [_WEATHER_TOOL], "tool_choice": "required", "json_mode": True},
        {"functions": [_DEEPWIKI_MCP_TOOL], "drop_params": True},
        {
            "functions": [_WEATHER_TOOL["function"]],
            "function_call": {"name": "get_weather"},
            "drop_params": True,
        },
    ],
    ids=[
        "no_tools",
        "required",
        "named_tool",
        "json_object",
        "json_schema",
        "format",
        "extra_body_format",
        "json_mode_field",
        "json_mode_field_and_required",
        "only_a_dropped_hosted_tool",
        "legacy_named_function",
    ],
)
async def test_ollama_leaves_the_reply_alone_when_it_never_offered_the_json_answer_form(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, mode: str, params: Mapping[str, object]
) -> None:
    body, outcome = await _ask_ollama(respx_mock, monkeypatch, mode, '{"reply_to_user": "sunny"}', **params)

    assert outcome == _Outcome(content='{"reply_to_user": "sunny"}', reasoning="", calls=(), finish_reason="stop")
    assert '{"reply_to_user": ' not in str(body["prompt"])


@_CALL_MODES
@pytest.mark.parametrize(
    "message",
    [
        {"role": "system", "content": "Always answer with a JSON object with the keys answer and confidence."},
        {"role": "developer", "content": 'Answer in the form { "answer": string }.'},
        {"role": "user", "content": "Answer in the form {'answer': string}."},
        {"role": "user", "content": [{"type": "text", "text": "Give me that as json"}]},
        {"role": "system", "content": "Always reply in YAML."},
        {"role": "system", "content": [{"text": "Be terse."}, {"text": "Always reply in JSON."}]},
    ],
    ids=["system", "developer_example", "user_python_example", "user_text_part", "yaml", "system_untyped_part"],
)
async def test_ollama_does_not_ask_for_its_own_reply_form_when_the_caller_talks_about_json_or_yaml(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, mode: str, message: Mapping[str, object]
) -> None:
    reply: Final = '{"reply_to_user": "sunny"}'
    messages: Final = [message, *_RESULT_HISTORY]

    body, outcome = await _ask_ollama(respx_mock, monkeypatch, mode, reply, messages, tools=[_WEATHER_TOOL])

    assert outcome == _Outcome(content=reply, reasoning="", calls=(), finish_reason="stop")
    assert '{"reply_to_user": ' not in str(body["prompt"])
    assert body["format"] == "json"


async def test_ollama_accepts_deeply_nested_system_content(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    nested: Final = functools.reduce(
        lambda content, _: [{"type": "tool_result", "content": content}], range(1000), [{"type": "text", "text": "hi"}]
    )
    messages: Final = [{"role": "system", "content": nested}, *_RESULT_HISTORY]

    _, outcome = await _ask_ollama(
        respx_mock, monkeypatch, "sync", '{"reply_to_user": "sunny"}', messages, tools=[_WEATHER_TOOL]
    )

    assert outcome == _Outcome(content="sunny", reasoning="", calls=(), finish_reason="stop")


@pytest.mark.parametrize("role", ["assistant", "tool"])
async def test_ollama_still_unwraps_when_only_a_model_or_tool_turn_holds_json(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    messages: Final = [
        {**turn, "content": '{"sky": "clear json"}'} if turn["role"] == role else turn for turn in _RESULT_HISTORY
    ]

    _, outcome = await _ask_ollama(
        respx_mock, monkeypatch, "sync", '{"reply_to_user": "sunny"}', messages, tools=[_WEATHER_TOOL]
    )

    assert outcome == _Outcome(content="sunny", reasoning="", calls=(), finish_reason="stop")


@_CALL_MODES
@pytest.mark.parametrize("reply", [_WEATHER_CALL, f"```json\n{_WEATHER_CALL}\n```"], ids=["bare", "fenced"])
async def test_ollama_second_call_after_a_tool_result_comes_back_as_a_tool_call(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, mode: str, reply: str
) -> None:
    _, outcome = await _ask_ollama(respx_mock, monkeypatch, mode, reply, tools=[_WEATHER_TOOL])

    assert outcome == _Outcome(
        content="", reasoning="", calls=(("get_weather", {"city": "Rome"}),), finish_reason="tool_calls"
    )


@_CALL_MODES
@pytest.mark.parametrize(
    ("reply", "content"),
    [
        ("It is 22.50 degrees.", "It is 22.50 degrees."),
        ('```json\n{"reply_to_user": "sunny"}\n```', "sunny"),
        ('{"reply_to_user": "one\ntwo"}', "one\ntwo"),
        ('{"reply_to_user": "It is 22.', "It is 22."),
        ('{"reply_to_user": "It is \\', "It is "),
        ('{"reply_to_user": "It is \\u00', "It is "),
        ('{"reply_to_user": "Sun \\ud83d\\ude00 \\ud83d', "Sun \N{GRINNING FACE} "),
        ('{"reply_to_user": "sunny", "city": "Rome"}', '{"reply_to_user": "sunny", "city": "Rome"}'),
        ('{"reply_to_user": "sunny"} {"reply_to_user": "wet"}', '{"reply_to_user": "sunny"} {"reply_to_user": "wet"}'),
        ('{"reply_to_user": "bad \\q"}', '{"reply_to_user": "bad \\q"}'),
        ('{"answer": "sunny"}', '{"answer": "sunny"}'),
    ],
    ids=[
        "plain_text",
        "fenced",
        "raw_newline",
        "cut_in_text",
        "cut_in_escape",
        "cut_in_unicode_escape",
        "cut_in_surrogate_pair",
        "extra_key",
        "two_objects",
        "invalid_escape",
        "json_the_caller_asked_for",
    ],
)
async def test_ollama_unwraps_only_a_whole_or_cut_off_json_answer(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, mode: str, reply: str, content: str
) -> None:
    _, outcome = await _ask_ollama(respx_mock, monkeypatch, mode, reply, tools=[_WEATHER_TOOL])

    assert outcome == _Outcome(content=content, reasoning="", calls=(), finish_reason="stop")


@pytest.mark.parametrize(
    "reply",
    [
        '{"reply_to_user": "sunny"' + " " * 100_000 + ",",
        '{"reply_to_user": "sunny"' + " " * 100_000 + "}" + " " * 100_000 + ",",
        '```json\n{"reply_to_user": "sunny"}' + " " * 100_000 + ",",
    ],
    ids=["before_brace", "after_brace", "in_code_fence"],
)
async def test_ollama_reads_a_reply_padded_with_whitespace_in_reasonable_time(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    started: Final = time.perf_counter()

    _, outcome = await _ask_ollama(respx_mock, monkeypatch, "sync", reply, tools=[_WEATHER_TOOL])

    assert outcome.content == reply
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize("order", [("plain", "json"), ("json", "plain")], ids=["plain_first", "json_first"])
def test_ollama_cached_reply_keeps_the_form_each_request_asked_for(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, order: Sequence[str]
) -> None:
    monkeypatch.setattr(litellm, "add_function_to_prompt", False)
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    route: Final = respx_mock.post("http://ollama.test:11434/api/generate").mock(
        side_effect=lambda request: _generate_reply_to(request, '{"reply_to_user": "sunny"}')
    )
    extra: Final[Mapping[str, Mapping[str, object]]] = {"plain": {}, "json": {"format": "json"}}

    contents: Final = [
        litellm.completion(
            model="ollama/llama3.2",
            messages=[_USER_TURN],
            tools=[_WEATHER_TOOL],
            api_base="http://ollama.test:11434",
            caching=True,
            **extra[form],
        )
        .choices[0]
        .message.content
        for form in (*order, *order)
    ]

    expected: Final = {"plain": "sunny", "json": '{"reply_to_user": "sunny"}'}
    assert contents == [expected[form] for form in (*order, *order)]
    assert route.call_count == 2


@pytest.mark.parametrize(
    "fields",
    [
        {"response": '{"reply_to_user": "sunny"}', "thinking": "Rome is left"},
        {"response": '<think>Rome is left</think>{"reply_to_user": "sunny"}'},
    ],
    ids=["thinking_field", "inline_think_tags"],
)
def test_ollama_keeps_the_reasoning_beside_an_unwrapped_answer(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, fields: Mapping[str, str]
) -> None:
    monkeypatch.setattr(litellm, "add_function_to_prompt", False)
    respx_mock.post("http://ollama.test:11434/api/generate").respond(
        json={"model": "llama3.2", "done": True, "prompt_eval_count": 5, "eval_count": 3, **fields}
    )

    response: Final = litellm.completion(
        model="ollama/llama3.2",
        messages=[_USER_TURN],
        tools=[_WEATHER_TOOL],
        api_base="http://ollama.test:11434",
    )

    assert _outcome(response.choices[0]) == _Outcome(
        content="sunny", reasoning="Rome is left", calls=(), finish_reason="stop"
    )


def _reasoning_effort_warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "Dropping reasoning_effort=" in r.getMessage()
    )


@pytest.mark.parametrize("effort", ("minimal", "xhigh"))
def test_reasoning_effort_mapped_to_think_off_warns_once(effort: str, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        result: Final = OllamaConfig().map_openai_params(
            non_default_params={"reasoning_effort": effort}, optional_params={}, model="qwen3:0.6b", drop_params=False
        )

    warnings: Final = _reasoning_effort_warnings(caplog)
    assert result["think"] is False
    assert len(warnings) == 1
    assert f"reasoning_effort={effort!r}" in warnings[0]
    assert "qwen3:0.6b" in warnings[0]


@pytest.mark.parametrize(
    "model, effort, think",
    (("qwen3:0.6b", "none", False), ("qwen3:0.6b", "high", True), ("gpt-oss:20b", "xhigh", "xhigh")),
)
def test_reasoning_effort_ollama_honors_does_not_warn(
    model: str, effort: str, think: object, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        result: Final = OllamaConfig().map_openai_params(
            non_default_params={"reasoning_effort": effort}, optional_params={}, model=model, drop_params=False
        )

    assert result["think"] == think
    assert _reasoning_effort_warnings(caplog) == ()


_VOICEMAIL: Final = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What does the audio say?"},
            {
                "type": "input_audio",
                "input_audio": {
                    "data": "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA=",
                    "format": "wav",
                },
            },
        ],
    }
]


@pytest.mark.parametrize("stream", [False, True], ids=["non-streaming", "streaming"])
def test_ollama_answers_400_for_audio_it_cannot_send(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _ollama_generate_route(respx_mock)

    with pytest.raises(litellm.BadRequestError, match="remove input_audio from the message"):
        litellm.completion(
            model="ollama/llama3.2", messages=_VOICEMAIL, api_base="http://ollama.test:11434", stream=stream
        )

    assert not route.called


def test_ollama_drop_params_sends_the_text_without_the_audio(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    route: Final = _ollama_generate_route(respx_mock)

    response: Final = litellm.completion(
        model="ollama/llama3.2", messages=_VOICEMAIL, api_base="http://ollama.test:11434", drop_params=True
    )

    assert json.loads(route.calls.last.request.content)["prompt"] == "### User:\nWhat does the audio say?\n\n"
    assert response.choices[0].message.content == "Sunny"


@pytest.mark.parametrize("stream", [False, True])
def test_ollama_generate_prices_cached_prompt_tokens_at_the_cached_rate(
    respx_mock: respx.MockRouter, stream: bool
) -> None:
    done: Final = {
        "model": "glm-5.4",
        "response": "" if stream else "Driving nails.",
        "done": True,
        "prompt_eval_count": 5928,
        "prompt_eval_cached_count": 5888,
        "eval_count": 22,
    }
    respx_mock.post("http://ollama.test:11434/api/generate").respond(
        content=json.dumps(done) + "\n", headers={"Content-Type": "application/x-ndjson"}
    )
    response: Final = litellm.completion(
        model="ollama/glm-5.4",
        messages=[{"role": "user", "content": "What is a hammer for?"}],
        api_base="http://ollama.test:11434",
        stream=stream,
    )
    completed: Final = litellm.stream_chunk_builder(list(response)) if stream else response
    rates: Final = litellm.model_cost["ollama/glm-5.4"]

    assert completed.usage.prompt_tokens == 5928
    assert completed.usage.prompt_tokens_details.cached_tokens == 5888
    assert litellm.completion_cost(completion_response=completed) == pytest.approx(
        40 * rates["input_cost_per_token"]
        + 5888 * rates["cache_read_input_token_cost"]
        + 22 * rates["output_cost_per_token"]
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("prompt_eval_count", "reported", "expected"), [(100, 900, 100), (100, True, None), (0, 900, None)]
)
def test_ollama_generate_never_reports_more_cached_prompt_tokens_than_prompt_tokens(
    respx_mock: respx.MockRouter, stream: bool, prompt_eval_count: int, reported: object, expected: int | None
) -> None:
    done: Final = {
        "model": "glm-5.4",
        "response": "" if stream else "Driving nails.",
        "done": True,
        "prompt_eval_count": prompt_eval_count,
        "prompt_eval_cached_count": reported,
        "eval_count": 10,
    }
    respx_mock.post("http://ollama.test:11434/api/generate").respond(
        content=json.dumps(done) + "\n", headers={"Content-Type": "application/x-ndjson"}
    )
    response: Final = litellm.completion(
        model="ollama/glm-5.4",
        messages=[{"role": "user", "content": "What is a hammer for?"}],
        api_base="http://ollama.test:11434",
        stream=stream,
    )
    completed: Final = litellm.stream_chunk_builder(list(response)) if stream else response
    details: Final = completed.usage.prompt_tokens_details

    assert completed.usage.prompt_tokens == prompt_eval_count
    assert (details.cached_tokens if details is not None else None) == expected
