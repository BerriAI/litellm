#!/usr/bin/env python3
"""
Test to verify the Google GenAI generate_content adapter functionality
"""

import json
import re
import sys
import types
import unittest
from collections.abc import AsyncIterator, Mapping, Sequence
from itertools import accumulate, chain, islice, product
from typing import Final, cast

import pytest

import litellm
from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter, GoogleGenAIStreamWrapper
from litellm.google_genai.main import agenerate_content
from litellm.litellm_core_utils.prompt_templates.factory import (
    THOUGHT_SIGNATURE_SEPARATOR,
    anthropic_messages_pt,
    missing_tool_result_message,
)
from litellm.llms.vertex_ai.gemini.transformation import gemini_convert_messages_with_history
from litellm.types.llms.openai import AllMessageValues, ChatCompletionAssistantToolCall
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageToolCall,
    Choices,
    Delta,
    Function,
    Message,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    Usage,
)
from litellm.utils import messages_without_foreign_thought_signatures
from tests.unit.llms.anthropic_google_cloud.gateway import GOOGLE_TOKEN, MESSAGES_URL, PROJECT, WORKSPACE, Gateway


@pytest.mark.parametrize(("data_key", "mime_key"), [("inline_data", "mime_type"), ("inlineData", "mimeType")])
@pytest.mark.parametrize(("role", "expected_role"), [("user", "user"), ("model", "assistant")])
def test_native_inline_media_preserves_mime_and_history_role(
    data_key: str,
    mime_key: str,
    role: str,
    expected_role: str,
) -> None:
    parts: Final = [
        {"text": 17, data_key: {mime_key: mime, "data": "bWVkaWE=", "unknown": 17}}
        for mime in ("image/png", "audio/wav", "video/mp4", "application/pdf")
    ]
    invalid_parts: Final = [17, {data_key: {"data": None}}, {"functionCall": {"name": 17, "args": {}}}]
    content: Final = {
        "role": role,
        "parts": [{"text": "Inspect this", data_key: {"data": None}}, *invalid_parts, *parts],
    }
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages([None, {"parts": "bad"}, content])
    assert messages == [
        {
            "role": expected_role,
            "content": [
                {"type": "text", "text": "Inspect this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,bWVkaWE=", "format": "image/png"}},
                {"type": "file", "file": {"file_data": "data:audio/wav;base64,bWVkaWE=", "format": "audio/wav"}},
                {"type": "file", "file": {"file_data": "data:video/mp4;base64,bWVkaWE=", "format": "video/mp4"}},
                {
                    "type": "file",
                    "file": {"file_data": "data:application/pdf;base64,bWVkaWE=", "format": "application/pdf"},
                },
            ],
        }
    ]


@pytest.mark.parametrize(
    ("data_key", "mime_key", "uri_key"),
    [
        ("file_data", "mime_type", "file_uri"),
        ("fileData", "mimeType", "fileUri"),
    ],
)
def test_native_file_references_preserve_mime_or_defer_resolution(
    data_key: str,
    mime_key: str,
    uri_key: str,
) -> None:
    uri: Final = "gs://media-tests/extensionless"
    mimes: Final = ("image/png", "audio/wav", "application/pdf")
    references: Final = [
        *[(uri, mime) for mime in mimes],
        ("gs://media-tests/report.pdf", None),
        ("https://generativelanguage.googleapis.com/v1beta/files/report", None),
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(
        [
            {
                "role": "user",
                "parts": [
                    {"text": "Inspect this"},
                    *[{data_key: {uri_key: reference, **({mime_key: mime} if mime else {})}} for reference, mime in references],
                ],
            }
        ]
    )
    converted: Final = gemini_convert_messages_with_history(messages, model="gemini-3.8-flash")
    assert converted[0]["parts"] == [
        {"text": "Inspect this"},
        *[{"file_data": {"mime_type": mime, "file_uri": uri}} for mime in mimes],
        {"file_data": {"file_uri": "gs://media-tests/report.pdf", "mime_type": "application/pdf"}},
        {"file_data": {"file_uri": "https://generativelanguage.googleapis.com/v1beta/files/report"}},
    ]


@pytest.mark.parametrize(("mime", "inline"), [("image/png", True), ("audio/wav", True), ("application/pdf", False)])
def test_native_model_media_reaches_outbound_history_in_order(mime: str, inline: bool) -> None:
    uri: Final = "gs://media-tests/extensionless"
    media: Final = (
        {"inlineData": {"mimeType": mime, "data": "bWVkaWE="}}
        if inline
        else {"fileData": {"mimeType": mime, "fileUri": uri}}
    )
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(
        [
            {"role": "model", "parts": [{"text": "before"}, media, {"text": "after"}]},
            {"role": "user", "parts": [{"text": "continue"}]},
        ]
    )
    converted: Final = gemini_convert_messages_with_history(messages, model="gemini-3.8-flash")
    expected_media: Final = (
        {"inline_data": {"mime_type": mime, "data": "bWVkaWE="}}
        if inline
        else {"file_data": {"mime_type": mime, "file_uri": uri}}
    )
    assert converted == [
        {"role": "model", "parts": [{"text": "before"}, expected_media, {"text": "after"}]},
        {"role": "user", "parts": [{"text": "continue"}]},
    ]


@pytest.mark.parametrize(
    ("response_key", "data_key", "mime_key"),
    [
        ("functionResponse", "inlineData", "mimeType"),
        ("function_response", "inline_data", "mime_type"),
    ],
)
def test_native_function_response_preserves_json_and_valid_media_through_roundtrip(
    response_key: str,
    data_key: str,
    mime_key: str,
) -> None:
    mimes: Final = ("image/png", "audio/wav", "application/pdf")
    media: Final = [{data_key: {mime_key: mime, "data": "bWVkaWE="}} for mime in mimes]
    response: Final = {
        "name": "get_media",
        "response": {"found": True},
        "parts": [17, {"text": "must not change the JSON result"}, {data_key: {"data": None}}, *media],
    }
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(
        [
            {"role": "model", "parts": [{"functionCall": {"name": "get_media", "args": {}}}]},
            {"parts": [{response_key: response}]},
        ]
    )
    converted: Final = gemini_convert_messages_with_history(messages, model="gemini-3.8-flash")
    assert converted[-1]["parts"][0]["function_response"] == {
        "name": "get_media",
        "id": "call_get_media",
        "response": {"found": True},
        "parts": [{"inline_data": {"mime_type": mime, "data": "bWVkaWE="}} for mime in mimes],
    }


@pytest.mark.parametrize("invalid_parts", [None, 17, "bad", {"text": "bad"}])
def test_native_function_response_preserves_json_when_media_is_malformed(invalid_parts: object) -> None:
    response: Final = {"name": "lookup", "response": {"ok": True}, "parts": invalid_parts}
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(
        [{"parts": [{"inlineData": {"data": None}, "functionResponse": response}]}]
    )
    assert messages == [{"role": "tool", "tool_call_id": "call_lookup", "content": '{"ok": true}'}]


@pytest.mark.parametrize("role", ["user", "model"])
def test_one_object_content_parts_translate_like_their_list_form(role: str) -> None:
    part: Final = {"text": "Reply with OK"}

    def messages(parts: object) -> object:
        return GoogleGenAIAdapter().translate_generate_content_to_completion(
            model="anthropic/claude-haiku-5-5", contents=[{"role": role, "parts": parts}]
        )["messages"]

    assert messages(part) == messages([part]) != []


@pytest.mark.parametrize(
    ("args", "expected_arguments"),
    [(None, "null"), ('{"query":"x"}', '"{\\"query\\":\\"x\\"}"')],
)
def test_native_function_call_preserves_arguments_and_matching_response(args: object, expected_arguments: str) -> None:
    request: Final = GoogleGenAIAdapter().translate_generate_content_to_completion(
        model="gemini/gemini-3.8-flash",
        contents=[
            {"role": "model", "parts": [{"functionCall": {"name": "lookup", "args": args}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "lookup", "response": {"ok": True}}}]},
        ],
    )
    assert request["messages"] == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_lookup", "type": "function", "function": {"name": "lookup", "arguments": expected_arguments}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_lookup", "content": '{"ok": true}'},
    ]


def test_adapter_import():
    """Test that the adapter can be imported successfully"""
    from litellm.google_genai.adapters.handler import GenerateContentToCompletionHandler
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    # Should not raise any exceptions
    assert GoogleGenAIAdapter is not None
    assert GenerateContentToCompletionHandler is not None


def test_single_content_transformation():
    """Test the transformation from generate_content to completion format with single content"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    # Test input
    model = "gpt-3.5-turbo"
    contents = {"role": "user", "parts": [{"text": "Hello, how are you?"}]}
    config = {"temperature": 0.7, "maxOutputTokens": 100}

    # Transform to completion format
    completion_request = adapter.translate_generate_content_to_completion(
        model=model, contents=contents, config=config
    )

    # Verify the transformation
    assert completion_request["model"] == "gpt-3.5-turbo"
    assert len(completion_request["messages"]) == 1
    assert completion_request["messages"][0]["role"] == "user"
    assert completion_request["messages"][0]["content"] == "Hello, how are you?"
    assert completion_request["temperature"] == 0.7
    assert completion_request["max_tokens"] == 100


def test_list_contents_transformation():
    """Test transformation with list of contents (conversation history)"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    # Test input with conversation history
    model = "gpt-3.5-turbo"
    contents = [
        {"role": "user", "parts": [{"text": "Hello, how are you?"}]},
        {"role": "model", "parts": [{"text": "I'm doing well, thank you!"}]},
        {"role": "user", "parts": [{"text": "What's the weather like?"}]},
    ]

    # Transform to completion format
    completion_request = adapter.translate_generate_content_to_completion(
        model=model, contents=contents
    )

    # Verify the transformation
    assert completion_request["model"] == "gpt-3.5-turbo"
    assert len(completion_request["messages"]) == 3

    # Check first message
    assert completion_request["messages"][0]["role"] == "user"
    assert completion_request["messages"][0]["content"] == "Hello, how are you?"

    # Check second message
    assert completion_request["messages"][1]["role"] == "assistant"
    assert completion_request["messages"][1]["content"] == "I'm doing well, thank you!"

    # Check third message
    assert completion_request["messages"][2]["role"] == "user"
    assert completion_request["messages"][2]["content"] == "What's the weather like?"


@pytest.mark.parametrize(
    "config",
    [
        {"temperature": 0.8, "maxOutputTokens": 150, "topP": 0.9, "stopSequences": ["END", "STOP"]},
        {"temperature": 0.8, "max_output_tokens": 150, "top_p": 0.9, "stop_sequences": ["END", "STOP"]},
    ],
    ids=["camelCase", "snake_case"],
)
def test_config_parameter_mapping(config: Mapping[str, object]):
    """Test that config parameters are correctly mapped"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    model = "gpt-3.5-turbo"
    contents = {"role": "user", "parts": [{"text": "Test"}]}

    completion_request = adapter.translate_generate_content_to_completion(
        model=model, contents=contents, config=config
    )

    # Verify parameter mapping
    assert completion_request["temperature"] == 0.8
    assert completion_request["max_tokens"] == 150
    assert completion_request["top_p"] == 0.9
    assert completion_request["stop"] == ["END", "STOP"]


def test_tools_transformation():
    """Test transformation of Google GenAI tools to OpenAI tools format"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    model = "gpt-3.5-turbo"
    contents = {"role": "user", "parts": [{"text": "What's the weather?"}]}

    # Google GenAI tools format
    tools = [
        {
            "functionDeclarations": [
                {
                    "name": "get_weather",
                    "description": "Get current weather information",
                    "parametersJsonSchema": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city name",
                            }
                        },
                        "required": ["location"],
                    },
                },
                {
                    "name": "get_forecast",
                    "description": "Get weather forecast",
                    "parametersJsonSchema": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                            "days": {"type": "integer"},
                        },
                    },
                },
            ]
        }
    ]

    completion_request = adapter.translate_generate_content_to_completion(
        model=model, contents=contents, tools=tools
    )

    # Verify tools transformation
    assert "tools" in completion_request
    openai_tools = completion_request["tools"]
    assert len(openai_tools) == 2

    # Check first tool
    tool1 = openai_tools[0]
    assert tool1["type"] == "function"
    assert tool1["function"]["name"] == "get_weather"
    assert tool1["function"]["description"] == "Get current weather information"
    assert "parameters" in tool1["function"]
    assert tool1["function"]["parameters"]["properties"]["location"]["type"] == "string"

    # Check second tool
    tool2 = openai_tools[1]
    assert tool2["type"] == "function"
    assert tool2["function"]["name"] == "get_forecast"
    assert tool2["function"]["description"] == "Get weather forecast"


def test_tool_config_transformation():
    """Test transformation of Google GenAI tool_config to OpenAI tool_choice"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    model = "gpt-3.5-turbo"
    contents = {"role": "user", "parts": [{"text": "Test"}]}

    # Test different tool config modes
    test_cases = [
        ({"functionCallingConfig": {"mode": "AUTO"}}, "auto"),
        ({"functionCallingConfig": {"mode": "ANY"}}, "required"),
        ({"functionCallingConfig": {"mode": "NONE"}}, "none"),
        ({"functionCallingConfig": {"mode": "UNKNOWN"}}, "auto"),  # Default case
    ]

    for tool_config, expected_choice in test_cases:
        completion_request = adapter.translate_generate_content_to_completion(
            model=model, contents=contents, tool_config=tool_config
        )

        assert "tool_choice" in completion_request
        assert completion_request["tool_choice"] == expected_choice


def test_function_call_message_transformation():
    """Test transformation of messages with function calls"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    model = "gpt-3.5-turbo"
    contents = [
        {"role": "user", "parts": [{"text": "What's the weather in San Francisco?"}]},
        {
            "role": "model",
            "parts": [
                {"text": "I'll check the weather for you."},
                {
                    "functionCall": {
                        "name": "get_weather",
                        "args": {"location": "San Francisco"},
                    }
                },
            ],
        },
    ]

    completion_request = adapter.translate_generate_content_to_completion(
        model=model, contents=contents
    )

    # Verify the transformation
    messages = completion_request["messages"]
    assert len(messages) == 2

    # Check user message
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "What's the weather in San Francisco?"

    # Check assistant message with tool call
    assistant_msg = messages[1]
    assert assistant_msg["role"] == "assistant"
    assert assistant_msg["content"] == "I'll check the weather for you."
    assert "tool_calls" in assistant_msg
    assert len(assistant_msg["tool_calls"]) == 1

    tool_call = assistant_msg["tool_calls"][0]
    assert tool_call["type"] == "function"
    assert tool_call["function"]["name"] == "get_weather"

    # Verify arguments are properly JSON encoded
    args = json.loads(tool_call["function"]["arguments"])
    assert args["location"] == "San Francisco"


def test_function_response_message_transformation():
    """Test transformation of messages with function responses"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    model = "gpt-3.5-turbo"
    contents = [
        {
            "role": "user",
            "parts": [
                {"text": "Here's the weather data:"},
                {
                    "functionResponse": {
                        "name": "get_weather",
                        "response": {
                            "temperature": "72F",
                            "condition": "sunny",
                            "humidity": "45%",
                        },
                    }
                },
            ],
        }
    ]

    completion_request = adapter.translate_generate_content_to_completion(
        model=model, contents=contents
    )

    # Verify the transformation
    messages = completion_request["messages"]
    assert len(messages) == 2

    user_msg = messages[1]
    assert user_msg["role"] == "user"
    assert user_msg["content"] == "Here's the weather data:"

    tool_msg = messages[0]
    assert tool_msg["role"] == "tool"
    assert "call_get_weather" in tool_msg["tool_call_id"]

    # Verify function response content
    response_content = json.loads(tool_msg["content"])
    assert response_content["temperature"] == "72F"
    assert response_content["condition"] == "sunny"
    assert response_content["humidity"] == "45%"


def test_completion_to_generate_content_with_tool_calls():
    """Test transforming completion response with tool calls back to generate_content format"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter
    from litellm.types.llms.openai import (
        ChatCompletionAssistantMessage,
        ChatCompletionAssistantToolCall,
        ChatCompletionToolCallFunctionChunk,
    )
    from litellm.types.utils import Choices, ModelResponse, Usage

    adapter = GoogleGenAIAdapter()

    # Create mock tool call
    mock_tool_call = ChatCompletionAssistantToolCall(
        id="call_123",
        type="function",
        function=ChatCompletionToolCallFunctionChunk(
            name="get_weather", arguments='{"location": "San Francisco"}'
        ),
    )

    # Create mock assistant message with tool call
    mock_message = ChatCompletionAssistantMessage(
        role="assistant",
        content="I'll check the weather for you.",
        tool_calls=[mock_tool_call],
    )

    mock_choice = Choices(finish_reason="tool_calls", index=0, message=mock_message)

    mock_usage = Usage(prompt_tokens=15, completion_tokens=25, total_tokens=40)

    mock_response = ModelResponse(
        id="test-123",
        choices=[mock_choice],
        created=1234567890,
        model="gpt-3.5-turbo",
        object="chat.completion",
        usage=mock_usage,
    )

    # Transform back to generate_content format
    generate_content_response = adapter.translate_completion_to_generate_content(
        mock_response
    )

    # Verify the transformation
    assert "candidates" in generate_content_response
    candidate = generate_content_response["candidates"][0]
    assert candidate["finishReason"] == "STOP"  # tool_calls maps to STOP

    # Check content parts
    parts = candidate["content"]["parts"]
    assert len(parts) == 2

    # Check text part
    text_part = parts[0]
    assert text_part["text"] == "I'll check the weather for you."

    # Check function call part
    function_part = parts[1]
    assert "functionCall" in function_part
    function_call = function_part["functionCall"]
    assert function_call["name"] == "get_weather"
    assert function_call["args"]["location"] == "San Francisco"

    assert "text" not in generate_content_response


def test_streaming_tool_calls_transformation():
    """Test streaming transformation with tool calls"""
    from litellm.google_genai.adapters.transformation import (
        GoogleGenAIAdapter,
        GoogleGenAIStreamWrapper,
    )
    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Delta,
        Function,
        ModelResponseStream,
        StreamingChoices,
    )

    adapter = GoogleGenAIAdapter()

    # Create mock function for tool call
    mock_function = Function(name="get_weather", arguments='{"location": "SF"}')

    # Create mock streaming tool call delta
    mock_tool_call_delta = ChatCompletionDeltaToolCall(
        id="call_123", type="function", function=mock_function, index=0
    )

    # Create mock delta with tool call
    mock_delta = Delta(content=None, tool_calls=[mock_tool_call_delta])

    mock_choice = StreamingChoices(finish_reason=None, index=0, delta=mock_delta)

    mock_response = ModelResponseStream(
        id="test-streaming",
        choices=[mock_choice],
        created=1234567890,
        model="gpt-3.5-turbo",
        object="chat.completion.chunk",
    )

    # Create mock wrapper for accumulation state
    mock_wrapper = GoogleGenAIStreamWrapper(completion_stream=None)

    # Transform streaming chunk
    streaming_chunk = adapter.translate_streaming_completion_to_generate_content(
        mock_response, mock_wrapper
    )

    # Verify the transformation
    assert "candidates" in streaming_chunk
    candidate = streaming_chunk["candidates"][0]

    # Check parts
    parts = candidate["content"]["parts"]
    assert len(parts) == 1

    # Check function call part
    function_part = parts[0]
    assert "functionCall" in function_part
    function_call = function_part["functionCall"]
    assert function_call["name"] == "get_weather"
    assert function_call["args"]["location"] == "SF"


def test_streaming_partial_tool_calls_accumulation():
    """Test accumulation of partial tool call arguments across streaming chunks"""
    from litellm.google_genai.adapters.transformation import (
        GoogleGenAIAdapter,
        GoogleGenAIStreamWrapper,
    )
    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Delta,
        Function,
        ModelResponseStream,
        StreamingChoices,
    )

    adapter = GoogleGenAIAdapter()
    mock_wrapper = GoogleGenAIStreamWrapper(completion_stream=None)

    # Simulate partial chunks that create valid JSON when accumulated
    partial_chunks = [
        ("read_file", '{"path"'),  # First chunk: {"path"
        (None, ': "/Users'),  # Second chunk: : "/Users
        (None, "/is"),  # Third chunk: /is
        (None, "haanjaffe"),  # Fourth chunk: haanjaffe
        (None, "r/Github/li"),  # Fifth chunk: r/Github/li
        (None, "tellm"),  # Sixth chunk: tellm
        (None, "/README.md"),  # Seventh chunk: /README.md
        (None, '"}'),  # Final chunk: "}
    ]

    # Process each partial chunk
    accumulated_results = []
    tool_call_id = "call_read_file_123"  # Same ID for all chunks

    for function_name, chunk_args in partial_chunks:
        # Create mock function for tool call with partial arguments
        mock_function = Function(
            name=function_name, arguments=chunk_args  # Only set in first chunk
        )

        # Create mock streaming tool call delta
        mock_tool_call_delta = ChatCompletionDeltaToolCall(
            id=tool_call_id,  # Same ID across all chunks
            type="function",
            function=mock_function,
            index=0,
        )

        # Create mock delta with tool call
        mock_delta = Delta(content=None, tool_calls=[mock_tool_call_delta])

        mock_choice = StreamingChoices(finish_reason=None, index=0, delta=mock_delta)

        mock_response = ModelResponseStream(
            id="test-streaming",
            choices=[mock_choice],
            created=1234567890,
            model="gpt-3.5-turbo",
            object="chat.completion.chunk",
        )

        # Transform streaming chunk with accumulation
        streaming_chunk = adapter.translate_streaming_completion_to_generate_content(
            mock_response, mock_wrapper
        )
        accumulated_results.append(streaming_chunk)

    # Verify accumulation behavior
    # Most chunks should be empty (because JSON is incomplete)
    empty_chunks = [chunk for chunk in accumulated_results if not chunk]
    non_empty_chunks = [chunk for chunk in accumulated_results if chunk]

    # Should have several empty chunks while accumulating
    assert (
        len(empty_chunks) > 0
    ), "Should have empty chunks while accumulating partial JSON"

    # Should have exactly one non-empty chunk when JSON becomes complete
    assert (
        len(non_empty_chunks) == 1
    ), f"Should have exactly one complete chunk, got {len(non_empty_chunks)}"

    # Verify the final complete chunk
    final_chunk = non_empty_chunks[0]
    assert "candidates" in final_chunk
    candidate = final_chunk["candidates"][0]

    # Check parts
    parts = candidate["content"]["parts"]
    assert len(parts) == 1, f"Expected 1 part, got {len(parts)}"

    # Check function call part
    function_part = parts[0]
    assert (
        "functionCall" in function_part
    ), "Should have functionCall in the final chunk"
    function_call = function_part["functionCall"]
    assert (
        function_call["name"] == "read_file"
    ), f"Expected function name 'read_file', got {function_call['name']}"
    assert (
        function_call["args"]["path"] == "/Users/ishaanjaffer/Github/litellm/README.md"
    ), f"Expected complete path, got {function_call['args']}"

    # Verify that accumulated_tool_calls is cleaned up after completion
    assert (
        len(mock_wrapper.accumulated_tool_calls) == 0
    ), "Should clean up completed tool calls from accumulator"


def test_streaming_multiple_partial_tool_calls():
    """Test accumulation of multiple partial tool calls simultaneously"""
    from litellm.google_genai.adapters.transformation import (
        GoogleGenAIAdapter,
        GoogleGenAIStreamWrapper,
    )
    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Delta,
        Function,
        ModelResponseStream,
        StreamingChoices,
    )

    adapter = GoogleGenAIAdapter()
    mock_wrapper = GoogleGenAIStreamWrapper(completion_stream=None)

    # Test data for two tool calls being accumulated simultaneously
    # Format: (tool_call_id, function_name, args_chunk, index)
    test_chunks = [
        ("call_1", "read_file", '{"file1"', 0),  # {"file1"
        ("call_2", "write_file", '{"file2"', 1),  # {"file2"
        ("call_1", None, ': "test1.txt"', 0),  # : "test1.txt"
        ("call_2", None, ': "test2.txt"', 1),  # : "test2.txt"
        ("call_1", None, "}", 0),  # }
        ("call_2", None, "}", 1),  # }
    ]

    completed_chunks = []

    for call_id, function_name, args_chunk, index in test_chunks:
        # Create mock function for tool call
        mock_function = Function(name=function_name, arguments=args_chunk)

        # Create mock streaming tool call delta
        mock_tool_call_delta = ChatCompletionDeltaToolCall(
            id=call_id, type="function", function=mock_function, index=index
        )

        # Create mock delta with tool call
        mock_delta = Delta(content=None, tool_calls=[mock_tool_call_delta])

        mock_choice = StreamingChoices(finish_reason=None, index=0, delta=mock_delta)

        mock_response = ModelResponseStream(
            id="test-streaming",
            choices=[mock_choice],
            created=1234567890,
            model="gpt-3.5-turbo",
            object="chat.completion.chunk",
        )

        # Transform streaming chunk with accumulation
        streaming_chunk = adapter.translate_streaming_completion_to_generate_content(
            mock_response, mock_wrapper
        )
        if streaming_chunk:  # Only collect non-empty chunks
            completed_chunks.append(streaming_chunk)

    # Should have exactly 2 completed chunks (one for each tool call)
    assert (
        len(completed_chunks) == 2
    ), f"Expected 2 completed chunks, got {len(completed_chunks)}"

    # Extract function calls from completed chunks
    function_calls = []
    for chunk in completed_chunks:
        parts = chunk["candidates"][0]["content"]["parts"]
        for part in parts:
            if "functionCall" in part:
                function_calls.append(part["functionCall"])

    # Should have 2 function calls
    assert (
        len(function_calls) == 2
    ), f"Expected 2 function calls, got {len(function_calls)}"

    # Verify both function calls are complete and correct
    function_names = [fc["name"] for fc in function_calls]
    assert "read_file" in function_names, "Should have read_file function call"
    assert "write_file" in function_names, "Should have write_file function call"

    # Verify arguments are correctly assembled
    for fc in function_calls:
        if fc["name"] == "read_file":
            assert (
                fc["args"]["file1"] == "test1.txt"
            ), f"Expected file1: test1.txt, got {fc['args']}"
        elif fc["name"] == "write_file":
            assert (
                fc["args"]["file2"] == "test2.txt"
            ), f"Expected file2: test2.txt, got {fc['args']}"

    # Verify cleanup
    assert (
        len(mock_wrapper.accumulated_tool_calls) == 0
    ), "Should clean up all completed tool calls"


def test_mixed_content_transformation():
    """Test transformation of mixed content (text + function calls)"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    model = "gpt-3.5-turbo"
    contents = [
        {
            "role": "model",
            "parts": [
                {
                    "text": "I'll help you with that. Let me check the weather and also get the forecast."
                },
                {
                    "functionCall": {
                        "name": "get_weather",
                        "args": {"location": "San Francisco"},
                    }
                },
                {
                    "functionCall": {
                        "name": "get_forecast",
                        "args": {"location": "San Francisco", "days": 3},
                    }
                },
            ],
        }
    ]

    completion_request = adapter.translate_generate_content_to_completion(
        model=model, contents=contents
    )

    # Verify the transformation
    messages = completion_request["messages"]
    assert len(messages) == 1

    assistant_msg = messages[0]
    assert assistant_msg["role"] == "assistant"
    assert (
        assistant_msg["content"]
        == "I'll help you with that. Let me check the weather and also get the forecast."
    )
    assert "tool_calls" in assistant_msg
    assert len(assistant_msg["tool_calls"]) == 2

    # Check first tool call
    tool_call1 = assistant_msg["tool_calls"][0]
    assert tool_call1["function"]["name"] == "get_weather"
    args1 = json.loads(tool_call1["function"]["arguments"])
    assert args1["location"] == "San Francisco"

    # Check second tool call
    tool_call2 = assistant_msg["tool_calls"][1]
    assert tool_call2["function"]["name"] == "get_forecast"
    args2 = json.loads(tool_call2["function"]["arguments"])
    assert args2["location"] == "San Francisco"
    assert args2["days"] == 3


def test_completion_to_generate_content_transformation():
    """Test transforming a completion response back to generate_content format"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter
    from litellm.types.llms.openai import ChatCompletionAssistantMessage
    from litellm.types.utils import Choices, ModelResponse, Usage

    adapter = GoogleGenAIAdapter()

    # Create proper mock response using actual types
    mock_message = ChatCompletionAssistantMessage(
        role="assistant", content="Hello! I'm doing well, thank you for asking."
    )

    mock_choice = Choices(finish_reason="stop", index=0, message=mock_message)

    mock_usage = Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)

    # Create mock completion response
    mock_response = ModelResponse(
        id="test-123",
        choices=[mock_choice],
        created=1234567890,
        model="gpt-3.5-turbo",
        object="chat.completion",
        usage=mock_usage,
    )

    # Transform back to generate_content format
    generate_content_response = adapter.translate_completion_to_generate_content(
        mock_response
    )

    assert "text" not in generate_content_response

    assert "candidates" in generate_content_response
    assert len(generate_content_response["candidates"]) == 1

    candidate = generate_content_response["candidates"][0]
    assert candidate["finishReason"] == "STOP"
    assert candidate["index"] == 0
    assert candidate["content"]["role"] == "model"
    assert len(candidate["content"]["parts"]) == 1
    assert (
        candidate["content"]["parts"][0]["text"]
        == "Hello! I'm doing well, thank you for asking."
    )

    assert "usageMetadata" in generate_content_response
    usage = generate_content_response["usageMetadata"]
    assert usage["promptTokenCount"] == 10
    assert usage["candidatesTokenCount"] == 20
    assert usage["totalTokenCount"] == 30


def test_finish_reason_mapping():
    """Test that finish reasons are correctly mapped"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    # Test different finish reason mappings
    test_cases = [
        ("stop", "STOP"),
        ("length", "MAX_TOKENS"),
        ("content_filter", "SAFETY"),
        ("tool_calls", "STOP"),
        ("unknown_reason", "STOP"),  # Default case
        (None, "STOP"),  # None case
    ]

    for openai_reason, expected_google_reason in test_cases:
        result = adapter._map_finish_reason(openai_reason)
        assert result == expected_google_reason


def test_empty_content_handling():
    """Test handling of empty or missing content"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    # Test with empty parts
    model = "gpt-3.5-turbo"
    contents = {"role": "user", "parts": []}

    completion_request = adapter.translate_generate_content_to_completion(
        model=model, contents=contents
    )

    # Should still create a valid request but with empty messages
    assert completion_request["model"] == "gpt-3.5-turbo"
    assert "messages" in completion_request
    assert len(completion_request["messages"]) == 0


def test_handler_parameter_exclusion():
    """Test that the handler properly excludes Google GenAI-specific parameters"""
    from litellm.google_genai.adapters.handler import GenerateContentToCompletionHandler

    # Test parameters that should be excluded
    model = "gpt-3.5-turbo"
    contents = {"role": "user", "parts": [{"text": "Test"}]}
    config = {"temperature": 0.7}

    extra_kwargs = {
        "agenerate_content_stream": True,  # Should be excluded
        "generate_content_stream": True,  # Should be excluded
    }

    completion_kwargs = GenerateContentToCompletionHandler._prepare_completion_kwargs(
        model=model,
        contents=contents,
        config=config,
        stream=False,
        extra_kwargs=extra_kwargs,
    )

    # Verify Google GenAI-specific parameters are excluded
    assert "agenerate_content_stream" not in completion_kwargs
    assert "generate_content_stream" not in completion_kwargs

    # Verify valid OpenAI parameters are present
    assert "model" in completion_kwargs
    assert completion_kwargs["model"] == "gpt-3.5-turbo"
    assert "temperature" in completion_kwargs
    assert completion_kwargs["temperature"] == 0.7


@pytest.mark.parametrize(
    "function_name,is_async,is_stream",
    [
        ("generate_content", False, False),
        ("agenerate_content", True, False),
        ("generate_content_stream", False, True),
        ("agenerate_content_stream", True, True),
    ],
)
def test_api_base_and_api_key_passthrough(function_name, is_async, is_stream):
    """Test that api_base and api_key parameters are passed through to litellm.completion/acompletion when using generate_content"""
    import asyncio
    import unittest.mock

    litellm.turn_on_debug()

    # Import the specific function being tested
    if function_name == "generate_content":
        from litellm.google_genai.main import generate_content as test_function
    elif function_name == "agenerate_content":
        from litellm.google_genai.main import agenerate_content as test_function
    elif function_name == "generate_content_stream":
        from litellm.google_genai.main import generate_content_stream as test_function
    elif function_name == "agenerate_content_stream":
        from litellm.google_genai.main import agenerate_content_stream as test_function

    # Test input parameters
    model = "gpt-3.5-turbo"
    test_api_base = "https://test-api.example.com"
    test_api_key = "test-api-key-123"

    # Mock the appropriate litellm function (completion vs acompletion)
    mock_target = "litellm.acompletion" if is_async else "litellm.completion"

    with unittest.mock.patch(mock_target) as mock_completion:
        # Mock return value
        mock_return = unittest.mock.MagicMock()
        if is_async:
            # For async functions, return a coroutine that resolves to the mock
            async def mock_async_return():
                return mock_return

            mock_completion.return_value = mock_async_return()
        else:
            mock_completion.return_value = mock_return

        # Define the test call
        def make_test_call():
            return test_function(
                model=model,
                contents={"role": "user", "parts": [{"text": "Hello, world!"}]},
                config={
                    "temperature": 0.7,
                },
                api_base=test_api_base,
                api_key=test_api_key,
            )

        # Call the handler with api_base and api_key
        try:
            if is_async:
                # Run the async function
                async def run_async_test():
                    return await make_test_call()

                asyncio.run(run_async_test())
            else:
                make_test_call()
        except Exception:
            # Ignore any errors from the mock response processing
            pass

        # Verify that the appropriate litellm function was called
        mock_completion.assert_called_once()

        # Get the arguments passed to litellm.completion/acompletion
        call_args, call_kwargs = mock_completion.call_args

        # Verify that api_base and api_key were passed through
        assert (
            "api_base" in call_kwargs
        ), f"api_base not found in completion kwargs: {call_kwargs.keys()}"
        assert (
            call_kwargs["api_base"] == test_api_base
        ), f"Expected api_base {test_api_base}, got {call_kwargs['api_base']}"

        assert (
            "api_key" in call_kwargs
        ), f"api_key not found in completion kwargs: {call_kwargs.keys()}"
        assert (
            call_kwargs["api_key"] == test_api_key
        ), f"Expected api_key {test_api_key}, got {call_kwargs['api_key']}"

        # Verify other expected parameters
        assert call_kwargs["model"] == model
        assert len(call_kwargs["messages"]) == 1
        assert call_kwargs["messages"][0]["role"] == "user"
        assert call_kwargs["messages"][0]["content"] == "Hello, world!"
        assert call_kwargs["temperature"] == 0.7

        # Verify stream parameter for streaming functions
        if is_stream:
            pass
        else:
            # For non-streaming, stream should be False or not present
            assert (
                call_kwargs.get("stream") is not True
            ), f"Expected stream not True for {function_name}"


@pytest.mark.asyncio
async def test_a_gemini_request_reaches_the_workspace_its_claude_on_google_cloud_deployment_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID", raising=False)
    monkeypatch.delenv("ANTHROPIC_GOOGLE_CLOUD_BASE_URL", raising=False)
    gateway: Final = Gateway()
    completion_request: Final = GoogleGenAIAdapter().translate_generate_content_to_completion(
        model="anthropic_google_cloud/claude-opus-5-5",
        contents=[{"role": "user", "parts": [{"text": "hi"}]}],
        litellm_params=GenericLiteLLMParams(api_key=GOOGLE_TOKEN, vertex_project=PROJECT, workspace_id=WORKSPACE),
    )

    await litellm.acompletion(**completion_request, client=gateway.async_client())

    (sent,) = gateway.sent
    assert sent.url == MESSAGES_URL


def test_shared_schema_normalization_utilities():
    """Test the shared schema normalization utility functions work correctly"""
    from litellm.litellm_core_utils.json_validation_rule import (
        normalize_json_schema_types,
        normalize_tool_schema,
    )

    # Test normalize_json_schema_types with nested structures
    schema_with_uppercase_types = {
        "type": "OBJECT",
        "properties": {
            "name": {"type": "STRING"},
            "age": {"type": "INTEGER"},
            "active": {"type": "BOOLEAN"},
            "scores": {"type": "ARRAY", "items": {"type": "NUMBER"}},
            "metadata": {
                "type": "OBJECT",
                "properties": {"nested_field": {"type": "STRING"}},
            },
        },
        "required": ["name", "age"],
    }

    normalized_schema = normalize_json_schema_types(schema_with_uppercase_types)

    # Check top-level type normalization
    assert normalized_schema["type"] == "object"

    # Check properties normalization
    props = normalized_schema["properties"]
    assert props["name"]["type"] == "string"
    assert props["age"]["type"] == "integer"
    assert props["active"]["type"] == "boolean"
    assert props["scores"]["type"] == "array"
    assert props["scores"]["items"]["type"] == "number"
    assert props["metadata"]["type"] == "object"
    assert props["metadata"]["properties"]["nested_field"]["type"] == "string"

    # Check non-type fields are preserved
    assert normalized_schema["required"] == ["name", "age"]

    # Test normalize_tool_schema
    tool_with_uppercase_types = {
        "type": "function",
        "function": {
            "name": "test_function",
            "description": "A test function",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "param1": {"type": "STRING"},
                    "param2": {"type": "BOOLEAN"},
                },
            },
        },
    }

    normalized_tool = normalize_tool_schema(tool_with_uppercase_types)

    # Check that function info is preserved
    assert normalized_tool["type"] == "function"
    assert normalized_tool["function"]["name"] == "test_function"
    assert normalized_tool["function"]["description"] == "A test function"

    # Check that parameters are normalized
    params = normalized_tool["function"]["parameters"]
    assert params["type"] == "object"
    assert params["properties"]["param1"]["type"] == "string"
    assert params["properties"]["param2"]["type"] == "boolean"

    # Test edge cases
    assert normalize_json_schema_types("not_a_dict") == "not_a_dict"
    assert normalize_json_schema_types([{"type": "STRING"}]) == [{"type": "string"}]
    assert normalize_tool_schema("not_a_dict") == "not_a_dict"


@pytest.mark.asyncio
async def test_google_generate_content_with_openai():
    """ """
    import unittest.mock

    from litellm.types.llms.openai import ChatCompletionAssistantMessage
    from litellm.types.router import GenericLiteLLMParams
    from litellm.types.utils import Choices, ModelResponse, Usage

    # Create a proper mock response object with expected attributes
    mock_message = ChatCompletionAssistantMessage(
        role="assistant", content="Hello! How can I help you today?"
    )

    mock_choice = Choices(finish_reason="stop", index=0, message=mock_message)

    mock_usage = Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)

    mock_response = ModelResponse(
        id="test-123",
        choices=[mock_choice],
        created=1234567890,
        model="gpt-4o-mini",
        object="chat.completion",
        usage=mock_usage,
    )

    # Use AsyncMock for proper async function mocking - patch at the module level where it's imported
    with unittest.mock.patch(
        "litellm.google_genai.main.litellm.acompletion",
        new_callable=unittest.mock.AsyncMock,
    ) as mock_completion:
        # Set the return value directly on the MagicMock
        mock_completion.return_value = mock_response

        response = await agenerate_content(
            model="openai/gpt-4o-mini",
            contents=[{"role": "user", "parts": [{"text": "Hello, world!"}]}],
            systemInstruction={"parts": [{"text": "You are a helpful assistant."}]},
            safetySettings=[
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "OFF"}
            ],
        )

        # Print the request args sent to litellm.completion
        call_args, call_kwargs = mock_completion.call_args
        print("Arguments sent to litellm.completion:")
        print(f"Args: {call_args}")
        print(f"Kwargs: {call_kwargs}")

        # Verify the mock was called
        mock_completion.assert_called_once()

        # Print the response for verification
        print(f"Response: {response}")
        #########################################################
        # validate only expected fields were sent to litellm.completion
        passed_fields = set(call_kwargs.keys())
        # remove any GenericLiteLLMParams fields
        passed_fields = passed_fields - set(GenericLiteLLMParams.model_fields.keys())
        # extra_headers is now explicitly passed through for providers that need custom headers
        assert passed_fields == set(
            ["model", "messages", "extra_headers"]
        ), f"Expected model, messages, and extra_headers to be passed through, got {passed_fields}"


def test_validate_environment_sets_x_goog_api_key():
    """
    Test that VertexGeminiConfig.validate_environment correctly merges an
    x-goog-api-key dict into the request headers.

    This is the mechanism by which Google AI Studio (Gemini) requests get
    authenticated via header instead of a query-string ?key= parameter.
    """
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    test_api_key = "test-gemini-api-key-123"

    # Simulate what _get_token_and_url returns for Gemini: a dict auth_header
    auth_header_dict = {"x-goog-api-key": test_api_key}

    headers = VertexGeminiConfig().validate_environment(
        api_key=auth_header_dict,
        headers=None,
        model="gemini-2.5-flash",
        messages=[],
        optional_params={},
        litellm_params={},
    )

    assert "x-goog-api-key" in headers, f"x-goog-api-key not in headers: {headers}"
    assert headers["x-goog-api-key"] == test_api_key
    assert headers["Content-Type"] == "application/json"


def test_get_gemini_url_excludes_api_key():
    """
    Verify that get_gemini_url never embeds the API key in the URL.

    API keys in URLs leak through httpx error tracebacks. The key must be
    sent via the x-goog-api-key header instead.
    """
    from litellm.llms.vertex_ai.common_utils import get_gemini_url

    for mode in ("chat", "embedding", "batch_embedding", "count_tokens"):
        url, _ = get_gemini_url(
            mode=mode,
            model="gemini-2.5-flash",
            stream=False,
        )
        assert "key=" not in url, f"API key found in URL for mode={mode}: {url}"

    # Streaming chat should only have ?alt=sse
    url, _ = get_gemini_url(mode="chat", model="gemini-2.5-flash", stream=True)
    assert "key=" not in url, f"API key found in streaming URL: {url}"
    assert "alt=sse" in url, f"Missing alt=sse in streaming URL: {url}"


def test_inline_data_base64_image_transformation():
    """Test transformation of Gemini inline_data (Base64 images) to OpenAI format"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    # Test input with Base64 image
    model = "gpt-4-vision-preview"
    contents = {
        "role": "user",
        "parts": [
            {"text": "What's in this image?"},
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                }
            },
        ],
    }

    # Transform to completion format
    completion_request = adapter.translate_generate_content_to_completion(
        model=model, contents=contents
    )

    # Verify the transformation
    assert completion_request["model"] == model
    assert len(completion_request["messages"]) == 1
    assert completion_request["messages"][0]["role"] == "user"

    # Verify content is an array (multimodal format)
    content = completion_request["messages"][0]["content"]
    assert isinstance(content, list), "Content should be a list for multimodal messages"
    assert len(content) == 2, "Should have 2 content parts (text + image)"

    # Verify text part
    text_part = content[0]
    assert text_part["type"] == "text"
    assert text_part["text"] == "What's in this image?"

    # Verify image part
    image_part = content[1]
    assert image_part["type"] == "image_url"
    assert "image_url" in image_part
    assert "url" in image_part["image_url"]
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        in image_part["image_url"]["url"]
    )


def test_inline_data_image_only_transformation():
    """Test transformation of Gemini inline_data with only image (no text)"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    # Test input with only Base64 image (no text)
    model = "gpt-4-vision-preview"
    contents = {
        "role": "user",
        "parts": [
            {
                "inline_data": {
                    "mime_type": "image/png",
                    "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                }
            }
        ],
    }

    # Transform to completion format
    completion_request = adapter.translate_generate_content_to_completion(
        model=model, contents=contents
    )

    # Verify the transformation
    assert completion_request["model"] == model
    assert len(completion_request["messages"]) == 1
    assert completion_request["messages"][0]["role"] == "user"

    # Verify content is an array (multimodal format)
    content = completion_request["messages"][0]["content"]
    assert isinstance(content, list), "Content should be a list for multimodal messages"
    assert len(content) == 1, "Should have 1 content part (image only)"

    # Verify image part
    image_part = content[0]
    assert image_part["type"] == "image_url"
    assert "image_url" in image_part
    assert "url" in image_part["image_url"]
    assert image_part["image_url"]["url"].startswith("data:image/png;base64,")


def test_inline_data_backward_compatibility_text_only():
    """Test that pure text messages still use simple string format (backward compatibility)"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    # Test input with only text (no images)
    model = "gpt-3.5-turbo"
    contents = {"role": "user", "parts": [{"text": "Hello, how are you?"}]}

    # Transform to completion format
    completion_request = adapter.translate_generate_content_to_completion(
        model=model, contents=contents
    )

    # Verify the transformation
    assert completion_request["model"] == model
    assert len(completion_request["messages"]) == 1
    assert completion_request["messages"][0]["role"] == "user"

    # Verify content is a simple string (not an array) for backward compatibility
    content = completion_request["messages"][0]["content"]
    assert isinstance(
        content, str
    ), "Content should be a string for text-only messages (backward compatibility)"
    assert content == "Hello, how are you?"


def test_tools_transformation_reads_parameters_declaration():
    """The google-genai SDK and REST callers send `parameters` (Gemini Schema types), not `parametersJsonSchema`"""
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()
    tools = [
        {
            "functionDeclarations": [
                {
                    "name": "park_hours_lookup",
                    "description": "Look up park hours for a given date and park.",
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "park_id": {"type": "STRING"},
                            "date": {"type": "STRING"},
                        },
                        "required": ["park_id", "date"],
                    },
                }
            ]
        }
    ]

    completion_request = adapter.translate_generate_content_to_completion(
        model="gpt-4.1",
        contents={"role": "user", "parts": [{"text": "When does EPCOT open?"}]},
        tools=tools,
    )

    assert completion_request["tools"][0]["function"]["parameters"] == {
        "type": "object",
        "properties": {"park_id": {"type": "string"}, "date": {"type": "string"}},
        "required": ["park_id", "date"],
    }


@pytest.mark.parametrize("declarations_key", ["functionDeclarations", "function_declarations"])
@pytest.mark.parametrize("schema_key", ["parametersJsonSchema", "parameters_json_schema"])
def test_tools_transformation_reads_function_declarations_in_either_case(declarations_key: str, schema_key: str):
    """google-genai 3.x sends a Python function tool's schema as snake_case `parameters_json_schema`"""
    schema: Final = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    tools: Final = [{declarations_key: [{"name": "get_weather", schema_key: schema}]}]

    completion_request: Final = GoogleGenAIAdapter().translate_generate_content_to_completion(
        model="gpt-4.1", contents={"role": "user", "parts": [{"text": "Weather in Paris?"}]}, tools=tools
    )

    assert completion_request["tools"][0]["function"]["parameters"] == schema


_WEATHER_TOOL: Final = {
    "function_declarations": [
        {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
    ]
}


@pytest.mark.parametrize(
    "unread_tool",
    [
        {"function_declarations": None, "google_search": {}},
        {"functionDeclarations": None},
        {"google_search": {}},
        {"function_declarations": {"name": "lookup_time"}},
        {"function_declarations": [[{"name": "lookup_time"}]]},
        {"function_declarations": "lookup_time"},
        {"functionDeclarations": ["lookup_time", 7, None]},
        "lookup_time",
        None,
    ],
)
def test_tools_transformation_skips_a_tool_it_cannot_read_without_raising(unread_tool: object):
    completion_request: Final = GoogleGenAIAdapter().translate_generate_content_to_completion(
        model="gpt-4.1",
        contents={"role": "user", "parts": [{"text": "Weather in Paris?"}]},
        tools=[unread_tool, _WEATHER_TOOL],
    )

    assert [tool["function"]["name"] for tool in completion_request["tools"]] == ["get_weather"]


def test_tools_transformation_reads_a_declaration_tuple_skipping_null_items_and_a_null_description():
    tools: Final = [
        {
            "function_declarations": (
                {"name": "get_weather", "description": None, "parameters_json_schema": {"type": "object"}},
                None,
            )
        }
    ]

    completion_request: Final = GoogleGenAIAdapter().translate_generate_content_to_completion(
        model="gpt-4.1", contents={"role": "user", "parts": [{"text": "Weather in Paris?"}]}, tools=tools
    )

    assert completion_request["tools"] == [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    ]


@pytest.mark.parametrize("config_key", ["functionCallingConfig", "function_calling_config"])
@pytest.mark.parametrize(
    ("calling_config", "expected_choice"),
    [
        ({"mode": "NONE"}, "none"),
        ({"mode": "ANY"}, "required"),
        ({"mode": "UNKNOWN"}, "auto"),
        ({"mode": ["NONE"]}, "auto"),
        ("NONE", "auto"),
        (None, "auto"),
    ],
)
def test_tool_config_reads_function_calling_config_in_either_case(
    config_key: str, calling_config: object, expected_choice: str
):
    completion_request: Final = GoogleGenAIAdapter().translate_generate_content_to_completion(
        model="gpt-4.1",
        contents={"role": "user", "parts": [{"text": "Weather in Paris?"}]},
        tool_config={config_key: calling_config},
    )

    assert completion_request["tool_choice"] == expected_choice


def test_tools_transformation_reads_the_camel_case_spelling_when_a_caller_sends_both():
    camel_schema: Final = {"type": "object", "properties": {"city": {"type": "string"}}}
    snake_schema: Final = {"type": "object", "properties": {"town": {"type": "string"}}}
    tools: Final = [
        {
            "functionDeclarations": [
                {"name": "get_weather", "parametersJsonSchema": camel_schema, "parameters_json_schema": snake_schema}
            ],
            "function_declarations": [{"name": "get_time", "parameters_json_schema": snake_schema}],
        }
    ]

    completion_request: Final = GoogleGenAIAdapter().translate_generate_content_to_completion(
        model="gpt-4.1",
        contents={"role": "user", "parts": [{"text": "Weather in Paris?"}]},
        tools=tools,
        tool_config={"functionCallingConfig": {"mode": "NONE"}, "function_calling_config": {"mode": "ANY"}},
    )

    assert [(tool["function"]["name"], tool["function"]["parameters"]) for tool in completion_request["tools"]] == [
        ("get_weather", camel_schema)
    ]
    assert completion_request["tool_choice"] == "none"


def test_tools_transformation_prefers_parameters_json_schema_over_parameters():
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()
    tools = [
        {
            "functionDeclarations": [
                {
                    "name": "lookup",
                    "parametersJsonSchema": {"type": "object", "properties": {"a": {"type": "string"}}},
                    "parameters": {"type": "OBJECT", "properties": {"b": {"type": "STRING"}}},
                }
            ]
        }
    ]

    completion_request = adapter.translate_generate_content_to_completion(
        model="gpt-4.1", contents={"role": "user", "parts": [{"text": "hi"}]}, tools=tools
    )

    assert completion_request["tools"][0]["function"]["parameters"]["properties"] == {"a": {"type": "string"}}


PARK_TIP_GEMINI_SCHEMA = {
    "type": "OBJECT",
    "title": "ParkTipResponse",
    "properties": {
        "park_name": {"type": "STRING"},
        "highlights": {"type": "ARRAY", "items": {"type": "STRING"}},
        "confidence": {"type": "STRING", "enum": ["low", "medium", "high"]},
    },
    "required": ["park_name", "highlights", "confidence"],
}

PARK_TIP_JSON_SCHEMA = {
    "type": "object",
    "title": "ParkTipResponse",
    "properties": {
        "park_name": {"type": "string"},
        "highlights": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["park_name", "highlights", "confidence"],
}


@pytest.mark.parametrize("mime_type_key", ["response_mime_type", "responseMimeType"])
@pytest.mark.parametrize(
    "schema_key,schema",
    [
        ("response_schema", PARK_TIP_GEMINI_SCHEMA),
        ("responseSchema", PARK_TIP_GEMINI_SCHEMA),
        ("response_json_schema", PARK_TIP_JSON_SCHEMA),
        ("responseJsonSchema", PARK_TIP_JSON_SCHEMA),
    ],
)
def test_response_schema_config_maps_to_json_schema_response_format(mime_type_key, schema_key, schema):
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()
    config = {mime_type_key: "application/json", schema_key: schema}

    completion_request = adapter.translate_generate_content_to_completion(
        model="gpt-4.1", contents={"role": "user", "parts": [{"text": "Summarize EPCOT"}]}, config=config
    )

    assert completion_request["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response", "schema": PARK_TIP_JSON_SCHEMA},
    }


def test_response_schema_drops_gemini_property_ordering_at_every_level():
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    sdk_pydantic_schema = {
        "type": "OBJECT",
        "title": "ParkTipResponse",
        "propertyOrdering": ["park_name", "highlights"],
        "properties": {
            "park_name": {"type": "STRING", "title": "Park Name"},
            "highlights": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "property_ordering": ["title", "detail"],
                    "properties": {
                        "title": {"type": "STRING"},
                        "detail": {"type": "STRING", "nullable": True},
                    },
                    "required": ["title"],
                },
            },
        },
        "required": ["park_name", "highlights"],
    }

    completion_request = GoogleGenAIAdapter().translate_generate_content_to_completion(
        model="claude-opus-5",
        contents={"role": "user", "parts": [{"text": "Summarize EPCOT"}]},
        config={"responseMimeType": "application/json", "responseSchema": sdk_pydantic_schema},
    )

    assert completion_request["response_format"]["json_schema"]["schema"] == {
        "type": "object",
        "title": "ParkTipResponse",
        "properties": {
            "park_name": {"type": "string", "title": "Park Name"},
            "highlights": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "detail": {"type": "string", "nullable": True},
                    },
                    "required": ["title"],
                },
            },
        },
        "required": ["park_name", "highlights"],
    }
    assert sdk_pydantic_schema["propertyOrdering"] == ["park_name", "highlights"]
    assert sdk_pydantic_schema["properties"]["highlights"]["items"]["property_ordering"] == ["title", "detail"]


def test_response_schema_without_mime_type_still_maps_to_json_schema():
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    completion_request = adapter.translate_generate_content_to_completion(
        model="gpt-4.1",
        contents={"role": "user", "parts": [{"text": "Summarize EPCOT"}]},
        config={"responseSchema": PARK_TIP_GEMINI_SCHEMA},
    )

    assert completion_request["response_format"]["type"] == "json_schema"
    assert completion_request["response_format"]["json_schema"]["schema"] == PARK_TIP_JSON_SCHEMA


@pytest.mark.parametrize(
    "config",
    [
        {"temperature": 0.2},
        {"responseMimeType": "text/plain"},
        {"responseMimeType": "application/json"},
        {"response_mime_type": "application/json", "temperature": 0.2},
        {"responseMimeType": "text/x.enum", "responseSchema": {"type": "STRING", "enum": ["a", "b"]}},
        {"responseMimeType": "application/json", "responseSchema": {"type": "ARRAY", "items": {"type": "STRING"}}},
        {"responseMimeType": "application/json", "responseSchema": {"type": "STRING", "enum": ["a", "b"]}},
        {"responseMimeType": "application/json", "responseSchema": {"properties": {"a": {"type": "STRING"}}}},
        {"responseMimeType": "application/json", "responseSchema": None},
    ],
)
def test_output_config_outside_object_schema_leaves_response_format_unset(config):
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    completion_request = adapter.translate_generate_content_to_completion(
        model="gpt-4.1", contents={"role": "user", "parts": [{"text": "Pick one"}]}, config=config
    )

    assert "response_format" not in completion_request


def test_response_schema_is_not_sent_to_deployment_without_response_format_support():
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter
    from litellm.types.router import GenericLiteLLMParams

    adapter = GoogleGenAIAdapter()
    config = {"responseMimeType": "application/json", "responseSchema": PARK_TIP_GEMINI_SCHEMA, "temperature": 0.2}

    completion_request = adapter.translate_generate_content_to_completion(
        model="openai/gpt-4",
        contents={"role": "user", "parts": [{"text": "Summarize EPCOT"}]},
        config=config,
        litellm_params=GenericLiteLLMParams(custom_llm_provider="openai"),
    )

    assert "response_format" not in completion_request
    assert completion_request["temperature"] == 0.2


def test_response_schema_is_sent_when_provider_cannot_be_resolved():
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()

    completion_request = adapter.translate_generate_content_to_completion(
        model="my-unmapped-deployment-alias",
        contents={"role": "user", "parts": [{"text": "Summarize EPCOT"}]},
        config={"responseSchema": PARK_TIP_GEMINI_SCHEMA},
    )

    assert completion_request["response_format"]["json_schema"]["schema"] == PARK_TIP_JSON_SCHEMA


def test_pydantic_generation_config_is_tolerated():
    from pydantic import BaseModel

    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    class SdkStyleConfig(BaseModel):
        response_mime_type: str = "application/json"
        response_schema: dict[str, object] = PARK_TIP_GEMINI_SCHEMA

    adapter = GoogleGenAIAdapter()

    completion_request = adapter.translate_generate_content_to_completion(
        model="gpt-4.1", contents={"role": "user", "parts": [{"text": "hi"}]}, config=SdkStyleConfig()
    )

    assert completion_request["messages"] == [{"role": "user", "content": "hi"}]
    assert "response_format" not in completion_request


def test_null_parameters_json_schema_falls_back_to_parameters():
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()
    tools = [
        {
            "functionDeclarations": [
                {
                    "name": "lookup",
                    "parametersJsonSchema": None,
                    "parameters": {"type": "OBJECT", "properties": {"b": {"type": "STRING"}}},
                }
            ]
        }
    ]

    completion_request = adapter.translate_generate_content_to_completion(
        model="gpt-4.1", contents={"role": "user", "parts": [{"text": "hi"}]}, tools=tools
    )

    assert completion_request["tools"][0]["function"]["parameters"] == {
        "type": "object",
        "properties": {"b": {"type": "string"}},
    }


@pytest.mark.parametrize("parameters", [5, "", "x", [1], True])
def test_non_object_tool_parameters_are_dropped_instead_of_forwarded(parameters):
    from litellm.google_genai.adapters.transformation import GoogleGenAIAdapter

    adapter = GoogleGenAIAdapter()
    tools = [{"functionDeclarations": [{"name": "lookup", "description": "Look it up", "parameters": parameters}]}]

    completion_request = adapter.translate_generate_content_to_completion(
        model="gpt-4.1", contents={"role": "user", "parts": [{"text": "hi"}]}, tools=tools
    )

    assert completion_request["tools"][0]["function"] == {"name": "lookup", "description": "Look it up"}


def test_streaming_chunk_has_no_top_level_text():
    from litellm.google_genai.adapters.transformation import (
        GoogleGenAIAdapter,
        GoogleGenAIStreamWrapper,
    )
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    adapter = GoogleGenAIAdapter()
    mock_response = ModelResponseStream(
        id="test-streaming",
        choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="Hello"))],
        created=1234567890,
        model="gpt-4.1",
        object="chat.completion.chunk",
    )

    streaming_chunk = adapter.translate_streaming_completion_to_generate_content(
        mock_response, GoogleGenAIStreamWrapper(completion_stream=None)
    )

    assert streaming_chunk["candidates"][0]["content"]["parts"] == [{"text": "Hello"}]
    assert "text" not in streaming_chunk


@pytest.mark.asyncio
async def test_generate_content_sends_response_schema_and_tool_parameters_to_the_provider(respx_mock, monkeypatch):
    import httpx

    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    route = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-park-tip",
                "object": "chat.completion",
                "created": 1234567890,
                "model": "gpt-4.1",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"park_name": "EPCOT"}'},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            },
        )
    )

    response = await agenerate_content(
        model="openai/gpt-4.1",
        contents=[{"role": "user", "parts": [{"text": "Summarize EPCOT. Do not call tools."}]}],
        tools=[
            {
                "functionDeclarations": [
                    {
                        "name": "park_hours_lookup",
                        "parameters": {
                            "type": "OBJECT",
                            "properties": {"park_id": {"type": "STRING"}},
                            "required": ["park_id"],
                        },
                    }
                ]
            }
        ],
        generationConfig={"response_mime_type": "application/json", "response_schema": PARK_TIP_GEMINI_SCHEMA},
        api_key="sk-test",
    )

    provider_request = json.loads(route.calls.last.request.content)

    assert provider_request["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response", "schema": PARK_TIP_JSON_SCHEMA},
    }
    assert provider_request["tools"][0]["function"]["parameters"] == {
        "type": "object",
        "properties": {"park_id": {"type": "string"}},
        "required": ["park_id"],
    }
    assert response["candidates"][0]["content"]["parts"] == [{"text": '{"park_name": "EPCOT"}'}]
    assert "text" not in response


def _assistant_tool_call_ids(messages: Sequence[AllMessageValues]) -> tuple[tuple[str | None, ...], ...]:
    return tuple(
        tuple(call["id"] for call in msg.get("tool_calls") or ()) for msg in messages if msg["role"] == "assistant"
    )


def _upstream_tool_calls(messages: Sequence[AllMessageValues]) -> tuple[ChatCompletionAssistantToolCall, ...]:
    return tuple(chain.from_iterable(msg.get("tool_calls") or () for msg in messages if msg["role"] == "assistant"))


def _tool_response_ids(messages: Sequence[AllMessageValues]) -> tuple[str, ...]:
    return tuple(msg["tool_call_id"] for msg in messages if msg["role"] == "tool")


def _tool_call_stream_chunk(
    call_id: str | None,
    name: str | None,
    arguments: str | None,
    index: int,
) -> ModelResponseStream:
    return ModelResponseStream(
        id="stream-1",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    content=None,
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            id=call_id,
                            type="function",
                            function=Function(name=name, arguments=arguments),
                            index=index,
                        )
                    ],
                ),
            )
        ],
        created=1234567890,
        model="claude-sonnet-5-5",
        object="chat.completion.chunk",
    )


@pytest.mark.parametrize(
    ("call_key", "response_key"),
    [("functionCall", "functionResponse"), ("function_call", "function_response")],
)
def test_native_function_calls_preserve_explicit_ids_and_disambiguate_duplicates_fifo(
    call_key: str,
    response_key: str,
) -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "Compare London, Paris, and Tokyo weather"}]},
        {
            "role": "model",
            "parts": [
                {call_key: {"name": "lookup", "args": {"city": "London"}}},
                {call_key: {"id": None, "name": "lookup", "args": {"city": "Paris"}}},
                {call_key: {"id": "toolu_1", "name": "forecast", "args": {"city": "London"}}},
                {call_key: {"id": "toolu_2", "name": "forecast", "args": {"city": "Paris"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {response_key: {"name": "lookup", "response": {"temp": 15}}},
                {response_key: {"id": None, "name": "lookup", "response": {"temp": 18}}},
                {response_key: {"id": "toolu_2", "name": "forecast", "response": {"rain": False}}},
                {response_key: {"id": "toolu_1", "name": "forecast", "response": {"rain": True}}},
            ],
        },
        {
            "role": "model",
            "parts": [
                {call_key: {"name": "lookup", "args": {"city": "Tokyo"}}},
                {call_key: {"id": "toolu_tokyo", "name": "lookup", "args": {"city": "Tokyo"}}},
                {call_key: {"name": "forecast", "args": {"city": "Tokyo"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {response_key: {"name": "lookup", "response": {"temp": 22}}},
                {response_key: {"name": "lookup", "response": {"temp": 23}}},
                {response_key: {"name": "forecast", "response": {"rain": False}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert [msg["role"] for msg in messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
        "tool",
        "assistant",
        "tool",
        "tool",
        "tool",
    ]
    assert _assistant_tool_call_ids(messages) == (
        ("call_lookup", "call_lookup_2", "toolu_1", "toolu_2"),
        ("call_lookup_3", "toolu_tokyo", "call_forecast"),
    )
    assert _tool_response_ids(messages) == (
        "call_lookup",
        "call_lookup_2",
        "toolu_2",
        "toolu_1",
        "call_lookup_3",
        "toolu_tokyo",
        "call_forecast",
    )


def test_native_function_call_ids_resolve_collisions_between_generated_and_explicit_ids() -> None:
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": "call_lookup", "name": "lookup", "args": {"q": "explicit_base"}}},
                {"functionCall": {"name": "lookup", "args": {"q": "generated_first"}}},
                {"functionCall": {"id": "call_lookup_2", "name": "lookup", "args": {"q": "collides_with_generated"}}},
                {"functionCall": {"name": "lookup", "args": {"q": "generated_second"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": "call_lookup_2", "name": "lookup", "response": {"hit": "collides"}}},
                {"functionResponse": {"id": "call_lookup_2", "name": "lookup", "response": {"hit": "echoed_gen"}}},
                {"functionResponse": {"name": "lookup", "response": {"hit": "omitted_for_generated_second"}}},
                {"functionResponse": {"id": "call_lookup", "name": "lookup", "response": {"hit": "explicit_base"}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert _assistant_tool_call_ids(messages) == (("call_lookup", "call_lookup_2", "call_lookup_2_2", "call_lookup_3"),)
    assert _tool_response_ids(messages) == (
        "call_lookup_2_2",
        "call_lookup_2",
        "call_lookup_3",
        "call_lookup",
    )


def test_native_duplicate_explicit_ids_and_missing_names_are_disambiguated() -> None:
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": "dup_id", "name": "search", "args": {"q": "first"}}},
                {"functionCall": {"id": "dup_id", "name": "search", "args": {"q": "second"}}},
                {"functionCall": {"args": {"q": "nameless"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": "dup_id", "name": "search", "response": {"hit": "first"}}},
                {"functionResponse": {"id": "dup_id", "name": "search", "response": {"hit": "second"}}},
                {"functionResponse": {"response": {"hit": "nameless"}}},
                {"functionResponse": {"id": "unmatched_explicit", "name": "search", "response": {"hit": "orphan"}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert _assistant_tool_call_ids(messages) == (("dup_id", "dup_id_2", "call_unknown"),)
    assert _tool_response_ids(messages) == ("dup_id", "dup_id_2", "call_unknown", "dup_id")


def test_native_abandoned_turn_reserves_ids_without_matching_later_responses() -> None:
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": "call_lookup_2", "name": "lookup", "args": {"q": "abandoned_explicit"}}},
                {"functionCall": {"name": "lookup", "args": {"q": "abandoned_omitted"}}},
            ],
        },
        {"role": "user", "parts": [{"text": "Cancel those lookups and run a new one"}]},
        {
            "role": "model",
            "parts": [{"functionCall": {"name": "lookup", "args": {"q": "fresh"}}}],
        },
        {
            "role": "user",
            "parts": [{"functionResponse": {"name": "lookup", "response": {"hit": "fresh"}}}],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert _assistant_tool_call_ids(messages) == (
        ("call_lookup_2", "call_lookup"),
        ("call_lookup_3",),
    )
    assert _tool_response_ids(messages) == ("call_lookup_3",)


def test_native_function_calls_split_across_consecutive_model_contents_share_one_turn() -> None:
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"name": "lookup", "args": {"q": "answered"}}},
                {"functionCall": {"name": "lookup", "args": {"q": "abandoned"}}},
            ],
        },
        {"role": "user", "parts": [{"functionResponse": {"name": "lookup", "response": {"hit": "answered"}}}]},
        {"role": "user", "parts": [{"text": "Never mind, compare Tokyo and Osaka instead"}]},
        {"role": "model", "parts": [{"text": "Checking both cities."}]},
        {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Tokyo"}}}]},
        {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Osaka"}}}]},
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"name": "get_weather", "response": {"city": "Tokyo"}}},
                {"functionResponse": {"name": "get_weather", "response": {"city": "Osaka"}}},
                {"functionResponse": {"name": "lookup", "response": {"hit": "late"}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert _assistant_tool_call_ids(messages) == (
        ("call_lookup", "call_lookup_2"),
        (),
        ("call_get_weather",),
        ("call_get_weather_2",),
    )
    tool_results: Final = [(msg["tool_call_id"], msg["content"]) for msg in messages if msg["role"] == "tool"]
    assert tool_results == [
        ("call_lookup", '{"hit": "answered"}'),
        ("call_lookup_2", missing_tool_result_message("call_lookup_2", "lookup")["content"]),
        ("call_get_weather", '{"city": "Tokyo"}'),
        ("call_get_weather_2", '{"city": "Osaka"}'),
        ("call_lookup", '{"hit": "late"}'),
    ]


def test_native_model_turn_with_calls_then_text_still_drops_earlier_waiting_calls() -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "Weather?"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "lookup", "args": {"city": "Rome"}}}]},
        {"role": "user", "parts": [{"text": "Skip that one"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "lookup", "args": {"city": "London"}}}]},
        {"role": "model", "parts": [{"text": "Checking."}]},
        {"role": "user", "parts": [{"functionResponse": {"name": "lookup", "response": {"city": "London"}}}]},
    ]
    assert _city_results(GoogleGenAIAdapter()._transform_contents_to_messages(contents)) == (
        ("London", '{"city": "London"}'),
    )


def test_call_left_out_after_an_earlier_call_was_abandoned_still_gets_a_no_result_message() -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "Weather?"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "lookup", "args": {"city": "Rome"}}}]},
        {"role": "user", "parts": [{"text": "Skip that one"}]},
        {"role": "model", "parts": [{"text": "Okay."}]},
        {"role": "user", "parts": [{"text": "Paris and London then"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {"name": "lookup", "args": {"city": "Paris"}}},
                {"functionCall": {"name": "lookup", "args": {"city": "London"}}},
            ],
        },
        {"role": "user", "parts": [{"functionResponse": {"name": "lookup", "response": {"city": "Paris"}}}]},
    ]
    skipped: Final = missing_tool_result_message("", "lookup")["content"]
    assert _city_results(GoogleGenAIAdapter()._transform_contents_to_messages(contents)) == (
        ("Paris", '{"city": "Paris"}'),
        ("London", skipped),
    )


def test_native_interleaved_text_between_function_calls_preserves_fifo_pairing() -> None:
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"name": "lookup", "args": {"city": "Tokyo"}}},
                {"text": "Also checking Osaka."},
                {"functionCall": {"name": "lookup", "args": {"city": "Osaka"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"name": "lookup", "response": {"city": "Tokyo", "temp": 22}}},
                {"text": "Both results attached."},
                {"functionResponse": {"name": "lookup", "response": {"city": "Osaka", "temp": 24}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert [msg["role"] for msg in messages] == ["assistant", "tool", "tool", "user"]
    assert messages[0]["content"] == "Also checking Osaka."
    assert messages[3]["content"] == "Both results attached."
    assert _assistant_tool_call_ids(messages) == (("call_lookup", "call_lookup_2"),)
    tool_results: Final = [(msg["tool_call_id"], msg["content"]) for msg in messages if msg["role"] == "tool"]
    assert tool_results == [
        ("call_lookup", '{"city": "Tokyo", "temp": 22}'),
        ("call_lookup_2", '{"city": "Osaka", "temp": 24}'),
    ]


def test_native_responses_with_client_generated_ids_pair_with_id_less_calls_by_name() -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "List the repo and show the git status"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {"name": "run_shell_command", "args": {"command": "ls"}}},
                {"functionCall": {"name": "run_shell_command", "args": {"command": "git status"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "run_shell_command_1764900000000_0",
                        "name": "run_shell_command",
                        "response": {"output": "README.md"},
                    }
                },
                {
                    "functionResponse": {
                        "id": "run_shell_command_1764900000000_1",
                        "name": "run_shell_command",
                        "response": {"output": "clean"},
                    }
                },
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert _assistant_tool_call_ids(messages) == (("call_run_shell_command", "call_run_shell_command_2"),)
    tool_results: Final = [(msg["tool_call_id"], msg["content"]) for msg in messages if msg["role"] == "tool"]
    assert tool_results == [
        ("call_run_shell_command", '{"output": "README.md"}'),
        ("call_run_shell_command_2", '{"output": "clean"}'),
    ]


def _city_results(messages: Sequence[AllMessageValues]) -> tuple[tuple[str | None, object], ...]:
    city_by_call: Final = {
        call["id"].partition(THOUGHT_SIGNATURE_SEPARATOR)[0]: json.loads(call["function"]["arguments"])["city"]
        for call in _upstream_tool_calls(messages)
    }
    return tuple(
        (city_by_call.get(msg["tool_call_id"].partition(THOUGHT_SIGNATURE_SEPARATOR)[0]), msg["content"])
        for msg in messages
        if msg["role"] == "tool"
    )


@pytest.mark.parametrize(
    ("london_id", "paris_id", "stale_id"),
    [
        pytest.param("toolu_london", "toolu_paris", "stale_id", id="stale_id_matches_no_call"),
        pytest.param("toolu.london", "toolu.paris", "toolu:london", id="stale_id_cleans_to_another_calls_id"),
    ],
)
def test_native_unknown_response_id_takes_the_call_left_after_id_matches_across_the_reply_turn(
    london_id: str, paris_id: str, stale_id: str
) -> None:
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": london_id, "name": "lookup", "args": {"city": "London"}}},
                {"functionCall": {"id": paris_id, "name": "lookup", "args": {"city": "Paris"}}},
            ],
        },
        {
            "role": "user",
            "parts": [{"functionResponse": {"id": stale_id, "name": "lookup", "response": {"city": "Paris"}}}],
        },
        {"role": "user", "parts": [{"text": "London came back too"}]},
        {
            "role": "user",
            "parts": [{"functionResponse": {"id": london_id, "name": "lookup", "response": {"city": "London"}}}],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert _city_results(messages) == (("Paris", '{"city": "Paris"}'), ("London", '{"city": "London"}'))


def test_native_extra_response_whose_id_cleans_to_an_answered_call_goes_upstream_on_that_call() -> None:
    contents: Final = [
        {
            "role": "model",
            "parts": [{"functionCall": {"id": "toolu-london", "name": "lookup", "args": {"city": "London"}}}],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": "toolu.london", "name": "lookup", "response": {"city": "Paris"}}},
                {"functionResponse": {"id": "toolu-london", "name": "lookup", "response": {"city": "London"}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert sorted(_city_results(messages), key=str) == [("London", '{"city": "London"}'), ("London", '{"city": "Paris"}')]
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", call_id) for call_id in _tool_response_ids(messages))


@pytest.mark.parametrize(
    ("calls", "orphan", "expected_id"),
    [
        pytest.param((), {"id": "a.b", "name": "lookup"}, "a-b", id="dotted_id"),
        pytest.param((), {"name": "pkg.lookup"}, "call_pkg-lookup", id="dotted_function_name"),
        pytest.param(
            ({"name": "pkg.lookup", "args": {"city": "London"}},),
            {"name": "pkg:lookup"},
            "call_pkg-lookup_2",
            id="function_name_differs_from_a_call_only_by_rejected_characters",
        ),
        pytest.param(
            (
                {"id": "toolu_1", "name": "search", "args": {"city": "Paris"}},
                {"name": "pkg.lookup", "args": {"city": "London"}},
            ),
            {"id": "toolu_1", "name": "pkg:lookup"},
            "toolu_1_2",
            id="id_of_another_functions_call",
        ),
        pytest.param(
            ({"id": "k" * 70, "name": "search", "args": {"city": "London"}},),
            {"id": "k" * 70, "name": "lookup"},
            "call_lookup",
            id="long_id_of_another_functions_call",
        ),
    ],
)
def test_native_result_matching_no_call_goes_upstream_with_a_valid_id_no_call_has(
    calls: tuple[Mapping[str, object], ...], orphan: Mapping[str, object], expected_id: str
) -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "go"}]},
        {"role": "model", "parts": [{"text": "working"}, *({"functionCall": call} for call in calls)]},
        {"role": "user", "parts": [{"functionResponse": {**orphan, "response": {"city": "Paris"}}}]},
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert _tool_response_ids(messages) == (expected_id,)
    assert expected_id not in {call["id"] for call in _upstream_tool_calls(messages)}


def test_native_result_matching_no_call_skips_ids_of_calls_in_earlier_turns() -> None:
    contents: Final = [
        {"role": "model", "parts": [_weather_call("toolu_1_2", "other", "Rome")]},
        {"role": "user", "parts": [_weather_result("toolu_1_2", "other", 9)]},
        {
            "role": "model",
            "parts": [
                _weather_call("toolu_1", "search", "Paris"),
                {"functionCall": {"name": "pkg.lookup", "args": {"city": "London"}}},
            ],
        },
        {"role": "user", "parts": [_weather_result("toolu_1", "pkg:lookup", 18)]},
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert _tool_response_ids(messages)[-1] not in {call["id"] for call in _upstream_tool_calls(messages)}


@pytest.mark.parametrize(
    ("calls", "responses"),
    [
        pytest.param((), ({"id": "a.b", "name": "lookup"}, {"id": "a:b", "name": "lookup"}), id="ids_cleaning_alike"),
        pytest.param(
            (), ({"id": "a.b", "name": "lookup"}, {"id": "a-b", "name": "lookup"}), id="id_cleaning_to_a_later_valid_id"
        ),
        pytest.param(
            (),
            ({"id": "a.b", "name": "lookup"}, {"id": f"a-b{THOUGHT_SIGNATURE_SEPARATOR}s1", "name": "lookup"}),
            id="id_cleaning_to_a_later_signed_valid_id",
        ),
        pytest.param(
            ({"name": "pkg.lookup", "args": {"city": "London"}},),
            ({"name": "pkg.lookup"}, {"name": "pkg:lookup"}, {"name": "pkg:lookup"}),
            id="repeated_responses_to_an_answered_call",
        ),
        pytest.param(
            ({"id": "a.b", "name": "search", "args": {"city": "London"}},),
            ({"id": "a.b", "name": "search"}, {"id": "a.b", "name": "lookup"}, {"id": "a.b_2", "name": "other"}),
            id="id_cleaning_to_an_earlier_results_id",
        ),
        pytest.param(
            ({"id": f"a.b{THOUGHT_SIGNATURE_SEPARATOR}s1", "name": "search", "args": {"city": "London"}},),
            (
                {"id": f"a.b{THOUGHT_SIGNATURE_SEPARATOR}s1", "name": "search"},
                {"id": f"a.b{THOUGHT_SIGNATURE_SEPARATOR}s2", "name": "lookup"},
            ),
            id="ids_differing_only_by_thought_signature",
        ),
        pytest.param(
            (),
            (
                {"id": f"x.y{THOUGHT_SIGNATURE_SEPARATOR}s1", "name": "lookup"},
                {"id": f"x.y{THOUGHT_SIGNATURE_SEPARATOR}s2", "name": "lookup"},
            ),
            id="ids_differing_only_by_thought_signature_with_no_call",
        ),
        pytest.param(
            ({"id": f"a.b{THOUGHT_SIGNATURE_SEPARATOR}s1", "name": "search", "args": {"city": "London"}},),
            (
                {"id": f"a.b{THOUGHT_SIGNATURE_SEPARATOR}s2", "name": "lookup"},
                {"id": f"a.b{THOUGHT_SIGNATURE_SEPARATOR}s1", "name": "search"},
            ),
            id="unmatched_result_before_the_calls_answer",
        ),
        pytest.param((), ({"id": "k" * 70, "name": "lookup"}, {"id": "k" * 70, "name": "lookup"}), id="long_ids"),
        pytest.param(
            ({"id": "a1", "name": "search", "args": {"city": "London"}},),
            ({"id": "a1", "name": "lookup"}, {"id": "a1", "name": "lookup"}),
            id="repeated_responses_with_the_valid_id_of_another_functions_call",
        ),
        pytest.param(
            ({"id": f"{'k' * 70}{THOUGHT_SIGNATURE_SEPARATOR}s1", "name": "search", "args": {"city": "London"}},),
            (
                {"id": f"{'k' * 70}{THOUGHT_SIGNATURE_SEPARATOR}s1", "name": "search"},
                {"id": f"{'k' * 70}{THOUGHT_SIGNATURE_SEPARATOR}s2", "name": "lookup"},
            ),
            id="long_ids_differing_only_by_thought_signature",
        ),
        pytest.param(
            ({"id": f"{THOUGHT_SIGNATURE_SEPARATOR}s1", "name": "lookup", "args": {"city": "London"}},),
            ({"id": f"{THOUGHT_SIGNATURE_SEPARATOR}s1", "name": "lookup"},),
            id="id_that_is_only_a_thought_signature",
        ),
    ],
)
def test_native_results_in_one_reply_turn_go_upstream_with_distinct_valid_ids(
    calls: tuple[Mapping[str, object], ...], responses: tuple[Mapping[str, object], ...]
) -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "go"}]},
        {"role": "model", "parts": [{"text": "working"}, *({"functionCall": call} for call in calls)]},
        {
            "role": "user",
            "parts": [{"functionResponse": {**response, "response": {"city": "Paris"}}} for response in responses],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    unsigned_ids: Final = tuple(
        call_id.partition(THOUGHT_SIGNATURE_SEPARATOR)[0] for call_id in _tool_response_ids(messages)
    )
    assert len(unsigned_ids) == len(responses)
    assert len(set(unsigned_ids)) == len(unsigned_ids)
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", call_id) for call_id in unsigned_ids)


def _calls_in_force_after(call_ids: frozenset[str | None], msg: AllMessageValues) -> frozenset[str | None]:
    if msg["role"] != "assistant":
        return call_ids
    return frozenset(call["id"] for call in msg.get("tool_calls") or ())


def _tool_results_answering_no_preceding_call(messages: Sequence[AllMessageValues]) -> tuple[str, ...]:
    calls_in_force: Final = tuple(accumulate(messages, _calls_in_force_after, initial=frozenset[str | None]()))[1:]
    return tuple(
        msg["tool_call_id"]
        for msg, call_ids in zip(messages, calls_in_force, strict=True)
        if msg["role"] == "tool" and msg["tool_call_id"] not in call_ids
    )


def _weather_round(call_id: str, reply_ids: tuple[str | None, ...]) -> tuple[Mapping[str, object], Mapping[str, object]]:
    replies: Final = tuple(
        {"name": "get_weather", "response": {"result": "18C"}} | ({"id": reply_id} if reply_id else {})
        for reply_id in reply_ids
    )
    return (
        {"role": "model", "parts": [{"functionCall": {"id": call_id, "name": "get_weather", "args": {"city": "Paris"}}}]},
        {"role": "user", "parts": [{"functionResponse": reply} for reply in replies]},
    )


@pytest.mark.parametrize(
    "rounds",
    [
        pytest.param((("w1", ("w1", "a.b")),), id="retry_with_a_new_id_after_the_answer"),
        pytest.param((("w1", ("a.b", "w1")),), id="retry_with_a_new_id_ahead_of_the_answer"),
        pytest.param((("w1", ("w1", "a.b", "a.b")),), id="two_retries_with_one_new_id"),
        pytest.param((("w1", (None, None)),), id="repeated_replies_with_no_id"),
        pytest.param((("w1", ("w1", "a.b")), ("w2", ("w2", "a.b"))), id="retry_in_each_of_two_rounds"),
        pytest.param((("w1", ("w1", "a.b", "a.b")), ("w2", ("w2", "a.b", "a.b"))), id="two_retries_in_each_round"),
    ],
)
def test_native_reply_with_no_waiting_call_goes_upstream_on_a_call_of_its_function(
    rounds: tuple[tuple[str, tuple[str | None, ...]], ...],
) -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "Weather in Paris?"}]},
        *chain.from_iterable(_weather_round(call_id, reply_ids) for call_id, reply_ids in rounds),
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert len(_tool_response_ids(messages)) == sum(len(reply_ids) for _, reply_ids in rounds)
    assert _tool_results_answering_no_preceding_call(messages) == ()


def _calls_made_by(call_ids: frozenset[str | None], msg: AllMessageValues) -> frozenset[str | None]:
    if msg["role"] != "assistant":
        return call_ids
    return call_ids | frozenset(call["id"] for call in msg.get("tool_calls") or ())


def _tool_results_answering_no_earlier_call(messages: Sequence[AllMessageValues]) -> tuple[str, ...]:
    calls_made: Final = tuple(accumulate(messages, _calls_made_by, initial=frozenset[str | None]()))[1:]
    return tuple(
        msg["tool_call_id"]
        for msg, call_ids in zip(messages, calls_made, strict=True)
        if msg["role"] == "tool" and msg["tool_call_id"] not in call_ids
    )


@pytest.mark.parametrize("leftover_id", [pytest.param("a.b", id="new_id"), pytest.param(None, id="no_id")])
def test_native_leftover_reply_to_a_function_only_an_earlier_turn_called_goes_upstream_on_that_call(
    leftover_id: str | None,
) -> None:
    leftover: Final = {"name": "get_weather", "response": {"result": "18C retry"}} | (
        {"id": leftover_id} if leftover_id else {}
    )
    contents: Final = [
        {"role": "user", "parts": [{"text": "Weather in Paris, then the time there?"}]},
        {"role": "model", "parts": [{"functionCall": {"id": "w1", "name": "get_weather", "args": {"city": "Paris"}}}]},
        {"role": "user", "parts": [{"functionResponse": {"id": "w1", "name": "get_weather", "response": {"result": "18C"}}}]},
        {"role": "model", "parts": [{"functionCall": {"id": "t1", "name": "get_time", "args": {"city": "Paris"}}}]},
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": "t1", "name": "get_time", "response": {"result": "14:05"}}},
                {"functionResponse": leftover},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert len(_tool_response_ids(messages)) == 3
    assert _tool_results_answering_no_earlier_call(messages) == ()


def _forecast_response(response_id: str, name: str, city: str) -> Mapping[str, object]:
    return {"functionResponse": {"id": response_id, "name": name, "response": {"city": city}}}


@pytest.mark.parametrize(
    ("earlier_parts", "forecast_calls", "late_parts", "late_results"),
    [
        pytest.param(
            (),
            (("a.2", "Paris"),),
            (_forecast_response("a.2", "forecast", "Paris"),),
            (("Paris", '{"city": "Paris"}'),),
            id="no_earlier_results",
        ),
        pytest.param(
            (_forecast_response("a:2", "other", "Nowhere"),),
            (("a.2", "Paris"),),
            (_forecast_response("a.2", "forecast", "Paris"),),
            (("Paris", '{"city": "Paris"}'),),
            id="earlier_result_whose_id_cleans_alike",
        ),
        pytest.param(
            (),
            (("a.2", "Paris"),),
            (_forecast_response("a:2", "other", "Nowhere"), _forecast_response("a.2", "forecast", "Paris")),
            ((None, '{"city": "Nowhere"}'), ("Paris", '{"city": "Paris"}')),
            id="result_whose_id_cleans_alike_ahead_of_it",
        ),
        pytest.param(
            (),
            ((f"a.2{THOUGHT_SIGNATURE_SEPARATOR}s1", "Paris"),),
            (
                _forecast_response("a:2", "other", "Nowhere"),
                _forecast_response(f"a.2{THOUGHT_SIGNATURE_SEPARATOR}s1", "forecast", "Paris"),
            ),
            ((None, '{"city": "Nowhere"}'), ("Paris", '{"city": "Paris"}')),
            id="result_whose_id_cleans_alike_ahead_of_a_signed_call",
        ),
        pytest.param(
            (),
            ((f"a.2{THOUGHT_SIGNATURE_SEPARATOR}s1", "Paris"),),
            (_forecast_response("a:2", "other", "Nowhere"),),
            ((None, '{"city": "Nowhere"}'),),
            id="result_whose_id_cleans_to_a_signed_call_of_another_function",
        ),
        pytest.param(
            (),
            (("a.2", "Paris"),),
            (_forecast_response("a.2", "forecast", "Paris"), _forecast_response("a.2", "forecast", "Paris")),
            (("Paris", '{"city": "Paris"}'), ("Paris", '{"city": "Paris"}')),
            id="same_answer_sent_twice",
        ),
        pytest.param(
            (),
            (("a.2", "Paris"),),
            (_forecast_response("a:2", "forecast", "Paris"),),
            (("Paris", '{"city": "Paris"}'),),
            id="answer_whose_id_cleans_to_the_calls_id",
        ),
        pytest.param(
            (),
            (("a.2", "Paris"),),
            (_forecast_response("a:2", "forecast", "Rome"), _forecast_response("a.2", "forecast", "Paris")),
            (("Paris", '{"city": "Paris"}'),),
            id="answer_whose_id_cleans_alike_ahead_of_the_exact_answer",
        ),
        pytest.param(
            (),
            (("a.2", "Paris"), ("a:2", "Rome")),
            (_forecast_response("a:2", "forecast", "Rome"), _forecast_response("a.2", "forecast", "Paris")),
            (("Rome", '{"city": "Rome"}'), ("Paris", '{"city": "Paris"}')),
            id="answers_to_calls_whose_ids_clean_alike",
        ),
    ],
)
@pytest.mark.parametrize(
    "waiting_parts",
    [
        pytest.param(({"text": "Waiting for the forecast."},), id="after_a_text_turn"),
        pytest.param(
            ({"functionCall": {"name": "clock", "args": {"city": "Oslo"}}},), id="after_a_call_to_another_function"
        ),
    ],
)
def test_native_late_response_whose_id_needed_cleaning_pairs_with_its_call(
    earlier_parts: tuple[Mapping[str, object], ...],
    forecast_calls: tuple[tuple[str, str], ...],
    late_parts: tuple[Mapping[str, object], ...],
    late_results: tuple[tuple[str | None, object], ...],
    waiting_parts: tuple[Mapping[str, object], ...],
) -> None:
    contents: Final = [
        {"role": "user", "parts": [*earlier_parts, {"text": "Weather and forecast?"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": "a.1", "name": "lookup", "args": {"city": "London"}}},
                *(
                    {"functionCall": {"id": call_id, "name": "forecast", "args": {"city": city}}}
                    for call_id, city in forecast_calls
                ),
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": "a.1", "name": "lookup", "response": {"city": "London"}}},
                {"text": "The forecast is still loading"},
            ],
        },
        {"role": "model", "parts": list(waiting_parts)},
        {"role": "user", "parts": list(late_parts)},
    ]
    results: Final = _city_results(GoogleGenAIAdapter()._transform_contents_to_messages(contents))
    assert ("London", '{"city": "London"}') in results
    assert results[-len(late_results) :] == late_results


@pytest.mark.parametrize(
    "extra_response",
    [
        pytest.param({"id": "a.b", "name": "lookup"}, id="id_matching_no_call"),
        pytest.param({"name": "pkg.lookup"}, id="second_response_to_an_answered_call"),
    ],
)
def test_native_extra_response_in_an_earlier_turn_leaves_later_turns_unchanged(
    extra_response: Mapping[str, object],
) -> None:
    def conversation(extra_responses: tuple[Mapping[str, object], ...]) -> tuple[Mapping[str, object], ...]:
        return (
            {"role": "model", "parts": [{"functionCall": {"name": "pkg.lookup", "args": {"city": "Rome"}}}]},
            {
                "role": "user",
                "parts": [
                    {"functionResponse": {"name": "pkg.lookup", "response": {"city": "Rome"}}},
                    *({"functionResponse": {**extra, "response": {"city": "Nowhere"}}} for extra in extra_responses),
                ],
            },
            {
                "role": "model",
                "parts": [
                    {"functionCall": {"id": "a.b", "name": "lookup", "args": {"city": "London"}}},
                    {"functionCall": {"name": "pkg.lookup", "args": {"city": "Paris"}}},
                ],
            },
            {
                "role": "user",
                "parts": [
                    {"functionResponse": {"id": "a.b", "name": "lookup", "response": {"city": "London"}}},
                    {"functionResponse": {"name": "pkg.lookup", "response": {"city": "Paris"}}},
                ],
            },
        )

    adapter: Final = GoogleGenAIAdapter()
    with_extra: Final = adapter._transform_contents_to_messages(conversation((extra_response,)))
    without_extra: Final = adapter._transform_contents_to_messages(conversation(()))
    assert with_extra[-3:] == without_extra[-3:]


@pytest.mark.parametrize(
    ("earlier_calls", "late_calls", "late_replies"),
    [
        pytest.param(
            (),
            (("pkg.lookup", "London"), ("pkg.lookup", "Paris")),
            (("pkg.lookup", "London"), ("pkg.lookup", "Paris")),
            id="dotted_function_called_twice",
        ),
        pytest.param(
            (),
            (("pkg.lookup", "London"), ("pkg-lookup", "Paris")),
            (("pkg-lookup", "Paris"), ("pkg.lookup", "London")),
            id="functions_whose_names_clean_alike",
        ),
        pytest.param(
            (("lookup", "Rome"),),
            (("lookup", "London"), ("lookup", "Paris")),
            (("lookup", "London"), ("lookup", "Paris")),
            id="function_called_in_an_earlier_round",
        ),
    ],
)
def test_native_late_responses_with_no_id_pair_with_their_calls(
    earlier_calls: tuple[tuple[str, str], ...],
    late_calls: tuple[tuple[str, str], ...],
    late_replies: tuple[tuple[str, str], ...],
) -> None:
    def calls(named_cities: tuple[tuple[str, str], ...]) -> Mapping[str, object]:
        return {
            "role": "model",
            "parts": [{"functionCall": {"name": name, "args": {"city": city}}} for name, city in named_cities],
        }

    def replies(named_cities: tuple[tuple[str, str], ...]) -> Mapping[str, object]:
        return {
            "role": "user",
            "parts": [{"functionResponse": {"name": name, "response": {"city": city}}} for name, city in named_cities],
        }

    contents: Final = [
        {"role": "user", "parts": [{"text": "Weather?"}]},
        *((calls(earlier_calls), replies(earlier_calls)) if earlier_calls else ()),
        calls(late_calls),
        {"role": "user", "parts": [{"text": "Still loading"}]},
        {"role": "model", "parts": [{"text": "Waiting for the results."}]},
        replies(late_replies),
    ]
    results: Final = _city_results(GoogleGenAIAdapter()._transform_contents_to_messages(contents))
    assert results[-len(late_replies) :] == tuple((city, json.dumps({"city": city})) for _, city in late_replies)


def test_native_non_string_ids_still_translate_and_pair_by_name() -> None:
    contents: Final = [
        {"role": "model", "parts": [{"functionCall": {"id": 7, "name": "lookup", "args": {"city": "Tokyo"}}}]},
        {"role": "user", "parts": [{"functionResponse": {"id": 7, "name": "lookup", "response": {"temp": 22}}}]},
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert _assistant_tool_call_ids(messages) == (("call_lookup",),)
    tool_results: Final = [(msg["tool_call_id"], msg["content"]) for msg in messages if msg["role"] == "tool"]
    assert tool_results == [("call_lookup", '{"temp": 22}')]


def test_native_id_less_responses_pair_in_call_order_when_only_some_calls_have_ids() -> None:
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": "toolu_london", "name": "lookup", "args": {"city": "London"}}},
                {"functionCall": {"name": "lookup", "args": {"city": "Paris"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"name": "lookup", "response": {"city": "London"}}},
                {"functionResponse": {"name": "lookup", "response": {"city": "Paris"}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert _assistant_tool_call_ids(messages) == (("toolu_london", "call_lookup"),)
    tool_results: Final = [(msg["tool_call_id"], msg["content"]) for msg in messages if msg["role"] == "tool"]
    assert tool_results == [
        ("toolu_london", '{"city": "London"}'),
        ("call_lookup", '{"city": "Paris"}'),
    ]


@pytest.mark.parametrize(
    ("name", "london_call_id", "paris_call_id", "london_response_id", "paris_response_id"),
    [
        pytest.param("lookup", None, None, "call_lookup", "call_lookup_2", id="generated_ids"),
        pytest.param(
            "pkg.lookup", None, None, "call_pkg.lookup", "call_pkg.lookup_2", id="generated_ids_of_a_dotted_function"
        ),
        pytest.param(
            "lookup",
            f"a.b{THOUGHT_SIGNATURE_SEPARATOR}s1",
            f"c.d{THOUGHT_SIGNATURE_SEPARATOR}s2",
            f"a-b{THOUGHT_SIGNATURE_SEPARATOR}s1",
            f"c-d{THOUGHT_SIGNATURE_SEPARATOR}s2",
            id="cleaned_signed_ids",
        ),
    ],
)
def test_native_responses_echoing_upstream_ids_pair_by_id_in_any_order(
    name: str,
    london_call_id: str | None,
    paris_call_id: str | None,
    london_response_id: str,
    paris_response_id: str,
) -> None:
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": london_call_id, "name": name, "args": {"city": "London"}}},
                {"functionCall": {"id": paris_call_id, "name": name, "args": {"city": "Paris"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": paris_response_id, "name": name, "response": {"city": "Paris"}}},
                {"functionResponse": {"id": london_response_id, "name": name, "response": {"city": "London"}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert _city_results(messages) == (("Paris", '{"city": "Paris"}'), ("London", '{"city": "London"}'))


def test_native_client_ids_over_64_chars_are_shortened_upstream_and_still_pair() -> None:
    shared_prefix: Final = "agent-run/" + "x" * 60
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": f"{shared_prefix}/paris", "name": "lookup", "args": {"city": "Paris"}}},
                {"functionCall": {"id": f"{shared_prefix}/rome", "name": "lookup", "args": {"city": "Rome"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": f"{shared_prefix}/rome", "name": "lookup", "response": {"city": "Rome"}}},
                {"functionResponse": {"id": f"{shared_prefix}/paris", "name": "lookup", "response": {"city": "Paris"}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    calls: Final = _upstream_tool_calls(messages)
    call_city_by_id: Final = {call["id"]: json.loads(call["function"]["arguments"])["city"] for call in calls}
    tool_results: Final = [(msg["tool_call_id"], msg["content"]) for msg in messages if msg["role"] == "tool"]
    assert len(call_city_by_id) == 2
    assert all(len(call_id) <= 64 for call_id in call_city_by_id)
    assert [(call_city_by_id[call_id], content) for call_id, content in tool_results] == [
        ("Rome", '{"city": "Rome"}'),
        ("Paris", '{"city": "Paris"}'),
    ]


def test_client_ids_reach_upstream_unchanged_up_to_64_chars_and_are_shortened_to_64_past_it() -> None:
    at_limit: Final = "call_" + "a" * 59
    past_limit: Final = "call_" + "b" * 60
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": at_limit, "name": "lookup", "args": {"city": "Paris"}}},
                {"functionCall": {"id": past_limit, "name": "lookup", "args": {"city": "Rome"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": at_limit, "name": "lookup", "response": {"city": "Paris"}}},
                {"functionResponse": {"id": past_limit, "name": "lookup", "response": {"city": "Rome"}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    upstream_ids: Final = tuple(call["id"] for call in _upstream_tool_calls(messages))
    assert upstream_ids[0] == at_limit
    assert upstream_ids[1] != past_limit and len(upstream_ids[1]) == 64
    assert _tool_response_ids(messages) == upstream_ids


@pytest.mark.parametrize("name_length", [59, 60, 64])
@pytest.mark.parametrize("calls", [1, 2], ids=["one_call", "two_calls_to_the_function"])
def test_calls_without_ids_to_a_long_function_name_go_upstream_with_ids_of_at_most_64_chars(
    name_length: int, calls: int
) -> None:
    name: Final = ("look_up_the_weather_forecast_for_the_city_the_user_named_" + "x" * 64)[:name_length]
    cities: Final = ("Paris", "Rome")[:calls]
    contents: Final = [
        {"role": "user", "parts": [{"text": "Weather?"}]},
        {"role": "model", "parts": [{"functionCall": {"name": name, "args": {"city": city}}} for city in cities]},
        {
            "role": "user",
            "parts": [{"functionResponse": {"name": name, "response": {"city": city}}} for city in cities],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    upstream_ids: Final = tuple(call["id"] for call in _upstream_tool_calls(messages))
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", call_id) for call_id in upstream_ids)
    assert len(set(upstream_ids)) == calls
    assert _tool_response_ids(messages) == upstream_ids


def test_thought_signed_client_ids_keep_their_signature_when_shortened_or_numbered() -> None:
    signature: Final = "CiQBjz1rX" + "s" * 300
    paris_id: Final = f"call_{'p' * 70}{THOUGHT_SIGNATURE_SEPARATOR}{signature}"
    rome_id: Final = f"call_rome{THOUGHT_SIGNATURE_SEPARATOR}{signature}"
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": paris_id, "name": "lookup", "args": {"city": "Paris"}}},
                {"functionCall": {"id": rome_id, "name": "lookup", "args": {"city": "Rome"}}},
                {"functionCall": {"id": rome_id, "name": "lookup", "args": {"city": "Rome again"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": rome_id, "name": "lookup", "response": {"city": "Rome"}}},
                {"functionResponse": {"id": paris_id, "name": "lookup", "response": {"city": "Paris"}}},
                {"functionResponse": {"id": rome_id, "name": "lookup", "response": {"city": "Rome again"}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    calls: Final = _upstream_tool_calls(messages)
    call_city_by_id: Final = {call["id"]: json.loads(call["function"]["arguments"])["city"] for call in calls}
    upstream_parts: Final = [call_id.partition(THOUGHT_SIGNATURE_SEPARATOR) for call_id in call_city_by_id]
    tool_results: Final = [(msg["tool_call_id"], msg["content"]) for msg in messages if msg["role"] == "tool"]
    assert len(call_city_by_id) == 3
    assert call_city_by_id[rome_id] == "Rome"
    assert all(len(call_id) <= 64 and kept == signature for call_id, _, kept in upstream_parts)
    assert [(call_city_by_id[call_id], content) for call_id, content in tool_results] == [
        ("Rome", '{"city": "Rome"}'),
        ("Paris", '{"city": "Paris"}'),
        ("Rome again", '{"city": "Rome again"}'),
    ]


def test_client_ids_differing_only_in_thought_signature_stay_unique_once_signatures_are_stripped() -> None:
    cities: Final = (
        ("call_rome", "Rome"),
        (f"call_rome{THOUGHT_SIGNATURE_SEPARATOR}CiQBsigA", "Milan"),
        (f"call_rome{THOUGHT_SIGNATURE_SEPARATOR}CiQBsigB", "Turin"),
    )
    contents: Final = [
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": call_id, "name": "lookup", "args": {"city": city}}} for call_id, city in cities
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": call_id, "name": "lookup", "response": {"city": city}}}
                for call_id, city in reversed(cities)
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    calls: Final = _upstream_tool_calls(messages)
    city_by_unsigned_id: Final = {
        call["id"].partition(THOUGHT_SIGNATURE_SEPARATOR)[0]: json.loads(call["function"]["arguments"])["city"]
        for call in calls
    }
    tool_results: Final = [
        (msg["tool_call_id"].partition(THOUGHT_SIGNATURE_SEPARATOR)[0], msg["content"])
        for msg in messages
        if msg["role"] == "tool"
    ]
    assert len(city_by_unsigned_id) == 3
    assert [(city_by_unsigned_id[call_id], content) for call_id, content in tool_results] == [
        ("Turin", '{"city": "Turin"}'),
        ("Milan", '{"city": "Milan"}'),
        ("Rome", '{"city": "Rome"}'),
    ]


def _anthropic_tool_pairs(messages: list[AllMessageValues]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    unsigned: Final = messages_without_foreign_thought_signatures(
        "acompletion", "claude-sonnet-5-5", messages, "anthropic"
    )
    sent: Final = messages if unsigned is None else cast(list[AllMessageValues], unsigned)
    turns: Final = anthropic_messages_pt(sent, model="claude-sonnet-5-5", llm_provider="anthropic")
    blocks: Final = tuple(chain.from_iterable(turn["content"] for turn in turns if isinstance(turn["content"], list)))
    return (
        tuple(block["id"] for block in blocks if block["type"] == "tool_use"),
        tuple(block["tool_use_id"] for block in blocks if block["type"] == "tool_result"),
    )


def test_client_ids_differing_only_in_characters_claude_rejects_reach_claude_as_distinct_ids() -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "Weather and time in Paris?"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": "tool.1", "name": "get_weather", "args": {"city": "Paris"}}},
                {"functionCall": {"id": "tool:1", "name": "get_time", "args": {"city": "Paris"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": "tool:1", "name": "get_time", "response": {"time": "14:05"}}},
                {"functionResponse": {"id": "tool.1", "name": "get_weather", "response": {"temp_c": 18}}},
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    tool_use_ids, tool_result_ids = _anthropic_tool_pairs(messages)
    result_by_call: Final = {
        call["function"]["name"]: next(
            msg["content"] for msg in messages if msg["role"] == "tool" and msg["tool_call_id"] == call["id"]
        )
        for call in _upstream_tool_calls(messages)
    }
    assert len(set(tool_use_ids)) == 2
    assert sorted(tool_result_ids) == sorted(tool_use_ids)
    assert result_by_call == {"get_weather": '{"temp_c": 18}', "get_time": '{"time": "14:05"}'}


@pytest.mark.parametrize(
    "client_ids",
    [
        pytest.param(("functions.read_file:0", "functions.read_file:1"), id="kimi_ids"),
        pytest.param(("agent/run 1", "agent/run 2"), id="slash_and_space"),
        pytest.param(("x.:thought.:a", "x.:thought.:b"), id="cleaned_form_spells_a_signature_separator"),
    ],
)
def test_client_ids_reach_an_upstream_that_forwards_them_as_distinct_ids_claude_accepts(
    client_ids: tuple[str, ...],
) -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "Read both files"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": client_id, "name": "read_file", "args": {"path": client_id}}}
                for client_id in client_ids
            ],
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": client_id, "name": "read_file", "response": {"path": client_id}}}
                for client_id in reversed(client_ids)
            ],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    unsigned: Final = messages_without_foreign_thought_signatures(
        "acompletion", "databricks-claude-sonnet-5-5", messages, "databricks"
    )
    sent: Final = messages if unsigned is None else cast(list[AllMessageValues], unsigned)
    path_by_call: Final = {
        call["id"]: json.loads(call["function"]["arguments"])["path"] for call in _upstream_tool_calls(sent)
    }
    results: Final = [msg for msg in sent if msg["role"] == "tool"]
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]+", call_id) for call_id in (*path_by_call, *_tool_response_ids(sent)))
    assert len(path_by_call) == len(results) == len(client_ids)
    assert all(json.loads(str(msg["content"]))["path"] == path_by_call[msg["tool_call_id"]] for msg in results)


class _TraceEventCounter:
    events: int = 0

    def __call__(self, frame: types.FrameType, event: str, arg: object) -> "_TraceEventCounter":
        self.events += 1
        return self


def _traced_events_to_number_ids(call_count: int) -> int:
    contents: Final = [
        {"role": "user", "parts": [{"text": "go"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": "x" + "".join(marks), "name": "f", "args": {}}}
                for marks in islice(product(".:", repeat=12), call_count)
            ],
        },
    ]
    counter: Final = _TraceEventCounter()
    previous_trace: Final = sys.gettrace()
    sys.settrace(counter)
    try:
        messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    finally:
        sys.settrace(previous_trace)
    assert len(set(_anthropic_tool_pairs(messages)[0])) == call_count
    return counter.events


def test_client_ids_that_clean_to_one_claude_id_take_linear_work_to_number() -> None:
    assert _traced_events_to_number_ids(400) < 5 * _traced_events_to_number_ids(100)


def _traced_events_to_number_stray_replies(reply_count: int) -> int:
    contents: Final = [
        {"role": "user", "parts": [{"text": "go"}]},
        {"role": "model", "parts": [{"text": "working"}]},
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": "a.b", "name": "lookup", "response": {"n": n}}}
                for n in range(reply_count)
            ],
        },
    ]
    counter: Final = _TraceEventCounter()
    previous_trace: Final = sys.gettrace()
    sys.settrace(counter)
    try:
        messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    finally:
        sys.settrace(previous_trace)
    assert len(set(_tool_response_ids(messages))) == reply_count
    return counter.events


def test_replies_with_one_id_that_match_no_call_take_linear_work_to_number() -> None:
    assert _traced_events_to_number_stray_replies(400) < 5 * _traced_events_to_number_stray_replies(100)


def _traced_events_to_pair_replies_with_made_up_ids(call_count: int) -> int:
    contents: Final = [
        {"role": "user", "parts": [{"text": "go"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "lookup", "args": {}}} for _ in range(call_count)]},
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": f"made-up-{n}", "name": "lookup", "response": {"n": n}}}
                for n in range(call_count)
            ],
        },
    ]
    counter: Final = _TraceEventCounter()
    previous_trace: Final = sys.gettrace()
    sys.settrace(counter)
    try:
        messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    finally:
        sys.settrace(previous_trace)
    assert len(set(_tool_response_ids(messages))) == call_count
    return counter.events


def test_replies_whose_ids_match_no_call_take_linear_work_to_pair() -> None:
    assert _traced_events_to_pair_replies_with_made_up_ids(400) < 5 * _traced_events_to_pair_replies_with_made_up_ids(100)


def _traced_events_for_text_turns_after_unanswered_calls(turn_count: int) -> int:
    text_turns: Final = chain.from_iterable(
        (
            {"role": "user", "parts": [{"text": f"question {n}"}]},
            {"role": "model", "parts": [{"text": f"answer {n}"}]},
        )
        for n in range(turn_count)
    )
    contents: Final = [
        {"role": "user", "parts": [{"text": "go"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "lookup", "args": {}}} for _ in range(10 * turn_count)]},
        *text_turns,
    ]
    counter: Final = _TraceEventCounter()
    previous_trace: Final = sys.gettrace()
    sys.settrace(counter)
    try:
        messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    finally:
        sys.settrace(previous_trace)
    assert len(messages) == 2 + 2 * turn_count
    return counter.events


def test_text_turns_after_unanswered_calls_take_linear_work() -> None:
    small: Final = _traced_events_for_text_turns_after_unanswered_calls(100)
    large: Final = _traced_events_for_text_turns_after_unanswered_calls(400)
    assert large < 5 * small


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    "call_ids",
    [
        pytest.param(("abc", "abc__thought_", "abc__thought_"), id="numbering_would_end_in_a_separator"),
        pytest.param(("a" * 45, "a" * 45 + "__thought_" + "z" * 20), id="length_cap_would_end_in_a_separator"),
    ],
)
def test_unsigned_ids_ending_like_a_signature_separator_reach_claude_as_distinct_ids(call_ids: tuple[str, ...]) -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "go"}]},
        {"role": "model", "parts": [{"functionCall": {"id": call_id, "name": "f", "args": {}}} for call_id in call_ids]},
    ]

    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)

    assert len(set(_anthropic_tool_pairs(messages)[0])) == len(call_ids)


def test_text_entry_between_two_result_entries_goes_after_both_results() -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "Weather in Paris and Rome?"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {"id": "toolu_paris_1", "name": "get_weather", "args": {"city": "Paris"}}},
                {"functionCall": {"id": "toolu_rome_1", "name": "get_weather", "args": {"city": "Rome"}}},
            ],
        },
        {
            "role": "user",
            "parts": [{"functionResponse": {"id": "toolu_paris_1", "name": "get_weather", "response": {"temp_c": 18}}}],
        },
        {"role": "user", "parts": [{"text": "Rome took longer, here it is."}]},
        {
            "role": "user",
            "parts": [{"functionResponse": {"id": "toolu_rome_1", "name": "get_weather", "response": {"temp_c": 24}}}],
        },
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    turns: Final = anthropic_messages_pt(messages, model="claude-sonnet-5-5", llm_provider="anthropic")
    reply: Final = turns[2]["content"]
    assert [msg["role"] for msg in messages] == ["user", "assistant", "tool", "tool", "user"]
    assert _tool_response_ids(messages) == ("toolu_paris_1", "toolu_rome_1")
    assert messages[-1]["content"] == "Rome took longer, here it is."
    assert isinstance(reply, list)
    assert [block["type"] for block in reply] == ["tool_result", "tool_result", "text"]


def _two_weather_calls_then(*replies: dict[str, object]) -> list[dict[str, object]]:
    return [
        {"role": "user", "parts": [{"text": "Weather in Paris and Rome?"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}},
                {"functionCall": {"name": "get_weather", "args": {"city": "Rome"}}},
            ],
        },
        *replies,
    ]


def test_partial_answer_gives_each_unanswered_call_a_no_result_message() -> None:
    contents: Final = _two_weather_calls_then(
        {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {"temp_c": 18}}}]}
    )
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    paris_call, rome_call = _upstream_tool_calls(messages)
    results: Final = {msg["tool_call_id"]: msg["content"] for msg in messages if msg["role"] == "tool"}
    tool_use_ids, tool_result_ids = _anthropic_tool_pairs(messages)
    assert results == {
        paris_call["id"]: '{"temp_c": 18}',
        rome_call["id"]: missing_tool_result_message(rome_call["id"], "get_weather")["content"],
    }
    assert sorted(tool_result_ids) == sorted(tool_use_ids)


_WAITING_FOR_THE_REST: Final = {"role": "model", "parts": [{"text": "Waiting for the rest."}]}


@pytest.mark.parametrize(
    "id_fields",
    [
        pytest.param(({"id": "a"}, {"id": "b"}, {"id": "c"}), id="calls_with_ids"),
        pytest.param(({}, {}, {}), id="calls_with_no_id"),
    ],
)
@pytest.mark.parametrize(
    ("turns_before_first_reply", "skipped_cities"),
    [
        pytest.param((), ("Rome", "Oslo"), id="first_reply_right_after_the_calls"),
        pytest.param(
            ({"role": "user", "parts": [{"text": "Still loading"}]}, _WAITING_FOR_THE_REST),
            (),
            id="every_reply_late",
        ),
        pytest.param(
            ({"role": "user", "parts": [{"text": "Still loading"}]}, {"role": "model", "parts": []}),
            (),
            id="every_reply_late_after_an_empty_model_turn",
        ),
        pytest.param(
            (
                {"role": "user", "parts": [{"text": "Still loading"}]},
                {"role": "model", "parts": [{"thoughtSignature": "c2ln"}]},
            ),
            (),
            id="every_reply_late_after_a_model_turn_with_only_a_thought_signature",
        ),
    ],
)
def test_replies_split_across_late_turns_get_no_result_messages_only_right_after_the_calls(
    id_fields: tuple[Mapping[str, str], ...],
    turns_before_first_reply: tuple[Mapping[str, object], ...],
    skipped_cities: tuple[str, ...],
) -> None:
    cities: Final = (("Paris", 18), ("Rome", 21), ("Oslo", 9))
    replies: Final = tuple(
        {
            "role": "user",
            "parts": [{"functionResponse": {**id_field, "name": "get_weather", "response": {"temp_c": temp_c}}}],
        }
        for id_field, (_, temp_c) in zip(id_fields, cities, strict=True)
    )
    contents: Final = [
        {"role": "user", "parts": [{"text": "Weather in Paris, Rome and Oslo?"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {**id_field, "name": "get_weather", "args": {"city": city}}}
                for id_field, (city, _) in zip(id_fields, cities, strict=True)
            ],
        },
        *turns_before_first_reply,
        replies[0],
        _WAITING_FOR_THE_REST,
        replies[1],
        _WAITING_FOR_THE_REST,
        replies[2],
    ]
    skipped: Final = missing_tool_result_message("", "get_weather")["content"]
    assert _city_results(GoogleGenAIAdapter()._transform_contents_to_messages(contents)) == (
        ("Paris", '{"temp_c": 18}'),
        *((city, skipped) for city in skipped_cities),
        ("Rome", '{"temp_c": 21}'),
        ("Oslo", '{"temp_c": 9}'),
    )


def test_partial_answer_leaves_an_unanswered_call_of_another_function_as_sent() -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "Weather in Paris and time in Rome?"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}},
                {"functionCall": {"name": "get_time", "args": {"city": "Rome"}}},
            ],
        },
        {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {"temp_c": 18}}}]},
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    weather_call, _ = _upstream_tool_calls(messages)
    results: Final = [(msg["tool_call_id"], msg["content"]) for msg in messages if msg["role"] == "tool"]
    assert results == [(weather_call["id"], '{"temp_c": 18}')]


def test_partial_answer_matches_the_function_the_way_pairing_does() -> None:
    contents: Final = [
        {"role": "user", "parts": [{"text": "Look up both"}]},
        {
            "role": "model",
            "parts": [
                {"functionCall": {"args": {"q": "a"}}},
                {"functionCall": {"args": {"q": "b"}}},
            ],
        },
        {"role": "user", "parts": [{"functionResponse": {"response": {"r": 1}}}]},
    ]
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    first_call, second_call = _upstream_tool_calls(messages)
    results: Final = [(msg["tool_call_id"], msg["content"]) for msg in messages if msg["role"] == "tool"]
    assert results[0] == (first_call["id"], '{"r": 1}')
    assert [call_id for call_id, _ in results] == [first_call["id"], second_call["id"]]


def _weather_call(call_id: str, name: str, city: str) -> dict[str, object]:
    return {"functionCall": {"id": call_id, "name": name, "args": {"city": city}}}


def _weather_result(call_id: str, name: str, temp_c: int) -> dict[str, object]:
    return {"functionResponse": {"id": call_id, "name": name, "response": {"temp_c": temp_c}}}


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        pytest.param(
            [
                {
                    "role": "model",
                    "parts": [
                        _weather_call("a", "get_weather", "Paris"),
                        _weather_call("b", "get_weather", "Rome"),
                    ],
                },
                {
                    "role": "user",
                    "parts": [_weather_result("a", "get_weather", 18), _weather_result("a", "get_weather", 18)],
                },
            ],
            [
                ("a", '{"temp_c": 18}'),
                ("a", '{"temp_c": 18}'),
                ("b", missing_tool_result_message("b", "get_weather")["content"]),
            ],
            id="same_function_keeps_the_answered_call_id",
        ),
        pytest.param(
            [
                {
                    "role": "model",
                    "parts": [
                        _weather_call("b", "get_weather", "Rome"),
                        _weather_call("a.b", "get_weather", "Paris"),
                    ],
                },
                {
                    "role": "user",
                    "parts": [_weather_result("a:b", "get_weather", 18), _weather_result("a:b", "get_weather", 18)],
                },
            ],
            [
                ("a-b", '{"temp_c": 18}'),
                ("a-b", '{"temp_c": 18}'),
                ("b", missing_tool_result_message("b", "get_weather")["content"]),
            ],
            id="repeat_of_an_id_that_cleans_to_the_answered_call_keeps_that_call_id",
        ),
        pytest.param(
            [
                {
                    "role": "model",
                    "parts": [
                        _weather_call("a.b", "get_weather", "Paris"),
                        _weather_call("a:b", "get_weather", "Rome"),
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        _weather_result("a:b", "get_weather", 21),
                        _weather_result("a:b", "get_weather", 18),
                        _weather_result("a:b", "get_weather", 21),
                    ],
                },
            ],
            [
                ("a-b_2", '{"temp_c": 21}'),
                ("a-b_2", '{"temp_c": 18}'),
                ("a-b_2", '{"temp_c": 21}'),
                ("a-b", missing_tool_result_message("a-b", "get_weather")["content"]),
            ],
            id="repeats_of_the_second_calls_exact_id_stay_on_it_while_the_first_waits",
        ),
        pytest.param(
            [
                {
                    "role": "model",
                    "parts": [
                        _weather_call("w.1", "get_weather", "Paris"),
                        _weather_call("w.1", "get_weather", "Rome"),
                    ],
                },
                {
                    "role": "user",
                    "parts": [_weather_result("w:1", "get_weather", 18), _weather_result("w:1", "get_weather", 24)],
                },
            ],
            [("w-1", '{"temp_c": 18}'), ("w-1_2", '{"temp_c": 24}')],
            id="cleaned_id_shared_by_two_calls_answers_each_once",
        ),
        pytest.param(
            [
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}},
                        {"functionCall": {"name": "get_weather", "args": {"city": "Rome"}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        _weather_result("call_get_weather", "get_weather", 18),
                        _weather_result("call_get_weather", "get_weather", 24),
                    ],
                },
            ],
            [("call_get_weather", '{"temp_c": 18}'), ("call_get_weather_2", '{"temp_c": 24}')],
            id="default_id_on_replies_to_calls_with_no_id_answers_each_once",
        ),
        pytest.param(
            [
                {
                    "role": "model",
                    "parts": [
                        _weather_call("w.1", "get_weather", "Paris"),
                        _weather_call("w:1", "get_weather", "Rome"),
                    ],
                },
                {
                    "role": "user",
                    "parts": [_weather_result("w.1", "get_weather", 18), _weather_result("w.1", "get_weather", 18)],
                },
            ],
            [
                ("w-1", '{"temp_c": 18}'),
                ("w-1", '{"temp_c": 18}'),
                ("w-1_2", missing_tool_result_message("w-1_2", "get_weather")["content"]),
            ],
            id="repeat_of_the_first_calls_exact_id_stays_on_it_while_the_second_waits",
        ),
        pytest.param(
            [
                {
                    "role": "model",
                    "parts": [
                        _weather_call("w.1", "get_weather", "Paris"),
                        _weather_call("w:1", "get_weather", "Rome"),
                        _weather_call("w.1_2", "get_weather", "Oslo"),
                    ],
                },
                {"role": "user", "parts": [_weather_result("w:1_2", "get_weather", 4)]},
            ],
            [
                ("w-1_2_2", '{"temp_c": 4}'),
                ("w-1", missing_tool_result_message("w-1", "get_weather")["content"]),
                ("w-1_2", missing_tool_result_message("w-1_2", "get_weather")["content"]),
            ],
            id="cleaned_id_answers_the_call_with_that_cleaned_id_before_a_numbered_call_id",
        ),
        pytest.param(
            [
                {
                    "role": "model",
                    "parts": [_weather_call("a", "get_weather", "Paris"), _weather_call("b", "get_time", "Rome")],
                },
                {
                    "role": "user",
                    "parts": [_weather_result("a", "get_weather", 18), _weather_result("a", "get_time", 9)],
                },
            ],
            [("a", '{"temp_c": 18}'), ("b", '{"temp_c": 9}')],
            id="other_function_pairs_by_name",
        ),
        pytest.param(
            [
                {
                    "role": "model",
                    "parts": [_weather_call("a", "get_weather", "Paris"), _weather_call("b", "get_time", "Rome")],
                },
                {
                    "role": "user",
                    "parts": [_weather_result("a", "get_time", 9), _weather_result("a", "get_weather", 18)],
                },
            ],
            [("b", '{"temp_c": 9}'), ("a", '{"temp_c": 18}')],
            id="other_function_first_pairs_by_name",
        ),
        pytest.param(
            [
                {"role": "model", "parts": [_weather_call("a", "get_weather", "Paris")]},
                {
                    "role": "user",
                    "parts": [_weather_result("a", "get_weather", 18), _weather_result("a", "get_time", 9)],
                },
            ],
            [("a", '{"temp_c": 18}'), ("call_get_time", '{"temp_c": 9}')],
            id="uncalled_function_does_not_take_the_call_id",
        ),
        pytest.param(
            [
                {"role": "model", "parts": [_weather_call("a", "get_weather", "Paris")]},
                {"role": "user", "parts": [_weather_result("a", "get_weather", 18)]},
                {"role": "model", "parts": [_weather_call("c", "get_weather", "Rome")]},
                {"role": "user", "parts": [_weather_result("a", "get_weather", 21)]},
            ],
            [("a", '{"temp_c": 18}'), ("c", '{"temp_c": 21}')],
            id="earlier_turn_id_pairs_by_name",
        ),
        pytest.param(
            [
                {"role": "model", "parts": [_weather_call("a", "get_weather", "Paris")]},
                {"role": "user", "parts": [_weather_result("a", "get_weather", 18)]},
                {"role": "model", "parts": [_weather_call("a", "get_weather", "Rome")]},
                {
                    "role": "user",
                    "parts": [_weather_result("a", "get_weather", 21), _weather_result("a", "get_weather", 21)],
                },
            ],
            [("a", '{"temp_c": 18}'), ("a_2", '{"temp_c": 21}'), ("a_2", '{"temp_c": 21}')],
            id="repeat_in_a_later_turn_keeps_that_turn_call_id",
        ),
        pytest.param(
            [
                {"role": "model", "parts": [_weather_call("a", "get_weather", "Paris")]},
                {"role": "user", "parts": [_weather_result("a", "get_weather", 18)]},
                {"role": "model", "parts": [_weather_call("a", "get_weather", "Rome")]},
                {"role": "user", "parts": [_weather_result("a", "get_weather", 21)]},
                {"role": "model", "parts": [{"text": "Both cities are done."}]},
                {"role": "user", "parts": [_weather_result("a", "get_weather", 21)]},
            ],
            [("a", '{"temp_c": 18}'), ("a_2", '{"temp_c": 21}'), ("a_2", '{"temp_c": 21}')],
            id="repeat_after_the_turn_keeps_the_latest_call_id",
        ),
        pytest.param(
            [
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}},
                        {"functionCall": {"name": "get_weather", "args": {"city": "Rome"}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {"functionResponse": {"name": "get_weather", "response": {"temp_c": 18}}},
                        {"functionResponse": {"name": "get_weather", "response": {"temp_c": 21}}},
                    ],
                },
                {"role": "model", "parts": [{"text": "Both cities are done."}]},
                {"role": "user", "parts": [_weather_result("call_get_weather_2", "get_weather", 21)]},
            ],
            [
                ("call_get_weather", '{"temp_c": 18}'),
                ("call_get_weather_2", '{"temp_c": 21}'),
                ("call_get_weather_2", '{"temp_c": 21}'),
            ],
            id="repeat_of_a_numbered_id_after_the_turn_keeps_that_call_id",
        ),
        pytest.param(
            [
                {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}]},
                {
                    "role": "user",
                    "parts": [
                        {"functionResponse": {"name": "get_weather", "response": {"temp_c": 18}}},
                        {"functionResponse": {"name": "get_weather", "response": {"temp_c": 18}}},
                    ],
                },
            ],
            [("call_get_weather", '{"temp_c": 18}'), ("call_get_weather", '{"temp_c": 18}')],
            id="repeat_with_no_id_keeps_the_answered_call_id",
        ),
        pytest.param(
            [
                {
                    "role": "model",
                    "parts": [_weather_call("a", "get_weather", "Paris"), _weather_call("a", "get_weather", "Rome")],
                },
                {
                    "role": "user",
                    "parts": [_weather_result("a", "get_weather", 18), _weather_result("a", "get_weather", 21)],
                },
                {"role": "model", "parts": [_weather_call("t", "get_time", "Rome")]},
                {"role": "user", "parts": [_weather_result("t", "get_time", 9), _weather_result("a", "get_weather", 18)]},
            ],
            [("a", '{"temp_c": 18}'), ("a_2", '{"temp_c": 21}'), ("t", '{"temp_c": 9}'), ("a", '{"temp_c": 18}')],
            id="repeat_after_a_later_turn_keeps_the_first_call_with_that_id",
        ),
    ],
)
def test_result_id_pairs_only_with_a_call_of_the_same_function(
    contents: list[dict[str, object]], expected: list[tuple[str, str]]
) -> None:
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    tool_results: Final = [(msg["tool_call_id"], msg["content"]) for msg in messages if msg["role"] == "tool"]
    assert tool_results == expected


def test_reply_with_no_function_response_gets_no_made_up_results() -> None:
    contents: Final = _two_weather_calls_then({"role": "user", "parts": [{"text": "Never mind."}]})
    messages: Final = GoogleGenAIAdapter()._transform_contents_to_messages(contents)
    assert [msg["role"] for msg in messages] == ["user", "assistant", "user"]


def test_outbound_generate_content_preserves_and_roundtrips_tool_call_ids() -> None:
    adapter: Final = GoogleGenAIAdapter()
    completion_response: Final = ModelResponse(
        id="resp-1",
        choices=[
            Choices(
                finish_reason="tool_calls",
                index=0,
                message=Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id="toolu_01abc",
                            type="function",
                            function=Function(name="get_weather", arguments='{"city": "Tokyo"}'),
                        ),
                        ChatCompletionMessageToolCall(
                            id="",
                            type="function",
                            function=Function(name="ping", arguments="{}"),
                        ),
                    ],
                ),
            )
        ],
        created=1234567890,
        model="claude-sonnet-5-5",
        object="chat.completion",
        usage=Usage(prompt_tokens=10, completion_tokens=12, total_tokens=22),
    )
    outbound: Final = adapter.translate_completion_to_generate_content(completion_response)
    expected_content: Final = {
        "role": "model",
        "parts": [
            {"functionCall": {"id": "toolu_01abc", "name": "get_weather", "args": {"city": "Tokyo"}}},
            {"functionCall": {"name": "ping", "args": {}}},
        ],
    }
    assert outbound["candidates"] == [
        {
            "content": expected_content,
            "finishReason": "STOP",
            "index": 0,
            "safetyRatings": [],
        }
    ]

    roundtrip_messages: Final = adapter._transform_contents_to_messages(
        [
            expected_content,
            {
                "role": "user",
                "parts": [
                    {"functionResponse": {"id": "toolu_01abc", "name": "get_weather", "response": {"temp": "20C"}}},
                    {"functionResponse": {"name": "ping", "response": {"ok": True}}},
                ],
            },
        ]
    )
    assert _assistant_tool_call_ids(roundtrip_messages) == (("toolu_01abc", "call_ping"),)
    assert _tool_response_ids(roundtrip_messages) == ("toolu_01abc", "call_ping")


@pytest.mark.asyncio
async def test_streaming_generate_content_accumulates_and_flushes_tool_call_ids() -> None:
    stream_chunks: Final = (
        _tool_call_stream_chunk("toolu_stream_1", "read_file", '{"pa', 0),
        _tool_call_stream_chunk(None, None, 'th": "a.py"}', 0),
        _tool_call_stream_chunk(None, "no_id_tool", "{}", 1),
        _tool_call_stream_chunk("toolu_stream_2", None, "", 2),
        _tool_call_stream_chunk(None, "list_dir", "", 2),
    )

    async def completion_stream() -> AsyncIterator[ModelResponseStream]:
        for item in stream_chunks:
            yield item

    events: Final = [event async for event in GoogleGenAIStreamWrapper(completion_stream=completion_stream())]
    streamed_parts: Final = chain.from_iterable(event["candidates"][0]["content"]["parts"] for event in events)
    streamed_calls: Final = [part["functionCall"] for part in streamed_parts if "functionCall" in part]
    assert streamed_calls == [
        {"id": "toolu_stream_1", "name": "read_file", "args": {"path": "a.py"}},
        {"name": "no_id_tool", "args": {}},
        {"id": "toolu_stream_2", "name": "list_dir", "args": {}},
    ]


@pytest.mark.asyncio
async def test_streaming_tool_call_id_arriving_in_its_own_chunk_is_kept() -> None:
    stream_chunks: Final = (
        _tool_call_stream_chunk(None, "get_weather", "", 0),
        _tool_call_stream_chunk("toolu_late", None, None, 0),
        _tool_call_stream_chunk(None, None, '{"city": "Paris"}', 0),
    )

    async def completion_stream() -> AsyncIterator[ModelResponseStream]:
        for item in stream_chunks:
            yield item

    events: Final = [event async for event in GoogleGenAIStreamWrapper(completion_stream=completion_stream())]
    streamed_parts: Final = chain.from_iterable(event["candidates"][0]["content"]["parts"] for event in events)
    streamed_calls: Final = [part["functionCall"] for part in streamed_parts if "functionCall" in part]
    assert streamed_calls == [{"id": "toolu_late", "name": "get_weather", "args": {"city": "Paris"}}]
