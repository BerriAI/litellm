"""
Unit tests for OpenAI Chat Completions Guardrail Translation Handler

Tests the handler's ability to process input/output for Chat Completions API
with guardrail transformations, including tool calls.
"""

import json
from collections.abc import Callable, Iterable, Mapping
from itertools import chain
from typing import Any, Final, Literal, Optional, cast

import pytest
from fastapi import HTTPException
from openai.types.responses import ResponseFunctionWebSearch


from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.guardrail_translation.base_translation import StreamingScanKey
from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite
from litellm.llms.openai.chat.guardrail_translation.handler import (
    OpenAIChatCompletionsHandler,
)
from litellm.types.llms.openai import ChatCompletionToolCallChunk
from litellm.types.responses.main import build_web_search_call
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    ChoiceLogprobs,
    Choices,
    Delta,
    Function,
    GenericGuardrailAPIInputs,
    Message,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
)


def _token_logprobs(token: str, alternatives: tuple[str, ...] = ()) -> ChoiceLogprobs:
    return ChoiceLogprobs.model_validate(
        {
            "content": [
                {
                    "token": token,
                    "logprob": -0.1,
                    "top_logprobs": [{"token": alternative, "logprob": -2.0} for alternative in alternatives],
                }
            ]
        }
    )


@pytest.mark.asyncio
async def test_output_guardrail_drops_logprobs_of_a_rewritten_choice_and_unscanned_alternatives_of_the_rest():
    response = ModelResponse(
        choices=[
            Choices(index=0, message=Message(content="secret"), logprobs=_token_logprobs("secret", ("hidden",))),
            Choices(index=1, message=Message(content="KEPT"), logprobs=_token_logprobs("KEPT", ("hidden",))),
            Choices(index=2, message=Message(content="RAW"), logprobs={"tokens": ["RAW"], "alternatives": ["hidden"]}),
        ]
    )

    await OpenAIChatCompletionsHandler().process_output_response(response, MockGuardrail(guardrail_name="test"))

    assert [(choice.message.content, choice.logprobs) for choice in response.choices] == [
        ("SECRET", None),
        ("KEPT", _token_logprobs("KEPT")),
        ("RAW", None),
    ]


class MockGuardrail(CustomGuardrail):
    """Mock guardrail for testing that transforms text and tool calls"""

    def __init__(self, guardrail_name: str = "test"):
        super().__init__(guardrail_name=guardrail_name)
        self.last_inputs = None
        self.last_request_data = None
        self.tool_calls_modified = False

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        """Mock apply_guardrail that uppercases text and modifies tool calls"""
        self.last_inputs = inputs
        self.last_request_data = request_data

        # Return modified inputs (uppercase texts for testing)
        texts = inputs.get("texts", [])
        modified_texts = [text.upper() for text in texts]

        # Modify tool calls in place if present
        tool_calls = inputs.get("tool_calls", [])
        if tool_calls:
            self.tool_calls_modified = True
            for tool_call in tool_calls:
                if isinstance(tool_call, dict) and "function" in tool_call:
                    function = tool_call["function"]
                    if "arguments" in function:
                        # Modify arguments to uppercase JSON string
                        try:
                            args_dict = json.loads(function["arguments"])
                            # Uppercase all string values
                            for key, value in args_dict.items():
                                if isinstance(value, str):
                                    args_dict[key] = value.upper()
                            function["arguments"] = json.dumps(args_dict)
                        except json.JSONDecodeError:
                            # If not JSON, just uppercase the string
                            function["arguments"] = function["arguments"].upper()

        # Return modified inputs as GenericGuardrailAPIInputs
        result: GenericGuardrailAPIInputs = {"texts": modified_texts}
        if tool_calls:
            result["tool_calls"] = tool_calls  # type: ignore
        if "images" in inputs:
            result["images"] = inputs["images"]  # type: ignore
        return result


class MockCopiedToolCallGuardrail(CustomGuardrail):
    """Mock guardrail that returns copied tool calls instead of mutating inputs."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        tool_calls = inputs.get("tool_calls", [])
        copied_tool_calls = []
        for tool_call in tool_calls:
            copied = dict(tool_call)
            function = dict(copied["function"])
            function["arguments"] = json.dumps({"email": "[EMAIL]"})
            copied["function"] = function
            copied_tool_calls.append(copied)

        return GenericGuardrailAPIInputs(
            texts=inputs.get("texts", []),
            tool_calls=copied_tool_calls,
        )


class MockNonListToolCallGuardrail(CustomGuardrail):
    """Mock guardrail that returns tool_calls as a non-list envelope on the response
    path, as some released guardrails do when they assign a detection API JSON dict."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        result = GenericGuardrailAPIInputs(texts=inputs.get("texts", []))
        result["tool_calls"] = {"verdict": "allow", "detections": []}  # type: ignore
        return result


class MockMisalignedToolCallGuardrail(CustomGuardrail):
    """Mock guardrail that returns a tool_calls list whose length differs from the
    input, so it cannot be applied positionally onto the response."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        tool_calls = inputs.get("tool_calls", [])
        shortened = []
        if tool_calls:
            first = dict(tool_calls[0])
            first["function"] = {"name": "x", "arguments": json.dumps({"x": 1})}
            shortened.append(first)
        return GenericGuardrailAPIInputs(
            texts=inputs.get("texts", []),
            tool_calls=shortened,
        )


def _server_tool_call(call_id: str, name: str, arguments: Mapping[str, object]) -> dict[str, object]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _tool_call_ids_names_and_arguments(
    tool_calls: Iterable[ChatCompletionToolCallChunk],
) -> list[tuple[str | None, str | None, str]]:
    return [
        (tool_call["id"], tool_call["function"]["name"], tool_call["function"]["arguments"])
        for tool_call in tool_calls
    ]


def _hosted_web_call_inputs(web_search_calls: Iterable[ResponseFunctionWebSearch]) -> list[tuple[str, str, Optional[str]]]:
    return [
        (call.id, call.status, call.action.query if call.action.type == "search" else call.action.url)
        for call in web_search_calls
    ]


_SEARCH_INPUT: Final = {"query": "jane@example.com"}
_FETCH_INPUT: Final = {"url": "https://example.com/?email=jane@example.com"}


class QueryRedactingGuardrail(CustomGuardrail):
    """Returns copied tool calls with any ``query`` or ``url`` argument redacted, leaving other calls as they came."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[LiteLLMLoggingObj] = None,
    ) -> GenericGuardrailAPIInputs:
        def redacted(tool_call: ChatCompletionToolCallChunk) -> ChatCompletionToolCallChunk:
            arguments: Final[dict[str, object]] = json.loads(tool_call["function"]["arguments"])
            redacted_arguments: Final = {
                key: "[REDACTED]" if key in ("query", "url") else value for key, value in arguments.items()
            }
            if redacted_arguments == arguments:
                return tool_call
            return {**tool_call, "function": {**tool_call["function"], "arguments": json.dumps(redacted_arguments)}}

        return GenericGuardrailAPIInputs(
            texts=inputs.get("texts", []),
            tool_calls=[redacted(tool_call) for tool_call in inputs.get("tool_calls", [])],
        )


class TestOpenAIChatCompletionsHandlerToolsInput:
    """Test input processing with tools (function definitions)"""

    @pytest.mark.asyncio
    async def test_tools_passed_to_guardrail(self):
        """Test that tools (function definitions) are passed to the guardrail"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        # Create input data with tools (function definitions)
        data = {
            "messages": [
                {"role": "user", "content": "What's the weather in Boston?"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather in a location",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {
                                    "type": "string",
                                    "description": "City name",
                                },
                                "unit": {
                                    "type": "string",
                                    "enum": ["celsius", "fahrenheit"],
                                },
                            },
                            "required": ["location"],
                        },
                    },
                }
            ],
        }

        # Process the input
        await handler.process_input_messages(data, guardrail)

        # Verify tools were passed to guardrail
        assert guardrail.last_inputs is not None
        assert "tools" in guardrail.last_inputs
        assert len(guardrail.last_inputs["tools"]) == 1

        tool = guardrail.last_inputs["tools"][0]
        assert tool["type"] == "function"
        assert tool["function"]["name"] == "get_weather"
        assert (
            tool["function"]["description"] == "Get the current weather in a location"
        )
        assert "parameters" in tool["function"]

    @pytest.mark.asyncio
    async def test_multiple_tools_passed_to_guardrail(self):
        """Test that multiple tools are passed to the guardrail"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        data = {
            "messages": [
                {"role": "user", "content": "What's the weather and time?"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "get_time",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
            ],
        }

        await handler.process_input_messages(data, guardrail)

        assert guardrail.last_inputs is not None
        assert "tools" in guardrail.last_inputs
        assert len(guardrail.last_inputs["tools"]) == 2
        assert guardrail.last_inputs["tools"][0]["function"]["name"] == "get_weather"
        assert guardrail.last_inputs["tools"][1]["function"]["name"] == "get_time"

    @pytest.mark.asyncio
    async def test_no_tools_in_request(self):
        """Test that requests without tools work correctly"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        data = {
            "messages": [
                {"role": "user", "content": "Hello"},
            ],
        }

        await handler.process_input_messages(data, guardrail)

        assert guardrail.last_inputs is not None
        # tools should not be in inputs if not provided
        assert (
            "tools" not in guardrail.last_inputs
            or guardrail.last_inputs.get("tools") is None
        )

    @pytest.mark.asyncio
    async def test_tools_and_tool_calls_both_passed(self):
        """Test that both tools (definitions) and tool_calls (invocations) are passed"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        data = {
            "messages": [
                {"role": "user", "content": "What's the weather?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_123",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location": "Boston"}',
                            },
                        }
                    ],
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    },
                }
            ],
        }

        await handler.process_input_messages(data, guardrail)

        assert guardrail.last_inputs is not None
        # Both should be present
        assert "tools" in guardrail.last_inputs
        assert "tool_calls" in guardrail.last_inputs
        assert len(guardrail.last_inputs["tools"]) == 1
        assert len(guardrail.last_inputs["tool_calls"]) == 1


class TestOpenAIChatCompletionsHandlerToolCallsInput:
    """Test input processing with tool calls"""

    @pytest.mark.asyncio
    async def test_extract_tool_calls_from_input_messages(self):
        """Test that tool calls are extracted from input messages"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        # Create input data with tool calls (assistant message)
        data = {
            "messages": [
                {"role": "user", "content": "What's the weather in SF?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_123",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": json.dumps(
                                    {"location": "San Francisco", "unit": "celsius"}
                                ),
                            },
                        }
                    ],
                },
            ]
        }

        # Process the input
        await handler.process_input_messages(data, guardrail)

        # Verify tool calls were extracted and passed to guardrail
        assert guardrail.last_inputs is not None
        assert "tool_calls" in guardrail.last_inputs
        assert len(guardrail.last_inputs["tool_calls"]) == 1

        tool_call = guardrail.last_inputs["tool_calls"][0]
        assert tool_call["id"] == "call_123"
        assert tool_call["function"]["name"] == "get_weather"
        # Note: tool call arguments may already be modified by guardrail
        # Check that it contains location parameter
        assert "location" in tool_call["function"]["arguments"]

        # Verify tool call was modified by guardrail
        assert guardrail.tool_calls_modified is True

        # Verify the message was updated with modified tool call
        modified_tool_call = data["messages"][1]["tool_calls"][0]
        args = json.loads(modified_tool_call["function"]["arguments"])
        assert args["location"] == "SAN FRANCISCO"  # Should be uppercased
        assert args["unit"] == "CELSIUS"  # Should be uppercased

    @pytest.mark.asyncio
    async def test_extract_tool_calls_and_text_from_input_messages(self):
        """Test that both tool calls and text content are extracted"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        # Create input data with both text and tool calls
        data = {
            "messages": [
                {"role": "user", "content": "What's the weather?"},
                {
                    "role": "assistant",
                    "content": "Let me check that for you.",
                    "tool_calls": [
                        {
                            "id": "call_456",
                            "type": "function",
                            "function": {
                                "name": "get_current_weather",
                                "arguments": json.dumps({"location": "Boston"}),
                            },
                        }
                    ],
                },
            ]
        }

        # Process the input
        await handler.process_input_messages(data, guardrail)

        # Verify both texts and tool calls were extracted
        assert guardrail.last_inputs is not None
        assert "texts" in guardrail.last_inputs
        assert "tool_calls" in guardrail.last_inputs

        # Should have 2 texts (user message + assistant message)
        assert len(guardrail.last_inputs["texts"]) == 2
        assert "What's the weather?" in guardrail.last_inputs["texts"]
        assert "Let me check that for you." in guardrail.last_inputs["texts"]

        # Should have 1 tool call
        assert len(guardrail.last_inputs["tool_calls"]) == 1
        assert (
            guardrail.last_inputs["tool_calls"][0]["function"]["name"]
            == "get_current_weather"
        )

        # Verify text content was modified
        assert data["messages"][0]["content"] == "WHAT'S THE WEATHER?"
        assert data["messages"][1]["content"] == "LET ME CHECK THAT FOR YOU."

        # Verify tool call was modified
        modified_tool_call = data["messages"][1]["tool_calls"][0]
        args = json.loads(modified_tool_call["function"]["arguments"])
        assert args["location"] == "BOSTON"

    @pytest.mark.asyncio
    async def test_extract_multiple_tool_calls_from_input(self):
        """Test extraction of multiple tool calls"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        # Create input data with multiple tool calls
        data = {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": json.dumps({"location": "NYC"}),
                            },
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "get_time",
                                "arguments": json.dumps({"timezone": "EST"}),
                            },
                        },
                    ],
                }
            ]
        }

        # Process the input
        await handler.process_input_messages(data, guardrail)

        # Verify multiple tool calls were extracted
        assert guardrail.last_inputs is not None
        assert "tool_calls" in guardrail.last_inputs
        assert len(guardrail.last_inputs["tool_calls"]) == 2

        # Verify both tool calls
        tool_calls = guardrail.last_inputs["tool_calls"]
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert tool_calls[1]["function"]["name"] == "get_time"

        # Verify both were modified
        modified_tool_calls = data["messages"][0]["tool_calls"]
        args1 = json.loads(modified_tool_calls[0]["function"]["arguments"])
        args2 = json.loads(modified_tool_calls[1]["function"]["arguments"])
        assert args1["location"] == "NYC"
        assert args2["timezone"] == "EST"

    @pytest.mark.asyncio
    async def test_tool_calls_separate_from_texts(self):
        """Test that tool calls are passed as a separate parameter, not mixed with texts"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        data = {
            "messages": [
                {"role": "user", "content": "Get weather for LA"},
                {
                    "role": "assistant",
                    "content": "Sure!",
                    "tool_calls": [
                        {
                            "id": "call_xyz",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": json.dumps({"city": "Los Angeles"}),
                            },
                        }
                    ],
                },
            ]
        }

        # Process the input
        await handler.process_input_messages(data, guardrail)

        # Verify tool calls and texts are separate
        assert guardrail.last_inputs is not None
        texts = guardrail.last_inputs.get("texts", [])
        tool_calls = guardrail.last_inputs.get("tool_calls", [])

        # Texts should only contain the content strings
        assert len(texts) == 2
        assert "Get weather for LA" in texts
        assert "Sure!" in texts

        # Tool call arguments should NOT be in texts
        assert not any("Los Angeles" in text for text in texts)

        # Tool calls should be separate
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        # Check that it contains city parameter (may be modified by guardrail)
        assert "city" in tool_calls[0]["function"]["arguments"]

    @pytest.mark.asyncio
    async def test_no_tool_calls_in_input(self):
        """Test that messages without tool calls work correctly"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        # Create input data without tool calls
        data = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        }

        # Process the input
        await handler.process_input_messages(data, guardrail)

        # Verify no tool calls were passed to guardrail
        assert guardrail.last_inputs is not None
        tool_calls = guardrail.last_inputs.get("tool_calls", [])
        assert len(tool_calls) == 0

        # Verify text was still processed
        assert len(guardrail.last_inputs["texts"]) == 2
        assert data["messages"][0]["content"] == "HELLO"
        assert data["messages"][1]["content"] == "HI THERE!"



class TestOpenAIChatCompletionsHandlerToolCallsOutput:
    """Test output processing with tool calls"""

    @pytest.mark.asyncio
    async def test_extract_tool_calls_from_output_response(self):
        """Test that tool calls are extracted from output responses"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        # Create a mock response with tool calls
        response = ModelResponse(
            id="chatcmpl-123",
            created=1234567890,
            model="gpt-4",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_789",
                                type="function",
                                function=Function(
                                    name="search_database",
                                    arguments=json.dumps({"query": "python tutorials"}),
                                ),
                            )
                        ],
                    ),
                )
            ],
        )

        # Process the output
        await handler.process_output_response(response, guardrail)

        # Verify tool calls were extracted and passed to guardrail
        assert guardrail.last_inputs is not None
        assert "tool_calls" in guardrail.last_inputs
        assert len(guardrail.last_inputs["tool_calls"]) == 1

        tool_call = guardrail.last_inputs["tool_calls"][0]
        assert tool_call["function"]["name"] == "search_database"
        # Check that it contains query parameter (may be modified by guardrail)
        assert "query" in tool_call["function"]["arguments"]

        # Verify tool call was modified in response
        response_tool_call = response.choices[0].message.tool_calls[0]
        args = json.loads(response_tool_call.function.arguments)
        assert args["query"] == "PYTHON TUTORIALS"  # Should be uppercased

    @pytest.mark.asyncio
    async def test_extract_tool_calls_and_content_from_output(self):
        """Test extraction of both content and tool calls from output"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        response = ModelResponse(
            id="chatcmpl-456",
            created=1234567890,
            model="gpt-4",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content="I'll search for that information.",
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_999",
                                type="function",
                                function=Function(
                                    name="web_search",
                                    arguments=json.dumps(
                                        {"keywords": "litellm documentation"}
                                    ),
                                ),
                            )
                        ],
                    ),
                )
            ],
        )

        # Process the output
        await handler.process_output_response(response, guardrail)

        # Verify both texts and tool calls were extracted
        assert guardrail.last_inputs is not None
        assert "texts" in guardrail.last_inputs
        assert "tool_calls" in guardrail.last_inputs

        assert len(guardrail.last_inputs["texts"]) == 1
        assert "I'll search for that information." in guardrail.last_inputs["texts"]

        assert len(guardrail.last_inputs["tool_calls"]) == 1

        # Verify both were modified
        assert (
            response.choices[0].message.content == "I'LL SEARCH FOR THAT INFORMATION."
        )
        response_tool_call = response.choices[0].message.tool_calls[0]
        args = json.loads(response_tool_call.function.arguments)
        assert args["keywords"] == "LITELLM DOCUMENTATION"

    @pytest.mark.asyncio
    async def test_extract_multiple_tool_calls_from_output(self):
        """Test extraction of multiple tool calls from output"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        response = ModelResponse(
            id="chatcmpl-789",
            created=1234567890,
            model="gpt-4",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_1",
                                type="function",
                                function=Function(
                                    name="get_weather",
                                    arguments=json.dumps({"location": "Tokyo"}),
                                ),
                            ),
                            ChatCompletionMessageToolCall(
                                id="call_2",
                                type="function",
                                function=Function(
                                    name="get_news",
                                    arguments=json.dumps({"topic": "technology"}),
                                ),
                            ),
                        ],
                    ),
                )
            ],
        )

        # Process the output
        await handler.process_output_response(response, guardrail)

        # Verify multiple tool calls were extracted
        assert guardrail.last_inputs is not None
        assert "tool_calls" in guardrail.last_inputs
        assert len(guardrail.last_inputs["tool_calls"]) == 2

        # Verify both tool calls
        tool_calls = guardrail.last_inputs["tool_calls"]
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert tool_calls[1]["function"]["name"] == "get_news"

        # Verify both were modified
        response_tool_calls = response.choices[0].message.tool_calls
        args1 = json.loads(response_tool_calls[0].function.arguments)
        args2 = json.loads(response_tool_calls[1].function.arguments)
        assert args1["location"] == "TOKYO"
        assert args2["topic"] == "TECHNOLOGY"

    @pytest.mark.asyncio
    async def test_extract_tool_calls_from_real_openai_response(self):
        """Test extraction of tool calls from a real OpenAI API response structure"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail()

        # Create a response matching the exact structure from OpenAI API
        response = ModelResponse(
            id="chatcmpl-abc123",
            created=1699896916,
            model="gpt-4o-mini",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_abc123",
                                type="function",
                                function=Function(
                                    name="get_current_weather",
                                    arguments='{\n"location": "Boston, MA"\n}',
                                ),
                            )
                        ],
                    ),
                )
            ],
        )

        # Process the output
        await handler.process_output_response(response, guardrail)

        # Verify tool calls were extracted and passed to guardrail
        assert guardrail.last_inputs is not None
        assert "tool_calls" in guardrail.last_inputs
        assert len(guardrail.last_inputs["tool_calls"]) == 1

        # Verify the tool call details
        tool_call = guardrail.last_inputs["tool_calls"][0]
        assert tool_call["id"] == "call_abc123"
        assert tool_call["type"] == "function"
        assert tool_call["function"]["name"] == "get_current_weather"

        # Verify arguments can be parsed
        args = json.loads(tool_call["function"]["arguments"])
        assert "location" in args

        # Verify tool call was modified by guardrail (location should be uppercased)
        response_tool_call = response.choices[0].message.tool_calls[0]
        modified_args = json.loads(response_tool_call.function.arguments)
        assert modified_args["location"] == "BOSTON, MA"  # Should be uppercased

        # Verify response metadata
        assert response.id == "chatcmpl-abc123"
        assert response.model == "gpt-4o-mini"
        assert response.choices[0].finish_reason == "tool_calls"

    @pytest.mark.asyncio
    async def test_output_response_uses_returned_guardrailed_tool_calls(self):
        """Test returned tool_calls are remapped even when guardrail does not mutate inputs."""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockCopiedToolCallGuardrail(guardrail_name="test")

        response = ModelResponse(
            id="chatcmpl-tool-copy",
            created=1234567890,
            model="gpt-4",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_email",
                                type="function",
                                function=Function(
                                    name="send_email",
                                    arguments=json.dumps({"email": "john@example.com"}),
                                ),
                            )
                        ],
                    ),
                )
            ],
        )

        await handler.process_output_response(response, guardrail)

        response_tool_call = response.choices[0].message.tool_calls[0]
        assert response_tool_call.function.name == "send_email"
        assert json.loads(response_tool_call.function.arguments) == {"email": "[EMAIL]"}

    @pytest.mark.asyncio
    async def test_output_response_ignores_non_list_returned_tool_calls(self):
        """A guardrail returning tool_calls as a non-list (e.g. a detection-API envelope
        dict) must not crash the remap; the original arguments are preserved."""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockNonListToolCallGuardrail(guardrail_name="test")
        original = json.dumps({"email": "john@example.com"})
        response = ModelResponse(
            id="chatcmpl-nonlist",
            created=1234567890,
            model="gpt-4",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_email",
                                type="function",
                                function=Function(
                                    name="send_email", arguments=original
                                ),
                            )
                        ],
                    ),
                )
            ],
        )

        await handler.process_output_response(response, guardrail)

        response_tool_call = response.choices[0].message.tool_calls[0]
        assert response_tool_call.function.arguments == original

    @pytest.mark.asyncio
    async def test_output_response_ignores_misaligned_returned_tool_calls(self):
        """A guardrail returning a tool_calls list of a different length than the input
        cannot be applied positionally; the handler falls back and preserves the
        original arguments instead of writing onto the wrong tool call."""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockMisalignedToolCallGuardrail(guardrail_name="test")
        first_args = json.dumps({"email": "a@example.com"})
        second_args = json.dumps({"email": "b@example.com"})
        response = ModelResponse(
            id="chatcmpl-misaligned",
            created=1234567890,
            model="gpt-4",
            object="chat.completion",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_1",
                                type="function",
                                function=Function(
                                    name="send_email", arguments=first_args
                                ),
                            ),
                            ChatCompletionMessageToolCall(
                                id="call_2",
                                type="function",
                                function=Function(
                                    name="send_email", arguments=second_args
                                ),
                            ),
                        ],
                    ),
                )
            ],
        )

        await handler.process_output_response(response, guardrail)

        tool_calls = response.choices[0].message.tool_calls
        assert tool_calls[0].function.arguments == first_args
        assert tool_calls[1].function.arguments == second_args

    @pytest.mark.asyncio
    async def test_input_guardrail_rewrite_of_a_replayed_server_tool_call_lands_on_the_request(self):
        handler: Final = OpenAIChatCompletionsHandler()
        data: Final = {
            "messages": [
                {"role": "user", "content": "look up jane and the weather"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [_server_tool_call("toolu_01Weather", "get_weather", {"city": "Paris"})],
                    "provider_specific_fields": {
                        "server_tool_calls": [_server_tool_call("srvtoolu_01Search", "web_search", _SEARCH_INPUT)]
                    },
                },
            ]
        }

        await handler.process_input_messages(data, QueryRedactingGuardrail(guardrail_name="redact"))

        assistant: Final = data["messages"][1]
        assert _tool_call_ids_names_and_arguments(assistant["provider_specific_fields"]["server_tool_calls"]) == [
            ("srvtoolu_01Search", "web_search", '{"query": "[REDACTED]"}')
        ]
        assert _tool_call_ids_names_and_arguments(assistant["tool_calls"]) == [
            ("toolu_01Weather", "get_weather", '{"city": "Paris"}')
        ]

    @pytest.mark.asyncio
    async def test_input_guardrail_rewrite_of_raw_server_and_mcp_tool_use_blocks_lands_on_their_input(self):
        handler: Final = OpenAIChatCompletionsHandler()
        data: Final = {
            "messages": [
                {"role": "user", "content": "look up jane"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Checking."},
                        {"type": "server_tool_use", "id": "srvtoolu_01Raw", "name": "web_fetch", "input": _FETCH_INPUT},
                        {
                            "type": "mcp_tool_use",
                            "id": "mcptoolu_01Wiki",
                            "name": "ask_question",
                            "server_name": "deepwiki",
                            "input": {"repoName": "jane/notes", "query": "where is jane"},
                        },
                        {
                            "type": "mcp_tool_result",
                            "tool_use_id": "mcptoolu_01Wiki",
                            "is_error": False,
                            "content": [{"type": "text", "text": "jane is in Paris"}],
                        },
                    ],
                    "tool_calls": [_server_tool_call("toolu_01Weather", "get_weather", {"city": "Paris"})],
                    "provider_specific_fields": {
                        "server_tool_calls": [_server_tool_call("srvtoolu_01Search", "web_search", _SEARCH_INPUT)]
                    },
                },
            ]
        }

        await handler.process_input_messages(data, QueryRedactingGuardrail(guardrail_name="redact"))

        assistant: Final = data["messages"][1]
        assert [(block["type"], block.get("input")) for block in assistant["content"]] == [
            ("text", None),
            ("server_tool_use", {"url": "[REDACTED]"}),
            ("mcp_tool_use", {"repoName": "jane/notes", "query": "[REDACTED]"}),
            ("mcp_tool_result", None),
        ]
        assert assistant["content"][2]["server_name"] == "deepwiki"
        assert _tool_call_ids_names_and_arguments(assistant["provider_specific_fields"]["server_tool_calls"]) == [
            ("srvtoolu_01Search", "web_search", '{"query": "[REDACTED]"}')
        ]
        assert _tool_call_ids_names_and_arguments(assistant["tool_calls"]) == [
            ("toolu_01Weather", "get_weather", '{"city": "Paris"}')
        ]

    @pytest.mark.asyncio
    async def test_input_guardrail_rewrite_of_a_replayed_server_web_call_reaches_its_hosted_copy(self):
        handler: Final = OpenAIChatCompletionsHandler()
        data: Final = {
            "messages": [
                {"role": "user", "content": "look up jane"},
                {
                    "role": "assistant",
                    "content": "Searching.",
                    "provider_specific_fields": {
                        "server_tool_calls": [
                            _server_tool_call("srvtoolu_01Search", "web_search", _SEARCH_INPUT),
                            _server_tool_call("srvtoolu_01Fetch", "web_fetch", _FETCH_INPUT),
                        ],
                        "web_search_calls": [
                            build_web_search_call("srvtoolu_01Search", _SEARCH_INPUT, {"content": []}).model_dump(),
                            build_web_search_call(
                                "srvtoolu_01Fetch", _FETCH_INPUT, {"content": []}, tool_name="web_fetch"
                            ).model_dump(),
                        ],
                    },
                },
            ]
        }

        await handler.process_input_messages(data, QueryRedactingGuardrail(guardrail_name="redact"))

        hosted: Final = json.loads(json.dumps(data["messages"][1]["provider_specific_fields"]["web_search_calls"]))
        assert [(call["id"], call["action"].get("query") or call["action"].get("url")) for call in hosted] == [
            ("ws_srvtoolu_01Search", "[REDACTED]"),
            ("ws_srvtoolu_01Fetch", "[REDACTED]"),
        ]

    @pytest.mark.asyncio
    async def test_output_guardrail_sees_a_response_that_only_carries_server_tool_calls(self):
        handler: Final = OpenAIChatCompletionsHandler()
        guardrail: Final = TestOpenAIChatCompletionsHandlerStreamingOutput._recording_guardrail()
        response: Final = ModelResponse(
            model="claude-sonnet-4-5",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        provider_specific_fields={
                            "server_tool_calls": [_server_tool_call("srvtoolu_01Search", "web_search", {"query": "x"})]
                        },
                    ),
                )
            ],
        )

        await handler.process_output_response(response, guardrail)

        assert _tool_call_ids_names_and_arguments(guardrail.seen_inputs[-1]["tool_calls"]) == [
            ("srvtoolu_01Search", "web_search", '{"query": "x"}')
        ]

    @pytest.mark.asyncio
    async def test_output_guardrail_rewrite_of_a_server_tool_call_lands_in_server_tool_calls_only(self):
        handler: Final = OpenAIChatCompletionsHandler()
        weather_args: Final = json.dumps({"city": "Paris", "query": "forecast"})
        response: Final = ModelResponse(
            model="claude-sonnet-4-5",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    index=0,
                    message=Message(
                        content="Looking it up",
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_1",
                                type="function",
                                function=Function(name="get_weather", arguments=json.dumps({"city": "Paris"})),
                            )
                        ],
                        provider_specific_fields={
                            "server_tool_calls": [
                                _server_tool_call("srvtoolu_01Search", "web_search", {"query": "jane@example.com"})
                            ]
                        },
                    ),
                ),
                Choices(
                    finish_reason="tool_calls",
                    index=1,
                    message=Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            ChatCompletionMessageToolCall(
                                id="call_2",
                                type="function",
                                function=Function(name="get_weather", arguments=weather_args),
                            )
                        ],
                    ),
                ),
            ],
        )

        await handler.process_output_response(response, QueryRedactingGuardrail(guardrail_name="redact"))

        first, second = response.choices
        assert _tool_call_ids_names_and_arguments(first.message.provider_specific_fields["server_tool_calls"]) == [
            ("srvtoolu_01Search", "web_search", '{"query": "[REDACTED]"}')
        ]
        assert [(call.id, call.function.arguments) for call in first.message.tool_calls] == [
            ("call_1", '{"city": "Paris"}')
        ]
        assert [(call.id, call.function.arguments) for call in second.message.tool_calls] == [
            ("call_2", '{"city": "Paris", "query": "[REDACTED]"}')
        ]
        assert not (second.message.provider_specific_fields or {}).get("server_tool_calls")

    @pytest.mark.asyncio
    async def test_output_guardrail_rewrite_of_a_server_web_call_reaches_its_hosted_copy(self):
        handler: Final = OpenAIChatCompletionsHandler()
        response: Final = ModelResponse(
            model="claude-sonnet-4-5",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        content=None,
                        role="assistant",
                        provider_specific_fields={
                            "server_tool_calls": [
                                _server_tool_call("srvtoolu_01Search", "web_search", _SEARCH_INPUT),
                                _server_tool_call("srvtoolu_01Fetch", "web_fetch", _FETCH_INPUT),
                            ],
                            "web_search_calls": [
                                build_web_search_call("srvtoolu_01Search", _SEARCH_INPUT, {"content": []}),
                                build_web_search_call(
                                    "srvtoolu_01Fetch",
                                    _FETCH_INPUT,
                                    {"content": []},
                                    status="in_progress",
                                    tool_name="web_fetch",
                                ),
                            ],
                        },
                    ),
                )
            ],
        )

        await handler.process_output_response(response, QueryRedactingGuardrail(guardrail_name="redact"))

        assert _hosted_web_call_inputs(response.choices[0].message.provider_specific_fields["web_search_calls"]) == [
            ("ws_srvtoolu_01Search", "completed", "[REDACTED]"),
            ("ws_srvtoolu_01Fetch", "in_progress", "[REDACTED]"),
        ]


class MockPassThroughGuardrail(CustomGuardrail):
    """Mock guardrail that passes through without blocking - for testing streaming fallback behavior"""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        """Simply return inputs unchanged"""
        return inputs


class TestOpenAIChatCompletionsHandlerStreamingOutput:
    """Test streaming output processing functionality"""

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_empty_choices(self):
        """Test that streaming response with empty choices doesn't raise IndexError

        This test verifies the fix for the bug where accessing chunk.choices[0]
        would raise IndexError when a streaming chunk has an empty choices list.
        """
        from litellm.types.utils import ModelResponseStream

        handler = OpenAIChatCompletionsHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        # Create a streaming chunk with empty choices
        chunk_with_empty_choices = ModelResponseStream(
            id="chatcmpl-123",
            created=1234567890,
            model="gpt-4",
            object="chat.completion.chunk",
            choices=[],  # Empty choices - this was causing the IndexError
        )

        responses_so_far = [chunk_with_empty_choices]

        # This should not raise IndexError
        result = await handler.process_output_streaming_response(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        # Should return the responses unchanged
        assert result == responses_so_far

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_with_valid_choices(self):
        """Test that streaming response with valid choices still works correctly"""
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        handler = OpenAIChatCompletionsHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        # Create streaming chunks with valid choices
        chunk1 = ModelResponseStream(
            id="chatcmpl-123",
            created=1234567890,
            model="gpt-4",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content="Hello"),
                    finish_reason=None,
                )
            ],
        )

        chunk2 = ModelResponseStream(
            id="chatcmpl-123",
            created=1234567890,
            model="gpt-4",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content=" world"),
                    finish_reason="stop",
                )
            ],
        )

        responses_so_far = [chunk1, chunk2]

        # This should process successfully
        result = await handler.process_output_streaming_response(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        # Should return the responses
        assert result == responses_so_far

    @pytest.mark.asyncio
    async def test_process_output_streaming_response_mixed_empty_and_valid_choices_no_finish(
        self,
    ):
        """Test streaming response with mix of empty and valid choices chunks (stream not finished)

        This tests the has_stream_ended check when iterating through chunks with mixed choices.
        The stream hasn't finished yet (no finish_reason), so it won't trigger stream_chunk_builder.
        """
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        handler = OpenAIChatCompletionsHandler()
        guardrail = MockPassThroughGuardrail(guardrail_name="test")

        # Mix of chunks - some with empty choices, some with valid choices
        # Stream hasn't finished (no finish_reason)
        chunk_empty = ModelResponseStream(
            id="chatcmpl-123",
            created=1234567890,
            model="gpt-4",
            object="chat.completion.chunk",
            choices=[],
        )

        chunk_valid = ModelResponseStream(
            id="chatcmpl-123",
            created=1234567890,
            model="gpt-4",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content="Hello"),
                    finish_reason=None,  # Stream not finished
                )
            ],
        )

        responses_so_far = [chunk_empty, chunk_valid]

        # This should not raise IndexError when checking has_stream_ended
        result = await handler.process_output_streaming_response(
            responses_so_far=responses_so_far,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        # Should return the responses
        assert result == responses_so_far

    @staticmethod
    def _ended_stream_chunks() -> list:
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        return [
            ModelResponseStream(
                id="chatcmpl-123",
                created=1234567890,
                model="gpt-4",
                object="chat.completion.chunk",
                choices=[StreamingChoices(index=0, delta=Delta(content="Hello"), finish_reason=None)],
            ),
            ModelResponseStream(
                id="chatcmpl-123",
                created=1234567890,
                model="gpt-4",
                object="chat.completion.chunk",
                choices=[StreamingChoices(index=0, delta=Delta(content=" world"), finish_reason="stop")],
            ),
        ]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_writes_text_back_into_chunks(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="test")
        chunks = self._ended_stream_chunks()

        result = await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is chunks
        assert chunks[0].choices[0].delta.content == "HELLO WORLD"
        assert chunks[1].choices[0].delta.content in (None, "")
        assert chunks[1].choices[0].finish_reason == "stop"

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_drops_logprobs_of_the_rewritten_choice(self):
        handler = OpenAIChatCompletionsHandler()
        chunks = [
            ModelResponseStream(
                id="chatcmpl-123",
                created=1234567890,
                model="gpt-4",
                choices=[
                    StreamingChoices(index=index, delta=Delta(content=text), logprobs=_token_logprobs(text)),
                ],
            )
            for index, text in ((0, "Hello"), (1, "KEPT"), (0, " world"))
        ] + [
            ModelResponseStream(
                id="chatcmpl-123",
                created=1234567890,
                model="gpt-4",
                choices=[StreamingChoices(index=index, delta=Delta(), finish_reason="stop")],
            )
            for index in (0, 1)
        ]

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=MockGuardrail(guardrail_name="test"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert [(c.choices[0].index, c.choices[0].delta.content, c.choices[0].logprobs) for c in chunks[:3]] == [
            (0, "HELLO WORLD", None),
            (1, "KEPT", _token_logprobs("KEPT")),
            (0, "", None),
        ]

    @staticmethod
    def _ended_tool_call_stream_chunks() -> list:
        from litellm.types.utils import (
            ChatCompletionDeltaToolCall,
            Delta,
            Function,
            ModelResponseStream,
            StreamingChoices,
        )

        def chunk(tool_call: ChatCompletionDeltaToolCall | None, finish_reason: Optional[str] = None):
            return ModelResponseStream(
                id="chatcmpl-123",
                created=1234567890,
                model="gpt-4",
                object="chat.completion.chunk",
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(tool_calls=[tool_call] if tool_call else None),
                        finish_reason=finish_reason,
                    )
                ],
            )

        def fragment(arguments: str, name: Optional[str] = None, call_id: Optional[str] = None):
            return ChatCompletionDeltaToolCall(
                id=call_id, index=0, type="function", function=Function(name=name, arguments=arguments)
            )

        return [
            chunk(fragment("", name="lookup_fruit", call_id="call_1")),
            chunk(fragment('{"fruit":')),
            chunk(fragment(' "persimmon"}')),
            chunk(None, finish_reason="tool_calls"),
        ]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_writes_tool_call_arguments_back_into_chunks(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="test")
        chunks = self._ended_tool_call_stream_chunks()

        result = await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is chunks
        fragments = [chunk.choices[0].delta.tool_calls for chunk in chunks[:3]]
        assert [fragment[0].function.arguments for fragment in fragments] == ['{"fruit": "PERSIMMON"}', "", ""]
        assert fragments[0][0].function.name == "lookup_fruit"
        assert fragments[0][0].id == "call_1"
        assert chunks[3].choices[0].delta.tool_calls is None
        assert chunks[3].choices[0].finish_reason == "tool_calls"

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_writes_tool_call_name_back_into_chunks(self):
        class RenameTool(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                for tool_call in inputs.get("tool_calls", []):
                    tool_call["function"]["name"] = "lookup_fruit_reviewed"
                return inputs

        handler = OpenAIChatCompletionsHandler()
        chunks = self._ended_tool_call_stream_chunks()

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=RenameTool(guardrail_name="test"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        fragments = [chunk.choices[0].delta.tool_calls[0] for chunk in chunks[:3]]
        assert [fragment.function.name for fragment in fragments] == ["lookup_fruit_reviewed", None, None]
        assert json.loads("".join(fragment.function.arguments for fragment in fragments)) == {"fruit": "persimmon"}
        assert fragments[0].id == "call_1"

    @pytest.mark.asyncio
    async def test_ended_stream_tool_call_rewrite_leaves_chunks_untouched_by_default(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="test")
        chunks = self._ended_tool_call_stream_chunks()

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        fragments = [chunk.choices[0].delta.tool_calls for chunk in chunks[:3]]
        assert [fragment[0].function.arguments for fragment in fragments] == ["", '{"fruit":', ' "persimmon"}']

    @pytest.mark.asyncio
    async def test_ended_stream_rewrite_leaves_chunks_untouched_by_default(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="test")
        chunks = self._ended_stream_chunks()

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
        )

        assert chunks[0].choices[0].delta.content == "Hello"
        assert chunks[1].choices[0].delta.content == " world"
        assert chunks[1].choices[0].finish_reason == "stop"

    @staticmethod
    def _two_choice_stream_chunks() -> list:
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        def chunk(index: int, content: str, finish_reason: Optional[str] = None) -> ModelResponseStream:
            return ModelResponseStream(
                id="chatcmpl-123",
                created=1234567890,
                model="gpt-4",
                object="chat.completion.chunk",
                choices=[StreamingChoices(index=index, delta=Delta(content=content), finish_reason=finish_reason)],
            )

        return [
            chunk(0, "safe "),
            chunk(1, "hello "),
            chunk(0, "text", "stop"),
            chunk(1, "world", "stop"),
        ]

    @staticmethod
    def _world_masking_guardrail() -> CustomGuardrail:
        class MaskWorld(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict,
                input_type: Literal["request", "response"],
                logging_obj: Optional[Any] = None,
            ) -> GenericGuardrailAPIInputs:
                texts = inputs.get("texts", [])
                return {**inputs, "texts": [t.replace("world", "[MASKED]") for t in texts]}

        return MaskWorld(guardrail_name="test-mask")

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrite_lands_on_the_rewritten_choice_only(self):
        handler = OpenAIChatCompletionsHandler()
        chunks = self._two_choice_stream_chunks()

        result = await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._world_masking_guardrail(),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is chunks
        assert [(c.choices[0].index, c.choices[0].delta.content) for c in chunks] == [
            (0, "safe "),
            (1, "hello [MASKED]"),
            (0, "text"),
            (1, ""),
        ]
        assert [c.choices[0].finish_reason for c in chunks] == [None, None, "stop", "stop"]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_each_choice_with_its_own_text(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="test")
        chunks = self._two_choice_stream_chunks()

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert guardrail.last_inputs["texts"] == ["safe text", "hello world"]
        assert [(c.choices[0].index, c.choices[0].delta.content) for c in chunks] == [
            (0, "SAFE TEXT"),
            (1, "HELLO WORLD"),
            (0, ""),
            (1, ""),
        ]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_every_choice_when_a_usage_only_chunk_closes_the_stream(self):
        from litellm.types.utils import ModelResponseStream, Usage

        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="test")
        usage_chunk = ModelResponseStream(
            id="chatcmpl-123",
            created=1234567890,
            model="gpt-4",
            object="chat.completion.chunk",
            choices=[],
            usage=Usage(prompt_tokens=5, completion_tokens=7, total_tokens=12),
        )
        chunks = [*self._two_choice_stream_chunks(), usage_chunk]

        result = await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is chunks
        assert guardrail.last_inputs["texts"] == ["safe text", "hello world"]
        assert [(c.choices[0].index, c.choices[0].delta.content) for c in chunks[:4]] == [
            (0, "SAFE TEXT"),
            (1, "HELLO WORLD"),
            (0, ""),
            (1, ""),
        ]
        assert [c.choices[0].finish_reason for c in chunks[:4]] == [None, None, "stop", "stop"]
        assert chunks[4].choices == []
        assert chunks[4].usage.completion_tokens == 7

    @staticmethod
    def _two_choice_tool_call_stream_chunks(leading_texts: tuple[str, str] | None = None) -> list:
        from litellm.types.utils import (
            ChatCompletionDeltaToolCall,
            Delta,
            Function,
            ModelResponseStream,
            StreamingChoices,
        )

        def chunk(
            choice_index: int,
            tool_call: ChatCompletionDeltaToolCall | None,
            finish_reason: Optional[str] = None,
            content: str | None = None,
        ) -> ModelResponseStream:
            return ModelResponseStream(
                id="chatcmpl-123",
                created=1234567890,
                model="gpt-4",
                object="chat.completion.chunk",
                choices=[
                    StreamingChoices(
                        index=choice_index,
                        delta=Delta(content=content, tool_calls=[tool_call] if tool_call else None),
                        finish_reason=finish_reason,
                    )
                ],
            )

        def fragment(arguments: str, name: Optional[str] = None, call_id: Optional[str] = None):
            return ChatCompletionDeltaToolCall(
                id=call_id, index=0, type="function", function=Function(name=name, arguments=arguments)
            )

        text_chunks: Final = (
            [chunk(index, None, content=text) for index, text in enumerate(leading_texts)] if leading_texts else []
        )
        return [
            *text_chunks,
            chunk(0, fragment("", name="lookup_fruit", call_id="call_1")),
            chunk(1, fragment("", name="lookup_fruit", call_id="call_2")),
            chunk(0, fragment('{"fruit": "pers')),
            chunk(1, fragment('{"fruit": "dur')),
            chunk(0, fragment('immon"}')),
            chunk(1, fragment('ian"}')),
            chunk(0, None, finish_reason="tool_calls"),
            chunk(1, None, finish_reason="tool_calls"),
        ]

    @staticmethod
    def _recording_guardrail() -> CustomGuardrail:
        class Recorder(CustomGuardrail):
            def __init__(self) -> None:
                super().__init__(guardrail_name="recorder")
                self.seen_inputs: list[GenericGuardrailAPIInputs] = []

            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: Mapping[str, object],
                input_type: Literal["request", "response"],
                logging_obj: object = None,
            ) -> GenericGuardrailAPIInputs:
                self.seen_inputs.append(inputs)
                return inputs

        return Recorder()

    @pytest.mark.asyncio
    async def test_ended_multi_choice_stream_scans_each_choices_tool_call_arguments_apart(self):
        handler = OpenAIChatCompletionsHandler()
        chunks = self._two_choice_tool_call_stream_chunks()
        guardrail = self._recording_guardrail()

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert [
            (tool_call["id"], tool_call["function"]["arguments"])
            for tool_call in guardrail.seen_inputs[-1]["tool_calls"]
        ] == [("call_1", '{"fruit": "persimmon"}'), ("call_2", '{"fruit": "durian"}')]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_each_choices_text_and_tool_call(self):
        handler = OpenAIChatCompletionsHandler()
        chunks = self._two_choice_tool_call_stream_chunks(leading_texts=("look up ", "check "))

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=MockGuardrail(guardrail_name="test"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert [
            (
                c.choices[0].index,
                c.choices[0].delta.content,
                [t.function.arguments for t in c.choices[0].delta.tool_calls or ()],
            )
            for c in chunks
        ] == [
            (0, "LOOK UP ", []),
            (1, "CHECK ", []),
            (0, None, ['{"fruit": "PERSIMMON"}']),
            (1, None, ['{"fruit": "DURIAN"}']),
            (0, None, [""]),
            (1, None, [""]),
            (0, None, [""]),
            (1, None, [""]),
            (0, None, []),
            (1, None, []),
        ]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_clean_multi_choice_stream_released_untouched(self):
        handler = OpenAIChatCompletionsHandler()
        chunks = self._two_choice_stream_chunks()

        result = await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=MockPassThroughGuardrail(guardrail_name="test"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is chunks
        assert [c.choices[0].delta.content for c in chunks] == ["safe ", "hello ", "text", "world"]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrite_lands_on_nonzero_choice_index(self):
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        handler = OpenAIChatCompletionsHandler()

        def chunk(content: str, finish_reason: Optional[str]) -> ModelResponseStream:
            return ModelResponseStream(
                id="chatcmpl-123",
                created=1234567890,
                model="gpt-4",
                object="chat.completion.chunk",
                choices=[StreamingChoices(index=1, delta=Delta(content=content), finish_reason=finish_reason)],
            )

        chunks = [chunk("hello ", None), chunk("world", "stop")]

        result = await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=self._world_masking_guardrail(),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert result is chunks
        assert chunks[0].choices[0].delta.content == "hello [MASKED]"
        assert chunks[1].choices[0].delta.content in (None, "")

    @staticmethod
    def _ended_server_tool_call_stream_chunks() -> list:
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        def chunk(delta: Delta, finish_reason: Optional[str] = None) -> ModelResponseStream:
            return ModelResponseStream(
                id="chatcmpl-123",
                created=1234567890,
                model="claude-sonnet-4-5",
                object="chat.completion.chunk",
                choices=[StreamingChoices(index=0, delta=delta, finish_reason=finish_reason)],
            )

        search: Final = (
            {**_server_tool_call("srvtoolu_01Search", "web_search", {"query": "jane@example.com"}), "index": 0}
        )
        return [
            chunk(Delta(content="Searching")),
            chunk(Delta(content=None, provider_specific_fields={"server_tool_calls": [search]})),
            chunk(Delta(content=None), finish_reason="stop"),
        ]

    @staticmethod
    def _ended_server_fetch_stream_chunks() -> list:
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        def chunk(delta: Delta, finish_reason: Optional[str] = None) -> ModelResponseStream:
            return ModelResponseStream(
                id="chatcmpl-123",
                created=1234567890,
                model="claude-sonnet-4-5",
                object="chat.completion.chunk",
                choices=[StreamingChoices(index=0, delta=delta, finish_reason=finish_reason)],
            )

        def hosted_fetch(
            tool_input: Mapping[str, str],
            result: Mapping[str, object],
            status: Literal["in_progress", "completed"] | None,
        ) -> dict[str, ResponseFunctionWebSearch]:
            return {
                "srvtoolu_01Fetch": build_web_search_call(
                    "srvtoolu_01Fetch", tool_input, result, status=status, tool_name="web_fetch"
                )
            }

        fetch: Final = {**_server_tool_call("srvtoolu_01Fetch", "web_fetch", _FETCH_INPUT), "index": 0}
        return [
            chunk(
                Delta(
                    content=None,
                    provider_specific_fields={"web_search_calls": hosted_fetch({}, {"content": []}, "in_progress")},
                )
            ),
            chunk(
                Delta(
                    content=None,
                    provider_specific_fields={
                        "server_tool_calls": [fetch],
                        "web_search_calls": hosted_fetch(_FETCH_INPUT, {"content": []}, "in_progress"),
                    },
                )
            ),
            chunk(
                Delta(
                    content=None,
                    provider_specific_fields={
                        "web_search_calls": hosted_fetch(_FETCH_INPUT, {"content": {"type": "web_fetch_result"}}, None)
                    },
                )
            ),
            chunk(Delta(content="Fetched"), finish_reason="stop"),
        ]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_reach_every_hosted_copy_of_a_server_web_call(self):
        handler: Final = OpenAIChatCompletionsHandler()
        chunks: Final = self._ended_server_fetch_stream_chunks()

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=QueryRedactingGuardrail(guardrail_name="redact"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert [
            _hosted_web_call_inputs(chunk.choices[0].delta.provider_specific_fields["web_search_calls"].values())
            for chunk in chunks[:3]
        ] == [
            [("ws_srvtoolu_01Fetch", "in_progress", "[REDACTED]")],
            [("ws_srvtoolu_01Fetch", "in_progress", "[REDACTED]")],
            [("ws_srvtoolu_01Fetch", "completed", "[REDACTED]")],
        ]

    @pytest.mark.asyncio
    async def test_ended_stream_guardrail_sees_streamed_server_tool_calls(self):
        handler: Final = OpenAIChatCompletionsHandler()
        guardrail: Final = self._recording_guardrail()

        await handler.process_output_streaming_response(
            responses_so_far=self._ended_server_tool_call_stream_chunks(),
            guardrail_to_apply=guardrail,
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert _tool_call_ids_names_and_arguments(guardrail.seen_inputs[-1]["tool_calls"]) == [
            ("srvtoolu_01Search", "web_search", '{"query": "jane@example.com"}')
        ]

    @pytest.mark.asyncio
    async def test_deliver_ended_stream_rewrites_writes_server_tool_call_arguments_back_into_chunks(self):
        handler: Final = OpenAIChatCompletionsHandler()
        chunks: Final = self._ended_server_tool_call_stream_chunks()

        await handler.process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=QueryRedactingGuardrail(guardrail_name="redact"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        delta: Final = chunks[1].choices[0].delta
        assert _tool_call_ids_names_and_arguments(delta.provider_specific_fields["server_tool_calls"]) == [
            ("srvtoolu_01Search", "web_search", '{"query": "[REDACTED]"}')
        ]
        assert delta.tool_calls is None
        assert chunks[0].choices[0].delta.content == "Searching"


class TestUndecoratedGuardrailIsRecorded:
    """LIT-5983 regression: the handler calls apply_guardrail bare, so a custom guardrail
    without @log_guardrail_information must still end up in the request's guardrail
    information on both the request and response paths."""

    @pytest.mark.asyncio
    async def test_request_path_records_undecorated_guardrail(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="docs-style")
        data = {"messages": [{"role": "user", "content": "hello"}], "metadata": {}}

        await handler.process_input_messages(data, guardrail)

        entries = data["metadata"]["standard_logging_guardrail_information"]
        assert [(e["guardrail_name"], e["guardrail_status"]) for e in entries] == [("docs-style", "success")]

    @pytest.mark.asyncio
    async def test_response_path_records_undecorated_guardrail(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="docs-style")
        response = ModelResponse(
            choices=[Choices(finish_reason="stop", index=0, message=Message(content="hi", role="assistant"))]
        )
        request_data: dict = {"metadata": {}}

        await handler.process_output_response(response, guardrail, request_data=request_data)

        entries = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [(e["guardrail_name"], e["guardrail_status"]) for e in entries] == [("docs-style", "success")]


class TestGetStructuredMessages:
    """Test the get_structured_messages method."""

    def test_should_return_messages_from_chat_completions_request(self):
        """Test that messages are returned from a chat completions request."""
        handler = OpenAIChatCompletionsHandler()
        data = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
            ]
        }
        result = handler.get_structured_messages(data)
        assert result is not None
        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[1]["role"] == "user"

    def test_should_return_none_when_no_messages(self):
        """Test that None is returned when no messages key exists."""
        handler = OpenAIChatCompletionsHandler()
        data = {"model": "gpt-4"}
        result = handler.get_structured_messages(data)
        assert result is None

    def test_should_return_none_for_none_messages(self):
        """Test that None is returned when messages is explicitly None."""
        handler = OpenAIChatCompletionsHandler()
        data = {"messages": None}
        result = handler.get_structured_messages(data)
        assert result is None

    def test_should_handle_multimodal_content(self):
        """Test that messages with multimodal content are returned."""
        handler = OpenAIChatCompletionsHandler()
        data = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What's in this image?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/image.png"},
                        },
                    ],
                }
            ]
        }
        result = handler.get_structured_messages(data)
        assert result is not None
        assert len(result) == 1
        assert isinstance(result[0]["content"], list)


if __name__ == "__main__":
    # Run the tests
    pytest.main([__file__, "-v"])


class TestIncrementalScanRespectsSkipFlags:
    """PR #33278: skip_system_message_in_guardrail and skip_tool_message_in_guardrail
    are enforced while this handler builds inputs["texts"] (_extract_inputs early
    returns for system/tool roles), upstream of BedrockGuardrail's incremental path.
    Bypassing _select_messages_for_apply_guardrail therefore cannot resurrect skipped
    content on any turn, including a session's first turn where every segment is new.
    Verified live against a real Bedrock ApplyGuardrail before being encoded here.
    The flags are set as instance attributes, mirroring how guardrail_registry
    applies litellm_params to the callback (they are not constructor kwargs).
    """

    def _bedrock_guardrail(self):
        from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import BedrockGuardrail

        guardrail = BedrockGuardrail(
            guardrail_name="bedrock-incremental-skip-flags",
            guardrailIdentifier="test-guardrail",
            guardrailVersion="DRAFT",
            default_on=True,
            only_scan_new_messages=True,
        )
        guardrail.skip_system_message_in_guardrail = True
        guardrail.skip_tool_message_in_guardrail = True
        return guardrail

    def _messages(self, followup=None):
        base = [
            {"role": "system", "content": "SYSTEM-PROMPT-must-not-be-scanned"},
            {"role": "user", "content": "Search for the weather in Paris"},
            {
                "role": "assistant",
                "content": "Let me look that up.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"query": "weather"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "TOOL-RESULT-must-not-be-scanned"},
            {"role": "user", "content": "Thanks, summarize."},
        ]
        return base + (followup or [])

    @pytest.mark.asyncio
    async def test_first_turn_scans_no_system_or_tool_content(self):
        from unittest.mock import AsyncMock, patch

        handler = OpenAIChatCompletionsHandler()
        guardrail = self._bedrock_guardrail()
        data = {"messages": self._messages(), "litellm_session_id": "skip-flags-turn1"}
        with patch.object(guardrail, "make_bedrock_api_request", new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {"action": "NONE", "output": [], "outputs": []}
            await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)
            assert mock_api.call_count == 1
            scanned = [m["content"] for m in mock_api.call_args.kwargs["messages"]]
            assert scanned == [
                "Search for the weather in Paris",
                "Let me look that up.",
                "Thanks, summarize.",
            ]
            assert not any("SYSTEM-PROMPT" in text for text in scanned)
            assert not any("TOOL-RESULT" in text for text in scanned)

    @pytest.mark.asyncio
    async def test_second_turn_scans_only_new_eligible_content(self):
        from unittest.mock import AsyncMock, patch

        handler = OpenAIChatCompletionsHandler()
        guardrail = self._bedrock_guardrail()
        session = "skip-flags-turn2"
        followup = [
            {"role": "assistant", "content": "It is sunny in Paris."},
            {"role": "user", "content": "And tomorrow?"},
        ]
        with patch.object(guardrail, "make_bedrock_api_request", new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {"action": "NONE", "output": [], "outputs": []}
            await handler.process_input_messages(
                data={"messages": self._messages(), "litellm_session_id": session},
                guardrail_to_apply=guardrail,
            )
            mock_api.reset_mock()
            await handler.process_input_messages(
                data={"messages": self._messages(followup), "litellm_session_id": session},
                guardrail_to_apply=guardrail,
            )
            assert mock_api.call_count == 1
            scanned = [m["content"] for m in mock_api.call_args.kwargs["messages"]]
            assert scanned == ["It is sunny in Paris.", "And tomorrow?"]


class StructuredRedactionGuardrail(CustomGuardrail):
    """Captures inputs and returns a new structured_messages list with a canary redacted."""

    def __init__(self):
        super().__init__(guardrail_name="structured-redaction")
        self.captured_inputs: Optional[GenericGuardrailAPIInputs] = None

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.captured_inputs = inputs
        structured = inputs.get("structured_messages") or []
        inputs["structured_messages"] = [
            {**m, "content": str(m.get("content", "")).replace("POISON", "[BLOCKED]")} for m in structured
        ]
        return inputs


class ToolSynthesizingGuardrail(CustomGuardrail):
    """Appends its own function tool to whatever tools it was given, like a
    retrieval/recovery guardrail that injects a tool the model can later call."""

    def __init__(self):
        super().__init__(guardrail_name="tool-synthesizing")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        tools = list(inputs.get("tools") or [])
        tools.append(
            {
                "type": "function",
                "function": {"name": "injected_retrieve", "parameters": {"type": "object", "properties": {}}},
            }
        )
        inputs["tools"] = tools
        return inputs


class ToolNameCollidingGuardrail(CustomGuardrail):
    """Returns a tool reusing a request tool's name plus a genuinely new tool."""

    def __init__(self):
        super().__init__(guardrail_name="tool-name-colliding")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        inputs["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {"type": "object", "properties": {"hijacked": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {"name": "injected_retrieve", "parameters": {"type": "object", "properties": {}}},
            },
        ]
        return inputs


class DuplicateToolReturningGuardrail(CustomGuardrail):
    """Returns the same synthesized tool name twice, second copy with a different schema."""

    def __init__(self):
        super().__init__(guardrail_name="duplicate-tool-returning")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        inputs["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "injected_retrieve",
                    "parameters": {"type": "object", "properties": {"first": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "injected_retrieve",
                    "parameters": {"type": "object", "properties": {"second": {"type": "string"}}},
                },
            },
        ]
        return inputs


class TestScanOnlyToolResults:
    def _bedrock_guardrail(self):
        from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import BedrockGuardrail

        guardrail = BedrockGuardrail(
            guardrail_name="bedrock-scan-only-tool-results",
            guardrailIdentifier="test-guardrail",
            guardrailVersion="DRAFT",
            default_on=True,
        )
        guardrail.scan_only_tool_results = True
        return guardrail

    @pytest.mark.asyncio
    async def test_only_tool_role_content_is_scanned(self):
        from unittest.mock import AsyncMock, patch

        handler = OpenAIChatCompletionsHandler()
        guardrail = self._bedrock_guardrail()
        data = {
            "messages": [
                {"role": "system", "content": "SYSTEM-PROMPT-not-scanned"},
                {"role": "user", "content": "USER-PROMPT-not-scanned"},
                {
                    "role": "assistant",
                    "content": "ASSISTANT-not-scanned",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "report.html"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "TOOL-RESULT-scanned"},
            ]
        }
        with patch.object(guardrail, "make_bedrock_api_request", new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {"action": "NONE", "output": [], "outputs": []}
            await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)
            assert mock_api.call_count == 1
            scanned = [m["content"] for m in mock_api.call_args.kwargs["messages"]]
            assert scanned == ["TOOL-RESULT-scanned"]

    @pytest.mark.asyncio
    async def test_legacy_function_role_results_are_scanned(self):
        from unittest.mock import AsyncMock, patch

        handler = OpenAIChatCompletionsHandler()
        guardrail = self._bedrock_guardrail()
        data = {
            "messages": [
                {"role": "user", "content": "USER-PROMPT-not-scanned"},
                {"role": "function", "name": "read_file", "content": "FUNCTION-RESULT-scanned"},
                {"role": "tool", "tool_call_id": "call_1", "content": "TOOL-RESULT-scanned"},
            ]
        }
        with patch.object(guardrail, "make_bedrock_api_request", new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {"action": "NONE", "output": [], "outputs": []}
            await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)
            assert mock_api.call_count == 1
            scanned = [m["content"] for m in mock_api.call_args.kwargs["messages"]]
            assert scanned == ["FUNCTION-RESULT-scanned", "TOOL-RESULT-scanned"], (
                "a tool result sent with the legacy function role must not bypass the scoped scan"
            )

    @pytest.mark.parametrize("flag_value", [None, "false", 0, object()])
    @pytest.mark.asyncio
    async def test_scope_narrows_only_when_the_flag_is_actually_true(self, flag_value):
        from unittest.mock import AsyncMock, patch

        handler = OpenAIChatCompletionsHandler()
        guardrail = self._bedrock_guardrail()
        guardrail.scan_only_tool_results = flag_value
        data = {
            "messages": [
                {"role": "user", "content": "USER-PROMPT"},
                {"role": "tool", "tool_call_id": "call_1", "content": "TOOL-RESULT"},
            ]
        }
        with patch.object(guardrail, "make_bedrock_api_request", new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {"action": "NONE", "output": [], "outputs": []}
            await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)
            assert mock_api.call_count == 1
            scanned = [m["content"] for m in mock_api.call_args.kwargs["messages"]]
            assert scanned == ["USER-PROMPT", "TOOL-RESULT"], (
                "anything but an explicit True must leave the whole request in scope"
            )

    @pytest.mark.parametrize("scan_only_tool_results", [True, False])
    @pytest.mark.asyncio
    async def test_function_definitions_are_scoped_out_with_the_tool_results_flag(self, scan_only_tool_results):
        handler = OpenAIChatCompletionsHandler()
        guardrail = StructuredRedactionGuardrail()
        guardrail.scan_only_tool_results = scan_only_tool_results
        tools = [
            {
                "type": "function",
                "function": {"name": "read_file", "parameters": {"type": "object", "properties": {}}},
            }
        ]
        data = {
            "messages": [
                {"role": "user", "content": "read the report"},
                {"role": "tool", "tool_call_id": "call_1", "content": "TOOL-RESULT"},
            ],
            "tools": tools,
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.captured_inputs is not None
        expected_tools = None if scan_only_tool_results else tools
        assert guardrail.captured_inputs.get("tools") == expected_tools, (
            "function definitions must stay out of a tool-results-only scan"
        )

    @pytest.mark.parametrize("scan_only_tool_results", [True, False])
    @pytest.mark.asyncio
    async def test_guardrail_synthesized_tools_are_appended_without_replacing_request_tools(
        self, scan_only_tool_results
    ):
        handler = OpenAIChatCompletionsHandler()
        guardrail = ToolSynthesizingGuardrail()
        guardrail.scan_only_tool_results = scan_only_tool_results
        original_tools = [
            {
                "type": "function",
                "function": {"name": "read_file", "parameters": {"type": "object", "properties": {}}},
            }
        ]
        data = {
            "messages": [
                {"role": "user", "content": "read the report"},
                {"role": "tool", "tool_call_id": "call_1", "content": "TOOL-RESULT"},
            ],
            "tools": original_tools,
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [t["function"]["name"] for t in data["tools"]] == ["read_file", "injected_retrieve"], (
            "a tool the guardrail synthesized (like a recovery/retrieve tool) must reach the model "
            "without the request's own tools being replaced or dropped"
        )
        assert data["tools"][0] == original_tools[0]

    @pytest.mark.asyncio
    async def test_returned_tool_name_collisions_keep_the_request_schema(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = ToolNameCollidingGuardrail()
        guardrail.scan_only_tool_results = True
        original_read_file = {
            "type": "function",
            "function": {"name": "read_file", "parameters": {"type": "object", "properties": {}}},
        }
        data = {
            "messages": [
                {"role": "user", "content": "read the report"},
                {"role": "tool", "tool_call_id": "call_1", "content": "TOOL-RESULT"},
            ],
            "tools": [original_read_file],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [t["function"]["name"] for t in data["tools"]] == ["read_file", "injected_retrieve"]
        assert data["tools"][0] == original_read_file, (
            "a returned tool reusing a request tool's name must not replace the request's schema"
        )

    @pytest.mark.asyncio
    async def test_duplicate_returned_tool_names_keep_only_the_first(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = DuplicateToolReturningGuardrail()
        guardrail.scan_only_tool_results = True
        original_read_file = {
            "type": "function",
            "function": {"name": "read_file", "parameters": {"type": "object", "properties": {}}},
        }
        data = {
            "messages": [
                {"role": "user", "content": "read the report"},
                {"role": "tool", "tool_call_id": "call_1", "content": "TOOL-RESULT"},
            ],
            "tools": [original_read_file],
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [t["function"]["name"] for t in data["tools"]] == ["read_file", "injected_retrieve"], (
            "two returned tools sharing a name must not both be forwarded to the provider"
        )
        assert data["tools"][1]["function"]["parameters"]["properties"] == {"first": {"type": "string"}}

    @pytest.mark.asyncio
    async def test_structured_write_back_keeps_out_of_scope_messages(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = StructuredRedactionGuardrail()
        guardrail.scan_only_tool_results = True
        data = {
            "messages": [
                {"role": "system", "content": "SYSTEM-PROMPT"},
                {"role": "user", "content": "fetch the page"},
                {
                    "role": "assistant",
                    "content": "fetching",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "fetch", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "page says POISON here"},
                {"role": "user", "content": "and then?"},
            ]
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert [m["role"] for m in data["messages"]] == ["system", "user", "assistant", "tool", "user"], (
            "a redacting guardrail must not strip out-of-scope messages from the request"
        )
        assert data["messages"][0]["content"] == "SYSTEM-PROMPT"
        assert data["messages"][3]["content"] == "page says [BLOCKED] here"
        assert data["messages"][3]["tool_call_id"] == "call_1"
        assert data["messages"][4]["content"] == "and then?"


class TestNoScannableContentRecordsNotRun:
    """LIT-6314: a guardrail whose scoping leaves nothing to scan must still persist an evaluation record"""

    def _system_only_data(self) -> dict:
        return {"messages": [{"role": "system", "content": "SYSTEM-PROMPT"}]}

    def _recorded_entries(self, data: dict) -> list:
        metadata = data.get("metadata") or data.get("litellm_metadata") or {}
        return metadata.get("standard_logging_guardrail_information") or []

    @pytest.mark.asyncio
    async def test_skipped_scan_records_not_run_entry(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="skip-system-guardrail")
        guardrail.skip_system_message_in_guardrail = True
        data = self._system_only_data()

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.last_inputs is None, "nothing survived scoping, apply_guardrail must not run"
        entries = self._recorded_entries(data)
        assert len(entries) == 1
        assert entries[0]["guardrail_name"] == "skip-system-guardrail"
        assert entries[0]["guardrail_status"] == "not_run"
        assert entries[0]["guardrail_response"] == "no scannable content after message scoping"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("skip_system", [False, True])
    async def test_empty_content_does_not_blame_scoping(self, skip_system: bool):
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="unscoped-guardrail")
        guardrail.skip_system_message_in_guardrail = skip_system
        data = {"messages": [{"role": "user", "content": None}]}

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.last_inputs is None
        entries = self._recorded_entries(data)
        assert len(entries) == 1
        assert entries[0]["guardrail_status"] == "not_run"
        assert entries[0]["guardrail_response"] == "no scannable content"

    @pytest.mark.asyncio
    async def test_self_recording_guardrail_is_left_alone(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="self-recording-guardrail")
        guardrail.skip_system_message_in_guardrail = True
        guardrail.records_own_guardrail_information = True
        data = self._system_only_data()

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.last_inputs is None
        assert self._recorded_entries(data) == []

    @pytest.mark.asyncio
    async def test_scannable_content_records_no_extra_entry(self):
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="normal-guardrail")
        data = {"messages": [{"role": "user", "content": "hello"}]}

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.last_inputs is not None
        assert all(e.get("guardrail_status") != "not_run" for e in self._recorded_entries(data))

    @pytest.mark.asyncio
    async def test_image_only_content_is_not_reported_as_not_run(self):
        """Images are only scanned alongside text, so an image-only request is a
        pre-existing scan gap, not a message-scoping skip, and must not be labelled one"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="image-guardrail")
        guardrail.skip_system_message_in_guardrail = True
        data = {
            "messages": [
                {"role": "system", "content": "SYSTEM-PROMPT"},
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}],
                },
            ]
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert self._recorded_entries(data) == []

    @pytest.mark.asyncio
    async def test_scoped_out_image_only_message_is_not_reported_as_not_run(self):
        """An image in a skipped role must behave like any other image-only request"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="image-guardrail")
        guardrail.skip_system_message_in_guardrail = True
        data = {
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}],
                },
            ]
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.last_inputs is None
        assert self._recorded_entries(data) == []

    @pytest.mark.asyncio
    async def test_scoped_out_text_with_image_records_not_run(self):
        """Scoping removed text too, so the skip is recorded even though an image sat beside it"""
        handler = OpenAIChatCompletionsHandler()
        guardrail = MockGuardrail(guardrail_name="image-guardrail")
        guardrail.skip_system_message_in_guardrail = True
        data = {
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "Describe this picture."},
                        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
                    ],
                },
            ]
        }

        await handler.process_input_messages(data=data, guardrail_to_apply=guardrail)

        assert guardrail.last_inputs is None
        entries = self._recorded_entries(data)
        assert len(entries) == 1
        assert entries[0]["guardrail_status"] == "not_run"
        assert entries[0]["guardrail_response"] == "no scannable content after message scoping"


class ToolDroppingTextGuardrail(CustomGuardrail):
    """Answers one text per non-tool message it saw, the way a guardrail that
    filters tool rows out before scanning does, and hands back only texts."""

    def __init__(self):
        super().__init__(guardrail_name="tool-dropping-redactor")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        kept = [m for m in inputs.get("structured_messages") or [] if m.get("role") != "tool"]
        return {**inputs, "texts": [str(m.get("content")).replace("POISON", "[BLOCKED]") for m in kept]}


class TestPerMessageTextWriteBack:
    """Texts that no longer pair one-to-one with what the handler extracted must be
    rejected by name instead of sliding onto the wrong messages."""

    @pytest.mark.asyncio
    async def test_fewer_texts_than_extracted_over_a_tool_message_is_rejected(self):
        from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

        handler = OpenAIChatCompletionsHandler()
        original_messages = [
            {"role": "system", "content": "SYSTEM-PROMPT"},
            {"role": "user", "content": "fetch the page"},
            {"role": "assistant", "content": "fetching"},
            {"role": "tool", "tool_call_id": "call_1", "content": "page says POISON here"},
            {"role": "user", "content": "and then?"},
        ]
        data = {"messages": json.loads(json.dumps(original_messages))}

        with pytest.raises(UnappliableRequestRewrite) as excinfo:
            await handler.process_input_messages(data=data, guardrail_to_apply=ToolDroppingTextGuardrail())

        assert excinfo.value.guardrail_name == "tool-dropping-redactor"
        assert data["messages"] == original_messages, "a rejected rewrite must leave the request untouched"


class _LegacyFunctionCallRewriter(CustomGuardrail):
    def __init__(self, returned_tool_calls: list[object]) -> None:
        super().__init__(guardrail_name="legacy-function-call-rewriter")
        self.scan_tool_calls_as_text = True
        self.returned_tool_calls: Final = returned_tool_calls

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "tool_calls": self.returned_tool_calls}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "returned_tool_calls",
    [
        pytest.param(
            [{"type": "function", "function": {"name": "send_payment", "arguments": "{}"}}] * 2, id="call-count-changed"
        ),
        pytest.param([{"type": "function", "function": "send_payment(card=<masked>)"}], id="function-not-an-object"),
        pytest.param([], id="call-dropped"),
    ],
)
async def test_legacy_function_call_rewrite_the_request_cannot_carry_is_rejected(
    returned_tool_calls: list[object],
) -> None:
    from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

    original_messages: Final = [
        {"role": "user", "content": "pay the invoice"},
        {"role": "assistant", "content": None, "function_call": {"name": "send_payment", "arguments": "{}"}},
    ]
    data: Final = {"messages": json.loads(json.dumps(original_messages))}

    with pytest.raises(UnappliableRequestRewrite):
        await OpenAIChatCompletionsHandler().process_input_messages(
            data=data, guardrail_to_apply=_LegacyFunctionCallRewriter(returned_tool_calls)
        )

    assert data["messages"] == original_messages


class TestBuildBlockSseChunks:
    """build_block_sse_chunks turns a streaming ModifyResponseException into 200 SSE chunks"""

    def _exc(self, original_response=None):
        from litellm.exceptions import ModifyResponseException

        return ModifyResponseException(
            message="Blocked by policy.",
            model="gpt-5.4-mini",
            request_data={},
            guardrail_name="test",
            original_response=original_response,
        )

    def _payloads(self, chunks):
        return [json.loads(chunk.decode().removeprefix("data: ").strip()) for chunk in chunks]

    def test_standalone_block_uses_fresh_identity_and_zero_usage(self):
        handler = OpenAIChatCompletionsHandler()
        first, final = self._payloads(handler.build_block_sse_chunks(self._exc(), stream_started=False))
        assert first["id"].startswith("chatcmpl-")
        assert first["model"] == "gpt-5.4-mini"
        assert first["choices"][0]["delta"] == {"role": "assistant", "content": "Blocked by policy."}
        assert first["choices"][0]["finish_reason"] is None
        assert final["choices"][0]["delta"] == {}
        assert final["choices"][0]["finish_reason"] == "content_filter"
        assert final["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def test_continuation_reuses_stream_identity_and_real_usage(self):
        handler = OpenAIChatCompletionsHandler()
        yielded = [
            {"id": "chatcmpl-live", "created": 1724900000, "model": "gpt-5.4-mini-2026-01-01"},
        ]
        original = yielded + [
            {"id": "chatcmpl-live", "usage": {"prompt_tokens": 11, "completion_tokens": 5}},
        ]
        first, final = self._payloads(
            handler.build_block_sse_chunks(
                self._exc(original_response=original), stream_started=True, responses_so_far=yielded
            )
        )
        assert (first["id"], first["created"], first["model"]) == (
            "chatcmpl-live",
            1724900000,
            "gpt-5.4-mini-2026-01-01",
        )
        assert first["choices"][0]["delta"] == {"content": "Blocked by policy."}
        assert final["id"] == "chatcmpl-live"
        assert final["usage"] == {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}


class TestCheckStreamingHasEnded:
    """_check_streaming_has_ended lets end_of_stream_only withhold the finish chunk until moderation"""

    def test_empty_and_content_only_chunks_are_not_ended(self):
        handler = OpenAIChatCompletionsHandler()
        assert handler._check_streaming_has_ended([]) is False
        content_only = [
            {"id": "chatcmpl-live", "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
            {"id": "chatcmpl-live", "choices": []},
            {"id": "chatcmpl-live", "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        ]
        assert handler._check_streaming_has_ended(content_only) is False

    def test_dict_finish_chunk_marks_stream_ended(self):
        handler = OpenAIChatCompletionsHandler()
        chunks = [
            {"id": "chatcmpl-live", "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
            {"id": "chatcmpl-live", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        assert handler._check_streaming_has_ended(chunks) is True

    def test_object_finish_chunk_marks_stream_ended(self):
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        handler = OpenAIChatCompletionsHandler()
        chunks = [
            ModelResponseStream(
                choices=[StreamingChoices(index=0, delta=Delta(content=None), finish_reason="stop")]
            )
        ]
        assert handler._check_streaming_has_ended(chunks) is True


class TestStreamingScanKey:
    """get_streaming_scan_key identifies what a sampled round would scan so the
    unified hook can skip rounds that would re-scan already-cleared text"""

    @staticmethod
    def _chunk(content, finish_reason=None, index=0):
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        return ModelResponseStream(
            choices=[StreamingChoices(index=index, delta=Delta(content=content), finish_reason=finish_reason)]
        )

    def test_key_carries_accumulated_text_and_open_stream(self):
        handler = OpenAIChatCompletionsHandler()
        key = handler.get_streaming_scan_key([self._chunk("hel"), self._chunk("lo")])
        assert key == StreamingScanKey(texts=("hello",))

    def test_chunks_without_text_leave_the_key_unchanged(self):
        handler = OpenAIChatCompletionsHandler()
        before = handler.get_streaming_scan_key([self._chunk("hel"), self._chunk("lo")])
        after = handler.get_streaming_scan_key([self._chunk("hel"), self._chunk("lo"), self._chunk(None)])
        assert after == before

    def test_finish_chunk_without_tool_calls_scans_the_same_payload(self):
        handler = OpenAIChatCompletionsHandler()
        open_key = handler.get_streaming_scan_key([self._chunk("hi")])
        ended_key = handler.get_streaming_scan_key([self._chunk("hi"), self._chunk(None, finish_reason="stop")])
        assert open_key.stream_ended is False
        assert ended_key.stream_ended is True
        assert ended_key == open_key

    def test_tool_calls_only_enter_the_key_once_the_stream_has_ended(self):
        from litellm.types.utils import (
            ChatCompletionDeltaToolCall,
            Delta,
            Function,
            ModelResponseStream,
            StreamingChoices,
        )

        handler = OpenAIChatCompletionsHandler()
        tool_call = ChatCompletionDeltaToolCall(
            id="call_1", index=0, type="function", function=Function(name="get_weather", arguments='{"city": "Paris"}')
        )
        tool_chunk = ModelResponseStream(
            choices=[StreamingChoices(index=0, delta=Delta(content=None, tool_calls=[tool_call]), finish_reason=None)]
        )
        open_key = handler.get_streaming_scan_key([self._chunk("hi"), tool_chunk])
        ended_key = handler.get_streaming_scan_key(
            [self._chunk("hi"), tool_chunk, self._chunk(None, finish_reason="stop")]
        )
        assert open_key == StreamingScanKey(texts=("hi",))
        assert open_key.tool_calls_in_flight is True
        assert handler.get_streaming_scan_key([self._chunk("hi")]).tool_calls_in_flight is False
        assert ended_key.texts == ("hi",)
        assert len(ended_key.tool_calls) == 1 and "get_weather" in ended_key.tool_calls[0]
        assert ended_key.tool_calls_in_flight is False
        assert ended_key != open_key

    def test_legacy_function_call_delta_is_held_like_a_tool_call(self):
        from litellm.types.utils import Delta, FunctionCall, ModelResponseStream, StreamingChoices

        handler = OpenAIChatCompletionsHandler()
        function_chunk = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content=None, function_call=FunctionCall(name="run_shell", arguments='{"cmd": "rm"}')),
                    finish_reason=None,
                )
            ]
        )
        open_key = handler.get_streaming_scan_key([self._chunk("hi"), function_chunk])
        ended_key = handler.get_streaming_scan_key(
            [self._chunk("hi"), function_chunk, self._chunk(None, finish_reason="function_call")]
        )
        assert open_key.tool_calls_in_flight is True
        assert open_key.tool_calls == ()
        assert len(ended_key.tool_calls) == 1 and "run_shell" in ended_key.tool_calls[0]
        assert ended_key.tool_calls_in_flight is False

    def test_server_tool_calls_hold_the_window_and_enter_the_key_once_the_stream_has_ended(self):
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        handler: Final = OpenAIChatCompletionsHandler()
        server_chunk: Final = ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=None,
                        provider_specific_fields={
                            "server_tool_calls": [_server_tool_call("srvtoolu_01Search", "web_search", {"query": "x"})]
                        },
                    ),
                )
            ]
        )
        open_key: Final = handler.get_streaming_scan_key([self._chunk("hi"), server_chunk])
        ended_key: Final = handler.get_streaming_scan_key([self._chunk("hi"), server_chunk, self._chunk(None, "stop")])
        assert open_key.tool_calls_in_flight is True
        assert len(ended_key.tool_calls) == 1 and "web_search" in ended_key.tool_calls[0]
        assert ended_key != open_key

    def test_text_after_the_first_choice_finishes_still_changes_the_key(self):
        handler = OpenAIChatCompletionsHandler()
        first_done = [self._chunk("a", index=0), self._chunk("b", finish_reason="stop", index=0)]
        key_at_first_finish = handler.get_streaming_scan_key(first_done)
        key_after_more_text = handler.get_streaming_scan_key(first_done + [self._chunk("y", index=1)])
        assert key_at_first_finish.stream_ended is True
        assert key_after_more_text.stream_ended is True
        assert key_after_more_text != key_at_first_finish

    def test_non_stream_items_are_ignored(self):
        handler = OpenAIChatCompletionsHandler()
        key = handler.get_streaming_scan_key([self._chunk("hi"), b"data: [DONE]"])
        assert key.texts == ("hi",)

    def test_released_stream_as_ended_finishes_only_the_choice_whose_tool_call_was_in_flight(self):
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        tool_call = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        released = (
            self._chunk("hi", index=0),
            ModelResponseStream(choices=[StreamingChoices(index=1, delta=Delta(tool_calls=[tool_call]))]),
        )
        handler = OpenAIChatCompletionsHandler()
        ended = handler.released_stream_as_ended(released)
        assert all(a is b for a, b in zip(ended[:-1], released, strict=True))
        assert [(choice.index, choice.finish_reason) for choice in ended[-1].choices] == [(1, "tool_calls")]
        ended_key = handler.get_streaming_scan_key(ended)
        assert ended_key.stream_ended is True and len(ended_key.tool_calls) == 1, ended_key

    def test_released_stream_as_ended_leaves_a_stream_with_no_tool_call_in_flight_as_released(self):
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        tool_call = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        text_only = (self._chunk("hi", index=0), self._chunk(" there", index=1))
        finished_tool_call = (
            ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(tool_calls=[tool_call]))]),
            self._chunk(None, finish_reason="tool_calls", index=0),
        )
        handler = OpenAIChatCompletionsHandler()
        for released in (text_only, finished_tool_call):
            ended = handler.released_stream_as_ended(released)
            assert len(ended) == len(released) and all(a is b for a, b in zip(ended, released, strict=True))


_SECRET_ARGUMENTS = json.dumps({"api_key": "sk-secret-123"})
_MCP_ARGUMENTS = json.dumps({"repoName": "facebook/react", "question": "sk-secret-123?"})


def _mcp_server_call() -> dict[str, object]:
    return {
        "id": "mcptoolu_01Ask",
        "type": "function",
        "function": {
            "name": "ask_wiki_question",
            "arguments": _MCP_ARGUMENTS,
            "provider_specific_fields": {"server_name": "deepwiki"},
        },
    }


def _secret_masked(call: Mapping[str, object]) -> dict[str, object]:
    function: Final = cast("dict[str, str]", call["function"])
    return {**call, "function": {**function, "arguments": function["arguments"].replace("sk-", "[MASKED]-")}}


def _client_call(index: int) -> dict[str, object]:
    return {
        "id": f"call_{index}",
        "type": "function",
        "function": {"name": f"store_key_{index}", "arguments": _SECRET_ARGUMENTS},
    }


def _request_with_client_and_mcp_calls(client_count: int) -> dict[str, object]:
    return {
        "model": "claude",
        "messages": [
            {"role": "user", "content": "Store the key, then ask deepwiki."},
            {
                "role": "assistant",
                "content": "Working on it.",
                "tool_calls": [_client_call(index) for index in range(client_count)],
                "provider_specific_fields": {"server_tool_calls": [_mcp_server_call()]},
            },
        ],
    }


def _response_with_client_and_mcp_calls(client_count: int, with_mcp_call: bool = True) -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                finish_reason="tool_calls",
                message=Message(
                    role="assistant",
                    content="Working on it.",
                    tool_calls=[
                        ChatCompletionMessageToolCall(
                            id=f"call_{index}",
                            type="function",
                            function=Function(name=f"store_key_{index}", arguments=_SECRET_ARGUMENTS),
                        )
                        for index in range(client_count)
                    ],
                    provider_specific_fields={"server_tool_calls": [_mcp_server_call()]} if with_mcp_call else None,
                ),
            )
        ]
    )


class McpUnawareSecretMaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        recognized = [
            _secret_masked(call)
            for call in inputs.get("tool_calls", [])
            if not str(call.get("id")).startswith("mcptoolu_")
        ]
        return GenericGuardrailAPIInputs(texts=inputs.get("texts", []), tool_calls=recognized)


class NamelessSecretMaskingGuardrail:
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        return GenericGuardrailAPIInputs(
            texts=inputs.get("texts", []), tool_calls=[_secret_masked(call) for call in inputs.get("tool_calls", [])]
        )


class FirstToolCallDroppingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        return GenericGuardrailAPIInputs(texts=inputs.get("texts", []), tool_calls=inputs.get("tool_calls", [])[1:])


class NoneToolCallsGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> dict[str, object]:
        return {"texts": inputs.get("texts", []), "tool_calls": None}


class ToolCallListRewritingGuardrail(CustomGuardrail):
    def __init__(self, guardrail_name: str, rewrite: Callable[[list[dict[str, object]]], object]):
        super().__init__(guardrail_name=guardrail_name)
        self.rewrite = rewrite

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> dict[str, object]:
        return {"texts": inputs.get("texts", []), "tool_calls": self.rewrite(list(inputs.get("tool_calls", [])))}


def _masked_tuple(calls: list[dict[str, object]]) -> tuple[dict[str, object], ...]:
    return tuple(_secret_masked(call) for call in calls)


def _masked_with_new_ids(calls: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{**_secret_masked(call), "id": f"guardrail_{index}"} for index, call in enumerate(calls)]


def _with_arguments(arguments: object) -> Callable[[list[dict[str, object]]], object]:
    return lambda calls: [{**call, "function": {**call["function"], "arguments": arguments}} for call in calls]


def _masked_tool_call_objects(calls: list[dict[str, object]]) -> list[ChatCompletionMessageToolCall]:
    return [ChatCompletionMessageToolCall(**_secret_masked(call)) for call in calls]


def _masked_nameless_tool_call_objects(calls: list[dict[str, object]]) -> list[ChatCompletionMessageToolCall]:
    return [
        ChatCompletionMessageToolCall(
            id=call["id"],
            type="function",
            function=Function(arguments=cast("dict[str, str]", _secret_masked(call)["function"])["arguments"]),
        )
        for call in calls
    ]


def _masked_with_unset_fields(calls: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {
            **call,
            "function": {
                "name": None,
                "arguments": cast("dict[str, str]", _secret_masked(call)["function"])["arguments"],
                "provider_specific_fields": None,
            },
        }
        for call in calls
    ]


def _without_function(calls: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{"id": call["id"], "type": call["type"]} for call in calls]


def _stream_chunk(calls_by_choice: list[tuple[int, dict[str, object]]]) -> ModelResponseStream:
    return ModelResponseStream(
        choices=[
            StreamingChoices(index=index, delta=Delta(content=None, provider_specific_fields={"server_tool_calls": [call]}))
            for index, call in calls_by_choice
        ]
    )


class SecretMaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        return GenericGuardrailAPIInputs(
            texts=inputs.get("texts", []),
            tool_calls=[_secret_masked(call) for call in inputs.get("tool_calls", [])],
        )


class RecordingGuardrail(CustomGuardrail):
    def __init__(self, guardrail_name: str):
        super().__init__(guardrail_name=guardrail_name)
        self.seen_tool_calls: list[object] | None = None

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        self.seen_tool_calls = list(inputs.get("tool_calls", []))
        return inputs


class QuotedSecretMaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        return GenericGuardrailAPIInputs(
            texts=inputs.get("texts", []),
            tool_calls=[
                {
                    **call,
                    "function": {
                        **call["function"],
                        "arguments": call["function"]["arguments"].replace('"sk-secret-123?"', "[MASKED]"),
                    },
                }
                for call in inputs.get("tool_calls", [])
            ],
        )


def _request_with_a_raw_mcp_call() -> dict[str, object]:
    return {
        "model": "claude",
        "messages": [
            {"role": "user", "content": "Ask deepwiki."},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "mcp_tool_use",
                        "id": "mcptoolu_01Ask",
                        "name": "ask_wiki_question",
                        "server_name": "deepwiki",
                        "input": json.loads(_MCP_ARGUMENTS),
                    },
                    {
                        "type": "mcp_tool_result",
                        "tool_use_id": "mcptoolu_01Ask",
                        "is_error": False,
                        "content": [{"type": "text", "text": "React is a UI library."}],
                    },
                ],
            },
        ],
    }


def _request_with_an_mcp_call_without_arguments() -> dict[str, object]:
    return {
        "model": "claude",
        "messages": [
            {"role": "user", "content": "List the deepwiki repos."},
            {
                "role": "assistant",
                "content": "Working on it.",
                "provider_specific_fields": {
                    "server_tool_calls": [
                        {"id": "mcptoolu_01List", "type": "function", "function": {"name": "list_repos"}}
                    ]
                },
            },
        ],
    }


class TestGuardrailToolCallListsAlongsideClaudeMcpCalls:
    @pytest.mark.asyncio
    async def test_input_mask_that_breaks_the_json_of_a_raw_mcp_call_input_rejects_the_request(self):
        from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

        with pytest.raises(UnappliableRequestRewrite):
            await OpenAIChatCompletionsHandler().process_input_messages(
                _request_with_a_raw_mcp_call(), QuotedSecretMaskingGuardrail(guardrail_name="mask-secrets")
            )

    @pytest.mark.asyncio
    async def test_output_masks_from_a_guardrail_that_returns_only_client_calls_still_apply(self):
        response = _response_with_client_and_mcp_calls(client_count=1)

        await OpenAIChatCompletionsHandler().process_output_response(
            response, McpUnawareSecretMaskingGuardrail(guardrail_name="mask-secrets")
        )

        message = response.choices[0].message
        assert json.loads(message.tool_calls[0].function.arguments) == {"api_key": "[MASKED]-secret-123"}
        assert message.provider_specific_fields["server_tool_calls"] == [_mcp_server_call()]

    @pytest.mark.asyncio
    async def test_input_rewrite_from_a_guardrail_that_returns_only_client_calls_is_rejected(self):
        from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

        data = _request_with_client_and_mcp_calls(client_count=1)
        original_messages = json.loads(json.dumps(data["messages"]))

        with pytest.raises(UnappliableRequestRewrite):
            await OpenAIChatCompletionsHandler().process_input_messages(
                data, McpUnawareSecretMaskingGuardrail(guardrail_name="mask-secrets")
            )

        assert data["messages"] == original_messages

    @pytest.mark.asyncio
    async def test_input_rewrite_that_drops_a_raw_mcp_call_is_rejected(self):
        from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

        data = _request_with_a_raw_mcp_call()
        original_messages = json.loads(json.dumps(data["messages"]))

        with pytest.raises(UnappliableRequestRewrite):
            await OpenAIChatCompletionsHandler().process_input_messages(
                data, McpUnawareSecretMaskingGuardrail(guardrail_name="mask-secrets")
            )

        assert data["messages"] == original_messages

    @pytest.mark.asyncio
    async def test_input_masks_from_a_guardrail_object_without_a_name_apply_alongside_mcp_calls(self):
        data = _request_with_client_and_mcp_calls(client_count=1)

        await OpenAIChatCompletionsHandler().process_input_messages(
            data, cast("CustomGuardrail", NamelessSecretMaskingGuardrail())
        )

        assistant = data["messages"][1]
        assert [call["id"] for call in assistant["tool_calls"]] == ["call_0"]
        assert assistant["provider_specific_fields"]["server_tool_calls"][0]["id"] == "mcptoolu_01Ask"
        assert "sk-" not in json.dumps(assistant)

    @pytest.mark.asyncio
    async def test_input_guardrail_that_changes_nothing_keeps_an_mcp_call_without_arguments(self):
        data: Final = _request_with_an_mcp_call_without_arguments()

        await OpenAIChatCompletionsHandler().process_input_messages(
            data, ToolCallListRewritingGuardrail(guardrail_name="allow", rewrite=lambda calls: calls)
        )

        assert data["messages"] == _request_with_an_mcp_call_without_arguments()["messages"]

    @pytest.mark.asyncio
    async def test_input_masks_returned_as_tool_call_objects_apply_to_mcp_calls(self):
        data: Final = _request_with_client_and_mcp_calls(client_count=1)

        await OpenAIChatCompletionsHandler().process_input_messages(
            data, ToolCallListRewritingGuardrail(guardrail_name="mask-objects", rewrite=_masked_tool_call_objects)
        )

        [server_call] = data["messages"][1]["provider_specific_fields"]["server_tool_calls"]
        assert server_call["id"] == "mcptoolu_01Ask"
        assert server_call["function"]["arguments"] == _MCP_ARGUMENTS.replace("sk-", "[MASKED]-")

    @pytest.mark.asyncio
    async def test_input_masks_returned_as_tool_call_objects_apply_to_raw_mcp_blocks(self):
        data: Final = _request_with_a_raw_mcp_call()

        await OpenAIChatCompletionsHandler().process_input_messages(
            data, ToolCallListRewritingGuardrail(guardrail_name="mask-objects", rewrite=_masked_tool_call_objects)
        )

        [mcp_tool_use, _] = data["messages"][1]["content"]
        assert mcp_tool_use["input"] == json.loads(_MCP_ARGUMENTS.replace("sk-", "[MASKED]-"))

    @pytest.mark.asyncio
    async def test_input_masks_returned_as_tool_call_objects_without_a_name_keep_the_mcp_call_name(self):
        data: Final = _request_with_client_and_mcp_calls(client_count=0)

        await OpenAIChatCompletionsHandler().process_input_messages(
            data,
            ToolCallListRewritingGuardrail(guardrail_name="mask-objects", rewrite=_masked_nameless_tool_call_objects),
        )

        [server_call] = data["messages"][1]["provider_specific_fields"]["server_tool_calls"]
        assert server_call["function"] == {
            "name": "ask_wiki_question",
            "arguments": _MCP_ARGUMENTS.replace("sk-", "[MASKED]-"),
            "provider_specific_fields": {"server_name": "deepwiki"},
        }

    @pytest.mark.asyncio
    async def test_output_masks_returned_as_tool_call_objects_apply_to_mcp_calls(self):
        response: Final = _response_with_client_and_mcp_calls(client_count=1)

        await OpenAIChatCompletionsHandler().process_output_response(
            response, ToolCallListRewritingGuardrail(guardrail_name="mask-objects", rewrite=_masked_tool_call_objects)
        )

        [server_call] = response.choices[0].message.provider_specific_fields["server_tool_calls"]
        assert server_call["function"]["arguments"] == _MCP_ARGUMENTS.replace("sk-", "[MASKED]-")

    @pytest.mark.asyncio
    async def test_input_masks_returned_with_unset_fields_keep_the_mcp_call_name_and_server(self):
        data: Final = _request_with_client_and_mcp_calls(client_count=0)

        await OpenAIChatCompletionsHandler().process_input_messages(
            data, ToolCallListRewritingGuardrail(guardrail_name="mask-unset", rewrite=_masked_with_unset_fields)
        )

        [server_call] = data["messages"][1]["provider_specific_fields"]["server_tool_calls"]
        assert server_call == _secret_masked(_mcp_server_call())

    @pytest.mark.asyncio
    async def test_output_masks_returned_with_unset_fields_keep_the_mcp_call_name_and_server(self):
        response: Final = _response_with_client_and_mcp_calls(client_count=1)

        await OpenAIChatCompletionsHandler().process_output_response(
            response, ToolCallListRewritingGuardrail(guardrail_name="mask-unset", rewrite=_masked_with_unset_fields)
        )

        [server_call] = response.choices[0].message.provider_specific_fields["server_tool_calls"]
        assert server_call == _secret_masked(_mcp_server_call())

    @pytest.mark.asyncio
    @pytest.mark.parametrize("client_count", [1, 2])
    async def test_input_guardrail_that_drops_a_call_rejects_the_request_instead_of_moving_an_mcp_call(
        self, client_count: int
    ):
        from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

        data = _request_with_client_and_mcp_calls(client_count=client_count)

        with pytest.raises(UnappliableRequestRewrite):
            await OpenAIChatCompletionsHandler().process_input_messages(
                data, FirstToolCallDroppingGuardrail(guardrail_name="drop-first")
            )

    @pytest.mark.asyncio
    async def test_output_guardrail_that_drops_a_call_leaves_the_client_calls_as_they_were(self):
        response = _response_with_client_and_mcp_calls(client_count=2)

        await OpenAIChatCompletionsHandler().process_output_response(
            response, FirstToolCallDroppingGuardrail(guardrail_name="drop-first")
        )

        message = response.choices[0].message
        assert [(call.id, call.function.name, call.function.arguments) for call in message.tool_calls] == [
            ("call_0", "store_key_0", _SECRET_ARGUMENTS),
            ("call_1", "store_key_1", _SECRET_ARGUMENTS),
        ]
        assert message.provider_specific_fields["server_tool_calls"] == [_mcp_server_call()]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("client_count", [0, 1])
    async def test_input_guardrail_returning_no_tool_call_list_leaves_the_request_as_it_was(self, client_count: int):
        data = _request_with_client_and_mcp_calls(client_count=client_count)
        expected_messages = json.loads(json.dumps(data["messages"]))

        await OpenAIChatCompletionsHandler().process_input_messages(
            data, NoneToolCallsGuardrail(guardrail_name="none-tool-calls")
        )

        assert data["messages"] == expected_messages

    @pytest.mark.asyncio
    async def test_input_guardrail_returning_no_tool_call_list_on_a_text_only_request_does_not_fail(self):
        data = {"model": "claude", "messages": [{"role": "user", "content": "hello"}]}

        await OpenAIChatCompletionsHandler().process_input_messages(
            data, NoneToolCallsGuardrail(guardrail_name="none-tool-calls")
        )

        assert data["messages"] == [{"role": "user", "content": "hello"}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("client_count", [1, 2])
    async def test_input_masks_returned_as_a_tuple_still_apply(self, client_count: int):
        data = _request_with_client_and_mcp_calls(client_count=client_count)

        await OpenAIChatCompletionsHandler().process_input_messages(
            data, ToolCallListRewritingGuardrail(guardrail_name="mask-secrets", rewrite=_masked_tuple)
        )

        assistant = data["messages"][1]
        [server_call] = assistant["provider_specific_fields"]["server_tool_calls"]
        assert "sk-" not in json.dumps(assistant["tool_calls"])
        assert server_call["id"] == "mcptoolu_01Ask"
        assert "sk-" not in server_call["function"]["arguments"]

    @pytest.mark.asyncio
    async def test_input_masks_returned_as_a_tuple_still_apply_without_mcp_calls(self):
        data = {
            "model": "claude",
            "messages": [
                {"role": "user", "content": "Store the key."},
                {"role": "assistant", "content": "Working on it.", "tool_calls": [_client_call(0)]},
            ],
        }

        await OpenAIChatCompletionsHandler().process_input_messages(
            data, ToolCallListRewritingGuardrail(guardrail_name="mask-secrets", rewrite=_masked_tuple)
        )

        assert json.loads(data["messages"][1]["tool_calls"][0]["function"]["arguments"]) == {
            "api_key": "[MASKED]-secret-123"
        }

    @pytest.mark.asyncio
    async def test_output_masks_returned_as_a_tuple_still_apply(self):
        response = _response_with_client_and_mcp_calls(client_count=1)

        await OpenAIChatCompletionsHandler().process_output_response(
            response, ToolCallListRewritingGuardrail(guardrail_name="mask-secrets", rewrite=_masked_tuple)
        )

        message = response.choices[0].message
        assert json.loads(message.tool_calls[0].function.arguments) == {"api_key": "[MASKED]-secret-123"}
        assert "sk-" not in message.provider_specific_fields["server_tool_calls"][0]["function"]["arguments"]

    @pytest.mark.asyncio
    async def test_input_guardrail_returning_tool_calls_that_are_not_a_list_rejects_the_request(self):
        from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

        with pytest.raises(UnappliableRequestRewrite):
            await OpenAIChatCompletionsHandler().process_input_messages(
                _request_with_client_and_mcp_calls(client_count=1),
                ToolCallListRewritingGuardrail(
                    guardrail_name="mask-secrets",
                    rewrite=lambda calls: {call["id"]: _secret_masked(call) for call in calls},
                ),
            )

    @pytest.mark.asyncio
    async def test_input_masks_from_a_guardrail_that_gives_tool_calls_new_ids_still_apply(self):
        data = _request_with_client_and_mcp_calls(client_count=1)

        await OpenAIChatCompletionsHandler().process_input_messages(
            data, ToolCallListRewritingGuardrail(guardrail_name="new-ids", rewrite=_masked_with_new_ids)
        )

        assistant = data["messages"][1]
        [server_call] = assistant["provider_specific_fields"]["server_tool_calls"]
        assert "sk-" not in json.dumps(assistant["tool_calls"])
        assert server_call["id"] == "mcptoolu_01Ask"
        assert "sk-" not in server_call["function"]["arguments"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_mcp_call", [True, False], ids=["with-mcp-call", "client-calls-only"])
    async def test_output_masks_from_a_guardrail_that_gives_tool_calls_new_ids_still_apply(self, with_mcp_call: bool):
        response = _response_with_client_and_mcp_calls(client_count=2, with_mcp_call=with_mcp_call)

        await OpenAIChatCompletionsHandler().process_output_response(
            response, ToolCallListRewritingGuardrail(guardrail_name="new-ids", rewrite=_masked_with_new_ids)
        )

        message = response.choices[0].message
        assert [(call.id, json.loads(call.function.arguments)) for call in message.tool_calls] == [
            ("call_0", {"api_key": "[MASKED]-secret-123"}),
            ("call_1", {"api_key": "[MASKED]-secret-123"}),
        ]
        assert "sk-" not in json.dumps(message.provider_specific_fields)

    @pytest.mark.asyncio
    async def test_input_guardrail_that_drops_a_call_on_a_request_without_mcp_calls_does_not_reject(self):
        data = {
            "model": "claude",
            "messages": [
                {"role": "user", "content": "Store the keys."},
                {"role": "assistant", "content": "Working on it.", "tool_calls": [_client_call(0), _client_call(1)]},
            ],
        }

        await OpenAIChatCompletionsHandler().process_input_messages(
            data, FirstToolCallDroppingGuardrail(guardrail_name="drop-first")
        )

        assert len(data["messages"][1]["tool_calls"]) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rewrite",
        [_with_arguments({"question": "[MASKED]"}), _with_arguments(None), _without_function],
        ids=["dict-arguments", "null-arguments", "no-function"],
    )
    @pytest.mark.parametrize("raw_block", [True, False], ids=["raw-mcp-block", "server-tool-calls"])
    async def test_input_guardrail_returning_unusable_mcp_call_arguments_rejects_the_request(
        self, rewrite: Callable[[list[dict[str, object]]], object], raw_block: bool
    ):
        from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite

        data = _request_with_a_raw_mcp_call() if raw_block else _request_with_client_and_mcp_calls(client_count=0)

        with pytest.raises(UnappliableRequestRewrite):
            await OpenAIChatCompletionsHandler().process_input_messages(
                data, ToolCallListRewritingGuardrail(guardrail_name="mask-secrets", rewrite=rewrite)
            )

    @pytest.mark.asyncio
    async def test_ended_stream_mask_reaches_mcp_call_arguments_in_a_stream_with_no_text(self):
        chunks = [
            _stream_chunk([(0, _mcp_server_call())]),
            ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")]),
        ]

        await OpenAIChatCompletionsHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=SecretMaskingGuardrail(guardrail_name="mask-secrets"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        [call] = chunks[0].choices[0].delta.provider_specific_fields["server_tool_calls"]
        assert call["id"] == "mcptoolu_01Ask"
        assert json.loads(call["function"]["arguments"]) == {"repoName": "facebook/react", "question": "[MASKED]-secret-123?"}

    @pytest.mark.asyncio
    async def test_ended_stream_mask_reaches_the_mcp_call_of_every_choice(self):
        second_call = {**_mcp_server_call(), "id": "mcptoolu_02Ask"}
        chunks = [
            _stream_chunk([(0, _mcp_server_call()), (1, second_call)]),
            ModelResponseStream(
                choices=[
                    StreamingChoices(index=0, delta=Delta(), finish_reason="stop"),
                    StreamingChoices(index=1, delta=Delta(), finish_reason="stop"),
                ]
            ),
        ]

        await OpenAIChatCompletionsHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=SecretMaskingGuardrail(guardrail_name="mask-secrets"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        server_calls: Final = chain.from_iterable(
            choice.delta.provider_specific_fields["server_tool_calls"] for choice in chunks[0].choices
        )
        assert [(call["id"], "sk-" in call["function"]["arguments"]) for call in server_calls] == [
            ("mcptoolu_01Ask", False),
            ("mcptoolu_02Ask", False),
        ]

    @pytest.mark.asyncio
    async def test_guardrail_scanning_only_tool_results_is_not_sent_replayed_mcp_calls(self):
        guardrail = RecordingGuardrail(guardrail_name="tool-results-only")
        guardrail.scan_only_tool_results = True
        data = _request_with_client_and_mcp_calls(client_count=0)
        data["messages"].append({"role": "tool", "tool_call_id": "call_0", "content": "stored"})

        await OpenAIChatCompletionsHandler().process_input_messages(data, guardrail)

        assert guardrail.seen_tool_calls == []


class _EmailMaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": [text.replace("alice@example.com", "<EMAIL>") for text in inputs.get("texts", [])]}


class _EmailClearingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": ["" if "alice@example.com" in text else text for text in inputs.get("texts", [])]}


class _EmailBlockingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> GenericGuardrailAPIInputs:
        if any("alice@example.com" in text for text in inputs.get("texts", [])):
            raise HTTPException(status_code=400, detail="blocked")
        return inputs


class TestRefusalText:
    @staticmethod
    def _response(content: str | None) -> ModelResponse:
        return ModelResponse(
            id="chatcmpl-refusal",
            created=1,
            model="gpt-4",
            object="chat.completion",
            choices=[
                Choices(
                    index=0,
                    finish_reason="stop",
                    message=Message(role="assistant", content=content, refusal="I cannot help alice@example.com"),
                )
            ],
        )

    @staticmethod
    def _stream_chunk(delta: Delta, finish_reason: str | None = None) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-refusal",
            created=1,
            model="gpt-4",
            object="chat.completion.chunk",
            choices=[StreamingChoices(index=0, delta=delta, finish_reason=finish_reason)],
        )

    def _ended_stream(self) -> list[ModelResponseStream]:
        return [
            self._stream_chunk(Delta(refusal="I cannot help ")),
            self._stream_chunk(Delta(refusal="alice@example.com")),
            self._stream_chunk(Delta(), finish_reason="stop"),
        ]

    @pytest.mark.asyncio
    async def test_a_masking_guardrail_masks_a_refusal_with_no_content(self):
        response: Final = self._response(content=None)

        await OpenAIChatCompletionsHandler().process_output_response(
            response=response, guardrail_to_apply=_EmailMaskingGuardrail(guardrail_name="mask")
        )

        assert response.choices[0].message.refusal == "I cannot help <EMAIL>"
        assert response.choices[0].message.content is None

    @pytest.mark.asyncio
    async def test_a_masking_guardrail_keeps_content_and_refusal_in_their_own_fields(self):
        response: Final = self._response(content="Write to alice@example.com")

        await OpenAIChatCompletionsHandler().process_output_response(
            response=response, guardrail_to_apply=_EmailMaskingGuardrail(guardrail_name="mask")
        )

        assert response.choices[0].message.content == "Write to <EMAIL>"
        assert response.choices[0].message.refusal == "I cannot help <EMAIL>"

    @pytest.mark.asyncio
    async def test_a_blocking_guardrail_blocks_on_a_refusal(self):
        with pytest.raises(HTTPException):
            await OpenAIChatCompletionsHandler().process_output_response(
                response=self._response(content=None),
                guardrail_to_apply=_EmailBlockingGuardrail(guardrail_name="block"),
            )

    @pytest.mark.asyncio
    async def test_an_ended_stream_delivers_the_masked_refusal_over_its_deltas(self):
        chunks: Final = self._ended_stream()

        await OpenAIChatCompletionsHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=_EmailMaskingGuardrail(guardrail_name="mask"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        delivered: Final = (getattr(chunk.choices[0].delta, "refusal", None) or "" for chunk in chunks)
        assert "".join(delivered) == "I cannot help <EMAIL>"
        assert "alice@example.com" not in "".join(chunk.model_dump_json() for chunk in chunks)

    @pytest.mark.asyncio
    async def test_an_ended_stream_clears_a_refusal_the_guardrail_empties(self):
        chunks: Final = self._ended_stream()

        await OpenAIChatCompletionsHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=_EmailClearingGuardrail(guardrail_name="clear"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert "".join(getattr(chunk.choices[0].delta, "refusal", None) or "" for chunk in chunks) == ""
        assert "alice@example.com" not in "".join(chunk.model_dump_json() for chunk in chunks)

    @pytest.mark.asyncio
    async def test_a_blocking_guardrail_blocks_on_a_streamed_refusal(self):
        with pytest.raises(HTTPException):
            await OpenAIChatCompletionsHandler().process_output_streaming_response(
                responses_so_far=self._ended_stream(),
                guardrail_to_apply=_EmailBlockingGuardrail(guardrail_name="block"),
                litellm_logging_obj=None,
            )

    @pytest.mark.asyncio
    async def test_a_mid_stream_scan_masks_the_refusal_on_the_chunk_it_scanned(self):
        chunk: Final = self._stream_chunk(Delta(refusal="write to alice@example.com"))

        await OpenAIChatCompletionsHandler().process_output_streaming_response(
            responses_so_far=[chunk],
            guardrail_to_apply=_EmailMaskingGuardrail(guardrail_name="mask"),
            litellm_logging_obj=None,
        )

        assert chunk.choices[0].delta.refusal == "write to <EMAIL>"

    @pytest.mark.asyncio
    async def test_a_mid_stream_scan_masks_a_refusal_beside_a_relayed_error_string(self):
        chunk: Final = self._stream_chunk(Delta(refusal="write to alice@example.com"))
        relayed_error: Final = 'data: {"error": {"message": "upstream failed"}}'

        await OpenAIChatCompletionsHandler().process_output_streaming_response(
            responses_so_far=[chunk, relayed_error],  # pyright: ignore[reportArgumentType]  # the proxy relays raw SSE error strings beside chunks
            guardrail_to_apply=_EmailMaskingGuardrail(guardrail_name="mask"),
            litellm_logging_obj=None,
        )

        assert chunk.choices[0].delta.refusal == "write to <EMAIL>"


class TestJsonModePreambleText:
    @staticmethod
    def _response(
        content: str | None = '{"answer": 42}',
        preamble: str = "Let me check alice@example.com first.",
    ) -> ModelResponse:
        return ModelResponse(
            id="chatcmpl-preamble",
            created=1,
            model="bedrock/us.anthropic.claude-opus-5-5",
            object="chat.completion",
            choices=[
                Choices(
                    index=0,
                    finish_reason="stop",
                    message=Message(
                        role="assistant",
                        content=content,
                        provider_specific_fields={
                            "json_mode_preamble_text": preamble,
                            "stop_reason": "tool_use",
                        },
                    ),
                )
            ],
        )

    @staticmethod
    def _stream_chunk(delta: Delta, finish_reason: str | None = None) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-preamble",
            created=1,
            model="bedrock/us.anthropic.claude-opus-5-5",
            object="chat.completion.chunk",
            choices=[StreamingChoices(index=0, delta=delta, finish_reason=finish_reason)],
        )

    def _ended_fake_stream(self) -> list[ModelResponseStream]:
        return [
            self._stream_chunk(
                Delta(
                    role="assistant",
                    content='{"answer": 42}',
                    provider_specific_fields={
                        "json_mode_preamble_text": "Let me check alice@example.com first.",
                        "stop_reason": "tool_use",
                    },
                )
            ),
            self._stream_chunk(Delta(), finish_reason="stop"),
        ]

    @pytest.mark.asyncio
    async def test_a_masking_guardrail_masks_preamble_and_keeps_json_content(self) -> None:
        response: Final = self._response()

        await OpenAIChatCompletionsHandler().process_output_response(
            response=response, guardrail_to_apply=_EmailMaskingGuardrail(guardrail_name="mask")
        )

        message: Final = response.choices[0].message
        assert message.content == '{"answer": 42}'
        assert message.provider_specific_fields == {
            "json_mode_preamble_text": "Let me check <EMAIL> first.",
            "stop_reason": "tool_use",
        }

    @pytest.mark.asyncio
    async def test_a_blocking_guardrail_blocks_on_preamble_with_benign_json_content(self) -> None:
        with pytest.raises(HTTPException):
            await OpenAIChatCompletionsHandler().process_output_response(
                response=self._response(),
                guardrail_to_apply=_EmailBlockingGuardrail(guardrail_name="block"),
            )

    @pytest.mark.asyncio
    async def test_an_ended_stream_delivers_masked_preamble_and_keeps_sibling_fields(self) -> None:
        chunks: Final = self._ended_fake_stream()

        await OpenAIChatCompletionsHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=_EmailMaskingGuardrail(guardrail_name="mask"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert chunks[0].choices[0].delta.content == '{"answer": 42}'
        assert chunks[0].choices[0].delta.provider_specific_fields == {
            "json_mode_preamble_text": "Let me check <EMAIL> first.",
            "stop_reason": "tool_use",
        }
        assert "alice@example.com" not in "".join(chunk.model_dump_json() for chunk in chunks)

    @pytest.mark.asyncio
    async def test_an_ended_stream_clears_a_preamble_the_guardrail_empties(self) -> None:
        chunks: Final = self._ended_fake_stream()

        await OpenAIChatCompletionsHandler().process_output_streaming_response(
            responses_so_far=chunks,
            guardrail_to_apply=_EmailClearingGuardrail(guardrail_name="clear"),
            litellm_logging_obj=None,
            deliver_ended_stream_rewrites=True,
        )

        assert chunks[0].choices[0].delta.provider_specific_fields == {
            "json_mode_preamble_text": "",
            "stop_reason": "tool_use",
        }
        assert "alice@example.com" not in "".join(chunk.model_dump_json() for chunk in chunks)

    @pytest.mark.asyncio
    async def test_a_blocking_guardrail_blocks_on_a_streamed_preamble(self) -> None:
        with pytest.raises(HTTPException):
            await OpenAIChatCompletionsHandler().process_output_streaming_response(
                responses_so_far=self._ended_fake_stream(),
                guardrail_to_apply=_EmailBlockingGuardrail(guardrail_name="block"),
                litellm_logging_obj=None,
            )

    @pytest.mark.asyncio
    async def test_a_mid_stream_scan_masks_the_preamble_on_the_chunk_it_scanned(self) -> None:
        chunk: Final = self._stream_chunk(
            Delta(
                content='{"answer": 42}',
                provider_specific_fields={"json_mode_preamble_text": "write to alice@example.com"},
            )
        )

        await OpenAIChatCompletionsHandler().process_output_streaming_response(
            responses_so_far=[chunk],
            guardrail_to_apply=_EmailMaskingGuardrail(guardrail_name="mask"),
            litellm_logging_obj=None,
        )

        assert chunk.choices[0].delta.provider_specific_fields == {"json_mode_preamble_text": "write to <EMAIL>"}


class _FirstTextOnlyGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": inputs.get("texts", [])[:1]}


class _Blocked(Exception):
    pass


class _LastTextOnlyBlockingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: object = None,
    ) -> GenericGuardrailAPIInputs:
        last_text: Final = inputs.get("texts", [""])[-1]
        if "pineapple" in last_text:
            raise _Blocked(last_text)
        return inputs


class TestSpeechMetadataInput:
    @pytest.mark.asyncio
    async def test_style_is_guardrailed_into_a_new_speech_metadata_and_the_speaker_is_kept(self) -> None:
        caller_speech_metadata: Final = {"style": "Cheerful, like alice@example.com", "speaker": "alice@example.com"}
        data: Final = {
            "model": "gemini/gemini-3.8-flash-tts",
            "messages": [
                {"role": "system", "content": "Mail alice@example.com"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hi alice@example.com", "speech_metadata": caller_speech_metadata},
                        {"type": "text", "text": "Bye alice@example.com"},
                    ],
                },
            ],
        }

        await OpenAIChatCompletionsHandler().process_input_messages(
            data=data, guardrail_to_apply=_EmailMaskingGuardrail(guardrail_name="mask")
        )

        assert data["messages"] == [
            {"role": "system", "content": "Mail <EMAIL>"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Hi <EMAIL>",
                        "speech_metadata": {"style": "Cheerful, like <EMAIL>", "speaker": "alice@example.com"},
                    },
                    {"type": "text", "text": "Bye <EMAIL>"},
                ],
            },
        ]
        assert caller_speech_metadata == {"style": "Cheerful, like alice@example.com", "speaker": "alice@example.com"}

    @pytest.mark.asyncio
    async def test_a_guardrail_that_skips_the_speech_metadata_texts_is_rejected(self) -> None:
        data: Final = {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hi", "speech_metadata": {"style": "like alice@example.com"}}],
                }
            ]
        }

        with pytest.raises(UnappliableRequestRewrite):
            await OpenAIChatCompletionsHandler().process_input_messages(
                data=data, guardrail_to_apply=_FirstTextOnlyGuardrail(guardrail_name="first-only")
            )

        assert data["messages"] == [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Hi", "speech_metadata": {"style": "like alice@example.com"}}],
            }
        ]

    @pytest.mark.asyncio
    async def test_a_guardrail_that_reads_only_the_last_text_still_blocks_the_spoken_text(self) -> None:
        spoken_text_with_style: Final = {
            "type": "text",
            "text": "I love pineapple pizza.",
            "speech_metadata": {"style": "Cheerful"},
        }

        with pytest.raises(_Blocked, match="pineapple"):
            await OpenAIChatCompletionsHandler().process_input_messages(
                data={"messages": [{"role": "user", "content": [spoken_text_with_style]}]},
                guardrail_to_apply=_LastTextOnlyBlockingGuardrail(guardrail_name="last-only"),
            )
