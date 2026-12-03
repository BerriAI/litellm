import datetime
from typing import Final
import httpx
import pytest
import json
from unittest.mock import patch, MagicMock

from litellm import ModelResponse
from litellm.constants import DEFAULT_OCI_CHAT_MAX_TOKENS
from litellm.llms.oci.chat.cohere import (
    adapt_messages_to_cohere_standard,
    adapt_tool_definitions_to_cohere_standard,
)
from litellm.llms.oci.chat.transformation import (
    OCIChatConfig,
    OCIStreamWrapper,
    get_vendor_from_model,
)
from litellm.types.llms.oci import OCIVendors

# Test constants
TEST_COMPARTMENT_ID = "ocid1.compartment.oc1..xxxxxx"
BASE_OCI_PARAMS = {
    "oci_region": "us-ashburn-1",
    "oci_user": "ocid1.user.oc1..xxxxxxEXAMPLExxxxxx",
    "oci_fingerprint": "4f:29:77:cc:b1:3e:55:ab:61:2a:de:47:f1:38:4c:90",
    "oci_tenancy": "ocid1.tenancy.oc1..xxxxxxEXAMPLExxxxxx",
    "oci_compartment_id": TEST_COMPARTMENT_ID,
    "oci_key_file": "/path/to/private_key.pem",
}


class TestOCICohereToolCalls:
    """Test Cohere tool calling functionality"""

    def test_cohere_tool_definition_transformation(self):
        """Test that OpenAI tool definitions are correctly transformed to Cohere format"""
        config = OCIChatConfig()

        # OpenAI format tools
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city or location to get weather for",
                            },
                            "unit": {
                                "type": "string",
                                "description": "Temperature unit (celsius or fahrenheit)",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Perform mathematical calculations",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": "Mathematical expression to evaluate",
                            }
                        },
                        "required": ["expression"],
                    },
                },
            },
        ]

        # Transform tools
        cohere_tools = adapt_tool_definitions_to_cohere_standard(openai_tools)

        # Verify transformation
        assert len(cohere_tools) == 2

        # Check first tool
        weather_tool = cohere_tools[0]
        assert weather_tool.name == "get_weather"
        assert weather_tool.description == "Get current weather for a location"
        assert "location" in weather_tool.parameterDefinitions
        assert "unit" in weather_tool.parameterDefinitions

        # Check location parameter
        location_param = weather_tool.parameterDefinitions["location"]
        assert location_param.description == "The city or location to get weather for"
        assert location_param.type == "str"
        assert location_param.isRequired == True

        # Check unit parameter
        unit_param = weather_tool.parameterDefinitions["unit"]
        assert (
            unit_param.description
            == "Temperature unit (celsius or fahrenheit). Allowed values: ['celsius', 'fahrenheit']"
        )
        assert unit_param.type == "str"
        assert unit_param.isRequired == False

        # Check second tool
        calc_tool = cohere_tools[1]
        assert calc_tool.name == "calculate"
        assert calc_tool.description == "Perform mathematical calculations"
        assert "expression" in calc_tool.parameterDefinitions

        expression_param = calc_tool.parameterDefinitions["expression"]
        assert expression_param.description == "Mathematical expression to evaluate"
        assert expression_param.type == "str"
        assert expression_param.isRequired == True

    def test_cohere_array_parameters_carry_their_item_type(self):
        """OCI answered a bare ``List`` parameter type with a 500 and accepted ``List[str]`` and ``List[List[int]]`` (checked 2026-12-02)."""
        tools: Final = [
            {
                "type": "function",
                "function": {
                    "name": "delegate",
                    "description": "Run a subagent",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "extensions": {"type": "array", "items": {"type": "string"}},
                            "grid": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
                            "anything": {"type": "array"},
                        },
                    },
                },
            }
        ]

        params: Final = adapt_tool_definitions_to_cohere_standard(tools)[0].parameterDefinitions

        assert params["extensions"].type == "List[str]"
        assert params["grid"].type == "List[List[int]]"
        assert params["anything"].type == "List[Dict]"

    def test_cohere_tool_keeps_parameters_named_title(self):
        tools: Final = [
            {
                "type": "function",
                "function": {
                    "name": "create_issue",
                    "description": "Open an issue",
                    "parameters": {
                        "title": "CreateIssue",
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "title": "Title"},
                            "labels": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {"title": {"type": "string"}, "color": {"type": "string"}},
                                    "required": ["title"],
                                },
                            },
                        },
                        "required": ["title"],
                    },
                },
            }
        ]

        params: Final = adapt_tool_definitions_to_cohere_standard(tools)[0].parameterDefinitions

        assert params["title"].isRequired is True
        assert params["title"].type == "str"
        assert json.loads(params["labels"].description.split("Item schema: ", 1)[1]) == {
            "type": "object",
            "properties": {"title": {"type": "string"}, "color": {"type": "string"}},
            "required": ["title"],
        }

    def test_cohere_request_with_tools(self):
        """Test request transformation for Cohere models with tools"""
        config = OCIChatConfig()
        messages = [{"role": "user", "content": "What's the weather like in Tokyo?"}]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city or location to get weather for",
                            }
                        },
                        "required": ["location"],
                    },
                },
            }
        ]
        optional_params = {
            "oci_compartment_id": TEST_COMPARTMENT_ID,
            "tools": tools,
        }

        transformed_request = config.transform_request(
            model="cohere.command-latest",
            messages=messages,  # type: ignore
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        # Verify basic structure
        assert transformed_request["compartmentId"] == TEST_COMPARTMENT_ID
        assert transformed_request["servingMode"]["servingType"] == "ON_DEMAND"
        assert transformed_request["servingMode"]["modelId"] == "cohere.command-latest"

        # Verify Cohere-specific structure
        chat_request = transformed_request["chatRequest"]
        assert chat_request["apiFormat"] == "COHERE"
        assert chat_request["message"] == "What's the weather like in Tokyo?"
        assert chat_request["chatHistory"] == []

        # Verify tools are transformed correctly
        assert "tools" in chat_request
        assert len(chat_request["tools"]) == 1
        tool = chat_request["tools"][0]
        assert tool["name"] == "get_weather"
        assert tool["description"] == "Get current weather for a location"
        assert "parameterDefinitions" in tool
        assert "location" in tool["parameterDefinitions"]

    def test_cohere_response_with_tool_calls(self):
        """Test response transformation for Cohere models with tool calls"""
        config = OCIChatConfig()

        # Mock Cohere response with tool calls
        mock_cohere_response = {
            "modelId": "cohere.command-latest",
            "modelVersion": "1.0",
            "chatResponse": {
                "apiFormat": "COHERE",
                "text": "I will look up the weather in Tokyo.",
                "finishReason": "COMPLETE",
                "toolCalls": [
                    {"name": "get_weather", "parameters": {"location": "Tokyo"}}
                ],
                "usage": {
                    "promptTokens": 26,
                    "completionTokens": 22,
                    "totalTokens": 48,
                },
            },
        }

        response = httpx.Response(
            status_code=200,
            json=mock_cohere_response,
            headers={"Content-Type": "application/json"},
        )

        result = config.transform_response(
            model="cohere.command-latest",
            raw_response=response,
            model_response=ModelResponse(),
            logging_obj={},  # type: ignore
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding={},
        )

        # Verify response structure
        assert isinstance(result, ModelResponse)
        assert result.model == "cohere.command-latest"
        assert (
            result.choices[0].message.content == "I will look up the weather in Tokyo."
        )

        # Verify tool calls are present
        assert result.choices[0].message.tool_calls is not None
        assert len(result.choices[0].message.tool_calls) == 1

        tool_call = result.choices[0].message.tool_calls[0]
        assert tool_call.id.startswith("call_")
        assert tool_call.type == "function"
        assert tool_call.function.name == "get_weather"
        assert tool_call.function.arguments == '{"location": "Tokyo"}'

        # Verify usage
        assert result.usage.prompt_tokens == 26
        assert result.usage.completion_tokens == 22
        assert result.usage.total_tokens == 48

    def test_cohere_request_folds_json_schema_into_json_object(self):
        """A Cohere json_schema must fold the schema onto JSON_OBJECT.

        OCI Cohere has no JSON_SCHEMA type; sending {"type": "JSON_SCHEMA", ...}
        (or the raw lowercase "json_schema" with a jsonSchema body) is rejected
        with HTTP 400. The schema rides on JSON_OBJECT instead.
        """
        config = OCIChatConfig()
        messages = [{"role": "user", "content": "Return structured info"}]
        schema = {
            "type": "object",
            "properties": {"foo": {"type": "string"}},
            "required": ["foo"],
        }
        optional_params = {
            "oci_compartment_id": TEST_COMPARTMENT_ID,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test_schema",
                    "strict": True,
                    "schema": schema,
                },
            },
        }

        transformed_request = config.transform_request(
            model="cohere.command-rplus",
            messages=messages,  # type: ignore[arg-type]
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        cohere_response_format = transformed_request["chatRequest"]["responseFormat"]
        assert cohere_response_format["type"] == "JSON_OBJECT"
        assert "jsonSchema" not in cohere_response_format
        assert "json_schema" not in cohere_response_format
        assert cohere_response_format["schema"] == schema

    def test_cohere_request_response_format_text_is_uppercased(self):
        """Cohere response_format type 'text' maps to OCI's canonical 'TEXT'."""
        config = OCIChatConfig()
        messages = [{"role": "user", "content": "Hello"}]
        optional_params = {
            "oci_compartment_id": TEST_COMPARTMENT_ID,
            "response_format": {"type": "text"},
        }

        transformed_request = config.transform_request(
            model="cohere.command-latest",
            messages=messages,  # type: ignore
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        assert transformed_request["chatRequest"]["responseFormat"] == {"type": "TEXT"}

    def test_cohere_tool_call_only_message_no_text(self):
        """Test chat history with an assistant message that has tool calls but no text content."""
        config = OCIChatConfig()

        messages = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "Paris"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Sunny, 25C",
                "tool_call_id": "call_1",
            },
        ]

        chat_history = adapt_messages_to_cohere_standard(messages)

        assert [msg.role for msg in chat_history] == ["USER", "CHATBOT", "TOOL"]

        assistant_msg: Final = chat_history[1]
        assert assistant_msg.role == "CHATBOT"
        assert assistant_msg.message is None or assistant_msg.message == ""
        assert assistant_msg.toolCalls is not None
        assert len(assistant_msg.toolCalls) == 1
        assert assistant_msg.toolCalls[0].name == "get_weather"

        tool_msg: Final = chat_history[2]
        assert tool_msg.role == "TOOL"
        assert tool_msg.toolResults[0].call.name == "get_weather"
        assert tool_msg.toolResults[0].outputs[0]["output"] == "Sunny, 25C"

    def test_cohere_chat_history_with_tool_calls(self):
        """Tool results trailing the last user turn must be preserved in chatHistory."""
        config = OCIChatConfig()

        messages = [
            {"role": "user", "content": "What's the weather like in Tokyo?"},
            {
                "role": "assistant",
                "content": "I will look up the weather in Tokyo.",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "Tokyo"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "The weather in Tokyo is 22°C with partly cloudy skies.",
                "tool_call_id": "call_0",
            },
        ]

        chat_history = adapt_messages_to_cohere_standard(messages)

        assert [msg.role for msg in chat_history] == ["USER", "CHATBOT", "TOOL"]

        assistant_msg: Final = chat_history[1]
        assert assistant_msg.role == "CHATBOT"
        assert assistant_msg.message == "I will look up the weather in Tokyo."
        assert assistant_msg.toolCalls is not None
        assert len(assistant_msg.toolCalls) == 1
        assert assistant_msg.toolCalls[0].name == "get_weather"
        assert assistant_msg.toolCalls[0].parameters == {"location": "Tokyo"}

        tool_msg: Final = chat_history[2]
        assert tool_msg.role == "TOOL"
        assert tool_msg.toolResults[0].call.name == "get_weather"
        assert tool_msg.toolResults[0].call.parameters == {"location": "Tokyo"}
        assert (
            tool_msg.toolResults[0].outputs[0]["output"]
            == "The weather in Tokyo is 22°C with partly cloudy skies."
        )

    def test_cohere_tool_result_turn_uses_top_level_tool_results(self):
        """The call after a tool call must move the tool result into the top-level
        ``toolResults`` field and clear ``message``, keeping the user turn in
        ``chatHistory``. OCI rejects ``message`` set next to trailing tool results
        (issue #46157).
        """
        config: Final = OCIChatConfig()
        messages: Final = [
            {"role": "user", "content": "How is support ticket priority decided?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_policy",
                            "arguments": json.dumps({"topic": "ticket priority"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "P1 for an outage, P2 for degraded service, P3 for questions.",
            },
        ]
        optional_params: Final = {"oci_compartment_id": TEST_COMPARTMENT_ID}

        chat_request: Final = config.transform_request(
            model="cohere.command-a-03-2025",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )["chatRequest"]

        assert chat_request["message"] == ""
        assert chat_request.get("isForceSingleStep") is None
        assert chat_request["toolResults"] == [
            {
                "call": {"name": "lookup_policy", "parameters": {"topic": "ticket priority"}},
                "outputs": [{"output": "P1 for an outage, P2 for degraded service, P3 for questions."}],
            }
        ]
        assert [msg["role"] for msg in chat_request["chatHistory"]] == ["USER", "CHATBOT"]
        assert chat_request["chatHistory"][0]["message"] == "How is support ticket priority decided?"
        assert chat_request["chatHistory"][1]["toolCalls"][0]["name"] == "lookup_policy"

    def test_cohere_parallel_tool_result_turn_uses_top_level_tool_results(self):
        """Parallel tool results trailing the turn are all lifted into the
        top-level ``toolResults`` in call order."""
        config: Final = OCIChatConfig()
        messages: Final = [
            {"role": "user", "content": "Compare the weather in Paris and London"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": json.dumps({"location": "Paris"})},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": json.dumps({"location": "London"})},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Paris: 18C"},
            {"role": "tool", "tool_call_id": "call_2", "content": "London: 15C"},
        ]
        optional_params: Final = {"oci_compartment_id": TEST_COMPARTMENT_ID}

        chat_request: Final = config.transform_request(
            model="cohere.command-a-03-2025",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )["chatRequest"]

        assert chat_request["message"] == ""
        assert [result["call"]["parameters"] for result in chat_request["toolResults"]] == [
            {"location": "Paris"},
            {"location": "London"},
        ]
        assert [msg["role"] for msg in chat_request["chatHistory"]] == ["USER", "CHATBOT"]

    def test_cohere_turn_ending_in_assistant_after_tool_result_keeps_every_message(self):
        config: Final = OCIChatConfig()
        messages: Final = [
            {"role": "user", "content": "What's the weather in Tokyo?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": json.dumps({"location": "Tokyo"})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Tokyo: 22C"},
            {"role": "assistant", "content": "It is 22C in Tokyo."},
        ]

        chat_request: Final = config.transform_request(
            model="cohere.command-a-03-2025",
            messages=messages,
            optional_params={"oci_compartment_id": TEST_COMPARTMENT_ID},
            litellm_params={},
            headers={},
        )["chatRequest"]

        assert chat_request["message"] == "What's the weather in Tokyo?"
        assert chat_request.get("toolResults") is None
        assert chat_request.get("isForceSingleStep") is None
        assert [msg["role"] for msg in chat_request["chatHistory"]] == ["CHATBOT", "TOOL", "CHATBOT"]
        assert chat_request["chatHistory"][-1]["message"] == "It is 22C in Tokyo."

    def test_cohere_user_message_right_after_tool_result_follows_a_placeholder_assistant_turn(self):
        config: Final = OCIChatConfig()
        messages: Final = [
            {"role": "user", "content": "How is support ticket priority decided?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup_policy", "arguments": json.dumps({"topic": "ticket priority"})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "P1 for an outage, P2 for degraded service."},
            {"role": "user", "content": "Which priority is a full outage?"},
        ]

        chat_request: Final = config.transform_request(
            model="cohere.command-a-03-2025",
            messages=messages,
            optional_params={"oci_compartment_id": TEST_COMPARTMENT_ID},
            litellm_params={},
            headers={},
        )["chatRequest"]

        assert chat_request["message"] == "Which priority is a full outage?"
        assert chat_request.get("isForceSingleStep") is None
        assert chat_request.get("toolResults") is None
        assert [msg["role"] for msg in chat_request["chatHistory"]] == ["USER", "CHATBOT", "TOOL", "CHATBOT"]
        assert chat_request["chatHistory"][2]["toolResults"] == [
            {
                "call": {"name": "lookup_policy", "parameters": {"topic": "ticket priority"}},
                "outputs": [{"output": "P1 for an outage, P2 for degraded service."}],
            }
        ]
        assert chat_request["chatHistory"][-1]["message"]
        assert chat_request["chatHistory"][-1].get("toolCalls") is None

    def test_cohere_citation_parses_document_ids_wire_alias(self):
        """OCI writes citation ids as ``documentIds``; the response model must
        accept that wire name (issue #46157)."""
        from litellm.types.llms.oci import CohereChatResult

        payload: Final = {
            "modelId": "cohere.command-a-03-2025",
            "modelVersion": "1.0",
            "chatResponse": {
                "apiFormat": "COHERE",
                "text": "P1 is for an outage.",
                "finishReason": "COMPLETE",
                "citations": [
                    {
                        "start": 44,
                        "end": 70,
                        "text": "P1 is for an outage.",
                        "documentIds": ["lookup_policy:0:1:0"],
                    }
                ],
                "usage": {"promptTokens": 20, "completionTokens": 8, "totalTokens": 28},
            },
        }

        result: Final = CohereChatResult.model_validate(payload)

        assert result.chatResponse.citations is not None
        assert result.chatResponse.citations[0].document_ids == ["lookup_policy:0:1:0"]

    def test_cohere_response_with_citations_parses(self):
        """A tool-answer response whose citations use ``documentIds`` must not
        raise in transform_response (issue #46157)."""
        config: Final = OCIChatConfig()
        mock_response: Final = {
            "modelId": "cohere.command-a-03-2025",
            "modelVersion": "1.0",
            "chatResponse": {
                "apiFormat": "COHERE",
                "text": "P1 is for an outage.",
                "finishReason": "COMPLETE",
                "citations": [
                    {
                        "start": 0,
                        "end": 20,
                        "text": "P1 is for an outage.",
                        "documentIds": ["lookup_policy:0:1:0"],
                    }
                ],
                "usage": {"promptTokens": 20, "completionTokens": 8, "totalTokens": 28},
            },
        }
        response: Final = httpx.Response(
            status_code=200,
            json=mock_response,
            headers={"Content-Type": "application/json"},
        )

        result: Final = config.transform_response(
            model="cohere.command-a-03-2025",
            raw_response=response,
            model_response=ModelResponse(),
            logging_obj={},
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding={},
        )

        assert result.choices[0].message.content == "P1 is for an outage."
        assert result.choices[0].finish_reason == "stop"

    def test_cohere_streaming_chunk_handling(self):
        """Test Cohere streaming chunk handling"""
        # Mock the required parameters
        mock_stream = MagicMock()
        mock_model = "cohere.command-latest"
        mock_logging = MagicMock()

        stream_wrapper = OCIStreamWrapper(
            completion_stream=mock_stream, model=mock_model, logging_obj=mock_logging
        )

        # Mock Cohere streaming chunk
        cohere_chunk = {
            "apiFormat": "COHERE",
            "text": "I will look up the weather",
            "index": 0,
        }

        chunk_data = f"data: {json.dumps(cohere_chunk)}"
        result = stream_wrapper.chunk_creator(chunk_data)

        # Verify streaming chunk structure
        assert result.choices[0].delta.content == "I will look up the weather"
        assert result.choices[0].index == 0
        assert result.choices[0].finish_reason is None

    def test_cohere_streaming_finish_chunk(self):
        """Test Cohere streaming finish chunk handling"""
        # Mock the required parameters
        mock_stream = MagicMock()
        mock_model = "cohere.command-latest"
        mock_logging = MagicMock()

        stream_wrapper = OCIStreamWrapper(
            completion_stream=mock_stream, model=mock_model, logging_obj=mock_logging
        )

        # Mock Cohere finish chunk
        cohere_finish_chunk = {
            "apiFormat": "COHERE",
            "text": ".",
            "index": 0,
            "finishReason": "COMPLETE",
        }

        chunk_data = f"data: {json.dumps(cohere_finish_chunk)}"
        result = stream_wrapper.chunk_creator(chunk_data)

        # Verify finish chunk structure
        assert result.choices[0].delta.content == "."
        assert result.choices[0].index == 0
        assert result.choices[0].finish_reason == "stop"  # COMPLETE is mapped to stop

    _TOOL_TURN_TEXT = "I will use the tool to find out the weather in Paris."
    _TOOL_TURN_DELTAS = [
        "I", " will", " use", " the", " tool", " to", " find", " out", " the", " weather", " in", " Paris", ".",
    ]
    _TOOL_TURN_CALLS = [{"name": "get_weather", "parameters": {"city": "Paris"}}]
    _TOOL_TURN_HISTORY = [
        {"role": "USER", "message": "Briefly say what you will do, then find out the weather in Paris using the tool."},
        {"role": "CHATBOT", "message": _TOOL_TURN_TEXT, "toolCalls": _TOOL_TURN_CALLS},
    ]
    _TOOL_TURN_TERMINAL_TOGETHER = [
        {
            "apiFormat": "COHERE",
            "text": _TOOL_TURN_TEXT,
            "chatHistory": _TOOL_TURN_HISTORY,
            "finishReason": "COMPLETE",
            "toolCalls": _TOOL_TURN_CALLS,
        },
    ]
    _TOOL_TURN_TERMINAL_SPLIT = [
        {
            "apiFormat": "COHERE",
            "text": _TOOL_TURN_TEXT,
            "chatHistory": _TOOL_TURN_HISTORY,
            "toolCalls": _TOOL_TURN_CALLS,
        },
        {"apiFormat": "COHERE", "finishReason": "COMPLETE"},
    ]

    @staticmethod
    def _drain_cohere_stream(events):
        wrapper = OCIStreamWrapper(
            completion_stream=MagicMock(), model="cohere.command-a-03-2025", logging_obj=MagicMock()
        )
        chunks = [wrapper.chunk_creator(f"data: {json.dumps(event)}") for event in events]
        content = "".join(chunk.choices[0].delta.content or "" for chunk in chunks)
        tool_calls = [call for chunk in chunks for call in (chunk.choices[0].delta.tool_calls or [])]
        finish_reasons = [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices[0].finish_reason]
        return content, tool_calls, finish_reasons

    @pytest.mark.parametrize("terminal_events", [_TOOL_TURN_TERMINAL_TOGETHER, _TOOL_TURN_TERMINAL_SPLIT])
    def test_cohere_tool_turn_streams_the_answer_once(self, terminal_events):
        """OCI restates the whole answer on the tool-calls chunk and again on the terminal chunk;
        the client must read it exactly once, with one tool call and one finish reason."""
        deltas = [{"apiFormat": "COHERE", "text": token} for token in self._TOOL_TURN_DELTAS]
        tool_calls_event = {"apiFormat": "COHERE", "text": self._TOOL_TURN_TEXT, "toolCalls": self._TOOL_TURN_CALLS}

        content, tool_calls, finish_reasons = self._drain_cohere_stream([*deltas, tool_calls_event, *terminal_events])

        assert content == self._TOOL_TURN_TEXT
        assert [(call["function"]["name"], call["function"]["arguments"]) for call in tool_calls] == [
            ("get_weather", '{"city": "Paris"}')
        ]
        assert finish_reasons == ["stop"]

    def test_cohere_tool_turn_without_preamble_deltas_keeps_the_only_text(self):
        """When the tool-calls chunk carries the only copy of the text, dropping it would lose the answer."""
        tool_calls_event = {"apiFormat": "COHERE", "text": self._TOOL_TURN_TEXT, "toolCalls": self._TOOL_TURN_CALLS}

        content, tool_calls, finish_reasons = self._drain_cohere_stream(
            [tool_calls_event, *self._TOOL_TURN_TERMINAL_TOGETHER]
        )

        assert content == self._TOOL_TURN_TEXT
        assert len(tool_calls) == 1
        assert finish_reasons == ["stop"]

    def test_cohere_parameter_mapping_excludes_tool_choice(self):
        """Test that tool_choice is excluded from Cohere parameter mapping"""
        config = OCIChatConfig()
        supported_params = config.get_supported_openai_params("cohere.command-latest")

        # Should support standard parameters
        assert "stream" in supported_params
        assert "max_tokens" in supported_params
        assert "temperature" in supported_params
        assert "tools" in supported_params
        assert "top_p" in supported_params

        # Should NOT support tool_choice (removed for Cohere)
        assert "tool_choice" not in supported_params

    def test_cohere_default_parameters(self):
        """maxTokens is defaulted (OCI's server default truncates at ~20 tokens);
        every other param is still pass-through with no hardcoded default."""
        config = OCIChatConfig()
        messages = [{"role": "user", "content": "Hello"}]
        optional_params = {"oci_compartment_id": TEST_COMPARTMENT_ID}

        transformed_request = config.transform_request(
            model="cohere.command-latest",
            messages=messages,  # type: ignore
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        chat_request = transformed_request["chatRequest"]

        assert chat_request["maxTokens"] == DEFAULT_OCI_CHAT_MAX_TOKENS
        assert "topK" not in chat_request
        assert "topP" not in chat_request
        assert "frequencyPenalty" not in chat_request

    def test_cohere_parameter_override(self):
        """Test that user-provided parameters override defaults"""
        config = OCIChatConfig()
        messages = [{"role": "user", "content": "Hello"}]
        optional_params = {
            "oci_compartment_id": TEST_COMPARTMENT_ID,
            "temperature": 0.5,
            "max_tokens": 1000,
        }

        transformed_request = config.transform_request(
            model="cohere.command-latest",
            messages=messages,  # type: ignore
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        chat_request = transformed_request["chatRequest"]

        # Verify user parameters are passed through
        assert chat_request["temperature"] == 0.5
        assert chat_request["maxTokens"] == 1000

        # Unset params are absent (no hardcoded defaults)
        assert "topK" not in chat_request
        assert "topP" not in chat_request
        assert "frequencyPenalty" not in chat_request

    def test_cohere_response_finish_reason_tool_call(self):
        """Test that finishReason='TOOL_CALL' is accepted by Pydantic and mapped to 'tool_calls'."""
        config = OCIChatConfig()

        mock_cohere_response = {
            "modelId": "cohere.command-latest",
            "modelVersion": "1.0",
            "chatResponse": {
                "apiFormat": "COHERE",
                "text": "",
                "finishReason": "TOOL_CALL",
                "toolCalls": [
                    {"name": "get_weather", "parameters": {"location": "London"}}
                ],
                "usage": {
                    "promptTokens": 20,
                    "completionTokens": 10,
                    "totalTokens": 30,
                },
            },
        }

        response = httpx.Response(
            status_code=200,
            json=mock_cohere_response,
            headers={"Content-Type": "application/json"},
        )

        result = config.transform_response(
            model="cohere.command-latest",
            raw_response=response,
            model_response=ModelResponse(),
            logging_obj={},  # type: ignore
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding={},
        )

        assert isinstance(result, ModelResponse)
        assert result.choices[0].finish_reason == "tool_calls"
        assert result.choices[0].message.tool_calls is not None
        assert len(result.choices[0].message.tool_calls) == 1
        assert result.choices[0].message.tool_calls[0].function.name == "get_weather"

    def test_cohere_response_unknown_finish_reason_degrades_to_stop(self):
        """A future/unknown finishReason in non-streaming responses must
        degrade to ``stop`` via ``handle_cohere_response``'s fallback
        rather than crash Pydantic validation. Mirrors the streaming
        handler's behavior. See bug caf74429.
        """
        config = OCIChatConfig()

        mock_cohere_response = {
            "modelId": "cohere.command-latest",
            "modelVersion": "1.0",
            "chatResponse": {
                "apiFormat": "COHERE",
                "text": "hello",
                "finishReason": "FUTURE_REASON_NOT_YET_KNOWN",
                "usage": {
                    "promptTokens": 1,
                    "completionTokens": 1,
                    "totalTokens": 2,
                },
            },
        }

        response = httpx.Response(
            status_code=200,
            json=mock_cohere_response,
            headers={"Content-Type": "application/json"},
        )

        result = config.transform_response(
            model="cohere.command-latest",
            raw_response=response,
            model_response=ModelResponse(),
            logging_obj={},  # type: ignore
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding={},
        )

        assert isinstance(result, ModelResponse)
        assert result.choices[0].finish_reason == "stop"

    def test_cohere_vendor_detection(self):
        """Test that Cohere models are correctly identified"""
        assert get_vendor_from_model("cohere.command-latest") == OCIVendors.COHERE
        assert get_vendor_from_model("cohere.command-a-03-2025") == OCIVendors.COHERE
        assert get_vendor_from_model("cohere.command-plus-latest") == OCIVendors.COHERE
        assert (
            get_vendor_from_model("cohere.command-r-plus-08-2024") == OCIVendors.COHERE
        )
        assert get_vendor_from_model("cohere.command-r-08-2024") == OCIVendors.COHERE

    def test_cohere_error_handling_invalid_tool_format(self):
        """Test error handling for invalid tool format"""
        config = OCIChatConfig()

        # Invalid tool format (missing function key)
        invalid_tools = [
            {
                "type": "function",
                "name": "get_weather",  # Missing "function" wrapper
                "description": "Get weather",
            }
        ]

        # The function should handle missing function key gracefully
        cohere_tools = adapt_tool_definitions_to_cohere_standard(invalid_tools)

        # Should create a tool with empty name and description
        assert len(cohere_tools) == 1
        assert cohere_tools[0].name == ""
        assert cohere_tools[0].description == ""

    def test_cohere_response_without_tool_calls(self):
        """Test response transformation without tool calls"""
        config = OCIChatConfig()

        mock_cohere_response = {
            "modelId": "cohere.command-latest",
            "modelVersion": "1.0",
            "chatResponse": {
                "apiFormat": "COHERE",
                "text": "Hello! How can I help you today?",
                "finishReason": "COMPLETE",
                "usage": {
                    "promptTokens": 10,
                    "completionTokens": 15,
                    "totalTokens": 25,
                },
            },
        }

        response = httpx.Response(
            status_code=200,
            json=mock_cohere_response,
            headers={"Content-Type": "application/json"},
        )

        result = config.transform_response(
            model="cohere.command-latest",
            raw_response=response,
            model_response=ModelResponse(),
            logging_obj={},  # type: ignore
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding={},
        )

        # Verify response structure
        assert isinstance(result, ModelResponse)
        assert result.model == "cohere.command-latest"
        assert result.choices[0].message.content == "Hello! How can I help you today?"
        assert result.choices[0].message.tool_calls is None
        assert result.usage.prompt_tokens == 10
        assert result.usage.completion_tokens == 15
        assert result.usage.total_tokens == 25


class TestOCICoherePreambleOverride:
    """Test Cohere system message handling via preambleOverride"""

    def test_single_system_message_sets_preamble_override(self):
        """Test that a single system message is extracted into preambleOverride"""
        config = OCIChatConfig()
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ]
        optional_params = {"oci_compartment_id": TEST_COMPARTMENT_ID}

        result = config.transform_request(
            model="cohere.command-latest",
            messages=messages,  # type: ignore
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        chat_request = result["chatRequest"]
        assert chat_request["preambleOverride"] == "You are a helpful assistant."

    def test_multiple_system_messages_combined(self):
        """Test that multiple system messages are joined with newlines"""
        config = OCIChatConfig()
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "system", "content": "Always respond in JSON."},
            {"role": "user", "content": "Hello"},
        ]
        optional_params = {"oci_compartment_id": TEST_COMPARTMENT_ID}

        result = config.transform_request(
            model="cohere.command-latest",
            messages=messages,  # type: ignore
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        chat_request = result["chatRequest"]
        assert (
            chat_request["preambleOverride"]
            == "You are a helpful assistant.\nAlways respond in JSON."
        )

    def test_system_message_with_content_array(self):
        """Test system message with list-style content (text blocks)"""
        config = OCIChatConfig()
        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "You are a coding assistant."},
                ],
            },
            {"role": "user", "content": "Hello"},
        ]
        optional_params = {"oci_compartment_id": TEST_COMPARTMENT_ID}

        result = config.transform_request(
            model="cohere.command-latest",
            messages=messages,  # type: ignore
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        chat_request = result["chatRequest"]
        assert chat_request["preambleOverride"] == "You are a coding assistant."

    def test_no_system_message_omits_preamble_override(self):
        """Test that preambleOverride is omitted when there are no system messages"""
        config = OCIChatConfig()
        messages = [
            {"role": "user", "content": "Hello"},
        ]
        optional_params = {"oci_compartment_id": TEST_COMPARTMENT_ID}

        result = config.transform_request(
            model="cohere.command-latest",
            messages=messages,  # type: ignore
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        chat_request = result["chatRequest"]
        assert "preambleOverride" not in chat_request

    def test_system_messages_excluded_from_chat_history(self):
        """Test that system messages do not appear in chatHistory"""
        config = OCIChatConfig()
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Second question"},
        ]
        optional_params = {"oci_compartment_id": TEST_COMPARTMENT_ID}

        result = config.transform_request(
            model="cohere.command-latest",
            messages=messages,  # type: ignore
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        chat_request = result["chatRequest"]
        roles = [msg["role"] for msg in chat_request["chatHistory"]]
        assert "SYSTEM" not in roles
        assert roles == ["USER", "CHATBOT"]


class TestCohereStreamChunkEdgeCases:
    """Additional coverage for handle_cohere_stream_chunk error/edge paths."""

    def _wrapper(self):
        from litellm.llms.oci.chat.transformation import OCIStreamWrapper

        return OCIStreamWrapper(
            completion_stream=MagicMock(),
            model="cohere.command-latest",
            logging_obj=MagicMock(),
        )

    def test_stream_chunk_tool_call_finish_reason(self):
        wrapper = self._wrapper()
        chunk = {
            "apiFormat": "COHERE",
            "text": "",
            "index": 0,
            "finishReason": "TOOL_CALL",
        }
        result = wrapper.chunk_creator(f"data: {json.dumps(chunk)}")
        assert result.choices[0].finish_reason == "tool_calls"

    def test_stream_chunk_max_tokens_finish_reason(self):
        wrapper = self._wrapper()
        chunk = {
            "apiFormat": "COHERE",
            "text": "truncated",
            "index": 0,
            "finishReason": "MAX_TOKENS",
        }
        result = wrapper.chunk_creator(f"data: {json.dumps(chunk)}")
        assert result.choices[0].finish_reason == "length"

    def test_stream_chunk_unknown_finish_reason_does_not_raise(self):
        from litellm.llms.oci.chat.cohere import handle_cohere_stream_chunk

        chunk = {
            "apiFormat": "COHERE",
            "text": "",
            "index": 0,
            "finishReason": "FUTURE_REASON",
        }
        # Should not raise — unknown reasons fall through the elif chain unchanged
        result = handle_cohere_stream_chunk(chunk)
        assert result.choices[0] is not None

    def test_stream_chunk_null_index_defaults_to_zero(self):
        wrapper = self._wrapper()
        chunk = {"apiFormat": "COHERE", "text": "hi", "index": None}
        result = wrapper.chunk_creator(f"data: {json.dumps(chunk)}")
        assert result.choices[0].index == 0


class TestCohereMessageAdaptationEdgeCases:
    """Coverage for adapt_messages_to_cohere_standard error paths."""

    def test_json_decode_error_in_tool_args_defaults_to_empty(self):
        from litellm.llms.oci.chat.cohere import adapt_messages_to_cohere_standard

        messages = [
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "fn", "arguments": "NOT JSON {{{"},
                    }
                ],
            },
            {"role": "user", "content": "follow up"},
        ]
        # Should not raise — bad JSON defaults to empty params {}
        history = adapt_messages_to_cohere_standard(messages)
        assert history[0].toolCalls[0].parameters == {}

    def test_extract_text_content_list_with_non_dict_items(self):
        from litellm.llms.oci.chat.cohere import extract_text_content

        # List with a non-dict item — should be silently skipped
        result = extract_text_content([{"type": "text", "text": "hello"}, "bad_item"])
        assert result == "hello"

    def test_extract_text_content_non_string_non_list(self):
        from litellm.llms.oci.chat.cohere import extract_text_content

        result = extract_text_content(12345)
        assert result == "12345"


class TestOCICohereStreaming:
    """Test Cohere streaming functionality"""

    def _create_stream_wrapper(self):
        """Helper to create OCIStreamWrapper with required parameters"""
        mock_stream = MagicMock()
        mock_model = "cohere.command-latest"
        mock_logging = MagicMock()

        return OCIStreamWrapper(
            completion_stream=mock_stream, model=mock_model, logging_obj=mock_logging
        )


    def test_cohere_streaming_chunk_parsing(self):
        """Test parsing of Cohere streaming chunks"""
        stream_wrapper = self._create_stream_wrapper()

        # Test valid Cohere chunk
        cohere_chunk = {"apiFormat": "COHERE", "text": "Hello", "index": 0}
        chunk_data = f"data: {json.dumps(cohere_chunk)}"

        result = stream_wrapper.chunk_creator(chunk_data)
        assert result.choices[0].delta.content == "Hello"
        assert result.choices[0].index == 0

    def test_cohere_streaming_invalid_chunk_format(self):
        """Test error handling for invalid chunk format"""
        stream_wrapper = self._create_stream_wrapper()

        # Test invalid chunk (not starting with "data:")
        with pytest.raises(ValueError, match="Chunk does not start with 'data:'"):
            stream_wrapper.chunk_creator("invalid chunk")

    def test_cohere_streaming_non_json_chunk(self):
        """Test error handling for non-JSON chunk"""
        from litellm.llms.oci.common_utils import OCIError

        stream_wrapper = self._create_stream_wrapper()

        # Test non-JSON chunk
        with pytest.raises(OCIError, match="Chunk cannot be parsed as JSON"):
            stream_wrapper.chunk_creator("data: invalid json")
