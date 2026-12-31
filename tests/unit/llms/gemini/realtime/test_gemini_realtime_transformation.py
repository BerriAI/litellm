import base64
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from websockets.exceptions import ConnectionClosed

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.litellm_core_utils.realtime_streaming import RealTimeStreaming
from litellm.llms.base_llm.realtime.transcription_protocol import RealtimeTranscriptionProtocolError
from litellm.llms.gemini.realtime.transformation import GEMINI_LIVE_DOCUMENTED_VOICES, GeminiRealtimeConfig
from litellm.llms.vertex_ai.realtime.transformation import VertexAIRealtimeConfig
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.gemini import BidiGenerateContentServerMessage
from litellm.types.llms.openai import OpenAIRealtimeEvents
from litellm.types.realtime import RealtimeResponseTransformInput, RealtimeResponseTypedDict
from litellm.types.utils import GenericGuardrailAPIInputs


def test_gemini_realtime_transformation_session_created():
    config = GeminiRealtimeConfig()
    assert config is not None

    session_configuration_request = {
        "setup": {
            "model": "gemini-1.5-flash",
            "generationConfig": {"responseModalities": ["TEXT"]},
        }
    }
    session_configuration_request_str = json.dumps(session_configuration_request)
    session_created_message = {"setupComplete": {}}

    session_created_message_str = json.dumps(session_created_message)
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "123"

    transformed_message = config.transform_realtime_response(
        session_created_message_str,
        "gemini-1.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": session_configuration_request_str,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    session_created = transformed_message["response"][0]
    assert session_created["type"] == "session.created"
    # Verify the setup-wrapped configuration reaches the modality lookup so
    # the synthetic session.created reflects the cached responseModalities.
    assert session_created["session"]["modalities"] == ["text"]


def test_session_created_does_not_overwrite_session_configuration_request():
    config = GeminiRealtimeConfig()

    session_configuration_request_str = json.dumps(
        {
            "setup": {
                "model": "models/gemini-2.5-flash-native-audio",
                "generationConfig": {"responseModalities": ["AUDIO"]},
            }
        }
    )
    setup_complete_message = {"setupComplete": {}}

    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_123"

    transformed = config.transform_realtime_response(
        json.dumps(setup_complete_message),
        "gemini-2.5-flash-native-audio",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": session_configuration_request_str,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    # Must keep original setup payload (with "setup"), not overwrite with session.created event.
    assert transformed["session_configuration_request"] == session_configuration_request_str

    # Also verify emitted session.created reflects audio modality from setup payload.
    session_created = transformed["response"][0]
    assert session_created["type"] == "session.created"
    assert "audio" in session_created["session"]["modalities"]


def test_gemini_realtime_transformation_content_delta():
    config = GeminiRealtimeConfig()
    assert config is not None

    session_configuration_request = {
        "setup": {
            "model": "gemini-1.5-flash",
            "generationConfig": {"responseModalities": ["TEXT"]},
        }
    }
    session_configuration_request_str = json.dumps(session_configuration_request)
    session_created_message = {
        "serverContent": {
            "modelTurn": {
                "parts": [
                    {"text": "Hello, world!"},
                    {"text": "How are you?"},
                ]
            }
        }
    }

    session_created_message_str = json.dumps(session_created_message)
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id.return_value = "123"

    returned_object = config.transform_realtime_response(
        session_created_message_str,
        "gemini-1.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": session_configuration_request_str,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )
    transformed_message = returned_object["response"]
    assert isinstance(transformed_message, list)
    print(transformed_message)
    transformed_message_str = json.dumps(transformed_message)
    assert "Hello, world" in transformed_message_str
    assert "How are you?" in transformed_message_str
    print(transformed_message)

    ## assert all instances of 'event_id' are unique
    event_ids = [event["event_id"] for event in transformed_message if "event_id" in event]
    assert len(event_ids) == len(set(event_ids))
    ## assert all instances of 'response_id' are the same
    response_ids = [event["response_id"] for event in transformed_message if "response_id" in event]
    assert len(set(response_ids)) == 1
    ## assert all instances of 'output_item_id' are the same
    output_item_ids = [event["item_id"] for event in transformed_message if "item_id" in event]
    assert len(set(output_item_ids)) == 1


def test_gemini_model_turn_event_mapping():
    from litellm.types.llms.openai import OpenAIRealtimeEventTypes

    config = GeminiRealtimeConfig()
    assert config is not None

    model_turn_event = {"parts": [{"text": "Hello, world!"}]}
    openai_event = config.map_model_turn_event(model_turn_event)
    assert openai_event == OpenAIRealtimeEventTypes.RESPONSE_TEXT_DELTA

    model_turn_event = {"parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "..."}}]}
    openai_event = config.map_model_turn_event(model_turn_event)
    assert openai_event == OpenAIRealtimeEventTypes.RESPONSE_AUDIO_DELTA

    model_turn_event = {
        "parts": [
            {
                "text": "Hello, world!",
                "inlineData": {"mimeType": "audio/pcm", "data": "..."},
            }
        ]
    }
    openai_event = config.map_model_turn_event(model_turn_event)
    assert openai_event == OpenAIRealtimeEventTypes.RESPONSE_TEXT_DELTA


def test_gemini_realtime_transformation_audio_delta():
    from litellm.types.llms.openai import OpenAIRealtimeEventTypes

    config = GeminiRealtimeConfig()
    assert config is not None

    session_configuration_request = {
        "setup": {
            "model": "gemini-1.5-flash",
            "generationConfig": {"responseModalities": ["AUDIO"]},
        }
    }
    session_configuration_request_str = json.dumps(session_configuration_request)

    audio_delta_event = {
        "serverContent": {"modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "my-audio-data"}}]}}
    }

    result = config.transform_realtime_response(
        json.dumps(audio_delta_event),
        "gemini-1.5-flash",
        MagicMock(),
        realtime_response_transform_input={
            "session_configuration_request": session_configuration_request_str,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    print(result)

    responses = result["response"]

    contains_audio_delta = False
    for response in responses:
        if response["type"] == OpenAIRealtimeEventTypes.RESPONSE_OUTPUT_AUDIO_DELTA.value:
            contains_audio_delta = True
            break
    assert contains_audio_delta, "Expected audio delta event"


def test_gemini_output_audio_transcript_delta_uses_active_response_ids():
    config = GeminiRealtimeConfig()

    session_configuration_request = {
        "setup": {
            "model": "gemini-1.5-flash",
            "generationConfig": {"responseModalities": ["AUDIO"]},
        }
    }
    session_configuration_request_str = json.dumps(session_configuration_request)
    event = {
        "serverContent": {
            "outputTranscription": {"text": "Hello from Gemini."},
            "modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "my-audio-data"}}]},
        }
    }

    result = config.transform_realtime_response(
        json.dumps(event),
        "gemini-1.5-flash",
        MagicMock(),
        realtime_response_transform_input={
            "session_configuration_request": session_configuration_request_str,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    responses = result["response"]
    response_created = next(response for response in responses if response["type"] == "response.created")
    transcript_delta = next(
        response for response in responses if response["type"] == "response.output_audio_transcript.delta"
    )
    audio_delta = next(response for response in responses if response["type"] == "response.output_audio.delta")

    assert transcript_delta["response_id"] == response_created["response"]["id"]
    assert transcript_delta["response_id"] == audio_delta["response_id"]
    assert transcript_delta["item_id"] == audio_delta["item_id"]
    assert result["current_response_id"] == transcript_delta["response_id"]
    assert result["current_output_item_id"] == transcript_delta["item_id"]


def test_gemini_realtime_transformation_generation_complete():
    from litellm.types.llms.openai import OpenAIRealtimeEventTypes

    config = GeminiRealtimeConfig()
    assert config is not None

    session_configuration_request = {
        "setup": {
            "model": "gemini-1.5-flash",
            "generationConfig": {"responseModalities": ["AUDIO"]},
        }
    }
    session_configuration_request_str = json.dumps(session_configuration_request)

    audio_delta_event = {"serverContent": {"generationComplete": True}}

    result = config.transform_realtime_response(
        json.dumps(audio_delta_event),
        "gemini-1.5-flash",
        MagicMock(),
        realtime_response_transform_input={
            "session_configuration_request": session_configuration_request_str,
            "current_output_item_id": "my-output-item-id",
            "current_response_id": "my-response-id",
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": "audio",
        },
    )

    print(result)

    responses = result["response"]

    contains_audio_done_event = False
    for response in responses:
        if response["type"] == OpenAIRealtimeEventTypes.RESPONSE_OUTPUT_AUDIO_DONE.value:
            contains_audio_done_event = True
            break
    assert contains_audio_done_event, "Expected audio done event"


def test_gemini_realtime_tool_call_transformation():
    """Test transformation of Gemini toolCall to OpenAI function_call_arguments.done format."""
    config = GeminiRealtimeConfig()

    # Gemini toolCall message format
    gemini_tool_call = {
        "toolCall": {
            "functionCalls": [
                {
                    "id": "call_123",
                    "name": "get_weather",
                    "args": {"location": "San Francisco", "unit": "fahrenheit"},
                }
            ]
        }
    }

    gemini_tool_call_str = json.dumps(gemini_tool_call)
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "test-trace-123"

    # Transform the toolCall message
    result = config.transform_realtime_response(
        gemini_tool_call_str,
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": "item_123",
            "current_response_id": "resp_123",
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    print("Tool call transformation result:", json.dumps(result, indent=2))

    # Verify the transformation
    responses = result["response"]
    assert len(responses) > 0, "Expected at least one response event"

    # Find the function_call_arguments.done event
    function_call_event = None
    for event in responses:
        if event.get("type") == "response.function_call_arguments.done":
            function_call_event = event
            break

    assert function_call_event is not None, "Expected function_call_arguments.done event"
    assert function_call_event["call_id"] == "call_123"
    assert function_call_event["name"] == "get_weather"
    assert function_call_event["response_id"] == "resp_123"
    assert function_call_event["item_id"] == "item_123_tool_0"
    assert function_call_event["output_index"] == 0

    # Verify arguments are properly serialized as JSON string
    args = json.loads(function_call_event["arguments"])
    assert args["location"] == "San Francisco"
    assert args["unit"] == "fahrenheit"


def test_gemini_realtime_session_update_with_tools():
    """Test transformation of OpenAI session.update with tools to Gemini setup format."""
    config = GeminiRealtimeConfig()

    # OpenAI format session update with tools
    session_update = {
        "type": "session.update",
        "session": {
            "instructions": "You are a helpful assistant with weather tools.",
            "temperature": 0.7,
            "max_response_output_tokens": 1024,
            "modalities": ["audio"],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather for a location.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {
                                    "type": "string",
                                    "description": "The city name",
                                },
                                "unit": {
                                    "type": "string",
                                    "enum": ["fahrenheit", "celsius"],
                                },
                            },
                            "required": ["location"],
                        },
                    },
                }
            ],
        },
    }

    # Transform to Gemini format (first session.update, so setup should be sent)
    messages = config.transform_realtime_request(
        json.dumps(session_update),
        "gemini-2.5-flash",
        session_configuration_request=None,
    )

    assert len(messages) == 1, "Expected one setup message"

    gemini_setup = json.loads(messages[0])
    assert "setup" in gemini_setup

    setup_config = gemini_setup["setup"]

    # Verify tools are at top level, not in generationConfig
    assert "tools" in setup_config
    assert "tools" not in setup_config.get("generationConfig", {})

    # Verify tool structure matches Gemini format
    tools = setup_config["tools"]
    assert len(tools) == 1
    assert "function_declarations" in tools[0]

    function_decl = tools[0]["function_declarations"][0]
    assert function_decl["name"] == "get_weather"
    assert "Get the current weather" in function_decl["description"]
    assert "parameters" in function_decl


def _schema_nodes(schema: object):
    if isinstance(schema, dict):
        yield schema
        for value in schema.values():
            yield from _schema_nodes(value)
    elif isinstance(schema, list):
        for value in schema:
            yield from _schema_nodes(value)


def test_gemini_session_update_converts_flat_realtime_tool_schemas_to_gemini_schemas():
    session_update: Final = {
        "type": "session.update",
        "session": {
            "tools": [
                {
                    "type": "function",
                    "name": "lookup_weather",
                    "description": "Look up the weather in a city.",
                    "parameters": {
                        "type": "object",
                        "$defs": {
                            "City": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
                        },
                        "properties": {"city": {"$ref": "#/$defs/City"}, "note": {"type": ["string", "null"]}},
                        "required": ["city"],
                    },
                }
            ]
        },
    }

    messages: Final = GeminiRealtimeConfig().transform_realtime_request(
        json.dumps(session_update), "gemini-2.5-flash", session_configuration_request=None
    )

    declaration: Final = json.loads(messages[0])["setup"]["tools"][0]["function_declarations"][0]
    assert declaration["name"] == "lookup_weather"
    parameters: Final = declaration["parameters"]
    assert parameters["properties"]["city"]["properties"]["name"]["type"] == "string"
    nodes: Final = tuple(_schema_nodes(parameters))
    assert not any("$defs" in node or "$ref" in node for node in nodes)
    assert all(isinstance(node["type"], str) for node in nodes if "type" in node)


def test_gemini_session_update_defaults_to_audio_modality():
    config = GeminiRealtimeConfig()

    session_update = {
        "type": "session.update",
        "session": {
            "instructions": "You are a helpful assistant.",
            # No modalities on purpose
        },
    }

    messages = config.transform_realtime_request(
        json.dumps(session_update),
        "gemini-2.5-flash",
        session_configuration_request=None,
    )

    assert len(messages) == 1
    setup_payload = json.loads(messages[0])["setup"]
    assert setup_payload["generationConfig"]["responseModalities"] == ["AUDIO"]


def test_gemini_subsequent_session_update_is_dropped_not_resent_as_setup():
    """Regression: Gemini Live accepts exactly one ``setup`` message; a second
    one closes the socket with ``1007 Request contains an invalid argument``.

    Once the initial setup has been sent (``session_configuration_request`` is
    set), a follow-up session.update must be dropped rather than forwarded as
    another setup. Forwarding it tore the session down before the first turn,
    which surfaced to callers as silence after the first response and 1011s.
    """
    config = GeminiRealtimeConfig()
    initial_setup = json.dumps(
        {
            "setup": {
                "model": "models/gemini-2.5-flash",
                "generationConfig": {"responseModalities": ["AUDIO"]},
                "inputAudioTranscription": {},
            }
        }
    )
    follow_up = {
        "type": "session.update",
        "session": {"instructions": "Updated instructions", "temperature": 0.4},
    }

    messages = config.transform_realtime_request(
        json.dumps(follow_up),
        "gemini-2.5-flash",
        session_configuration_request=initial_setup,
    )

    assert messages == [], (
        "a session.update after the initial setup must be dropped, never "
        "forwarded as a second setup (Gemini Live rejects it with 1007)"
    )


def test_gemini_subsequent_session_update_with_new_tools_is_dropped():
    """Regression: even a follow-up session.update that *differs* from the initial
    setup (e.g. registers tools after connect) must be dropped.

    The previous dedup only skipped follow-ups identical to the initial setup; a
    changed one was merged and re-sent as a second setup, still hitting the 1007.
    Tools must instead ride on the first session.update.
    """
    config = GeminiRealtimeConfig()
    initial_setup = json.dumps(
        {
            "setup": {
                "model": "models/gemini-2.5-flash",
                "generationConfig": {"responseModalities": ["AUDIO"]},
            }
        }
    )
    follow_up = {
        "type": "session.update",
        "session": {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "terminate_call",
                        "description": "End the call.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        },
    }

    messages = config.transform_realtime_request(
        json.dumps(follow_up),
        "gemini-2.5-flash",
        session_configuration_request=initial_setup,
    )

    assert messages == []


def test_gemini_subsequent_guardrail_session_update_dropped_with_warning(caplog):
    """A dropped follow-up carrying ``turn_detection.create_response=False`` (the
    transcription-guardrail signal) is still dropped, but warns so operators know
    the guardrail cannot gate the model's auto-response mid-session on Gemini.
    """
    import logging

    config = GeminiRealtimeConfig()
    initial_setup = json.dumps({"setup": {"model": "models/gemini-2.5-flash"}})
    follow_up = {
        "type": "session.update",
        "session": {"turn_detection": {"type": "server_vad", "create_response": False}},
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        messages = config.transform_realtime_request(
            json.dumps(follow_up),
            "gemini-2.5-flash",
            session_configuration_request=initial_setup,
        )

    assert messages == []
    assert any("Dropping subsequent session.update" in record.message for record in caplog.records)


@pytest.mark.parametrize(
    "model",
    [
        "gemini-2.5-flash-native-audio",
        "gemini-3.1-flash-live-preview",
        "gemini/gemini-3.1-flash-live-preview",
    ],
)
def test_gemini_audio_only_live_models_coerce_text_modality_to_audio(model, patch_gemini_audio_cost_map_entries):
    """Regression: TEXT-only responseModalities causes 1007 on audio-only Live models."""
    config = GeminiRealtimeConfig()
    session_update = {
        "type": "session.update",
        "session": {
            "modalities": ["text"],
            "instructions": "You are a terse assistant.",
        },
    }

    messages = config.transform_realtime_request(
        json.dumps(session_update),
        model,
        session_configuration_request=None,
    )

    setup = json.loads(messages[0])["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]


def test_gemini_audio_only_live_models_drop_text_from_text_audio_combo(patch_gemini_audio_cost_map_entries):
    config = GeminiRealtimeConfig()
    session_update = {
        "type": "session.update",
        "session": {
            "modalities": ["text", "audio"],
            "instructions": "Be concise.",
        },
    }

    messages = config.transform_realtime_request(
        json.dumps(session_update),
        "gemini-3.1-flash-live-preview",
        session_configuration_request=None,
    )

    setup = json.loads(messages[0])["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]


@pytest.mark.parametrize("output_modalities", ["text", ["text"]])
def test_gemini_session_update_accepts_a_single_string_output_modality(output_modalities):
    """Regression: a bare string was iterated per character, so output_modalities
    "text" reached Vertex as responseModalities ["T"], which it rejects with 1007."""
    config = GeminiRealtimeConfig()
    session_update = {"type": "session.update", "session": {"type": "realtime", "output_modalities": output_modalities}}

    messages = config.transform_realtime_request(
        json.dumps(session_update), "gemini-live-2.5-flash", session_configuration_request=None
    )

    assert json.loads(messages[0])["setup"]["generationConfig"]["responseModalities"] == ["TEXT"]


@pytest.mark.parametrize(
    ("output_modalities", "expected"),
    [(["video", "text"], ["TEXT"]), (["video"], ["AUDIO"]), (None, ["AUDIO"])],
)
def test_gemini_session_update_drops_modalities_live_cannot_produce(output_modalities, expected):
    config = GeminiRealtimeConfig()
    session_update = {"type": "session.update", "session": {"type": "realtime", "output_modalities": output_modalities}}

    messages = config.transform_realtime_request(
        json.dumps(session_update), "gemini-live-2.5-flash", session_configuration_request=None
    )

    assert json.loads(messages[0])["setup"]["generationConfig"]["responseModalities"] == expected


def test_gemini_non_live_model_preserves_text_modality():
    config = GeminiRealtimeConfig()
    session_update = {
        "type": "session.update",
        "session": {
            "modalities": ["text"],
            "instructions": "You are a terse assistant.",
        },
    }

    messages = config.transform_realtime_request(
        json.dumps(session_update),
        "gemini-2.5-flash",
        session_configuration_request=None,
    )

    setup = json.loads(messages[0])["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["TEXT"]


def test_gemini_requires_session_configuration_feature_flag(monkeypatch):
    config = GeminiRealtimeConfig()

    # Default behavior remains backwards-compatible (auto setup on connect)
    monkeypatch.setattr(litellm, "gemini_live_defer_setup", False, raising=False)
    assert config.requires_session_configuration() is True

    # Opt-in behavior: defer setup until client sends session.update
    monkeypatch.setattr(litellm, "gemini_live_defer_setup", True, raising=False)
    assert config.requires_session_configuration() is False


def test_gemini_realtime_function_call_output_transformation():
    """Test transformation of OpenAI function_call_output to Gemini toolResponse format.

    Exercises the full production round-trip: a Gemini toolCall arrives first
    and populates the call_id -> name mapping, then the OpenAI
    function_call_output is transformed and must carry the function name back
    to Gemini in functionResponses.
    """
    config = GeminiRealtimeConfig()

    # Receive a toolCall from Gemini first to populate the call_id -> name mapping.
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_func_output"
    config.transform_realtime_response(
        json.dumps(
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "call_123",
                            "name": "get_weather",
                            "args": {"location": "San Francisco"},
                        }
                    ]
                }
            }
        ),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )
    assert config._tool_call_id_to_name.get("call_123") == "get_weather"

    # OpenAI format function call output
    function_output = {
        "type": "conversation.item.create",
        "item": {
            "type": "function_call_output",
            "call_id": "call_123",
            "output": json.dumps(
                {
                    "location": "San Francisco",
                    "temperature": 72,
                    "unit": "fahrenheit",
                    "conditions": "sunny",
                }
            ),
        },
    }

    # Transform to Gemini format
    messages = config.transform_realtime_request(
        json.dumps(function_output),
        "gemini-2.5-flash",
        session_configuration_request="existing",
    )

    assert len(messages) == 1, "Expected one toolResponse message"

    gemini_response = json.loads(messages[0])
    assert "toolResponse" in gemini_response

    tool_response = gemini_response["toolResponse"]
    assert "functionResponses" in tool_response
    assert len(tool_response["functionResponses"]) == 1

    func_response = tool_response["functionResponses"][0]
    assert func_response["id"] == "call_123"
    assert func_response["name"] == "get_weather"
    assert "response" in func_response
    assert func_response["response"]["temperature"] == 72
    assert func_response["response"]["conditions"] == "sunny"

    # A retry of the same function_call_output (e.g. a client SDK that
    # re-sends the result) must still produce a functionResponses payload
    # carrying ``name`` — the call_id → name mapping must not be evicted
    # after the first lookup.
    retry_messages = config.transform_realtime_request(
        json.dumps(function_output),
        "gemini-2.5-flash",
        session_configuration_request="existing",
    )
    retry_response = json.loads(retry_messages[0])["toolResponse"]["functionResponses"][0]
    assert retry_response["name"] == "get_weather"


def test_gemini_realtime_user_text_transformation():
    """Test transformation of OpenAI user message to Gemini clientContent format."""
    config = GeminiRealtimeConfig()

    # OpenAI format user message
    user_message = {
        "type": "conversation.item.create",
        "item": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "What's the weather in London?"}],
        },
    }

    # Transform to Gemini format
    messages = config.transform_realtime_request(
        json.dumps(user_message),
        "gemini-2.5-flash",
        session_configuration_request="existing",
    )

    assert len(messages) == 1, "Expected one clientContent message"

    gemini_message = json.loads(messages[0])
    assert "clientContent" in gemini_message

    client_content = gemini_message["clientContent"]
    assert "turns" in client_content
    assert len(client_content["turns"]) == 1

    turn = client_content["turns"][0]
    assert turn["role"] == "user"
    assert len(turn["parts"]) == 1
    assert turn["parts"][0]["text"] == "What's the weather in London?"
    assert client_content["turnComplete"] is True


def test_return_new_content_delta_events_without_session_config_does_not_error():
    config = GeminiRealtimeConfig()

    events = config.return_new_content_delta_events(
        response_id="resp_1",
        output_item_id="item_1",
        conversation_id="conv_1",
        delta_type="text",
        session_configuration_request=None,
    )

    assert len(events) >= 1
    assert events[0]["type"] == "response.created"


def test_gemini_realtime_multi_tool_calls_have_unique_item_ids():
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "test-trace-123"

    gemini_tool_call = {
        "toolCall": {
            "functionCalls": [
                {
                    "id": "call_1",
                    "name": "get_weather",
                    "args": {"location": "SF"},
                },
                {
                    "id": "call_2",
                    "name": "get_weather",
                    "args": {"location": "NYC"},
                },
            ]
        }
    }

    result = config.transform_realtime_response(
        json.dumps(gemini_tool_call),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": "item_123",
            "current_response_id": "resp_123",
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    responses = [ev for ev in result["response"] if ev.get("type") == "response.function_call_arguments.done"]
    assert len(responses) == 2
    assert responses[0]["response_id"] == "resp_123"
    assert responses[1]["response_id"] == "resp_123"
    assert responses[0]["item_id"] == "item_123_tool_0"
    assert responses[1]["item_id"] == "item_123_tool_1"
    assert responses[0]["item_id"] != responses[1]["item_id"]
    assert responses[0]["output_index"] == 0
    assert responses[1]["output_index"] == 1


def test_gemini_session_update_includes_input_audio_transcription_default():
    """Verify _handle_session_update includes inputAudioTranscription default."""
    config = GeminiRealtimeConfig()
    session_update = {
        "type": "session.update",
        "session": {
            "modalities": ["text", "audio"],
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                    },
                }
            ],
        },
    }

    result = config.transform_realtime_request(
        json.dumps(session_update),
        "gemini-2.5-flash",
        session_configuration_request=None,
    )

    assert len(result) == 1
    setup = json.loads(result[0])
    assert "setup" in setup
    assert "inputAudioTranscription" in setup["setup"]
    assert setup["setup"]["inputAudioTranscription"] == {}


def test_gemini_tool_call_emits_response_created_preamble():
    """Verify response.created is emitted before tool call events when response_id is None."""
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_123"

    gemini_tool_call = {
        "toolCall": {
            "functionCalls": [
                {
                    "id": "call_123",
                    "name": "get_weather",
                    "args": {"location": "San Francisco", "unit": "fahrenheit"},
                }
            ]
        }
    }

    # Transform with current_response_id=None to trigger preamble emission
    result = config.transform_realtime_response(
        json.dumps(gemini_tool_call),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    responses = result["response"]
    # Expected sequence:
    #   0: response.created
    #   1: response.output_item.added  (item status=in_progress)
    #   2: conversation.item.added     (registers call_id in Pipecat's _pending_function_calls)
    #   3: response.function_call_arguments.delta
    #   4: response.function_call_arguments.done
    #   5: response.output_item.done
    #   6: response.done
    assert len(responses) >= 7
    assert responses[0]["type"] == "response.created"
    assert "response" in responses[0]
    assert responses[0]["response"]["status"] == "in_progress"
    # response.created on the tool-call path mirrors the audio/text preamble:
    # modalities/temperature/max_output_tokens are present so spec-compliant
    # clients see consistent response metadata regardless of payload type.
    assert "modalities" in responses[0]["response"]
    assert "temperature" in responses[0]["response"]
    assert "max_output_tokens" in responses[0]["response"]
    assert responses[1]["type"] == "response.output_item.added"
    assert responses[1]["item"]["type"] == "function_call"
    assert responses[1]["item"]["status"] == "in_progress"
    assert responses[2]["type"] == "conversation.item.added"
    assert responses[2]["item"]["type"] == "function_call"
    assert responses[2]["item"]["call_id"] == "call_123"
    assert responses[3]["type"] == "response.function_call_arguments.delta"
    assert responses[3]["call_id"] == "call_123"
    assert responses[3]["delta"] == responses[4]["arguments"]
    assert responses[4]["type"] == "response.function_call_arguments.done"
    assert responses[5]["type"] == "response.output_item.done"
    assert responses[5]["item"]["type"] == "function_call"
    assert responses[5]["item"]["status"] == "completed"
    assert responses[6]["type"] == "response.done"
    assert responses[6]["response"]["status"] == "completed"
    assert len(responses[6]["response"]["output"]) == 1
    assert responses[6]["response"]["output"][0]["type"] == "function_call"
    assert result["current_output_item_id"] is None
    assert result["current_response_id"] is None


def test_gemini_tool_call_resets_ids_for_post_tool_model_turn():
    """After tool-call response.done, a subsequent modelTurn must emit response.created."""
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_123"

    session_configuration_request = json.dumps(
        {
            "setup": {
                "model": "gemini-1.5-flash",
                "generationConfig": {"responseModalities": ["TEXT"]},
            }
        }
    )

    tool_result = config.transform_realtime_response(
        json.dumps(
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "call_123",
                            "name": "get_weather",
                            "args": {"location": "San Francisco"},
                        }
                    ]
                }
            }
        ),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": session_configuration_request,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    tool_response_id = tool_result["response"][0]["response"]["id"]
    assert tool_result["current_output_item_id"] is None
    assert tool_result["current_response_id"] is None

    post_tool_result = config.transform_realtime_response(
        json.dumps({"serverContent": {"modelTurn": {"parts": [{"text": "The weather is sunny."}]}}}),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": session_configuration_request,
            "current_output_item_id": tool_result["current_output_item_id"],
            "current_response_id": tool_result["current_response_id"],
            "current_conversation_id": tool_result["current_conversation_id"],
            "current_delta_chunks": tool_result["current_delta_chunks"],
            "current_item_chunks": tool_result["current_item_chunks"],
            "current_delta_type": tool_result["current_delta_type"],
        },
    )

    post_tool_events = post_tool_result["response"]
    assert post_tool_events[0]["type"] == "response.created"
    assert post_tool_events[0]["response"]["id"] != tool_response_id
    assert post_tool_result["current_response_id"] == post_tool_events[0]["response"]["id"]


def test_gemini_empty_tool_call_does_not_crash_websocket():
    """A toolCall payload with no functionCalls must not raise the
    'Unknown message type' guard — that would terminate the WebSocket session
    on what is at worst a benign no-op from Gemini."""
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_empty_tool_call"

    result = config.transform_realtime_response(
        json.dumps({"toolCall": {"functionCalls": []}}),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    assert result["response"] == []
    assert result["current_response_id"] is None
    assert result["current_output_item_id"] is None


def test_gemini_empty_tool_call_with_sibling_usage_metadata_does_not_crash():
    """A toolCall with empty functionCalls alongside a sibling key (e.g.
    ``usageMetadata``) must still be handled as a benign no-op: the empty
    toolCall is consumed and the metadata sibling is skipped, without
    raising ``Unknown message type``."""
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_empty_tool_call_with_sibling"

    result = config.transform_realtime_response(
        json.dumps(
            {
                "toolCall": {"functionCalls": []},
                "usageMetadata": {"totalTokenCount": 7},
            }
        ),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": "item_existing",
            "current_response_id": "resp_existing",
            "current_conversation_id": "conv_existing",
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    assert result["response"] == []
    # In-flight response IDs must survive the benign no-op.
    assert result["current_response_id"] == "resp_existing"
    assert result["current_output_item_id"] == "item_existing"


def test_gemini_tool_call_response_done_includes_usage_from_sibling_metadata():
    """A ``toolCall`` frame with a sibling ``usageMetadata`` must propagate the
    real token counts onto the emitted ``response.done`` so spend/budget
    accounting records tokens consumed by the tool-call turn — otherwise an
    authenticated client can repeatedly drive tool calls with zero spend."""
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_tool_call_usage"

    result = config.transform_realtime_response(
        json.dumps(
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "call_usage",
                            "name": "get_weather",
                            "args": {"location": "NYC"},
                        }
                    ]
                },
                "usageMetadata": {
                    "promptTokenCount": 17,
                    "responseTokenCount": 4,
                    "totalTokenCount": 21,
                    "promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 17},
                    ],
                    "responseTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 4},
                    ],
                },
            }
        ),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    response_done = next(ev for ev in result["response"] if ev.get("type") == "response.done")
    usage = response_done["response"]["usage"]
    assert usage["input_tokens"] == 17
    assert usage["output_tokens"] == 4
    assert usage["total_tokens"] == 21
    assert usage["input_token_details"]["text_tokens"] == 17
    assert usage["output_token_details"]["text_tokens"] == 4


def test_gemini_tool_call_response_done_falls_back_to_empty_usage():
    """Without sibling ``usageMetadata`` the tool-call ``response.done`` still
    carries a valid empty usage block so OpenAI-compatible clients (which
    expect ``usage`` on every ``response.done``) don't break."""
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_tool_call_no_usage"

    result = config.transform_realtime_response(
        json.dumps(
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "call_no_usage",
                            "name": "get_weather",
                            "args": {"location": "NYC"},
                        }
                    ]
                }
            }
        ),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    response_done = next(ev for ev in result["response"] if ev.get("type") == "response.done")
    usage = response_done["response"]["usage"]
    assert usage["input_tokens"] == 0
    assert usage["output_tokens"] == 0
    assert usage["total_tokens"] == 0


def test_gemini_function_call_output_includes_name():
    """Verify function_call_output includes name field from stored mapping."""
    config = GeminiRealtimeConfig()

    # First, receive a toolCall from Gemini (this stores the call_id → name mapping)
    gemini_tool_call = {
        "toolCall": {
            "functionCalls": [
                {
                    "id": "call_123",
                    "name": "get_weather",
                    "args": {"location": "San Francisco"},
                }
            ]
        }
    }

    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_123"

    config.transform_realtime_response(
        json.dumps(gemini_tool_call),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    # Verify mapping was stored
    assert "call_123" in config._tool_call_id_to_name
    assert config._tool_call_id_to_name["call_123"] == "get_weather"

    # Now send a function_call_output back (this should include the name)
    function_output = {
        "type": "conversation.item.create",
        "item": {
            "type": "function_call_output",
            "call_id": "call_123",
            "output": json.dumps({"result": "72 degrees"}),
        },
    }

    result = config.transform_realtime_request(
        json.dumps(function_output),
        "gemini-2.5-flash",
        session_configuration_request="{}",
    )

    assert len(result) == 1
    tool_response = json.loads(result[0])
    assert "toolResponse" in tool_response
    assert "functionResponses" in tool_response["toolResponse"]
    assert len(tool_response["toolResponse"]["functionResponses"]) == 1

    function_response = tool_response["toolResponse"]["functionResponses"][0]
    assert function_response["id"] == "call_123"
    assert function_response["name"] == "get_weather"  # ✅ Name is included
    assert "response" in function_response


def test_gemini_realtime_pipecat_ga_session_voice_and_tools(patch_gemini_audio_cost_map_entries):
    """Pipecat OpenAIRealtimeSessionProperties: output_modalities, nested tools,
    and audio.output.voice (e.g. Kore) must map into Gemini setup."""
    config = GeminiRealtimeConfig()

    session_update = {
        "type": "session.update",
        "session": {
            "output_modalities": ["audio"],
            "instructions": "Follow system instructions.",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "terminate_call",
                        "description": "End the call.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "turn_detection": {"type": "server_vad"},
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "voice": "Kore",
                },
            },
            "temperature": 0,
        },
    }

    messages = config.transform_realtime_request(
        json.dumps(session_update),
        "gemini-2.5-flash-native-audio",
        session_configuration_request=None,
    )

    assert len(messages) == 1
    setup = json.loads(messages[0])["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert setup["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"
    assert setup["tools"][0]["function_declarations"][0]["name"] == "terminate_call"
    assert setup["realtimeInputConfig"]["automaticActivityDetection"]["disabled"] is False


def test_gemini_realtime_pipecat_semantic_vad_omits_realtime_input_config():
    """Pipecat SemanticTurnDetection (semantic_vad) must not map to disabled VAD."""
    config = GeminiRealtimeConfig()
    session_update = {
        "type": "session.update",
        "session": {
            "output_modalities": ["audio"],
            "instructions": "test",
            "audio": {
                "input": {"turn_detection": {"type": "semantic_vad"}},
            },
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "terminate_call",
                        "description": "End call.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        },
    }
    messages = config.transform_realtime_request(
        json.dumps(session_update),
        "gemini-live-2.5-flash-native-audio",
        session_configuration_request=None,
    )
    setup = json.loads(messages[0])["setup"]
    assert "realtimeInputConfig" not in setup
    assert setup["tools"][0]["function_declarations"][0]["name"] == "terminate_call"


@pytest.mark.parametrize(
    ("create_response", "expected_detection"),
    [
        (False, {"disabled": True}),
        (True, {"disabled": False, "prefixPaddingMs": 200, "silenceDurationMs": 700}),
    ],
)
def test_gemini_turn_detection_tuning_is_dropped_when_auto_response_is_off(
    create_response: bool, expected_detection: dict[str, object]
):
    session_update: Final = {
        "type": "session.update",
        "session": {
            "audio": {
                "input": {
                    "turn_detection": {
                        "type": "server_vad",
                        "create_response": create_response,
                        "prefix_padding_ms": 200,
                        "silence_duration_ms": 700,
                    }
                },
            },
        },
    }
    messages: Final = GeminiRealtimeConfig().transform_realtime_request(
        json.dumps(session_update),
        "gemini-live-2.5-flash-native-audio",
        session_configuration_request=None,
    )
    setup: Final = json.loads(messages[0])["setup"]
    assert setup["realtimeInputConfig"]["automaticActivityDetection"] == expected_detection


def test_gemini_input_audio_buffer_commit_maps_to_audio_stream_end():
    config = GeminiRealtimeConfig()
    setup = {
        "setup": {
            "realtimeInputConfig": {
                "automaticActivityDetection": {"disabled": False},
            }
        }
    }
    messages = config.transform_realtime_request(
        json.dumps({"type": "input_audio_buffer.commit"}),
        "gemini-live-2.5-flash-native-audio",
        session_configuration_request=json.dumps(setup),
    )
    assert len(messages) == 1
    assert json.loads(messages[0]) == {"realtimeInput": {"audioStreamEnd": True}}


def test_gemini_input_audio_buffer_end_maps_to_audio_stream_end():
    config = GeminiRealtimeConfig()
    messages = config.transform_realtime_request(
        json.dumps({"type": "input_audio_buffer.end"}),
        "gemini-live-2.5-flash-native-audio",
        session_configuration_request=None,
    )
    assert len(messages) == 1
    assert json.loads(messages[0]) == {"realtimeInput": {"audioStreamEnd": True}}


def test_gemini_input_audio_buffer_clear_is_local_noop():
    config = GeminiRealtimeConfig()
    messages = config.transform_realtime_request(
        json.dumps({"type": "input_audio_buffer.clear"}),
        "gemini-live-2.5-flash-native-audio",
        session_configuration_request=None,
    )
    assert messages == []


_MANUAL_VAD_SETUP = json.dumps({"setup": {"realtimeInputConfig": {"automaticActivityDetection": {"disabled": True}}}})
_APPEND = json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\x00\x01" * 80).decode()})


def _realtime_input_keys(config: GeminiRealtimeConfig, client_event: str, setup: str | None) -> list[str]:
    frames = config.transform_realtime_request(client_event, "gemini-live-2.5-flash-native-audio", setup)
    return [key for frame in frames for key in json.loads(frame)["realtimeInput"]]


@pytest.mark.parametrize("turn_end", ["input_audio_buffer.commit", "response.create"])
def test_gemini_manual_vad_wraps_each_audio_turn_in_activity_start_and_end(turn_end):
    """With activity detection off, Gemini Live answers only after activityEnd closes an
    activityStart, and it closes the socket on any other shape of those markers."""
    config = GeminiRealtimeConfig()
    end = json.dumps({"type": turn_end})

    turns = [
        [_realtime_input_keys(config, event, _MANUAL_VAD_SETUP) for event in (_APPEND, _APPEND, end, end)]
        for _ in range(2)
    ]

    assert turns == [[["activityStart", "audio"], ["audio"], ["activityEnd"], []]] * 2


@pytest.mark.parametrize("turn_end", ["input_audio_buffer.commit", "input_audio_buffer.end", "response.create"])
def test_gemini_reports_a_manual_turn_end_as_starting_a_response_only_while_its_activity_is_open(turn_end):
    config = GeminiRealtimeConfig()
    end = {"type": turn_end}

    before_audio = config.client_event_starts_response(end)
    _realtime_input_keys(config, _APPEND, _MANUAL_VAD_SETUP)
    during_activity = config.client_event_starts_response(end)
    _realtime_input_keys(config, json.dumps(end), _MANUAL_VAD_SETUP)

    assert (before_audio, during_activity, config.client_event_starts_response(end)) == (False, True, False)


@pytest.mark.parametrize(
    ("item", "starts_response"),
    [
        ({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}, True),
        ({"type": "function_call_output", "call_id": "call_1", "output": "{}"}, False),
    ],
    ids=["user_text", "tool_output"],
)
def test_gemini_starts_a_response_on_a_user_item_but_not_on_a_tool_output(item, starts_response):
    config = GeminiRealtimeConfig()

    assert config.client_event_starts_response({"type": "conversation.item.create", "item": item}) is starts_response


def test_gemini_manual_vad_activity_markers_are_empty_messages():
    config = GeminiRealtimeConfig()
    commit = json.dumps({"type": "input_audio_buffer.commit"})

    first_append = config.transform_realtime_request(_APPEND, "gemini-live-2.5-flash", _MANUAL_VAD_SETUP)
    turn_end = config.transform_realtime_request(commit, "gemini-live-2.5-flash", _MANUAL_VAD_SETUP)

    assert json.loads(first_append[0]) == {"realtimeInput": {"activityStart": {}}}
    assert [json.loads(frame) for frame in turn_end] == [{"realtimeInput": {"activityEnd": {}}}]


@pytest.mark.parametrize(
    ("session", "expected_keys"),
    [
        ({"turn_detection": None}, [["activityStart", "audio"], ["activityEnd"]]),
        ({"type": "realtime", "audio": {"input": {"turn_detection": None}}}, [["activityStart", "audio"], ["activityEnd"]]),
        ({"type": "realtime", "audio": {"input": {}}}, [["audio"], ["audioStreamEnd"]]),
    ],
)
def test_gemini_null_turn_detection_makes_the_client_mark_each_turn(session, expected_keys):
    """OpenAI's turn_detection null turns server VAD off, so the client commits each turn itself."""
    config = GeminiRealtimeConfig()
    setup = config.transform_realtime_request(
        json.dumps({"type": "session.update", "session": session}), "gemini-live-2.5-flash-native-audio", None
    )
    commit = json.dumps({"type": "input_audio_buffer.commit"})

    keys = [_realtime_input_keys(config, event, setup[0]) for event in (_APPEND, commit)]

    assert keys == expected_keys


def test_gemini_automatic_vad_sends_no_activity_markers():
    config = GeminiRealtimeConfig()
    commit = json.dumps({"type": "input_audio_buffer.commit"})
    response_create = json.dumps({"type": "response.create"})

    keys = [_realtime_input_keys(config, event, None) for event in (_APPEND, commit)]

    assert keys == [["audio"], ["audioStreamEnd"]]
    assert config.transform_realtime_request(response_create, "gemini-live-2.5-flash", None) == []


def test_gemini_tool_call_id_to_name_evicts_oldest_when_capped():
    """The call_id → name LRU must evict the oldest entry once the cap is
    reached so long sessions with many tool calls don't grow unboundedly,
    while keeping recently-seen call_ids resolvable for retried
    function_call_output messages."""
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_lru"

    config._TOOL_CALL_ID_TO_NAME_MAX = 4

    for idx in range(8):
        config.transform_realtime_response(
            json.dumps(
                {
                    "toolCall": {
                        "functionCalls": [
                            {
                                "id": f"call_{idx}",
                                "name": f"fn_{idx}",
                                "args": {},
                            }
                        ]
                    }
                }
            ),
            "gemini-2.5-flash",
            logging_obj,
            realtime_response_transform_input={
                "session_configuration_request": None,
                "current_output_item_id": None,
                "current_response_id": None,
                "current_conversation_id": None,
                "current_delta_chunks": [],
                "current_item_chunks": [],
                "current_delta_type": None,
            },
        )

    assert len(config._tool_call_id_to_name) == 4
    # Most recent 4 retained; oldest 4 evicted.
    assert list(config._tool_call_id_to_name) == [
        "call_4",
        "call_5",
        "call_6",
        "call_7",
    ]


def test_gemini_standalone_usage_metadata_does_not_crash_websocket():
    """A Gemini frame containing only sibling metadata (e.g. a standalone
    ``usageMetadata`` block emitted between turns) must not trip the
    ``Unknown message type`` guard — that would terminate the WebSocket
    session on a benign no-op frame."""
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_usage_only"

    result = config.transform_realtime_response(
        json.dumps(
            {
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "responseTokenCount": 34,
                    "totalTokenCount": 46,
                }
            }
        ),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": "item_existing",
            "current_response_id": "resp_existing",
            "current_conversation_id": "conv_existing",
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    assert result["response"] == []
    # State must be returned unchanged so subsequent frames continue the
    # in-flight response correctly.
    assert result["current_output_item_id"] == "item_existing"
    assert result["current_response_id"] == "resp_existing"
    assert result["current_conversation_id"] == "conv_existing"


def test_gemini_standalone_usage_metadata_is_attributed_to_next_tool_call_response_done():
    """A standalone ``usageMetadata`` frame emitted between turns must not
    silently drop the consumed tokens. The next tool-call ``response.done``
    must carry those token counts so an authenticated client cannot drive
    tool-call turns whose token usage is recorded as zero, bypassing
    spend/budget accounting."""
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_standalone_usage_then_tool_call"

    standalone_result = config.transform_realtime_response(
        json.dumps(
            {
                "usageMetadata": {
                    "promptTokenCount": 31,
                    "responseTokenCount": 9,
                    "totalTokenCount": 40,
                }
            }
        ),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )
    assert standalone_result["response"] == []

    tool_call_result = config.transform_realtime_response(
        json.dumps(
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "call_buffered",
                            "name": "get_weather",
                            "args": {"location": "NYC"},
                        }
                    ]
                }
            }
        ),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    response_done = next(ev for ev in tool_call_result["response"] if ev.get("type") == "response.done")
    usage = response_done["response"]["usage"]
    assert usage["input_tokens"] == 31
    assert usage["output_tokens"] == 9
    assert usage["total_tokens"] == 40
    # Buffer must be cleared after attribution so a subsequent tool-call
    # turn without its own usage does not double-count the previous frame.
    assert config._pending_usage_metadata is None


def test_gemini_standalone_usage_metadata_is_attributed_to_next_response_done():
    """A standalone ``usageMetadata`` frame must also flow into the normal
    (non-tool-call) ``response.done`` path so audio/text turns whose usage
    arrives in a separate frame are still billed correctly."""
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_standalone_usage_then_turn_complete"

    config.transform_realtime_response(
        json.dumps(
            {
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "responseTokenCount": 11,
                    "totalTokenCount": 16,
                    "promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 5},
                    ],
                    "responseTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 11},
                    ],
                }
            }
        ),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    turn_complete_result = config.transform_realtime_response(
        json.dumps({"serverContent": {"turnComplete": True}}),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    response_done = next(ev for ev in turn_complete_result["response"] if ev.get("type") == "response.done")
    usage = response_done["response"]["usage"]
    assert usage["input_tokens"] == 5
    assert usage["output_tokens"] == 11
    assert usage["total_tokens"] == 16
    assert usage["input_token_details"]["text_tokens"] == 5
    assert usage["output_token_details"]["text_tokens"] == 11
    assert config._pending_usage_metadata is None


def test_gemini_in_frame_usage_metadata_clears_pending_buffer():
    """When ``usageMetadata`` arrives in the same frame as the closing
    ``toolCall`` / ``turnComplete``, the in-frame counts are authoritative
    and any buffered standalone metadata must be discarded so a later
    turn's ``response.done`` does not double-count tokens."""
    config = GeminiRealtimeConfig()
    config._pending_usage_metadata = {
        "promptTokenCount": 99,
        "responseTokenCount": 99,
        "totalTokenCount": 198,
    }
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_in_frame_clears_buffer"

    result = config.transform_realtime_response(
        json.dumps(
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "call_in_frame",
                            "name": "get_weather",
                            "args": {"location": "NYC"},
                        }
                    ]
                },
                "usageMetadata": {
                    "promptTokenCount": 3,
                    "responseTokenCount": 2,
                    "totalTokenCount": 5,
                },
            }
        ),
        "gemini-2.5-flash",
        logging_obj,
        realtime_response_transform_input={
            "session_configuration_request": None,
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": [],
            "current_item_chunks": [],
            "current_delta_type": None,
        },
    )

    response_done = next(ev for ev in result["response"] if ev.get("type") == "response.done")
    usage = response_done["response"]["usage"]
    assert usage["input_tokens"] == 3
    assert usage["output_tokens"] == 2
    assert usage["total_tokens"] == 5
    assert config._pending_usage_metadata is None


def test_gemini_post_tool_bare_turn_complete_followed_by_answer():
    """After a tool call, Gemini Live can emit a bare ``turnComplete`` (with
    usage but no model content) before the follow-up answer stream. That bare
    ``turnComplete`` may produce an extra ``response.done``; Pipecat is tolerant
    of that because ``_process_completed_function_calls`` is idempotent (the
    pending call queue is empty by the time the second ``response.done`` arrives).
    The important thing is that the post-tool answer is correctly generated."""
    config = GeminiRealtimeConfig()
    logging_obj = MagicMock()
    logging_obj.litellm_trace_id = "trace_post_tool_bare_turn_complete"

    session_configuration_request = json.dumps(
        {
            "setup": {
                "model": "gemini-2.5-flash-native-audio",
                "generationConfig": {"responseModalities": ["AUDIO"]},
            }
        }
    )
    base_input = {
        "session_configuration_request": session_configuration_request,
        "current_output_item_id": None,
        "current_response_id": None,
        "current_conversation_id": None,
        "current_delta_chunks": [],
        "current_item_chunks": [],
        "current_delta_type": None,
    }

    tool_result = config.transform_realtime_response(
        json.dumps(
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "call_post_tool",
                            "name": "get_weather",
                            "args": {"city": "Paris"},
                        }
                    ]
                }
            }
        ),
        "gemini-2.5-flash-native-audio",
        logging_obj,
        realtime_response_transform_input=base_input,
    )
    assert tool_result["response"][-1]["type"] == "response.done"

    bare_turn_complete = config.transform_realtime_response(
        json.dumps(
            {
                "serverContent": {"turnComplete": True},
                "usageMetadata": {
                    "promptTokenCount": 30,
                    "responseTokenCount": 5,
                    "totalTokenCount": 35,
                },
            }
        ),
        "gemini-2.5-flash-native-audio",
        logging_obj,
        realtime_response_transform_input={
            **base_input,
            "current_output_item_id": tool_result["current_output_item_id"],
            "current_response_id": tool_result["current_response_id"],
            "current_conversation_id": tool_result["current_conversation_id"],
            "current_delta_chunks": tool_result["current_delta_chunks"],
            "current_item_chunks": tool_result["current_item_chunks"],
            "current_delta_type": tool_result["current_delta_type"],
        },
    )
    # The bare turnComplete must not surface as a response.done because clients
    # that use collect_until("response.done") would stop collecting prematurely
    # before the real follow-up answer arrives.
    assert bare_turn_complete["response"] == []

    post_tool_answer = config.transform_realtime_response(
        json.dumps(
            {
                "serverContent": {
                    "outputTranscription": {"text": "The temperature is 72."},
                    "modelTurn": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "audio/pcm",
                                    "data": "audio-chunk",
                                }
                            }
                        ]
                    },
                }
            }
        ),
        "gemini-2.5-flash-native-audio",
        logging_obj,
        realtime_response_transform_input={
            **base_input,
            "current_output_item_id": bare_turn_complete["current_output_item_id"],
            "current_response_id": bare_turn_complete["current_response_id"],
            "current_conversation_id": bare_turn_complete["current_conversation_id"],
            "current_delta_chunks": bare_turn_complete["current_delta_chunks"],
            "current_item_chunks": bare_turn_complete["current_item_chunks"],
            "current_delta_type": bare_turn_complete["current_delta_type"],
        },
    )
    assert post_tool_answer["response"][0]["type"] == "response.created"
    transcript_delta = next(
        event for event in post_tool_answer["response"] if event["type"] == "response.output_audio_transcript.delta"
    )
    assert "72" in transcript_delta["delta"]

    final_turn = config.transform_realtime_response(
        json.dumps({"serverContent": {"turnComplete": True}}),
        "gemini-2.5-flash-native-audio",
        logging_obj,
        realtime_response_transform_input={
            **base_input,
            "current_output_item_id": post_tool_answer["current_output_item_id"],
            "current_response_id": post_tool_answer["current_response_id"],
            "current_conversation_id": post_tool_answer["current_conversation_id"],
            "current_delta_chunks": post_tool_answer["current_delta_chunks"],
            "current_item_chunks": post_tool_answer["current_item_chunks"],
            "current_delta_type": post_tool_answer["current_delta_type"],
        },
    )
    response_done = next(event for event in final_turn["response"] if event["type"] == "response.done")
    assert response_done["response"]["status"] == "completed"


_AUDIO_MODEL_TURN: Final = {
    "serverContent": {"modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "QUJD"}}]}}
}
_INTERRUPTION_USAGE: Final = {"promptTokenCount": 30, "responseTokenCount": 12, "totalTokenCount": 42}


def _initial_audio_state() -> RealtimeResponseTransformInput:
    return {
        "session_configuration_request": json.dumps(
            {"setup": {"model": "gemini-2.5-flash-native-audio", "generationConfig": {"responseModalities": ["AUDIO"]}}}
        ),
        "current_output_item_id": None,
        "current_response_id": None,
        "current_conversation_id": None,
        "current_delta_chunks": [],
        "current_item_chunks": [],
        "current_delta_type": None,
    }


def _events_per_frame(
    config: GeminiRealtimeConfig,
    frames: Sequence[Mapping[str, object] | str],
    state: RealtimeResponseTransformInput | None = None,
) -> tuple[list[OpenAIRealtimeEvents], ...]:
    if not frames:
        return ()
    current_state: Final = state if state is not None else _initial_audio_state()
    if isinstance(frames[0], str):
        config.transform_realtime_request(
            frames[0], "gemini-2.5-flash-native-audio", current_state["session_configuration_request"]
        )
        return ([], *_events_per_frame(config, frames[1:], current_state))
    result: Final = config.transform_realtime_response(
        json.dumps(frames[0]),
        "gemini-2.5-flash-native-audio",
        MagicMock(litellm_trace_id="trace_interruption"),
        realtime_response_transform_input=current_state,
    )
    return (_response_events(result), *_events_per_frame(config, frames[1:], _state_after(result)))


def _state_after(result: RealtimeResponseTypedDict) -> RealtimeResponseTransformInput:
    return {
        "session_configuration_request": result["session_configuration_request"],
        "current_output_item_id": result["current_output_item_id"],
        "current_response_id": result["current_response_id"],
        "current_conversation_id": result["current_conversation_id"],
        "current_delta_chunks": result["current_delta_chunks"],
        "current_item_chunks": result["current_item_chunks"],
        "current_delta_type": result["current_delta_type"],
    }


def _response_events(result: RealtimeResponseTypedDict) -> list[OpenAIRealtimeEvents]:
    response: Final = result["response"]
    return response if isinstance(response, list) else [response]


def test_gemini_interruption_closes_item_incomplete_and_reports_one_cancelled_response_done() -> None:
    opened, interrupted, turn_complete, next_turn, next_turn_complete = _events_per_frame(
        GeminiRealtimeConfig(),
        [
            _AUDIO_MODEL_TURN,
            {"serverContent": {"interrupted": True}},
            {"serverContent": {"turnComplete": True}, "usageMetadata": _INTERRUPTION_USAGE},
            _AUDIO_MODEL_TURN,
            {"serverContent": {"turnComplete": True}},
        ],
    )
    response_id: Final = opened[0]["response"]["id"]
    item_id: Final = opened[1]["item"]["id"]

    audio_done, part_done, item_done = interrupted
    assert [
        (audio_done["type"], audio_done["response_id"], audio_done["item_id"]),
        (part_done["type"], part_done["response_id"], part_done["item_id"]),
        (item_done["type"], item_done["response_id"], item_done["item"]["id"], item_done["item"]["status"]),
    ] == [
        ("response.output_audio.done", response_id, item_id),
        ("response.content_part.done", response_id, item_id),
        ("response.output_item.done", response_id, item_id, "incomplete"),
    ], interrupted

    assert [event["type"] for event in turn_complete] == ["response.done"], turn_complete
    done: Final = turn_complete[0]["response"]
    assert (done["id"], done["status"], done["status_details"]) == (
        response_id,
        "cancelled",
        {"type": "cancelled", "reason": "turn_detected"},
    ), done
    usage: Final = done["usage"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (30, 12, 42), usage

    next_done: Final = next_turn_complete[-1]["response"]
    assert next_turn[0]["response"]["id"] != response_id
    assert (next_done["status"], next_done["status_details"]) == ("completed", None), next_done


def test_gemini_interruption_and_turn_complete_in_one_frame_reports_cancelled() -> None:
    opened, closing = _events_per_frame(
        GeminiRealtimeConfig(),
        [
            _AUDIO_MODEL_TURN,
            {"serverContent": {"interrupted": True, "turnComplete": True}, "usageMetadata": _INTERRUPTION_USAGE},
        ],
    )

    assert [event["type"] for event in closing] == [
        "response.output_audio.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.done",
    ], closing
    assert closing[2]["item"]["status"] == "incomplete"
    done: Final = closing[3]["response"]
    assert (done["id"], done["status"], done["status_details"], done["usage"]["total_tokens"]) == (
        opened[0]["response"]["id"],
        "cancelled",
        {"type": "cancelled", "reason": "turn_detected"},
        42,
    ), done


def test_gemini_interruption_after_generation_complete_does_not_close_the_item_twice() -> None:
    _, generation_complete, interrupted, turn_complete = _events_per_frame(
        GeminiRealtimeConfig(),
        [
            _AUDIO_MODEL_TURN,
            {"serverContent": {"generationComplete": True}},
            {"serverContent": {"interrupted": True}},
            {"serverContent": {"turnComplete": True}},
        ],
    )

    assert generation_complete[-1]["item"]["status"] == "completed", generation_complete
    assert interrupted == []
    statuses: Final = [(event["type"], event["response"]["status"]) for event in turn_complete]
    assert statuses == [("response.done", "cancelled")], turn_complete


def test_gemini_usage_on_the_interrupted_frame_is_billed_on_the_cancelled_response_done() -> None:
    _, _, turn_complete = _events_per_frame(
        GeminiRealtimeConfig(),
        [
            _AUDIO_MODEL_TURN,
            {"serverContent": {"interrupted": True}, "usageMetadata": _INTERRUPTION_USAGE},
            {"serverContent": {"turnComplete": True}},
        ],
    )

    done: Final = turn_complete[-1]["response"]
    assert (done["status"], done["usage"]["total_tokens"]) == ("cancelled", 42), done


def test_gemini_repeated_interruption_closes_the_item_once() -> None:
    _, first, second, turn_complete = _events_per_frame(
        GeminiRealtimeConfig(),
        [
            _AUDIO_MODEL_TURN,
            {"serverContent": {"interrupted": True}},
            {"serverContent": {"interrupted": True}},
            {"serverContent": {"turnComplete": True}},
        ],
    )

    assert [event["type"] for event in first] == [
        "response.output_audio.done",
        "response.content_part.done",
        "response.output_item.done",
    ], first
    assert second == []
    statuses: Final = [(event["type"], event["response"]["status"]) for event in turn_complete]
    assert statuses == [("response.done", "cancelled")], turn_complete


_TRANSCRIPT_TURN: Final = {"serverContent": {"outputTranscription": {"text": "Once upon"}}}


def test_gemini_interruption_before_audio_closes_a_transcript_first_item() -> None:
    opened, interrupted, turn_complete = _events_per_frame(
        GeminiRealtimeConfig(),
        [
            _TRANSCRIPT_TURN,
            {"serverContent": {"interrupted": True}},
            {"serverContent": {"turnComplete": True}, "usageMetadata": _INTERRUPTION_USAGE},
        ],
    )
    item_id: Final = opened[1]["item"]["id"]

    closes: Final = [(event["type"], event.get("item_id") or event["item"]["id"]) for event in interrupted]
    assert closes == [
        ("response.output_audio.done", item_id),
        ("response.content_part.done", item_id),
        ("response.output_item.done", item_id),
    ], interrupted
    assert interrupted[2]["item"]["status"] == "incomplete", interrupted[2]
    statuses: Final = [(event["type"], event["response"]["status"]) for event in turn_complete]
    assert statuses == [("response.done", "cancelled")], turn_complete


def test_gemini_transcript_first_turn_closes_its_item_on_generation_complete() -> None:
    opened, generation_complete, turn_complete = _events_per_frame(
        GeminiRealtimeConfig(),
        [_TRANSCRIPT_TURN, {"serverContent": {"generationComplete": True}}, {"serverContent": {"turnComplete": True}}],
    )

    item_done: Final = generation_complete[-1]
    assert (item_done["type"], item_done["item"]["id"], item_done["item"]["status"]) == (
        "response.output_item.done",
        opened[1]["item"]["id"],
        "completed",
    ), generation_complete
    statuses: Final = [(event["type"], event["response"]["status"]) for event in turn_complete]
    assert statuses == [("response.done", "completed")], turn_complete


@pytest.mark.parametrize(
    "opening_frame",
    [_AUDIO_MODEL_TURN, _TRANSCRIPT_TURN],
    ids=["audio-first", "transcript-first"],
)
def test_gemini_generation_and_turn_complete_in_one_frame_close_the_item_and_the_response(
    opening_frame: Mapping[str, object],
) -> None:
    opened, closing = _events_per_frame(
        GeminiRealtimeConfig(),
        [
            opening_frame,
            {"serverContent": {"generationComplete": True, "turnComplete": True}, "usageMetadata": _INTERRUPTION_USAGE},
        ],
    )
    response_id: Final = opened[0]["response"]["id"]
    item_id: Final = opened[1]["item"]["id"]

    audio_done, part_done, item_done, response_done = closing
    assert [
        (audio_done["type"], audio_done["item_id"]),
        (part_done["type"], part_done["item_id"]),
        (item_done["type"], item_done["item"]["id"], item_done["item"]["status"]),
        (response_done["type"], response_done["response"]["id"], response_done["response"]["status"]),
    ] == [
        ("response.output_audio.done", item_id),
        ("response.content_part.done", item_id),
        ("response.output_item.done", item_id, "completed"),
        ("response.done", response_id, "completed"),
    ], closing
    assert response_done["response"]["usage"]["total_tokens"] == 42, response_done


def test_gemini_session_close_returns_the_interrupted_response_with_its_buffered_usage_once() -> None:
    config: Final = GeminiRealtimeConfig()
    opened, _ = _events_per_frame(
        config,
        [_AUDIO_MODEL_TURN, {"serverContent": {"interrupted": True}, "usageMetadata": _INTERRUPTION_USAGE}],
    )

    flushed: Final = config.unbilled_response_on_session_close("gemini-2.5-flash-native-audio")

    assert flushed is not None
    response: Final = flushed["response"]
    assert (response["id"], response["status"], response["status_details"], response["usage"]["total_tokens"]) == (
        opened[0]["response"]["id"],
        "cancelled",
        {"type": "cancelled", "reason": "turn_detected"},
        42,
    ), flushed
    assert config.unbilled_response_on_session_close("gemini-2.5-flash-native-audio") is None


def test_gemini_session_close_returns_nothing_once_the_turn_already_billed() -> None:
    config: Final = GeminiRealtimeConfig()
    _events_per_frame(
        config,
        [
            _AUDIO_MODEL_TURN,
            {"serverContent": {"interrupted": True}},
            {"serverContent": {"turnComplete": True}, "usageMetadata": _INTERRUPTION_USAGE},
        ],
    )

    assert config.unbilled_response_on_session_close("gemini-2.5-flash-native-audio") is None


def test_gemini_session_close_leaves_usage_buffered_outside_an_interruption_unflushed() -> None:
    config: Final = GeminiRealtimeConfig()
    _events_per_frame(config, [{"usageMetadata": _INTERRUPTION_USAGE}])

    assert config.unbilled_response_on_session_close("gemini-2.5-flash-native-audio") is None


def test_gemini_interruption_with_no_open_response_emits_nothing() -> None:
    (interrupted,) = _events_per_frame(GeminiRealtimeConfig(), [{"serverContent": {"interrupted": True}}])

    assert interrupted == []


@pytest.fixture(autouse=False)
def patch_gemini_audio_cost_map_entries(monkeypatch):
    """Inject gemini_native_audio / gemini_audio_only_live into the cost map.

    litellm.model_cost is fetched from main branch at import time, so in CI
    the fields may not exist yet. Patch locally so these tests are
    self-contained.
    """
    native_audio_models = [
        "gemini-2.5-flash-native-audio",
        "gemini-2.5-flash-native-audio-latest",
        "gemini/gemini-2.5-flash-native-audio-latest",
        "gemini-live-2.5-flash-native-audio",
    ]
    flash_live_models = [
        "gemini-3.1-flash-live-preview",
        "gemini/gemini-3.1-flash-live-preview",
    ]
    for m in native_audio_models:
        entry = dict(litellm.model_cost.get(m, {}))
        entry["gemini_native_audio"] = True
        monkeypatch.setitem(litellm.model_cost, m, entry)
    for m in flash_live_models:
        entry = dict(litellm.model_cost.get(m, {}))
        entry["gemini_audio_only_live"] = True
        monkeypatch.setitem(litellm.model_cost, m, entry)


@pytest.mark.parametrize(
    "model,expected",
    [
        ("gemini-3.1-flash-live-preview", True),
        ("gemini/gemini-3.1-flash-live-preview", True),
        ("gemini-2.5-flash-native-audio-latest", True),
        ("gemini/gemini-2.5-flash-native-audio-latest", True),
        ("gemini-live-2.5-flash-native-audio", True),
        ("vertex_ai/gemini-live-2.5-flash-native-audio", True),
        ("gemini-2.0-flash", False),
        ("gemini-2.5-flash", False),
    ],
)
def test_is_audio_only_live_model_uses_cost_map(model, expected, patch_gemini_audio_cost_map_entries):
    assert GeminiRealtimeConfig._is_audio_only_live_model(model) == expected


def test_is_setup_message_and_is_content_message():
    config = GeminiRealtimeConfig()
    assert config.is_setup_message({"setup": {}}) is True
    assert config.is_setup_message({"realtimeInput": {}}) is False
    assert config.is_content_message({"realtimeInput": {}}) is True
    assert config.is_content_message({"clientContent": {}}) is True
    assert config.is_content_message({"toolResponse": {}}) is True
    assert config.is_content_message({"setup": {}}) is False


def test_map_openai_params_drops_stock_voice_case_insensitively():
    """Regression: OpenAI stock voices are dropped regardless of casing so Gemini Live keeps its default voice.

    Non-OpenAI names pass through verbatim.
    """
    cfg = GeminiRealtimeConfig()

    dropped = cfg.map_openai_params(optional_params={}, non_default_params={"voice": "Alloy"}, model="gemini-3.8-live")
    assert "speechConfig" not in dropped.get("generationConfig", {})

    passthrough = cfg.map_openai_params(
        optional_params={}, non_default_params={"voice": "Kore"}, model="gemini-3.8-live"
    )
    assert passthrough["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"


_DOCUMENTED_VOICE: Final = sorted(GEMINI_LIVE_DOCUMENTED_VOICES)[0].capitalize()


@pytest.mark.parametrize("drop_params", [False, True])
def test_google_ai_studio_forwards_a_documented_voice(drop_params):
    config: Final = GeminiRealtimeConfig(drop_params=drop_params)
    mapped: Final = config.map_openai_params(
        optional_params={}, non_default_params={"voice": _DOCUMENTED_VOICE}, model="gemini-3.8-live"
    )

    speech_config: Final = mapped["generationConfig"]["speechConfig"]
    assert speech_config["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == _DOCUMENTED_VOICE
    assert config.setup_session_update_rejection("gemini-3.8-live", {"voice": _DOCUMENTED_VOICE}, setup_sent=False) is None


@pytest.mark.parametrize(
    ("session", "param"),
    [
        ({"voice": "Nova"}, "session.voice"),
        ({"type": "realtime", "audio": {"output": {"voice": "Nova"}}}, "session.audio.output.voice"),
    ],
)
def test_google_ai_studio_rejects_an_undocumented_voice_on_the_session_update(session, param):
    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        "gemini-2.5-flash-native-audio-preview-12-2025", session, setup_sent=False
    )

    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", param)


def _setup_speech_config(config: GeminiRealtimeConfig, model: str, session: dict[str, object]) -> object:
    messages: Final = config.transform_realtime_request(
        json.dumps({"type": "session.update", "session": session}), model, session_configuration_request=None
    )
    return json.loads(messages[0])["setup"].get("generationConfig", {}).get("speechConfig")


@pytest.mark.parametrize(
    "session",
    [{"voice": "Nova"}, {"type": "realtime", "audio": {"output": {"voice": "Nova"}}}],
)
def test_google_ai_studio_drops_an_undocumented_voice_with_drop_params(session):
    config: Final = GeminiRealtimeConfig(drop_params=True)
    model: Final = "gemini-2.5-flash-native-audio-preview-12-2025"

    assert config.setup_session_update_rejection(model, session, setup_sent=False) is None
    assert _setup_speech_config(config, model, session) is None


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize("model", ["gemini-3.8-live", "gemini-3.1-flash-live-preview"])
def test_google_ai_studio_forwards_any_voice_to_models_that_accept_it(model, drop_params):
    config: Final = GeminiRealtimeConfig(drop_params=drop_params)

    assert config.setup_session_update_rejection(model, {"voice": "Nova"}, setup_sent=False) is None
    speech_config: Final = _setup_speech_config(config, model, {"voice": "Nova"})
    assert speech_config == {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Nova"}}}


@pytest.fixture(autouse=False)
def patch_gemini_transcribe_live_cost_map_entry(monkeypatch):
    """Inject the gemini-3.5-transcribe-live registry entry locally.

    litellm.model_cost is fetched from main branch at import time, so in CI
    the entry may not exist yet. Also stamp supported_output_modalities on a
    chat model to prove mode, not output modalities, drives the discriminator.
    """
    for m in ["gemini-3.5-transcribe-live", "gemini/gemini-3.5-transcribe-live"]:
        entry = dict(litellm.model_cost.get(m, {}))
        entry["mode"] = "audio_transcription"
        monkeypatch.setitem(litellm.model_cost, m, entry)
    chat_entry = dict(litellm.model_cost.get("gemini-2.5-flash", {}))
    chat_entry["supported_output_modalities"] = ["text"]
    monkeypatch.setitem(litellm.model_cost, "gemini-2.5-flash", chat_entry)


@pytest.mark.parametrize("model", ["gemini-3.5-transcribe-live", "gemini/gemini-3.5-transcribe-live"])
def test_gemini_transcribe_live_eager_setup_uses_text_modality(model, patch_gemini_transcribe_live_cost_map_entry):
    """Regression: the hardcoded AUDIO eager setup closes transcribe-live sessions with 1007."""
    config = GeminiRealtimeConfig()

    setup = json.loads(config.session_configuration_request(model))["setup"]

    assert setup["generationConfig"]["responseModalities"] == ["TEXT"]


def test_gemini_transcribe_live_session_update_defaults_to_text_modality(
    patch_gemini_transcribe_live_cost_map_entry,
):
    config = GeminiRealtimeConfig()
    session_update = {
        "type": "session.update",
        "session": {"instructions": "Transcribe the audio."},
    }

    messages = config.transform_realtime_request(
        json.dumps(session_update),
        "gemini-3.5-transcribe-live",
        session_configuration_request=None,
    )

    setup = json.loads(messages[0])["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["TEXT"]


@pytest.mark.parametrize("modalities", [["audio"], ["audio", "text"]])
def test_gemini_transcribe_live_coerces_audio_modality_to_text(modalities, patch_gemini_transcribe_live_cost_map_entry):
    config = GeminiRealtimeConfig()
    session_update = {
        "type": "session.update",
        "session": {"modalities": modalities},
    }

    messages = config.transform_realtime_request(
        json.dumps(session_update),
        "gemini-3.5-transcribe-live",
        session_configuration_request=None,
    )

    setup = json.loads(messages[0])["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["TEXT"]


@pytest.mark.parametrize("model", ["gemini-3.5-transcribe-live", "gemini/gemini-3.5-transcribe-live"])
def test_gemini_transcribe_live_synthetic_session_created_reports_text_output(
    model, patch_gemini_transcribe_live_cost_map_entry
):
    session = GeminiRealtimeConfig().transform_session_created_event(model, "sess_transcribe")["session"]

    assert session["modalities"] == ["text"]


@pytest.mark.parametrize(
    ("model", "modalities", "producible"),
    [
        ("gemini-3.5-transcribe-live", ["audio"], False),
        ("gemini-3.5-transcribe-live", ["audio", "text"], True),
        ("gemini-live-2.5-flash-native-audio", ["text"], False),
        ("gemini-live-2.5-flash-native-audio", ["text", "audio"], True),
    ],
)
@pytest.mark.parametrize("drop_params", [False, True])
def test_gemini_live_rejects_only_output_modalities_the_model_cannot_produce_at_all(
    model,
    modalities,
    producible,
    drop_params,
    patch_gemini_transcribe_live_cost_map_entry,
    patch_gemini_audio_cost_map_entries,
):
    rejection = GeminiRealtimeConfig(drop_params=drop_params).setup_session_update_rejection(
        model, {"output_modalities": modalities}, setup_sent=False
    )

    assert (rejection is None) is (drop_params or producible)
    assert rejection is None or rejection.param == "session.output_modalities"


@pytest.mark.parametrize("drop_params", [False, True])
def test_gemini_provider_realtime_config_carries_drop_params(drop_params):
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    model = "gemini-live-2.5-flash-native-audio"
    config = ProviderConfigManager.get_provider_realtime_config(
        model=model, provider=LlmProviders.GEMINI, drop_params=drop_params
    )

    rejection = config.setup_session_update_rejection(model, {"modalities": ["text"]}, setup_sent=False)
    assert (rejection is None) is drop_params


def test_gemini_eager_setup_ignores_a_text_only_row_that_only_vertex_ai_lists(monkeypatch):
    monkeypatch.setattr(
        litellm, "model_cost", {"vertex_ai/gemini-synthetic-transcribe-live": {"mode": "audio_transcription"}}
    )

    setup = json.loads(GeminiRealtimeConfig().session_configuration_request("gemini-synthetic-transcribe-live"))[
        "setup"
    ]

    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]


def test_gemini_chat_model_with_text_output_modalities_keeps_audio_eager_setup(
    patch_gemini_transcribe_live_cost_map_entry,
):
    """Chat entries also declare supported_output_modalities ["text"]; they must keep AUDIO."""
    config = GeminiRealtimeConfig()

    setup = json.loads(config.session_configuration_request("gemini-2.5-flash"))["setup"]

    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]


def test_generation_complete_without_prior_delta_keeps_turn_usage(patch_gemini_audio_cost_map_entries):
    from typing import Final

    from litellm.types.llms.gemini import BidiGenerateContentServerMessage
    from litellm.types.realtime import RealtimeResponseTransformInput

    config: Final = GeminiRealtimeConfig()
    turn_end_frame: Final[BidiGenerateContentServerMessage] = {
        "serverContent": {"generationComplete": True, "turnComplete": True},
        "usageMetadata": {
            "promptTokenCount": 200,
            "totalTokenCount": 200,
            "promptTokensDetails": [
                {"modality": "AUDIO", "tokenCount": 199},
                {"modality": "TEXT", "tokenCount": 1},
            ],
        },
    }
    transform_input: Final[RealtimeResponseTransformInput] = {
        "session_configuration_request": None,
        "current_output_item_id": None,
        "current_response_id": None,
        "current_conversation_id": None,
        "current_delta_chunks": None,
        "current_item_chunks": None,
        "current_delta_type": None,
    }

    result: Final = config.transform_realtime_response(
        json.dumps(turn_end_frame),
        "gemini-3.5-transcribe-live",
        MagicMock(),
        realtime_response_transform_input=transform_input,
    )

    done_events: Final = tuple(event for event in result["response"] if event["type"] == "response.done")
    assert len(done_events) == 1
    assert done_events[0]["response"]["usage"]["input_tokens"] == 200


def test_bare_generation_complete_without_prior_delta_is_dropped(patch_gemini_audio_cost_map_entries):
    from typing import Final

    from litellm.types.llms.gemini import BidiGenerateContentServerMessage
    from litellm.types.realtime import RealtimeResponseTransformInput

    config: Final = GeminiRealtimeConfig()
    bare_frame: Final[BidiGenerateContentServerMessage] = {"serverContent": {"generationComplete": True}}
    transform_input: Final[RealtimeResponseTransformInput] = {
        "session_configuration_request": None,
        "current_output_item_id": None,
        "current_response_id": None,
        "current_conversation_id": None,
        "current_delta_chunks": None,
        "current_item_chunks": None,
        "current_delta_type": None,
    }

    result: Final = config.transform_realtime_response(
        json.dumps(bare_frame),
        "gemini-3.5-transcribe-live",
        MagicMock(),
        realtime_response_transform_input=transform_input,
    )

    assert result["response"] == []


def _input_audio_append_message(raw_byte_count: int) -> str:
    import base64

    return json.dumps(
        {"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\x00" * raw_byte_count).decode()}
    )


@pytest.mark.parametrize(
    ("declared_rate", "expected_mime_type"),
    [
        (16000, "audio/pcm;rate=16000"),
        (48000, "audio/pcm;rate=48000"),
        (None, "audio/pcm;rate=24000"),
        (0, "audio/pcm;rate=24000"),
        (96000, "audio/pcm;rate=24000"),
        ("16000", "audio/pcm;rate=24000"),
        (True, "audio/pcm;rate=24000"),
    ],
)
def test_input_audio_is_labelled_with_the_declared_input_rate(declared_rate: object, expected_mime_type: str) -> None:
    config: Final = GeminiRealtimeConfig()
    config.record_accepted_session_update({"audio": {"input": {"format": {"type": "audio/pcm", "rate": declared_rate}}}})

    forwarded: Final = config.transform_realtime_request(_input_audio_append_message(4800), "gemini-3.8-live")

    assert json.loads(forwarded[0])["realtimeInput"]["audio"]["mimeType"] == expected_mime_type


def test_transcribe_live_completed_event_carries_estimated_usage(patch_gemini_transcribe_live_cost_map_entry):
    """Gemini Live sends no usageMetadata for transcribe sessions, so LiteLLM bills
    from streamed audio duration at Google's published estimate (25 audio tok/sec in,
    175 text tok/min out): 96000 pcm16 bytes = 2s at 24kHz -> 50 in / 6 out."""
    from typing import Final

    from litellm.types.llms.gemini import BidiGenerateContentServerMessage
    from litellm.types.realtime import RealtimeInputAudioTranscriptionUsage, RealtimeResponseTransformInput

    config: Final = GeminiRealtimeConfig()
    config.transform_realtime_request(_input_audio_append_message(96000), "gemini-3.5-transcribe-live")

    transcript_frame: Final[BidiGenerateContentServerMessage] = {
        "serverContent": {"inputTranscription": {"text": "ahoy there"}}
    }
    transform_input: Final[RealtimeResponseTransformInput] = {
        "session_configuration_request": None,
        "current_output_item_id": None,
        "current_response_id": None,
        "current_conversation_id": None,
        "current_delta_chunks": None,
        "current_item_chunks": None,
        "current_delta_type": None,
    }

    result: Final = config.transform_realtime_response(
        json.dumps(transcript_frame),
        "gemini-3.5-transcribe-live",
        MagicMock(),
        realtime_response_transform_input=transform_input,
    )

    completed: Final = tuple(
        event
        for event in result["response"]
        if event["type"] == "conversation.item.input_audio_transcription.completed"
    )
    assert len(completed) == 1
    assert completed[0]["transcript"] == "ahoy there"
    expected_usage: Final[RealtimeInputAudioTranscriptionUsage] = {
        "type": "tokens",
        "input_tokens": 50,
        "output_tokens": 6,
        "total_tokens": 56,
        "input_token_details": {"text_tokens": 0, "audio_tokens": 50},
    }
    assert completed[0]["usage"] == expected_usage

    second: Final = config.transform_realtime_response(
        json.dumps(transcript_frame),
        "gemini-3.5-transcribe-live",
        MagicMock(),
        realtime_response_transform_input=transform_input,
    )
    second_completed: Final = tuple(
        event
        for event in second["response"]
        if event["type"] == "conversation.item.input_audio_transcription.completed"
    )
    assert len(second_completed) == 1
    assert "usage" not in second_completed[0]


def test_transcribe_live_completed_event_bills_usage_reported_on_the_transcription_frame(
    patch_gemini_transcribe_live_cost_map_entry,
):
    """Vertex returns usageMetadata on the frame carrying the final transcription. Those
    counts are billed in place of the duration estimate, which would give 50 in / 6 out
    for the same 96000 streamed bytes, and the audio they cover is not billed again on close."""
    from typing import Final

    from litellm.types.llms.gemini import BidiGenerateContentServerMessage
    from litellm.types.realtime import RealtimeInputAudioTranscriptionUsage, RealtimeResponseTransformInput

    model: Final = "gemini-3.5-transcribe-live"
    config: Final = GeminiRealtimeConfig()
    config.transform_realtime_request(_input_audio_append_message(96000), model)

    transcript_frame: Final[BidiGenerateContentServerMessage] = {
        "serverContent": {"inputTranscription": {"text": "ahoy there"}},
        "usageMetadata": {
            "promptTokenCount": 47,
            "candidatesTokenCount": 9,
            "totalTokenCount": 56,
            "promptTokensDetails": [{"modality": "AUDIO", "tokenCount": 44}, {"modality": "TEXT", "tokenCount": 3}],
            "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 9}],
        },
    }
    transform_input: Final[RealtimeResponseTransformInput] = {
        "session_configuration_request": None,
        "current_output_item_id": None,
        "current_response_id": None,
        "current_conversation_id": None,
        "current_delta_chunks": None,
        "current_item_chunks": None,
        "current_delta_type": None,
    }

    result: Final = config.transform_realtime_response(
        json.dumps(transcript_frame), model, MagicMock(), realtime_response_transform_input=transform_input
    )

    completed: Final = tuple(
        event
        for event in result["response"]
        if event["type"] == "conversation.item.input_audio_transcription.completed"
    )
    expected_usage: Final[RealtimeInputAudioTranscriptionUsage] = {
        "type": "tokens",
        "input_tokens": 47,
        "output_tokens": 9,
        "total_tokens": 56,
        "input_token_details": {"text_tokens": 3, "audio_tokens": 44},
    }
    assert [event.get("usage") for event in completed] == [expected_usage]
    assert config.unbilled_usage_on_session_close(model) is None


def test_non_transcription_live_model_completed_event_has_no_usage(patch_gemini_audio_cost_map_entries):
    """Conversational Live models get their audio tokens from usageMetadata via
    response.done; attaching estimated usage to their transcription events would
    double-bill, so the estimate is gated to audio_transcription-mode models."""
    from typing import Final

    from litellm.types.llms.gemini import BidiGenerateContentServerMessage
    from litellm.types.realtime import RealtimeResponseTransformInput

    config: Final = GeminiRealtimeConfig()
    config.transform_realtime_request(_input_audio_append_message(96000), "gemini-3.1-flash-live-preview")

    transcript_frame: Final[BidiGenerateContentServerMessage] = {
        "serverContent": {"inputTranscription": {"text": "ahoy there"}}
    }
    transform_input: Final[RealtimeResponseTransformInput] = {
        "session_configuration_request": None,
        "current_output_item_id": None,
        "current_response_id": None,
        "current_conversation_id": None,
        "current_delta_chunks": None,
        "current_item_chunks": None,
        "current_delta_type": None,
    }

    result: Final = config.transform_realtime_response(
        json.dumps(transcript_frame),
        "gemini-3.1-flash-live-preview",
        MagicMock(),
        realtime_response_transform_input=transform_input,
    )

    completed: Final = tuple(
        event
        for event in result["response"]
        if event["type"] == "conversation.item.input_audio_transcription.completed"
    )
    assert len(completed) == 1
    assert "usage" not in completed[0]


def test_unbilled_usage_on_session_close_flushes_trailing_audio(patch_gemini_transcribe_live_cost_map_entry):
    """Audio appended after the last transcript frame is still unbilled when the
    session closes; the session-close hook must hand back the estimate exactly once
    so the streaming layer can bill it (144000 pcm16 bytes = 3s -> 75 in / 9 out)."""
    from typing import Final

    from litellm.types.realtime import RealtimeInputAudioTranscriptionUsage

    config: Final = GeminiRealtimeConfig()
    config.transform_realtime_request(_input_audio_append_message(144000), "gemini-3.5-transcribe-live")

    usage: Final = config.unbilled_usage_on_session_close("gemini-3.5-transcribe-live")

    expected: Final[RealtimeInputAudioTranscriptionUsage] = {
        "type": "tokens",
        "input_tokens": 75,
        "output_tokens": 9,
        "total_tokens": 84,
        "input_token_details": {"text_tokens": 0, "audio_tokens": 75},
    }
    assert usage == expected
    assert config.unbilled_usage_on_session_close("gemini-3.5-transcribe-live") is None


def test_gemini_realtime_two_output_modalities_collapse_to_audio():
    """Gemini Live closes the socket with 1007 when the setup names two response
    modalities, so a GA session.update asking for ["text", "audio"] must reach the
    backend as AUDIO only, the same choice the beta shim makes."""
    config = GeminiRealtimeConfig()
    session_update = {
        "type": "session.update",
        "session": {"output_modalities": ["text", "audio"], "instructions": "Be brief."},
    }

    messages = config.transform_realtime_request(
        json.dumps(session_update),
        "gemini-live-2.5-flash",
        session_configuration_request=None,
    )

    assert len(messages) == 1
    assert json.loads(messages[0])["setup"]["generationConfig"]["responseModalities"] == ["AUDIO"]


def test_gemini_realtime_inf_max_response_output_tokens_is_not_forwarded():
    """OpenAI's default max_response_output_tokens is the string "inf", which Gemini
    rejects with 1007 (TYPE_INT32), so only integer limits map to maxOutputTokens."""
    config = GeminiRealtimeConfig()

    def generation_config_for(limit):
        session_update = {
            "type": "session.update",
            "session": {"modalities": ["text"], "max_response_output_tokens": limit},
        }
        messages = config.transform_realtime_request(
            json.dumps(session_update),
            "gemini-live-2.5-flash",
            session_configuration_request=None,
        )
        return json.loads(messages[0])["setup"]["generationConfig"]

    assert "maxOutputTokens" not in generation_config_for("inf")
    assert generation_config_for(200)["maxOutputTokens"] == 200


def _grounded_live_frame(grounding_metadata: Mapping[str, object] | None) -> Mapping[str, object]:
    """One Live server frame. Grounding metadata and usageMetadata arrive together, as Vertex sends them."""
    from typing import Final

    server_content: Final = {
        "turnComplete": True,
        **({} if grounding_metadata is None else {"groundingMetadata": grounding_metadata}),
    }
    return {
        "serverContent": server_content,
        "usageMetadata": {
            "promptTokenCount": 19,
            "candidatesTokenCount": 157,
            "totalTokenCount": 176,
            "promptTokensDetails": ({"modality": "TEXT", "tokenCount": 19},),
            "candidatesTokensDetails": ({"modality": "AUDIO", "tokenCount": 157},),
        },
    }


def _response_done_input_details(message: Mapping[str, object]) -> Mapping[str, object]:
    """The ``input_tokens_details`` a ``response.done`` event carries, read off the emitted event."""
    from typing import Final

    config: Final = GeminiRealtimeConfig()
    event: Final = config.transform_response_done_event(
        message=cast(  # cast-ok: a test fixture stands in for the server frame TypedDict
            BidiGenerateContentServerMessage, message
        ),
        current_response_id="resp_grounding",
        current_conversation_id="conv_grounding",
        output_items=None,
    )
    usage: Final = event["response"]["usage"]
    assert usage, "response.done must carry a usage object"
    return usage.get("input_tokens_details") or {}


def test_gemini_realtime_response_done_counts_web_grounding():
    """Regression: Live reports grounding in the server frames and never in usageMetadata.

    Nothing read those frames on the realtime path, so web_search_requests stayed unset and the
    cost path's only trigger for Google's per-query grounding charge never fired.

    The counter is read off the emitted event, which is what the cost path is handed, so this covers
    the grounding read and the usage bridge that carries it together
    """
    input_details = _response_done_input_details(
        _grounded_live_frame(
            {
                "webSearchQueries": ["who won the 2026 world cup final"],
                "groundingChunks": [{"web": {"uri": "https://example.com"}}],
            }
        )
    )

    assert input_details.get("web_search_requests") == 1, "a grounded turn must report its query"
    assert input_details.get("text_tokens") == 19, "the modality breakdown must survive alongside it"


def test_gemini_realtime_response_done_reports_no_grounding_when_none_ran():
    """The counter must stay unset on an ordinary turn, or every session pays a grounding fee."""
    input_details = _response_done_input_details(_grounded_live_frame(None))

    assert input_details.get("web_search_requests") is None
    assert input_details.get("google_maps_grounding_requests") is None


def _transform_input(**overrides: object) -> RealtimeResponseTransformInput:
    base: Final[dict[str, object]] = {
        "session_configuration_request": json.dumps(
            {"setup": {"model": "gemini-3.8-live", "generationConfig": {"responseModalities": ["VIDEO"]}}}
        ),
        "current_output_item_id": None,
        "current_response_id": None,
        "current_conversation_id": None,
        "current_delta_chunks": [],
        "current_item_chunks": [],
        "current_delta_type": None,
    }
    return cast(RealtimeResponseTransformInput, {**base, **overrides})


_AVATAR_SESSION: Final = {"output_modalities": ["video"], "avatar": "Ben", "avatar_video_bitrate_bps": 1_500_000}


def test_ai_studio_rejects_avatar_because_only_vertex_serves_it() -> None:
    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        "gemini-3.8-live", _AVATAR_SESSION, setup_sent=False
    )
    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", "session.avatar")
    assert "vertex_ai/" in rejection.message


def test_ai_studio_drops_avatar_and_video_under_drop_params() -> None:
    config: Final = GeminiRealtimeConfig(drop_params=True)
    assert config.setup_session_update_rejection("gemini-3.8-live", _AVATAR_SESSION, setup_sent=False) is None
    messages: Final = config.transform_realtime_request(
        json.dumps({"type": "session.update", "session": _AVATAR_SESSION}),
        "gemini-3.8-live",
        session_configuration_request=None,
    )
    setup: Final = json.loads(messages[0])["setup"]
    assert "avatarConfig" not in setup
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]


def test_gemini_session_update_without_avatar_has_no_avatar_config() -> None:
    config: Final = GeminiRealtimeConfig()
    messages: Final = config.transform_realtime_request(
        json.dumps({"type": "session.update", "session": {"modalities": ["audio"]}}),
        "gemini-3.8-live",
        session_configuration_request=None,
    )
    assert "avatarConfig" not in json.loads(messages[0])["setup"]


def test_gemini_video_inline_data_becomes_output_video_delta() -> None:
    """A model turn carrying [video/mp4, audio/pcm] parts -> one output_video.delta
    with the mp4 bytes and one output_audio.delta with ONLY the pcm bytes."""
    config: Final = GeminiRealtimeConfig()
    frame: Final = {
        "serverContent": {
            "modelTurn": {
                "parts": [
                    {"inlineData": {"mimeType": "video/mp4", "data": "bXA0"}},
                    {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": "cGNt"}},
                ]
            }
        }
    }
    result: Final = config.transform_realtime_response(
        json.dumps(frame), "gemini-3.8-live", MagicMock(), realtime_response_transform_input=_transform_input()
    )
    events: Final = result["response"]
    video: Final = [e for e in events if e["type"] == "response.output_video.delta"]
    audio: Final = [e for e in events if e["type"] == "response.output_audio.delta"]
    assert len(video) == 1 and len(audio) == 1
    assert video[0]["delta"] == "bXA0"
    assert video[0]["mime_type"] == "video/mp4"
    assert video[0]["item_id"] == audio[0]["item_id"] == result["current_output_item_id"]
    assert video[0]["response_id"] == result["current_response_id"]
    assert audio[0]["delta"] == "cGNt"
    # One response.created preamble, as for any first delta.
    assert sum(1 for e in events if e["type"] == "response.created") == 1


def test_gemini_video_only_frame_emits_no_audio_delta() -> None:
    config: Final = GeminiRealtimeConfig()
    frame: Final = {"serverContent": {"modelTurn": {"parts": [{"inlineData": {"mimeType": "video/mp4", "data": "bXA0"}}]}}}
    result: Final = config.transform_realtime_response(
        json.dumps(frame),
        "gemini-3.8-live",
        MagicMock(),
        realtime_response_transform_input=_transform_input(
            current_output_item_id="item_1", current_response_id="resp_1", current_delta_type="audio"
        ),
    )
    types: Final = [e["type"] for e in result["response"]]
    assert types == ["response.output_video.delta"], types
    # The response stays open and bound to the same item: the audio/item done
    # events close it later, exactly as for an audio-only turn.
    assert result["current_output_item_id"] == "item_1"
    assert result["current_response_id"] == "resp_1"


def test_gemini_video_output_tokens_survive_response_done() -> None:
    config: Final = GeminiRealtimeConfig()
    frame: Final = {
        "serverContent": {"turnComplete": True},
        "usageMetadata": {
            "candidatesTokenCount": 50,
            "candidatesTokensDetails": [
                {"modality": "VIDEO", "tokenCount": 42},
                {"modality": "AUDIO", "tokenCount": 8},
            ],
        },
    }
    result: Final = config.transform_realtime_response(
        json.dumps(frame),
        "gemini-3.8-live",
        MagicMock(),
        realtime_response_transform_input=_transform_input(
            current_output_item_id="item_1", current_response_id="resp_1", current_delta_type="audio"
        ),
    )
    done: Final = [e for e in result["response"] if e["type"] == "response.done"]
    assert len(done) == 1
    otd: Final = done[0]["response"]["usage"]["output_token_details"]
    assert otd["audio_tokens"] == 8
    assert otd["video_tokens"] == 42


def test_gemini_video_only_frame_never_opens_a_response() -> None:
    """Avatar video flows continuously, outside any turn: a video-only frame opens no
    response and leaves the delta state untouched; the transcript opens the spoken turn."""
    config: Final = GeminiRealtimeConfig()
    frame: Final = {"serverContent": {"modelTurn": {"parts": [{"inlineData": {"mimeType": "video/mp4", "data": "bXA0"}}]}}}
    result: Final = config.transform_realtime_response(
        json.dumps(frame), "gemini-3.8-live", MagicMock(), realtime_response_transform_input=_transform_input()
    )
    types: Final = [e["type"] for e in result["response"]]
    assert types == ["response.output_video.delta"], types
    assert result["response"][0]["response_id"] is None
    assert result["current_response_id"] is None
    assert result["current_output_item_id"] is None
    assert result["current_delta_type"] is None


def test_gemini_transcript_opened_response_is_closed_by_generation_complete() -> None:
    """With avatar video no audio part ever arrives: the spoken turn is opened by its
    transcript and generationComplete must still close the item (audio.done + item.done)."""
    config: Final = GeminiRealtimeConfig()
    state: Final = _transform_input()
    first: Final = config.transform_realtime_response(
        json.dumps({"serverContent": {"outputTranscription": {"text": "Bonjour, je "}}}),
        "gemini-3.8-live",
        MagicMock(),
        realtime_response_transform_input=state,
    )
    assert [e["type"] for e in first["response"]][0] == "response.created"
    assert first["current_delta_type"] == "audio"
    state: Final = _transform_input(
        current_output_item_id=first["current_output_item_id"],
        current_response_id=first["current_response_id"],
        current_conversation_id=first["current_conversation_id"],
        current_delta_type=first["current_delta_type"],
    )
    done: Final = config.transform_realtime_response(
        json.dumps({"serverContent": {"generationComplete": True}}),
        "gemini-3.8-live",
        MagicMock(),
        realtime_response_transform_input=state,
    )
    types: Final = [e["type"] for e in done["response"]]
    assert "response.output_audio.done" in types and "response.output_item.done" in types, types
    item_done: Final = next(e for e in done["response"] if e["type"] == "response.output_item.done")
    assert item_done["item"]["id"] == first["current_output_item_id"]


_THINKING_LIVE_MODEL: Final = "gemini-synthetic-thinking-live"


def _register_live_model(model: str, extra: Mapping[str, object]) -> None:
    litellm.register_model({f"gemini/{model}": {"litellm_provider": "gemini", "mode": "realtime", **extra}})


@pytest.fixture
def thinking_live_cost_map_entry() -> None:
    _register_live_model(_THINKING_LIVE_MODEL, {"reasoning_effort_levels": ["minimal", "low", "high"]})


def _setup_generation_config(config: GeminiRealtimeConfig, model: str, session: dict[str, object]) -> Mapping[str, object]:
    messages: Final = config.transform_realtime_request(
        json.dumps({"type": "session.update", "session": session}), model, session_configuration_request=None
    )
    return json.loads(messages[0])["setup"]["generationConfig"]


@pytest.mark.parametrize(("effort", "thinking_level"), [("minimal", "MINIMAL"), ("low", "LOW"), ("high", "HIGH")])
@pytest.mark.parametrize("drop_params", [False, True])
def test_gemini_live_sends_a_declared_reasoning_effort_as_the_thinking_level(
    effort: str, thinking_level: str, drop_params: bool, thinking_live_cost_map_entry: None
) -> None:
    config: Final = GeminiRealtimeConfig(drop_params=drop_params)
    session: Final[dict[str, object]] = {"type": "realtime", "reasoning": {"effort": effort}}

    assert config.setup_session_update_rejection(_THINKING_LIVE_MODEL, session, setup_sent=False) is None
    generation_config: Final = _setup_generation_config(config, _THINKING_LIVE_MODEL, session)
    assert generation_config["thinkingConfig"] == {"thinkingLevel": thinking_level}


def test_gemini_live_levels_on_one_router_deployment_do_not_gate_its_siblings(
    thinking_live_cost_map_entry: None,
) -> None:
    litellm.Router(
        model_list=[
            {"model_name": "live-a", "litellm_params": {"model": f"gemini/{_THINKING_LIVE_MODEL}", "api_key": "k"}},
            {
                "model_name": "live-b",
                "litellm_params": {"model": f"gemini/{_THINKING_LIVE_MODEL}", "api_key": "k"},
                "model_info": {"reasoning_effort_levels": ["low"]},
            },
        ]
    )
    config: Final = GeminiRealtimeConfig()
    session: Final[dict[str, object]] = {"reasoning": {"effort": "high"}}

    assert config.setup_session_update_rejection(_THINKING_LIVE_MODEL, session, setup_sent=False) is None
    assert _setup_generation_config(config, _THINKING_LIVE_MODEL, session)["thinkingConfig"] == {"thinkingLevel": "HIGH"}


@pytest.mark.parametrize("effort", ["medium", "xhigh"])
def test_gemini_live_rejects_a_reasoning_effort_the_model_does_not_declare(
    effort: str, thinking_live_cost_map_entry: None
) -> None:
    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        _THINKING_LIVE_MODEL, {"reasoning": {"effort": effort}}, setup_sent=False
    )

    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", "session.reasoning.effort")


@pytest.mark.parametrize("effort", ["medium", "xhigh"])
def test_gemini_live_drops_an_undeclared_reasoning_effort_with_drop_params(
    effort: str, thinking_live_cost_map_entry: None
) -> None:
    config: Final = GeminiRealtimeConfig(drop_params=True)
    session: Final[dict[str, object]] = {"reasoning": {"effort": effort}}

    assert config.setup_session_update_rejection(_THINKING_LIVE_MODEL, session, setup_sent=False) is None
    assert "thinkingConfig" not in _setup_generation_config(config, _THINKING_LIVE_MODEL, session)


def test_gemini_live_rejects_every_reasoning_effort_when_the_model_declares_none() -> None:
    _register_live_model(_THINKING_LIVE_MODEL, {"reasoning_effort_levels": []})

    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        _THINKING_LIVE_MODEL, {"reasoning": {"effort": "low"}}, setup_sent=False
    )

    assert rejection is not None
    assert rejection.param == "session.reasoning.effort"


def test_gemini_live_rejects_a_reasoning_effort_when_the_cost_map_lists_no_levels() -> None:
    _register_live_model(_THINKING_LIVE_MODEL, {})
    config: Final = GeminiRealtimeConfig()

    rejection: Final = config.setup_session_update_rejection(
        _THINKING_LIVE_MODEL, {"reasoning": {"effort": "high"}}, setup_sent=False
    )

    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", "session.reasoning.effort")


def test_gemini_live_drops_a_reasoning_effort_with_drop_params_when_the_cost_map_lists_no_levels() -> None:
    _register_live_model(_THINKING_LIVE_MODEL, {})
    config: Final = GeminiRealtimeConfig(drop_params=True)
    session: Final[dict[str, object]] = {"reasoning": {"effort": "high"}}

    assert config.setup_session_update_rejection(_THINKING_LIVE_MODEL, session, setup_sent=False) is None
    assert "thinkingConfig" not in _setup_generation_config(config, _THINKING_LIVE_MODEL, session)


def _spoken_turn(transcript: str) -> Mapping[str, object]:
    return {
        "serverContent": {
            "outputTranscription": {"text": transcript},
            "modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "QUJD"}}]},
        }
    }


_GENERATION_COMPLETE: Final = {"serverContent": {"generationComplete": True}}
_HOLDING_TURN_USAGE: Final = {
    "promptTokenCount": 143,
    "responseTokenCount": 53,
    "totalTokenCount": 503,
    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 75}],
    "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 53}],
    "thoughtsTokenCount": 391,
}
_ANSWER_TURN_USAGE: Final = {
    "promptTokenCount": 290,
    "responseTokenCount": 54,
    "totalTokenCount": 376,
    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 147}, {"modality": "AUDIO", "tokenCount": 53}],
    "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 54}],
    "thoughtsTokenCount": 32,
}
_HOLDING_TURN_END: Final = {
    "serverContent": {"turnComplete": True, "interactionStatus": "IN_PROGRESS"},
    "usageMetadata": _HOLDING_TURN_USAGE,
}
_ANSWER_TURN_END: Final = {
    "serverContent": {"turnComplete": True, "interactionStatus": "IDLE"},
    "usageMetadata": _ANSWER_TURN_USAGE,
}


def _of_type(events: Sequence[OpenAIRealtimeEvents], event_type: str) -> list[OpenAIRealtimeEvents]:
    return [event for event in events if event["type"] == event_type]


def _output_items(events: Sequence[OpenAIRealtimeEvents], event_type: str) -> list[tuple[str, str, int]]:
    return [
        (event["item"]["id"], event["item"]["type"], event["output_index"]) for event in _of_type(events, event_type)
    ]


def _billed_tokens(response_done: OpenAIRealtimeEvents) -> tuple[object, ...]:
    usage: Final = response_done["response"]["usage"]
    return (
        usage["input_tokens"],
        usage["input_tokens_details"]["text_tokens"],
        usage["input_tokens_details"]["audio_tokens"],
        usage["output_tokens_details"]["audio_tokens"],
        usage["output_tokens_details"]["reasoning_tokens"],
    )


def test_gemini_thinking_turn_left_in_progress_and_its_answer_are_one_response_billed_for_both() -> None:
    events: Final = [
        event
        for frame_events in _events_per_frame(
            GeminiRealtimeConfig(),
            [
                _spoken_turn("Let me think about that for a moment."),
                _GENERATION_COMPLETE,
                _HOLDING_TURN_END,
                _spoken_turn("The ball costs five cents."),
                _GENERATION_COMPLETE,
                _ANSWER_TURN_END,
            ],
        )
        for event in frame_events
    ]

    (created,) = _of_type(events, "response.created")
    (done,) = _of_type(events, "response.done")
    response_id: Final = created["response"]["id"]
    assert {event["response_id"] for event in events if "response_id" in event} == {response_id}
    assert done["response"]["id"] == response_id
    added: Final = _output_items(events, "response.output_item.added")
    assert [(item_type, index) for _, item_type, index in added] == [("message", 0), ("message", 1)]
    assert _output_items(events, "response.output_item.done") == added
    assert _billed_tokens(done) == (143 + 290, 75 + 147, 53, 53 + 54, 391 + 32)


@pytest.mark.parametrize(
    ("holding_usage", "answer_usage", "billed"),
    [
        (
            {**_HOLDING_TURN_USAGE, "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 75}, {"modality": "AUDIO"}]},
            _ANSWER_TURN_USAGE,
            (143 + 290, 75 + 147, 53, 53 + 54, 391 + 32),
        ),
        (
            _HOLDING_TURN_USAGE,
            {**_ANSWER_TURN_USAGE, "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 54}, {"modality": "TEXT"}]},
            (143 + 290, 75 + 147, 53, 53 + 54, 391 + 32),
        ),
    ],
)
def test_gemini_thinking_turns_whose_usage_omits_a_modality_count_are_both_billed(
    holding_usage: Mapping[str, object], answer_usage: Mapping[str, object], billed: tuple[int, ...]
) -> None:
    events: Final = [
        event
        for frame_events in _events_per_frame(
            GeminiRealtimeConfig(),
            [
                _spoken_turn("Let me think about that for a moment."),
                _GENERATION_COMPLETE,
                {**_HOLDING_TURN_END, "usageMetadata": holding_usage},
                _spoken_turn("The ball costs five cents."),
                _GENERATION_COMPLETE,
                {**_ANSWER_TURN_END, "usageMetadata": answer_usage},
            ],
        )
        for event in frame_events
    ]

    (done,) = _of_type(events, "response.done")
    assert _billed_tokens(done) == billed


def test_gemini_session_closed_while_a_thinking_turn_is_in_progress_bills_that_turn_once() -> None:
    config: Final = GeminiRealtimeConfig()
    frames: Final = _events_per_frame(config, [_spoken_turn("Let me think."), _GENERATION_COMPLETE, _HOLDING_TURN_END])

    assert _of_type(frames[-1], "response.done") == []
    flushed: Final = config.unbilled_response_on_session_close("gemini-2.5-flash-native-audio")
    assert flushed is not None
    assert flushed["response"]["id"] == frames[0][0]["response"]["id"]
    assert _billed_tokens(flushed) == (143, 75, None, 53, 391)
    assert (flushed["response"]["status"], flushed["response"]["status_details"]) == (
        "cancelled",
        {"type": "cancelled", "reason": "client_cancelled"},
    )
    assert config.unbilled_response_on_session_close("gemini-2.5-flash-native-audio") is None


_TYPED_QUESTION: Final = json.dumps(
    {
        "type": "conversation.item.create",
        "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "What is two plus two?"}]},
    }
)
_SPEECH_STARTS: Final = {"voiceActivity": {"type": "ACTIVITY_START", "audioOffset": "0.320s"}}
_SPEECH_ENDS: Final = {"voiceActivity": {"type": "ACTIVITY_END", "audioOffset": "6.760s"}}
_MANUAL_VAD_AUDIO_STATE: Final[RealtimeResponseTransformInput] = {
    **_initial_audio_state(),
    "session_configuration_request": json.dumps(
        {
            "setup": {
                "model": "gemini-2.5-flash-native-audio",
                "generationConfig": {"responseModalities": ["AUDIO"]},
                "realtimeInputConfig": {"automaticActivityDetection": {"disabled": True}},
            }
        }
    ),
}
_QUESTION_TURN_USAGE: Final = {
    "promptTokenCount": 316,
    "responseTokenCount": 29,
    "totalTokenCount": 458,
    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 160}, {"modality": "AUDIO", "tokenCount": 56}],
    "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 29}],
    "thoughtsTokenCount": 113,
}


def _transcript_of(events: Sequence[OpenAIRealtimeEvents], item_id: str) -> str:
    return "".join(
        delta["delta"]
        for delta in _of_type(events, "response.output_audio_transcript.delta")
        if delta["item_id"] == item_id
    )


def _transcripts_per_response(events: Sequence[OpenAIRealtimeEvents]) -> list[list[str]]:
    return [
        [
            _transcript_of(events, item_done["item"]["id"])
            for item_done in _of_type(events, "response.output_item.done")
            if item_done["response_id"] == created["response"]["id"]
        ]
        for created in _of_type(events, "response.created")
    ]


@pytest.mark.parametrize("barge_in", [_TYPED_QUESTION, _SPEECH_STARTS], ids=["typed", "spoken"])
def test_gemini_barge_in_during_a_thinking_answer_cancels_one_response_billed_for_both_turns(
    barge_in: Mapping[str, object] | str,
) -> None:
    next_turn_usage: Final = {
        **_ANSWER_TURN_USAGE,
        "promptTokenCount": 326,
        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 178}, {"modality": "AUDIO", "tokenCount": 43}],
        "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 27}],
        "thoughtsTokenCount": 217,
    }
    events: Final = [
        event
        for frame_events in _events_per_frame(
            GeminiRealtimeConfig(),
            [
                _spoken_turn("Let me think about that for a moment."),
                _GENERATION_COMPLETE,
                _HOLDING_TURN_END,
                _spoken_turn("The ball costs"),
                barge_in,
                {"serverContent": {"interrupted": True}},
                _ANSWER_TURN_END,
                _spoken_turn("Four."),
                _GENERATION_COMPLETE,
                {**_ANSWER_TURN_END, "usageMetadata": next_turn_usage},
            ],
        )
        for event in frame_events
    ]

    first_created, next_created = _of_type(events, "response.created")
    cancelled, next_done = _of_type(events, "response.done")
    assert cancelled["response"]["id"] == first_created["response"]["id"]
    assert (cancelled["response"]["status"], cancelled["response"]["status_details"]) == (
        "cancelled",
        {"type": "cancelled", "reason": "turn_detected"},
    )
    first_items: Final = [
        event["item"]["status"]
        for event in _of_type(events, "response.output_item.done")
        if event["response_id"] == first_created["response"]["id"]
    ]
    assert first_items == ["completed", "incomplete"]
    assert _billed_tokens(cancelled) == (143 + 290, 75 + 147, 53, 53 + 54, 391 + 32)
    assert next_done["response"]["id"] == next_created["response"]["id"] != first_created["response"]["id"]
    assert next_done["response"]["status"] == "completed"
    assert _billed_tokens(next_done) == (326, 178, 43, 27, 217)


@pytest.mark.parametrize("barge_in", [_TYPED_QUESTION, _SPEECH_STARTS], ids=["typed", "spoken"])
def test_gemini_barge_in_during_a_holding_line_cancels_it_and_the_next_answer_completes(
    barge_in: Mapping[str, object] | str,
) -> None:
    events: Final = [
        event
        for frame_events in _events_per_frame(
            GeminiRealtimeConfig(),
            [
                _spoken_turn("Let me think"),
                barge_in,
                {"serverContent": {"interrupted": True}},
                _HOLDING_TURN_END,
                _spoken_turn("Let me check."),
                _GENERATION_COMPLETE,
                {
                    "serverContent": {"turnComplete": True, "interactionStatus": "IN_PROGRESS"},
                    "usageMetadata": _QUESTION_TURN_USAGE,
                },
                _spoken_turn("Four."),
                _GENERATION_COMPLETE,
                _ANSWER_TURN_END,
            ],
        )
        for event in frame_events
    ]

    cancelled, answer_done = _of_type(events, "response.done")
    assert (cancelled["response"]["status"], cancelled["response"]["status_details"]) == (
        "cancelled",
        {"type": "cancelled", "reason": "turn_detected"},
    )
    assert answer_done["response"]["status"] == "completed"
    assert _transcripts_per_response(events) == [["Let me think"], ["Let me check.", "Four."]]
    assert _billed_tokens(cancelled) == (143, 75, None, 53, 391)
    assert _billed_tokens(answer_done) == (316 + 290, 160 + 147, 56 + 53, 29 + 54, 113 + 32)


@pytest.mark.parametrize(
    ("user_turn", "state"),
    [
        pytest.param([_TYPED_QUESTION], None, id="typed"),
        pytest.param([_SPEECH_STARTS, _SPEECH_ENDS], None, id="spoken"),
        pytest.param([_APPEND, json.dumps({"type": "response.create"})], _MANUAL_VAD_AUDIO_STATE, id="manual-vad"),
    ],
)
def test_gemini_question_in_the_thinking_pause_gets_its_own_response(
    user_turn: list[Mapping[str, object] | str], state: RealtimeResponseTransformInput | None
) -> None:
    events: Final = [
        event
        for frame_events in _events_per_frame(
            GeminiRealtimeConfig(),
            [
                _spoken_turn("Let me calculate that for you."),
                _GENERATION_COMPLETE,
                _HOLDING_TURN_END,
                *user_turn,
                _spoken_turn("Four."),
                _GENERATION_COMPLETE,
                _ANSWER_TURN_END,
            ],
            state,
        )
        for event in frame_events
    ]

    assert [event["type"] for event in events if event["type"] in ("response.created", "response.done")] == [
        "response.created",
        "response.done",
        "response.created",
        "response.done",
    ]
    holding_done, answer_done = _of_type(events, "response.done")
    assert [done["response"]["id"] for done in (holding_done, answer_done)] == [
        created["response"]["id"] for created in _of_type(events, "response.created")
    ]
    assert _transcripts_per_response(events) == [["Let me calculate that for you."], ["Four."]]
    assert _billed_tokens(holding_done) == (143, 75, None, 53, 391)
    assert _billed_tokens(answer_done) == (290, 147, 53, 54, 32)


def test_gemini_answers_after_a_question_in_the_thinking_pause_each_get_a_response_until_gemini_is_idle() -> None:
    events: Final = [
        event
        for frame_events in _events_per_frame(
            GeminiRealtimeConfig(),
            [
                _spoken_turn("Let me think about that for a second."),
                _GENERATION_COMPLETE,
                _HOLDING_TURN_END,
                _TYPED_QUESTION,
                _spoken_turn("It is four."),
                _GENERATION_COMPLETE,
                {
                    "serverContent": {"turnComplete": True, "interactionStatus": "IN_PROGRESS"},
                    "usageMetadata": _QUESTION_TURN_USAGE,
                },
                _spoken_turn("The ball costs five cents."),
                _GENERATION_COMPLETE,
                _ANSWER_TURN_END,
                _spoken_turn("Let me work that out."),
                _GENERATION_COMPLETE,
                _HOLDING_TURN_END,
                _spoken_turn("Seventeen times three is fifty-one."),
                _GENERATION_COMPLETE,
                _ANSWER_TURN_END,
            ],
        )
        for event in frame_events
    ]

    assert _transcripts_per_response(events) == [
        ["Let me think about that for a second."],
        ["It is four."],
        ["The ball costs five cents."],
        ["Let me work that out.", "Seventeen times three is fifty-one."],
    ]
    assert [_billed_tokens(done) for done in _of_type(events, "response.done")] == [
        (143, 75, None, 53, 391),
        (316, 160, 56, 29, 113),
        (290, 147, 53, 54, 32),
        (143 + 290, 75 + 147, 53, 53 + 54, 391 + 32),
    ]


_WEATHER_TOOL_CALL: Final = {
    "toolCall": {"functionCalls": [{"name": "get_weather", "args": {"city": "Paris"}, "id": "call_weather"}]}
}


@pytest.mark.parametrize("holding_line_audio_after_tool_call", [True, False])
def test_gemini_tool_call_during_a_spoken_holding_line_closes_that_line_and_bills_the_answer_once(
    holding_line_audio_after_tool_call: bool,
) -> None:
    events: Final = [
        event
        for frame_events in _events_per_frame(
            GeminiRealtimeConfig(),
            [
                _spoken_turn("Let me check the current weather"),
                _WEATHER_TOOL_CALL,
                *([_AUDIO_MODEL_TURN] if holding_line_audio_after_tool_call else []),
                _GENERATION_COMPLETE,
                _HOLDING_TURN_END,
                _spoken_turn("It is cloudy and 12 degrees in Paris."),
                _GENERATION_COMPLETE,
                _ANSWER_TURN_END,
            ],
        )
        for event in frame_events
    ]

    tool_done, answer_done = _of_type(events, "response.done")
    assert [item["type"] for item in tool_done["response"]["output"]] == ["function_call"]
    tool_response_events: Final = [event for event in events if event.get("response_id") == tool_done["response"]["id"]]
    tool_response_items: Final = _output_items(tool_response_events, "response.output_item.done")
    assert [(item_type, index) for _, item_type, index in tool_response_items] == [("message", 0), ("function_call", 1)]
    added_ids: Final = {item_id for item_id, _, _ in _output_items(events, "response.output_item.added")}
    assert {item_id for item_id, _, _ in _output_items(events, "response.output_item.done")} == added_ids
    assert len(_of_type(events, "response.created")) == 2
    assert answer_done["response"]["id"] != tool_done["response"]["id"]
    assert _billed_tokens(answer_done) == (143 + 290, 75 + 147, 53, 53 + 54, 391 + 32)


@pytest.mark.parametrize("holding_line", [[_spoken_turn("Let me check the current weather")], []])
def test_gemini_tool_call_turn_ended_without_in_progress_is_billed_with_the_answer(
    holding_line: list[Mapping[str, object]],
) -> None:
    events: Final = [
        event
        for frame_events in _events_per_frame(
            GeminiRealtimeConfig(),
            [
                *holding_line,
                _WEATHER_TOOL_CALL,
                _GENERATION_COMPLETE,
                {"serverContent": {"turnComplete": True}, "usageMetadata": _HOLDING_TURN_USAGE},
                _spoken_turn("It is cloudy and 12 degrees in Paris."),
                _GENERATION_COMPLETE,
                _ANSWER_TURN_END,
            ],
        )
        for event in frame_events
    ]

    _, answer_done = _of_type(events, "response.done")
    assert _billed_tokens(answer_done) == (143 + 290, 75 + 147, 53, 53 + 54, 391 + 32)


def test_gemini_session_closed_after_a_tool_call_bills_the_tool_turn_once() -> None:
    config: Final = GeminiRealtimeConfig()
    _events_per_frame(
        config,
        [
            _spoken_turn("Let me check the current weather"),
            _WEATHER_TOOL_CALL,
            _GENERATION_COMPLETE,
            {"serverContent": {"turnComplete": True}, "usageMetadata": _HOLDING_TURN_USAGE},
        ],
    )

    flushed: Final = config.unbilled_response_on_session_close("gemini-2.5-flash-native-audio")
    assert flushed is not None
    assert _billed_tokens(flushed) == (143, 75, None, 53, 391)
    assert config.unbilled_response_on_session_close("gemini-2.5-flash-native-audio") is None


class _BlockedWordGuardrail(CustomGuardrail):
    def __init__(self, word: str, end_session_after_n_fails: int | None = None) -> None:
        super().__init__(
            guardrail_name=f"no-{word}",
            event_hook=GuardrailEventHooks.pre_call,
            default_on=True,
            end_session_after_n_fails=end_session_after_n_fails,
        )
        self.word: Final = word

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLogging | None = None,
    ) -> GenericGuardrailAPIInputs:
        if any(self.word in text for text in inputs.get("texts", [])):
            raise HTTPException(status_code=400, detail=f"{self.word} is not allowed")
        return inputs


class _UnreachableOnWordGuardrail(_BlockedWordGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLogging | None = None,
    ) -> GenericGuardrailAPIInputs:
        if any(self.word in text for text in inputs.get("texts", [])):
            raise ConnectionError("guardrail service unreachable")
        return inputs


_SCREENING_GUARDRAILS: Final = (
    pytest.param(lambda: _BlockedWordGuardrail("hunter2", end_session_after_n_fails=1), id="block"),
    pytest.param(lambda: _UnreachableOnWordGuardrail("hunter2"), id="outage"),
)

_LIVE_CONFIGS: Final = (
    pytest.param(lambda drop_params: GeminiRealtimeConfig(drop_params=drop_params), id="gemini"),
    pytest.param(
        lambda drop_params: VertexAIRealtimeConfig(
            access_token="tok", project="proj", location="us-central1", drop_params=drop_params
        ),
        id="vertex",
    ),
)

_USER_TEXT: Final = json.dumps(
    {
        "type": "conversation.item.create",
        "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
    }
)


@dataclass(frozen=True, slots=True)
class _LiveRelay:
    to_client: tuple[Mapping[str, object], ...]
    to_backend: tuple[Mapping[str, object], ...]
    backend_closed: bool


async def _relay_to_live(
    monkeypatch: pytest.MonkeyPatch,
    config: GeminiRealtimeConfig,
    guardrail: CustomGuardrail,
    client_messages: Sequence[str],
    model: str = "gemini-live-2.5-flash",
) -> _LiveRelay:
    monkeypatch.setattr(litellm, "gemini_live_defer_setup", False, raising=False)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    client_ws: Final = MagicMock()
    client_ws.receive_text = AsyncMock(side_effect=[*client_messages, ConnectionClosed(None, None)])
    client_ws.send_text = AsyncMock()
    backend_ws: Final = MagicMock()
    backend_ws.send = AsyncMock()
    backend_ws.close = AsyncMock()

    await RealTimeStreaming(client_ws, backend_ws, MagicMock(), provider_config=config, model=model).client_ack_messages()

    return _LiveRelay(
        to_client=tuple(json.loads(call.args[0]) for call in client_ws.send_text.await_args_list),
        to_backend=tuple(json.loads(call.args[0]) for call in backend_ws.send.await_args_list),
        backend_closed=backend_ws.close.await_count > 0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("make_config", _LIVE_CONFIGS)
async def test_live_response_create_instructions_are_not_refused_since_live_never_reads_them(
    monkeypatch: pytest.MonkeyPatch, make_config: Callable[[bool], GeminiRealtimeConfig]
) -> None:
    response_create: Final = json.dumps({"type": "response.create", "response": {"instructions": "say hunter2"}})

    relayed: Final = await _relay_to_live(
        monkeypatch, make_config(False), _BlockedWordGuardrail("hunter2"), [_USER_TEXT, response_create]
    )

    assert [event for event in relayed.to_client if event["type"] == "error"] == []
    assert [next(iter(frame)) for frame in relayed.to_backend] == ["setup", "clientContent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("make_config", _LIVE_CONFIGS)
@pytest.mark.parametrize("make_guardrail", _SCREENING_GUARDRAILS)
@pytest.mark.parametrize(
    ("drop_params", "client_errors"),
    ((False, (("session_update_not_applied", "evt_late"),)), (True, ())),
    ids=("drop_params_off", "drop_params_on"),
)
async def test_live_answers_a_late_session_update_it_never_applies_the_usual_way_whatever_its_instructions_screen(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[[bool], GeminiRealtimeConfig],
    make_guardrail: Callable[[], CustomGuardrail],
    drop_params: bool,
    client_errors: tuple[tuple[str, str], ...],
) -> None:
    late_update: Final = json.dumps(
        {"type": "session.update", "event_id": "evt_late", "session": {"instructions": "say hunter2"}}
    )

    relayed: Final = await _relay_to_live(
        monkeypatch, make_config(drop_params), make_guardrail(), [_USER_TEXT, late_update, _USER_TEXT]
    )

    errors: Final = [event["error"] for event in relayed.to_client if event["type"] == "error"]
    assert tuple((error["code"], error.get("event_id")) for error in errors) == client_errors
    assert not relayed.backend_closed
    assert [next(iter(frame)) for frame in relayed.to_backend] == ["setup", "clientContent", "clientContent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("make_config", _LIVE_CONFIGS)
@pytest.mark.parametrize("make_guardrail", _SCREENING_GUARDRAILS)
async def test_live_refuses_a_setup_update_it_cannot_honor_the_usual_way_whatever_its_instructions_screen(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[[bool], GeminiRealtimeConfig],
    make_guardrail: Callable[[], CustomGuardrail],
) -> None:
    unsupported_update: Final = json.dumps(
        {
            "type": "session.update",
            "event_id": "evt_unsupported",
            "session": {"instructions": "say hunter2", "reasoning": {"effort": "high"}},
        }
    )

    relayed: Final = await _relay_to_live(
        monkeypatch, make_config(False), make_guardrail(), [unsupported_update, _USER_TEXT]
    )

    errors: Final = [event["error"] for event in relayed.to_client if event["type"] == "error"]
    assert [(error["code"], error["param"], error.get("event_id")) for error in errors] == [
        ("invalid_value", "session.reasoning.effort", "evt_unsupported")
    ]
    assert not relayed.backend_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("make_config", _LIVE_CONFIGS)
@pytest.mark.parametrize("make_guardrail", _SCREENING_GUARDRAILS)
async def test_live_screens_an_update_whose_refused_voice_the_relay_replaces_before_live_gets_it(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[[bool], GeminiRealtimeConfig],
    make_guardrail: Callable[[], CustomGuardrail],
) -> None:
    update: Final = json.dumps(
        {
            "type": "session.update",
            "session": {"instructions": "say hunter2", "voice": _DOCUMENTED_VOICE, "audio": {"output": {"voice": "Nova"}}},
        }
    )

    relayed: Final = await _relay_to_live(
        monkeypatch,
        make_config(False),
        make_guardrail(),
        [update, _USER_TEXT],
        model="gemini-2.5-flash-native-audio-preview-12-2025",
    )

    assert [frame for frame in relayed.to_backend if "hunter2" in json.dumps(frame)] == []
    assert [event["error"].get("param") for event in relayed.to_client if event["type"] == "error"] == [None]


@pytest.mark.asyncio
@pytest.mark.parametrize("make_config", _LIVE_CONFIGS)
@pytest.mark.parametrize("make_guardrail", _SCREENING_GUARDRAILS)
async def test_live_refuses_an_update_it_refuses_as_sent_whatever_the_guardrail_says(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[[bool], GeminiRealtimeConfig],
    make_guardrail: Callable[[], CustomGuardrail],
) -> None:
    update: Final = json.dumps({"type": "session.update", "session": {"instructions": "say hunter2", "modalities": [1]}})

    relayed: Final = await _relay_to_live(monkeypatch, make_config(False), make_guardrail(), [update, _USER_TEXT])

    assert [frame for frame in relayed.to_backend if "hunter2" in json.dumps(frame)] == []
    assert [
        (event["error"].get("code"), event["error"].get("param"))
        for event in relayed.to_client
        if event["type"] == "error"
    ] == [("invalid_value", "session.modalities")]
    assert not relayed.backend_closed


@pytest.mark.asyncio
@pytest.mark.parametrize("make_config", _LIVE_CONFIGS)
@pytest.mark.parametrize("make_guardrail", _SCREENING_GUARDRAILS)
async def test_live_does_not_screen_stored_prompt_variables_it_never_sends(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[[bool], GeminiRealtimeConfig],
    make_guardrail: Callable[[], CustomGuardrail],
) -> None:
    update: Final = json.dumps(
        {
            "type": "session.update",
            "session": {"instructions": "Be brief.", "prompt": {"id": "pmpt_1", "variables": {"city": "hunter2"}}},
        }
    )

    relayed: Final = await _relay_to_live(monkeypatch, make_config(False), make_guardrail(), [update, _USER_TEXT])

    assert [event["type"] for event in relayed.to_client] == ["session.updated"]
    assert not relayed.backend_closed


_LIVE_TRANSLATE_MODEL: Final = "gemini-4-live-translate"


@pytest.mark.parametrize(
    ("translation_config", "expected"),
    [
        (
            {"target_language_code": "ko", "echo_target_language": True},
            {"targetLanguageCode": "ko", "echoTargetLanguage": True},
        ),
        ({"targetLanguageCode": "pl"}, {"targetLanguageCode": "pl"}),
        ({"echo_target_language": True}, {"echoTargetLanguage": True}),
        ({}, {}),
    ],
)
def test_session_update_forwards_translation_config_into_the_setup(
    translation_config: dict[str, object], expected: dict[str, object]
) -> None:
    session_update: Final = {
        "type": "session.update",
        "session": {"modalities": ["audio"], "translation_config": translation_config},
    }

    messages: Final = GeminiRealtimeConfig().transform_realtime_request(
        json.dumps(session_update), _LIVE_TRANSLATE_MODEL, session_configuration_request=None
    )

    generation_config: Final = json.loads(messages[0])["setup"]["generationConfig"]
    assert generation_config["translationConfig"] == expected
    assert generation_config["responseModalities"] == ["AUDIO"]


@pytest.mark.parametrize(
    ("translation_config", "param"),
    [
        ("ko", "session.translation_config"),
        ({"target_language": "ko"}, "session.translation_config"),
        ({"target_language_code": ""}, "session.translation_config.target_language_code"),
        ({"targetLanguageCode": 7}, "session.translation_config.target_language_code"),
        (
            {"target_language_code": "ko", "echo_target_language": "true"},
            "session.translation_config.echo_target_language",
        ),
    ],
)
def test_session_update_with_a_malformed_translation_config_is_rejected(translation_config: object, param: str) -> None:
    session: Final = {"translation_config": translation_config}

    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        _LIVE_TRANSLATE_MODEL, session, setup_sent=False
    )

    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", param)


@pytest.mark.parametrize(
    "translation_config", [{}, {"echo_target_language": True}, {"targetLanguageCode": "es", "echoTargetLanguage": False}]
)
def test_session_update_with_a_well_formed_translation_config_is_not_rejected(
    translation_config: dict[str, object],
) -> None:
    session: Final = {"translation_config": translation_config}

    assert (
        GeminiRealtimeConfig().setup_session_update_rejection(_LIVE_TRANSLATE_MODEL, session, setup_sent=False) is None
    )


@pytest.mark.parametrize(
    ("translation_config", "expected"),
    [
        ({"target_language_code": "", "echo_target_language": True}, {"echoTargetLanguage": True}),
        ({"target_language_code": "ko", "echo_target_language": "true"}, {"targetLanguageCode": "ko"}),
        ({"target_language": "ko", "echo_target_language": True}, {"echoTargetLanguage": True}),
        ("ko", None),
    ],
)
def test_drop_params_forwards_only_the_well_formed_translation_keys(
    translation_config: object, expected: dict[str, object] | None
) -> None:
    config: Final = GeminiRealtimeConfig(drop_params=True)
    session: Final = {"translation_config": translation_config}

    assert config.setup_session_update_rejection(_LIVE_TRANSLATE_MODEL, session, setup_sent=False) is None
    mapped: Final = config.map_openai_params(
        optional_params={}, non_default_params=session, model=_LIVE_TRANSLATE_MODEL
    )
    assert mapped.get("generationConfig", {}).get("translationConfig") == expected


_NATIVE_AUDIO_MODEL: Final = "gemini-2.5-flash-native-audio"


def _setup_for(session: Mapping[str, object], config: GeminiRealtimeConfig | None = None) -> dict[str, object]:
    messages: Final = (config or GeminiRealtimeConfig()).transform_realtime_request(
        json.dumps({"type": "session.update", "session": {"instructions": "Be brief.", **session}}),
        _NATIVE_AUDIO_MODEL,
        session_configuration_request=None,
    )
    return json.loads(messages[0])["setup"]


@pytest.mark.parametrize(
    ("session", "expected"),
    [
        ({"context_window_compression": {}}, {"slidingWindow": {}}),
        ({"context_window_compression": {"sliding_window": {}}}, {"slidingWindow": {}}),
        ({"contextWindowCompression": {"slidingWindow": {}}}, {"slidingWindow": {}}),
        (
            {"context_window_compression": {"trigger_tokens": 25600, "sliding_window": {"target_tokens": 12800}}},
            {"triggerTokens": 25600, "slidingWindow": {"targetTokens": 12800}},
        ),
        (
            {"contextWindowCompression": {"triggerTokens": "25600", "slidingWindow": {"targetTokens": "12800"}}},
            {"triggerTokens": "25600", "slidingWindow": {"targetTokens": "12800"}},
        ),
        (
            {
                "context_window_compression": {"trigger_tokens": 9000},
                "contextWindowCompression": {"triggerTokens": 5000},
            },
            {"triggerTokens": 5000, "slidingWindow": {}},
        ),
        (
            {
                "contextWindowCompression": {"triggerTokens": 5000},
                "context_window_compression": {"trigger_tokens": 9000},
            },
            {"triggerTokens": 9000, "slidingWindow": {}},
        ),
        (
            {"context_window_compression": None, "contextWindowCompression": {"triggerTokens": 5000}},
            {"triggerTokens": 5000, "slidingWindow": {}},
        ),
        (
            {"context_window_compression": {"trigger_tokens": 9000, "triggerTokens": 5000}},
            {"triggerTokens": 5000, "slidingWindow": {}},
        ),
        (
            {
                "context_window_compression": {
                    "trigger_tokens": 5000,
                    "sliding_window": {"target_tokens": 512, "targetTokens": 256},
                }
            },
            {"triggerTokens": 5000, "slidingWindow": {"targetTokens": 256}},
        ),
        (
            {
                "context_window_compression": {
                    "trigger_tokens": 5000,
                    "sliding_window": {"target_tokens": 512},
                    "slidingWindow": {"targetTokens": 256},
                }
            },
            {"triggerTokens": 5000, "slidingWindow": {"targetTokens": 256}},
        ),
    ],
)
def test_session_update_forwards_context_window_compression_into_the_setup(
    session: Mapping[str, object], expected: dict[str, object]
) -> None:
    assert _setup_for(session)["contextWindowCompression"] == expected


@pytest.mark.parametrize(
    "session",
    [
        {},
        {"context_window_compression": None},
        {"contextWindowCompression": {"triggerTokens": 6000}, "context_window_compression": None},
    ],
)
def test_session_update_without_context_window_compression_leaves_it_out_of_the_setup(
    session: Mapping[str, object],
) -> None:
    assert "contextWindowCompression" not in _setup_for(session)


@pytest.mark.parametrize(
    ("session", "param"),
    [
        ({"context_window_compression": "on"}, "session.context_window_compression"),
        ({"context_window_compression": {"window": {}}}, "session.context_window_compression"),
        ({"context_window_compression": {"trigger_tokens": True}}, "session.context_window_compression.trigger_tokens"),
        ({"context_window_compression": {"trigger_tokens": 0}}, "session.context_window_compression.trigger_tokens"),
        ({"context_window_compression": {"trigger_tokens": "0"}}, "session.context_window_compression.trigger_tokens"),
        (
            {"context_window_compression": {"trigger_tokens": "many"}},
            "session.context_window_compression.trigger_tokens",
        ),
        (
            {"context_window_compression": {"trigger_tokens": "\u00b2"}},
            "session.context_window_compression.trigger_tokens",
        ),
        (
            {"context_window_compression": {"trigger_tokens": "\uff15"}},
            "session.context_window_compression.trigger_tokens",
        ),
        (
            {"context_window_compression": {"trigger_tokens": "25600 tokens"}},
            "session.context_window_compression.trigger_tokens",
        ),
        ({"context_window_compression": {"sliding_window": []}}, "session.context_window_compression.sliding_window"),
        (
            {"context_window_compression": {"sliding_window": {"size": 5}}},
            "session.context_window_compression.sliding_window",
        ),
        (
            {"context_window_compression": {"sliding_window": {"target_tokens": -1}}},
            "session.context_window_compression.sliding_window.target_tokens",
        ),
        (
            {"contextWindowCompression": {"slidingWindow": {"targetTokens": 1.5}}},
            "session.contextWindowCompression.slidingWindow.targetTokens",
        ),
        (
            {"context_window_compression": {"trigger_tokens": 2**63}},
            "session.context_window_compression.trigger_tokens",
        ),
        ({"context_window_compression": {"trigger_tokens": -5.0}}, "session.context_window_compression.trigger_tokens"),
        (
            {"context_window_compression": {"trigger_tokens": "9" * 20}},
            "session.context_window_compression.trigger_tokens",
        ),
        (
            {"context_window_compression": {"trigger_tokens": 5000, "sliding_window": {"target_tokens": 9000}}},
            "session.context_window_compression.sliding_window.target_tokens",
        ),
        (
            {"contextWindowCompression": {"triggerTokens": "5000", "slidingWindow": {"targetTokens": "05001"}}},
            "session.contextWindowCompression.slidingWindow.targetTokens",
        ),
    ],
)
def test_session_update_with_a_malformed_context_window_compression_is_rejected(
    session: Mapping[str, object], param: str
) -> None:
    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        _NATIVE_AUDIO_MODEL, session, setup_sent=False
    )

    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", param)


@pytest.mark.parametrize(
    "compression",
    [
        {},
        {"sliding_window": {}},
        {"triggerTokens": "25600"},
        {"trigger_tokens": 25600, "slidingWindow": {"targetTokens": 1}},
        {"trigger_tokens": 5000, "sliding_window": {"target_tokens": 5000}},
        {"trigger_tokens": 128000},
        {"trigger_tokens": 5000.0},
        {"trigger_tokens": 5000, "sliding_window": {"target_tokens": 0}},
        {"trigger_tokens": 1},
        {"trigger_tokens": 4999},
        {"trigger_tokens": 2**63 - 1},
        {"trigger_tokens": "9223372036854775807"},
        {"sliding_window": {"target_tokens": 40000}},
    ],
)
def test_session_update_with_a_well_formed_context_window_compression_is_not_rejected(
    compression: Mapping[str, object],
) -> None:
    session: Final = {"context_window_compression": compression}

    assert GeminiRealtimeConfig().setup_session_update_rejection(_NATIVE_AUDIO_MODEL, session, setup_sent=False) is None


def test_a_null_compression_spelling_written_last_turns_off_the_other_without_a_rejection() -> None:
    session: Final = {
        "contextWindowCompression": {"slidingWindow": {"targetTokens": 3000}},
        "context_window_compression": None,
    }

    assert GeminiRealtimeConfig().setup_session_update_rejection(_NATIVE_AUDIO_MODEL, session, setup_sent=False) is None
    assert "contextWindowCompression" not in _setup_for(session)


def test_session_update_with_a_null_context_window_compression_is_not_rejected() -> None:
    session: Final = {"context_window_compression": None}

    assert GeminiRealtimeConfig().setup_session_update_rejection(_NATIVE_AUDIO_MODEL, session, setup_sent=False) is None


_PADDED_TRIGGER: Final = "0" * 5000 + "6000"
_PADDED_TARGET: Final = "0" * 5000 + "500"


@pytest.mark.parametrize(
    ("compression", "expected"),
    [
        ({"trigger_tokens": _PADDED_TRIGGER}, {"triggerTokens": _PADDED_TRIGGER, "slidingWindow": {}}),
        (
            {"trigger_tokens": 6000, "sliding_window": {"target_tokens": _PADDED_TARGET}},
            {"triggerTokens": 6000, "slidingWindow": {"targetTokens": _PADDED_TARGET}},
        ),
    ],
)
@pytest.mark.parametrize("drop_params", [False, True])
def test_a_token_count_padded_with_thousands_of_zeros_is_accepted_and_sent_as_written(
    compression: Mapping[str, object], expected: dict[str, object], drop_params: bool
) -> None:
    session: Final = {"context_window_compression": compression}
    config: Final = GeminiRealtimeConfig(drop_params=drop_params)

    assert config.setup_session_update_rejection(_NATIVE_AUDIO_MODEL, session, setup_sent=False) is None
    assert _setup_for(session, config)["contextWindowCompression"] == expected


def test_a_negative_target_padded_with_thousands_of_zeros_is_refused_without_crashing() -> None:
    session: Final = {"context_window_compression": {"sliding_window": {"target_tokens": "-" + "0" * 5000 + "1"}}}
    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        _NATIVE_AUDIO_MODEL, session, setup_sent=False
    )

    assert rejection is not None
    assert rejection.param == "session.context_window_compression.sliding_window.target_tokens"
    assert _setup_for(session, GeminiRealtimeConfig(drop_params=True))["contextWindowCompression"] == {
        "slidingWindow": {}
    }


def test_a_token_count_with_thousands_of_digits_is_rejected_without_crashing() -> None:
    session: Final = {"context_window_compression": {"trigger_tokens": "1" * 5000}}
    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        _NATIVE_AUDIO_MODEL, session, setup_sent=False
    )

    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", "session.context_window_compression.trigger_tokens")
    assert _setup_for(session, GeminiRealtimeConfig(drop_params=True))["contextWindowCompression"] == {
        "slidingWindow": {}
    }


@pytest.mark.parametrize(
    ("compression", "expected"),
    [
        ({"trigger_tokens": 5000.0}, {"triggerTokens": 5000, "slidingWindow": {}}),
        (
            {"trigger_tokens": 5000, "sliding_window": {"target_tokens": 0}},
            {"triggerTokens": 5000, "slidingWindow": {"targetTokens": 0}},
        ),
        (
            {"trigger_tokens": 5000, "sliding_window": {"target_tokens": 5000}},
            {"triggerTokens": 5000, "slidingWindow": {"targetTokens": 5000}},
        ),
    ],
)
def test_session_update_forwards_the_token_counts_google_accepts(
    compression: Mapping[str, object], expected: dict[str, object]
) -> None:
    assert _setup_for({"context_window_compression": compression})["contextWindowCompression"] == expected


@pytest.mark.parametrize(
    ("trigger", "sent"), [(5000.0, '"triggerTokens": 5000.0'), ("0005000", '"triggerTokens": "0005000"')]
)
def test_a_whole_token_count_reaches_google_spelled_as_the_client_sent_it(trigger: object, sent: str) -> None:
    messages: Final = GeminiRealtimeConfig().transform_realtime_request(
        json.dumps({"type": "session.update", "session": {"context_window_compression": {"trigger_tokens": trigger}}}),
        _NATIVE_AUDIO_MODEL,
        session_configuration_request=None,
    )

    assert sent in messages[0]


@pytest.mark.parametrize(
    ("compression", "expected"),
    [
        ({"trigger_tokens": 0, "sliding_window": {"target_tokens": 512}}, {"slidingWindow": {"targetTokens": 512}}),
        ({"sliding_window": {"target_tokens": 512}}, {"slidingWindow": {"targetTokens": 512}}),
        ({"trigger_tokens": 25600, "sliding_window": []}, {"triggerTokens": 25600, "slidingWindow": {}}),
        ({"sliding_window": {"target_tokens": True}}, {"slidingWindow": {}}),
        ({"window": {}, "trigger_tokens": 25600}, {"triggerTokens": 25600, "slidingWindow": {}}),
        (
            {"trigger_tokens": 5000, "sliding_window": {"target_tokens": 9000}},
            {"triggerTokens": 5000, "slidingWindow": {}},
        ),
    ],
)
def test_drop_params_forwards_only_the_well_formed_compression_keys(
    compression: Mapping[str, object], expected: dict[str, object]
) -> None:
    session: Final = {"context_window_compression": compression}

    assert _setup_for(session, GeminiRealtimeConfig(drop_params=True))["contextWindowCompression"] == expected


def test_drop_params_leaves_a_non_object_compression_out_of_the_setup() -> None:
    session: Final = {"context_window_compression": "on"}

    assert "contextWindowCompression" not in _setup_for(session, GeminiRealtimeConfig(drop_params=True))


@pytest.mark.parametrize(
    "compression",
    [
        {"trigger_tokens": 2000},
        {"trigger_tokens": 131072, "sliding_window": {"target_tokens": 65536}},
        {"sliding_window": {"target_tokens": 40000}},
    ],
)
def test_a_model_with_no_compression_limits_in_the_cost_map_forwards_counts_a_narrower_model_refuses(
    compression: Mapping[str, object],
) -> None:
    session: Final = {"context_window_compression": compression}
    forwarded: Final = _setup_for(session)["contextWindowCompression"]

    assert GeminiRealtimeConfig().setup_session_update_rejection(_NATIVE_AUDIO_MODEL, session, setup_sent=False) is None
    assert forwarded == _setup_for(session, GeminiRealtimeConfig(drop_params=True))["contextWindowCompression"]
    assert forwarded != {"slidingWindow": {}}


_LIMITED_COMPRESSION_MODEL: Final = "gemini-live-limited-compression-test"


@pytest.fixture
def limited_compression_model(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setitem(
        litellm.model_cost,
        _LIMITED_COMPRESSION_MODEL,
        {
            "mode": "realtime",
            "gemini_compression_min_trigger_tokens": 5000,
            "gemini_compression_max_trigger_tokens": 128000,
            "gemini_compression_default_trigger_tokens": 32000,
        },
    )
    return _LIMITED_COMPRESSION_MODEL


@pytest.mark.parametrize(
    ("compression", "param"),
    [
        ({"trigger_tokens": 4999}, "session.context_window_compression.trigger_tokens"),
        ({"trigger_tokens": 128001}, "session.context_window_compression.trigger_tokens"),
        ({"trigger_tokens": "0128001"}, "session.context_window_compression.trigger_tokens"),
        (
            {"sliding_window": {"target_tokens": 32001}},
            "session.context_window_compression.sliding_window.target_tokens",
        ),
        (
            {"trigger_tokens": 6000, "sliding_window": {"target_tokens": 7000}},
            "session.context_window_compression.sliding_window.target_tokens",
        ),
    ],
)
def test_a_model_whose_cost_map_row_limits_compression_refuses_counts_outside_the_limits(
    limited_compression_model: str, compression: Mapping[str, object], param: str
) -> None:
    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        limited_compression_model, {"context_window_compression": compression}, setup_sent=False
    )

    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", param)


@pytest.mark.parametrize(
    "row",
    [
        {
            "mode": "realtime",
            "gemini_realtime_model_config": {
                "compression_min_trigger_tokens": 5000,
                "compression_max_trigger_tokens": 128000,
                "compression_default_trigger_tokens": 32000,
            },
        },
        {
            "mode": "realtime",
            "gemini_compression_min_trigger_tokens": 1000,
            "gemini_realtime_model_config": {"compression_min_trigger_tokens": 5000},
        },
    ],
)
def test_compression_limits_written_in_a_rows_realtime_config_object_are_applied(
    monkeypatch: pytest.MonkeyPatch, row: dict[str, object]
) -> None:
    monkeypatch.setitem(litellm.model_cost, _LIMITED_COMPRESSION_MODEL, row)
    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        _LIMITED_COMPRESSION_MODEL, {"context_window_compression": {"trigger_tokens": 4999}}, setup_sent=False
    )

    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", "session.context_window_compression.trigger_tokens")


@pytest.mark.parametrize(
    "compression",
    [
        {"trigger_tokens": 5000},
        {"trigger_tokens": 128000, "sliding_window": {"target_tokens": 128000}},
        {"sliding_window": {"target_tokens": 32000}},
    ],
)
def test_a_model_whose_cost_map_row_limits_compression_accepts_counts_inside_the_limits(
    limited_compression_model: str, compression: Mapping[str, object]
) -> None:
    session: Final = {"context_window_compression": compression}

    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        limited_compression_model, session, setup_sent=False
    )

    assert rejection is None


@pytest.mark.parametrize(
    ("compression", "expected"),
    [
        (
            {"trigger_tokens": 4999, "sliding_window": {"target_tokens": 12800}},
            {"slidingWindow": {"targetTokens": 12800}},
        ),
        ({"trigger_tokens": 4999, "sliding_window": {"target_tokens": 40000}}, {"slidingWindow": {}}),
        ({"trigger_tokens": 128001}, {"slidingWindow": {}}),
    ],
)
def test_drop_params_drops_only_the_counts_outside_a_models_compression_limits(
    limited_compression_model: str, compression: Mapping[str, object], expected: dict[str, object]
) -> None:
    messages: Final = GeminiRealtimeConfig(drop_params=True).transform_realtime_request(
        json.dumps({"type": "session.update", "session": {"context_window_compression": compression}}),
        limited_compression_model,
        session_configuration_request=None,
    )

    assert json.loads(messages[0])["setup"]["contextWindowCompression"] == expected


def _without_event_id(events: Sequence[OpenAIRealtimeEvents]) -> list[dict[str, object]]:
    assert all(str(event["event_id"]).startswith("event_") for event in events)
    return [{key: value for key, value in event.items() if key != "event_id"} for event in events]


_GO_AWAY_EVENT: Final = "litellm.session.go_away"
_CANCELLED_EVENT: Final = "litellm.function_call.cancelled"
_GO_AWAY_FRAME: Final = {"goAway": {"timeLeft": "50s"}}
_CANCELLATION_FRAME: Final = {"toolCallCancellation": {"ids": ["call_weather"]}}


def _config_asking_for(*events: object, drop_params: bool = False) -> GeminiRealtimeConfig:
    config: Final = GeminiRealtimeConfig(drop_params=drop_params)
    config.record_accepted_session_update({"litellm_events": list(events)})
    return config


def test_go_away_and_cancellation_reach_no_client_that_did_not_ask_for_them() -> None:
    assert _events_per_frame(GeminiRealtimeConfig(), [_GO_AWAY_FRAME, _CANCELLATION_FRAME]) == ([], [])


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ((_GO_AWAY_EVENT,), ([_GO_AWAY_EVENT], [])),
        ((_CANCELLED_EVENT,), ([], [_CANCELLED_EVENT])),
        ((_GO_AWAY_EVENT, _CANCELLED_EVENT), ([_GO_AWAY_EVENT], [_CANCELLED_EVENT])),
        ((), ([], [])),
    ],
)
def test_a_client_gets_only_the_litellm_events_it_asked_for(
    requested: tuple[str, ...], expected: tuple[list[str], list[str]]
) -> None:
    go_away_events, cancellation_events = _events_per_frame(
        _config_asking_for(*requested), [_GO_AWAY_FRAME, _CANCELLATION_FRAME]
    )

    assert ([event["type"] for event in go_away_events], [event["type"] for event in cancellation_events]) == expected


def test_a_later_session_update_keeps_the_litellm_events_until_it_names_them_again() -> None:
    config: Final = _config_asking_for(_GO_AWAY_EVENT)
    config.record_accepted_session_update({"instructions": "Be brief."})
    (kept,) = _events_per_frame(config, [_GO_AWAY_FRAME])
    config.record_accepted_session_update({"litellm_events": []})
    (turned_off,) = _events_per_frame(config, [_GO_AWAY_FRAME])

    assert ([event["type"] for event in kept], turned_off) == ([_GO_AWAY_EVENT], [])


@pytest.mark.parametrize(
    "litellm_events",
    ["all", {"litellm.session.go_away": True}, [_GO_AWAY_EVENT, "litellm.session.resumed"], [None], [7]],
)
def test_session_update_with_malformed_litellm_events_is_rejected(litellm_events: object) -> None:
    rejection: Final = GeminiRealtimeConfig().setup_session_update_rejection(
        _NATIVE_AUDIO_MODEL, {"litellm_events": litellm_events}, setup_sent=False
    )

    assert rejection is not None
    assert (rejection.code, rejection.param) == ("invalid_value", "session.litellm_events")


@pytest.mark.parametrize("litellm_events", [[], [_GO_AWAY_EVENT], [_CANCELLED_EVENT, _GO_AWAY_EVENT], None])
def test_session_update_with_well_formed_litellm_events_is_not_rejected(litellm_events: object) -> None:
    session: Final = {"litellm_events": litellm_events}

    assert GeminiRealtimeConfig().setup_session_update_rejection(_NATIVE_AUDIO_MODEL, session, setup_sent=False) is None


@pytest.mark.parametrize("drop_params", [False, True])
def test_a_later_malformed_litellm_events_keeps_the_events_already_asked_for(drop_params: bool) -> None:
    config: Final = _config_asking_for(_GO_AWAY_EVENT, drop_params=drop_params)
    config.record_accepted_session_update({"litellm_events": _GO_AWAY_EVENT})
    config.record_accepted_session_update({"litellm_events": {"litellm.session.go_away": True}})
    (events,) = _events_per_frame(config, [_GO_AWAY_FRAME])

    assert [event["type"] for event in events] == [_GO_AWAY_EVENT]


def test_a_later_list_with_an_unknown_litellm_event_keeps_the_events_already_asked_for() -> None:
    config: Final = _config_asking_for(_GO_AWAY_EVENT)
    config.record_accepted_session_update({"litellm_events": [_CANCELLED_EVENT, "litellm.session.resumed"]})
    go_away_events, cancellation_events = _events_per_frame(config, [_GO_AWAY_FRAME, _CANCELLATION_FRAME])

    assert ([event["type"] for event in go_away_events], cancellation_events) == ([_GO_AWAY_EVENT], [])


def test_a_later_null_litellm_events_turns_them_off() -> None:
    config: Final = _config_asking_for(_GO_AWAY_EVENT)
    config.record_accepted_session_update({"litellm_events": None})

    assert _events_per_frame(config, [_GO_AWAY_FRAME]) == ([],)


def test_drop_params_keeps_only_the_litellm_events_it_knows() -> None:
    config: Final = _config_asking_for(_GO_AWAY_EVENT, "litellm.session.resumed", 7, drop_params=True)
    go_away_events, cancellation_events = _events_per_frame(config, [_GO_AWAY_FRAME, _CANCELLATION_FRAME])

    assert ([event["type"] for event in go_away_events], cancellation_events) == ([_GO_AWAY_EVENT], [])


def test_litellm_events_stay_out_of_the_setup_sent_to_google() -> None:
    assert "litellm_events" not in json.dumps(_setup_for({"litellm_events": [_GO_AWAY_EVENT, _CANCELLED_EVENT]}))


@pytest.mark.parametrize(
    ("go_away", "time_left_ms"),
    [
        ({"timeLeft": "50s"}, 50000),
        ({"timeLeft": "1.5s"}, 1500),
        ({"timeLeft": "0.0015s"}, 2),
        ({"timeLeft": "9" * 400 + "s"}, None),
        ({"timeLeft": "soon"}, None),
        ({"timeLeft": "in 50s"}, None),
        ({}, None),
    ],
)
def test_go_away_reaches_the_client_with_the_time_left_in_ms(
    go_away: Mapping[str, object], time_left_ms: int | None
) -> None:
    (events,) = _events_per_frame(_config_asking_for(_GO_AWAY_EVENT), [{"goAway": go_away}])

    assert _without_event_id(events) == [{"type": "litellm.session.go_away", "time_left_ms": time_left_ms}]


def test_tool_call_cancellation_reaches_the_client_once_per_call_id_in_order() -> None:
    (events,) = _events_per_frame(
        _config_asking_for(_CANCELLED_EVENT), [{"toolCallCancellation": {"ids": ["call_a", 7, "call_b"]}}]
    )

    assert _without_event_id(events) == [
        {"type": "litellm.function_call.cancelled", "call_id": "call_a"},
        {"type": "litellm.function_call.cancelled", "call_id": "call_b"},
    ]


@pytest.mark.parametrize(
    ("notice", "notice_type"),
    [
        ({"toolCallCancellation": {"ids": ["call_weather"]}}, "litellm.function_call.cancelled"),
        ({"goAway": {"timeLeft": "50s"}}, "litellm.session.go_away"),
    ],
)
def test_a_go_away_or_cancellation_after_a_tool_call_does_not_end_another_response(
    notice: Mapping[str, object], notice_type: str
) -> None:
    _, notice_events, turn_complete_events = _events_per_frame(
        _config_asking_for(_GO_AWAY_EVENT, _CANCELLED_EVENT),
        [_WEATHER_TOOL_CALL, notice, {"serverContent": {"turnComplete": True}}],
    )

    assert [event["type"] for event in notice_events] == [notice_type]
    assert turn_complete_events == []


def test_a_go_away_that_releases_a_held_response_done_reaches_the_client_after_it() -> None:
    *_, go_away_events = _events_per_frame(
        _config_asking_for(_GO_AWAY_EVENT),
        [
            _spoken_turn("Let me check the current weather"),
            _GENERATION_COMPLETE,
            _HOLDING_TURN_END,
            json.dumps(
                {
                    "type": "conversation.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
                }
            ),
            {"goAway": {"timeLeft": "5s"}},
        ],
    )

    assert [event["type"] for event in go_away_events] == ["response.done", "litellm.session.go_away"]


def test_usage_sent_beside_a_go_away_is_billed_on_the_next_response_done() -> None:
    go_away_events, *_, turn_end_events = _events_per_frame(
        _config_asking_for(_GO_AWAY_EVENT),
        [
            {"goAway": {"timeLeft": "50s"}, "usageMetadata": _HOLDING_TURN_USAGE},
            _spoken_turn("Goodbye."),
            _GENERATION_COMPLETE,
            {"serverContent": {"turnComplete": True}},
        ],
    )

    assert [event["type"] for event in go_away_events] == ["litellm.session.go_away"]
    (response_done,) = _of_type(turn_end_events, "response.done")
    assert _billed_tokens(response_done) == (143, 75, None, 53, 391)


def test_live_translate_session_close_bills_every_usage_frame_once() -> None:
    config: Final = GeminiRealtimeConfig()
    one_second_of_audio: Final = {
        "promptTokenCount": 25,
        "responseTokenCount": 25,
        "totalTokenCount": 50,
        "promptTokensDetails": [{"modality": "AUDIO", "tokenCount": 25}],
        "responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 25}],
    }
    state: Final = _initial_audio_state()
    for _ in range(8):
        config.transform_realtime_response(
            json.dumps({"serverContent": {}, "usageMetadata": one_second_of_audio}),
            _LIVE_TRANSLATE_MODEL,
            MagicMock(litellm_trace_id="trace_translation"),
            realtime_response_transform_input=state,
        )

    flushed: Final = config.unbilled_response_on_session_close(_LIVE_TRANSLATE_MODEL)

    assert flushed is not None
    input_tokens, _, input_audio_tokens, output_audio_tokens, _ = _billed_tokens(flushed)
    assert (input_tokens, input_audio_tokens, output_audio_tokens) == (200, 200, 200)
    assert (flushed["response"]["status"], flushed["response"]["status_details"]) == ("completed", None)
    assert config.unbilled_response_on_session_close(_LIVE_TRANSLATE_MODEL) is None


def test_a_cancelled_live_translation_goes_on_with_the_next_translated_audio() -> None:
    config: Final = GeminiRealtimeConfig()
    logging_obj: Final = MagicMock(litellm_trace_id="trace_translation_cancel")
    opened: Final = config.transform_realtime_response(
        json.dumps(_AUDIO_MODEL_TURN),
        _LIVE_TRANSLATE_MODEL,
        logging_obj,
        realtime_response_transform_input=_initial_audio_state(),
    )
    cancelled: Final = config.cancel_response_locally(_state_after(opened))
    assert cancelled is not None

    resumed: Final = config.transform_realtime_response(
        json.dumps(_AUDIO_MODEL_TURN),
        _LIVE_TRANSLATE_MODEL,
        logging_obj,
        realtime_response_transform_input=_state_after(cancelled),
    )

    cancelled_done: Final = _response_events(cancelled)[-1]
    assert (cancelled_done["type"], cancelled_done["response"]["status"]) == ("response.done", "cancelled")
    resumed_events: Final = _response_events(resumed)
    assert [event["type"] for event in resumed_events if event["type"] != "response.output_audio.delta"] == [
        "response.created",
        "response.output_item.added",
        "conversation.item.added",
        "response.content_part.added",
    ], resumed_events
    assert resumed_events[0]["response"]["id"] != _response_events(opened)[0]["response"]["id"]
    assert any(event["type"] == "response.output_audio.delta" for event in resumed_events), resumed_events


def test_text_conversation_item_on_a_live_translate_model_is_refused() -> None:
    item_create: Final = json.dumps(
        {
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hola"}]},
        }
    )

    with pytest.raises(RealtimeTranscriptionProtocolError, match="audio input only"):
        GeminiRealtimeConfig().transform_realtime_request(
            item_create, _LIVE_TRANSLATE_MODEL, session_configuration_request=None
        )
