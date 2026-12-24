"""
Tests for embedding thought signatures in tool call IDs for OpenAI client compatibility.

When using OpenAI clients (instead of LiteLLM SDK), provider_specific_fields are not preserved.
This test suite validates that thought signatures can be embedded in tool call IDs and extracted
when converting back to Gemini format.

Note: Embedding signatures in tool call IDs is a beta feature that requires
enable_preview_features=True to be enabled.
"""

import base64
import json
import re
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from itertools import chain
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.litellm_core_utils.prompt_templates.factory import (
    THOUGHT_SIGNATURE_SEPARATOR,
    convert_to_gemini_tool_call_invoke,
    encode_tool_call_id_with_signature,
    get_dummy_thought_signature,
    get_thought_signature_from_tool,
)
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.vertex_ai.gemini.transformation import _gemini_convert_messages_with_history
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    VertexGeminiConfig,
)
from litellm.responses.litellm_completion_transformation.session_handler import ResponsesSessionHandler
from litellm.responses.litellm_completion_transformation.transformation import (
    ChatCompletionSession,
    LiteLLMCompletionResponsesConfig,
)
from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.llms.vertex_ai import HttpxPartType


def test_encode_decode_tool_call_id_with_signature():
    """Test that thought signatures can be encoded in and decoded from tool call IDs"""
    base_id = "call_abc123"
    test_signature = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"

    # Test encoding
    encoded_id = encode_tool_call_id_with_signature(base_id, test_signature)
    assert THOUGHT_SIGNATURE_SEPARATOR in encoded_id
    assert encoded_id.startswith(base_id)

    # Test decoding using factory function with realistic tool call structure
    tool = {
        "id": encoded_id,
        "type": "function",
        "function": {
            "name": "get_current_temperature",
            "arguments": '{"location": "Paris"}',
        },
    }

    extracted_signature = get_thought_signature_from_tool(tool)
    assert extracted_signature == test_signature

    # Verify base ID is preserved
    decoded_base_id = encoded_id.split(THOUGHT_SIGNATURE_SEPARATOR)[0]
    assert decoded_base_id == base_id


def test_encode_tool_call_id_without_signature():
    """Test that IDs without signatures are returned unchanged"""
    base_id = "call_abc123def456"

    # Encode without signature
    encoded_id = encode_tool_call_id_with_signature(base_id, None)
    assert encoded_id == base_id
    assert THOUGHT_SIGNATURE_SEPARATOR not in encoded_id

    # Decode ID without signature using factory function
    tool_obj = {"id": base_id, "type": "function"}
    decoded_signature = get_thought_signature_from_tool(tool_obj)
    assert decoded_signature is None


@pytest.mark.parametrize("enable_preview_features", [True, False])
def test_tool_call_id_includes_signature_in_response(enable_preview_features):
    """Test that tool call IDs in responses include embedded thought signatures only when preview features are enabled"""
    test_signature = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"

    parts_with_signature = [
        HttpxPartType(
            functionCall={
                "name": "get_current_temperature",
                "args": {"location": "Paris"},
            },
            thoughtSignature=test_signature,
        )
    ]

    function, tools, _ = VertexGeminiConfig._transform_parts(
        parts=parts_with_signature,
        cumulative_tool_call_idx=0,
        is_function_call=False,
    )

    # Verify tool call exists
    assert tools is not None
    assert len(tools) == 1
    tool_call_id = tools[0]["id"]

    # Verify signature is always in provider_specific_fields
    assert tools[0].get("provider_specific_fields", {}).get("thought_signature") == test_signature

    # When preview features enabled, signature should be embedded in ID
    assert THOUGHT_SIGNATURE_SEPARATOR in tool_call_id
    # Verify we can decode it using the factory function
    tool_obj = {"id": tool_call_id, "type": "function"}
    decoded_sig = get_thought_signature_from_tool(tool_obj)
    assert decoded_sig == test_signature


def test_get_thought_signature_backward_compatibility():
    """Test that provider_specific_fields still works (backward compatibility)"""
    test_signature = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"

    # Test with provider_specific_fields (LiteLLM SDK scenario)
    tool = {
        "id": "call_abc123",
        "type": "function",
        "function": {
            "name": "get_current_temperature",
            "arguments": '{"location": "Paris"}',
        },
        "provider_specific_fields": {"thought_signature": test_signature},
    }

    extracted_signature = get_thought_signature_from_tool(tool)
    assert extracted_signature == test_signature


def test_get_thought_signature_prioritizes_provider_fields():
    """Test that provider_specific_fields takes priority over tool call ID"""
    signature_in_fields = "signature_from_fields"
    signature_in_id = "signature_from_id"

    encoded_id = encode_tool_call_id_with_signature("call_abc123", signature_in_id)

    tool = {
        "id": encoded_id,
        "type": "function",
        "function": {
            "name": "get_current_temperature",
            "arguments": '{"location": "Paris"}',
        },
        "provider_specific_fields": {"thought_signature": signature_in_fields},
    }

    extracted_signature = get_thought_signature_from_tool(tool)
    # Should prioritize provider_specific_fields
    assert extracted_signature == signature_in_fields


def test_convert_to_gemini_with_embedded_signature():
    """Test that convert_to_gemini_tool_call_invoke extracts signatures from tool call IDs"""
    test_signature = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"

    # Create tool call ID with embedded signature (as OpenAI client would send)
    base_id = "call_abc123"
    encoded_id = encode_tool_call_id_with_signature(base_id, test_signature)

    # Assistant message as sent by OpenAI client (no provider_specific_fields)
    assistant_message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": encoded_id,  # ID has signature embedded
                "type": "function",
                "function": {
                    "name": "get_current_temperature",
                    "arguments": '{"location": "Paris"}',
                },
            }
        ],
    }

    gemini_parts = convert_to_gemini_tool_call_invoke(assistant_message)

    # Verify thought signature is extracted and sent to Gemini
    assert len(gemini_parts) == 1
    assert "function_call" in gemini_parts[0]
    assert "thoughtSignature" in gemini_parts[0]
    assert gemini_parts[0]["thoughtSignature"] == test_signature


@pytest.mark.parametrize("enable_preview_features", [True, False])
def test_openai_client_e2e_flow(enable_preview_features):
    """
    End-to-end test simulating OpenAI client usage:
    1. LiteLLM receives response from Gemini with thought signature
    2. LiteLLM embeds signature in tool call ID (if preview features enabled)
    3. OpenAI client sends message back with same tool call ID
    4. LiteLLM extracts signature from ID/provider_specific_fields and sends to Gemini
    """
    test_signature = "Co4CAdHtim/rWgXbz2Ghp4tShzLeMASrPw6JJyYIC3cbVyZnKzU3uv8/wVzyS2sKRPL2m8QQHHXbNQhEEz500G7n/4ZMmksdTtfQcJMoT76S1DGwhnAiLwTgWCNXs3lEb4M19EVYoWFxhrH5Lr9YMIquoU9U4paydGwvZyIyigamIg4B6WnxrRsf0KZV12gJed0DZuKczvOFtHz3zUnmZRlOiTzd5gBVyQM+5jv1VI8m4WUKd6cN/5a5ZvaA0ggiO6kdVhlpIVs7GczSEVJD8KH4u02X7VSnb7CvykqDntZzV0y8rZFBEFGKrChmeHlWXP4D1IB3F9KQyhuLgWImMzg4BajKVxxMU737JGnNISy5"

    # Step 1: Gemini returns function call with thought signature
    gemini_parts = [
        HttpxPartType(
            functionCall={
                "name": "get_current_temperature",
                "args": {"location": "Paris"},
            },
            thoughtSignature=test_signature,
        )
    ]

    # Step 2: LiteLLM transforms to OpenAI format
    function, tools, _ = VertexGeminiConfig._transform_parts(
        parts=gemini_parts,
        cumulative_tool_call_idx=0,
        is_function_call=False,
    )

    assert tools is not None
    assert len(tools) == 1
    tool_call_id = tools[0]["id"]

    assert THOUGHT_SIGNATURE_SEPARATOR in tool_call_id

    # Step 3: OpenAI client sends back assistant message
    # For the disabled case, we simulate that the client might have provider_specific_fields
    # or we use the embedded ID if preview features were enabled
    openai_assistant_message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": tool_call_id,  # Preserved from response (with embedded signature)
                "type": "function",
                "function": {
                    "name": "get_current_temperature",
                    "arguments": '{"location": "Paris"}',
                },
            }
        ],
    }
    # Step 4: LiteLLM converts back to Gemini format, extracting signature
    gemini_parts_converted = convert_to_gemini_tool_call_invoke(openai_assistant_message)

    # Verify signature is preserved through the round trip
    assert len(gemini_parts_converted) == 1
    assert "thoughtSignature" in gemini_parts_converted[0]
    assert gemini_parts_converted[0]["thoughtSignature"] == test_signature


@pytest.mark.parametrize("enable_preview_features", [True, False])
def test_parallel_tool_calls_with_signatures(enable_preview_features):
    """Test that parallel tool calls preserve signatures correctly"""
    signature1 = "c2lnbmF0dXJlX2Zvcl9maXJzdF9jYWxs"
    # Only first call has signature (Gemini behavior for parallel calls)

    gemini_parts = [
        HttpxPartType(
            functionCall={"name": "get_temperature", "args": {"location": "Paris"}},
            thoughtSignature=signature1,
        ),
        HttpxPartType(
            functionCall={"name": "get_temperature", "args": {"location": "London"}},
            # No signature for second parallel call
        ),
    ]

    function, tools, _ = VertexGeminiConfig._transform_parts(
        parts=gemini_parts,
        cumulative_tool_call_idx=0,
        is_function_call=False,
    )

    assert tools is not None
    assert len(tools) == 2

    # First tool call should have signature in provider_specific_fields
    assert tools[0].get("provider_specific_fields", {}).get("thought_signature") == signature1

    # When preview features enabled, first tool call has signature in ID
    assert THOUGHT_SIGNATURE_SEPARATOR in tools[0]["id"]
    sig1 = get_thought_signature_from_tool({"id": tools[0]["id"], "type": "function"})
    assert sig1 == signature1

    # Second tool call has no signature in ID (regardless of flag)
    assert THOUGHT_SIGNATURE_SEPARATOR not in tools[1]["id"]
    sig2 = get_thought_signature_from_tool({"id": tools[1]["id"], "type": "function"})
    assert sig2 is None


SIGNATURE_WITH_PLUS_SLASH_AND_PADDING: Final = base64.b64encode(b"\xfb\xef\xff thought signature\xfb\xff").decode()
SIGNATURE_THAT_DECODES_WITHOUT_ITS_PLUS_SLASH_AND_PADDING: Final = base64.b64encode(
    b"\xfb\xef\xff thought signatur\xff\xfe"
).decode()


def _replayed_signature(signature: str, model: str) -> str | None:
    parts: Final = convert_to_gemini_tool_call_invoke(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": encode_tool_call_id_with_signature("call_1", signature),
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        model=model,
    )
    return parts[0].get("thoughtSignature")


@pytest.mark.parametrize(
    "mangled_signature",
    [
        re.sub(r"[+/=]", "", SIGNATURE_WITH_PLUS_SLASH_AND_PADDING),
        re.sub(r"[+/=]", "_", SIGNATURE_THAT_DECODES_WITHOUT_ITS_PLUS_SLASH_AND_PADDING),
    ],
    ids=["stripped", "replaced"],
)
def test_client_mangled_signature_in_tool_call_id_is_not_replayed(mangled_signature: str):
    assert _replayed_signature(mangled_signature, "gemini-3.8-flash") == get_dummy_thought_signature()
    assert _replayed_signature(mangled_signature, "gemini-2.5-flash") is None


@pytest.mark.parametrize("model", ["gemini-3.8-flash", "gemini-2.5-flash"])
def test_intact_signature_in_tool_call_id_is_replayed_byte_for_byte(model: str):
    assert _replayed_signature(SIGNATURE_WITH_PLUS_SLASH_AND_PADDING, model) == SIGNATURE_WITH_PLUS_SLASH_AND_PADDING


GEMINI_URL_PATTERN: Final = r"https://generativelanguage\.googleapis\.com/v1[a-z]*/models/gemini-3\.5-flash:.*"
BOUNDED_TOOL_CALL_ID: Final = re.compile(r"[A-Za-z0-9_-]{1,64}")
LONG_SIGNATURE: Final = "Ab+/" * 200
WEATHER_FUNCTION: Final = {
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}
WEATHER_TOOL: Final = {"type": "function", "function": WEATHER_FUNCTION}
USER_TURN: Final = {"role": "user", "content": "What is the weather in Paris?"}


def _function_call_candidate(native_id: str | None) -> dict[str, object]:
    function_call: Final = {"name": "get_weather", "args": {"city": "Paris"}}
    return {
        "content": {
            "role": "model",
            "parts": [
                {
                    "functionCall": function_call if native_id is None else {**function_call, "id": native_id},
                    "thoughtSignature": LONG_SIGNATURE,
                }
            ],
        },
        "finishReason": "STOP",
        "index": 0,
    }


def _gemini_body(native_id: str | None) -> dict[str, object]:
    return {
        "candidates": [_function_call_candidate(native_id)],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 7, "totalTokenCount": 12},
    }


def _gemini_response(native_id: str | None, stream: bool) -> httpx.Response:
    body: Final = _gemini_body(native_id)
    if stream:
        return httpx.Response(200, text=f"data: {json.dumps(body)}\n\n", headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json=body)


def _gemini_answer() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": "Sunny"}]}, "finishReason": "STOP", "index": 0}
            ],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 1, "totalTokenCount": 10},
        },
    )


class _GeminiTurn(TypedDict):
    role: ReadOnly[str]
    parts: ReadOnly[Sequence[Mapping[str, object]]]


class _GeminiRequestBody(TypedDict):
    contents: ReadOnly[Sequence[_GeminiTurn]]


def _is_bounded(tool_call_id: object) -> bool:
    return isinstance(tool_call_id, str) and BOUNDED_TOOL_CALL_ID.fullmatch(tool_call_id) is not None


def _replayed_signatures(sent_body: _GeminiRequestBody) -> list[object]:
    model_turns: Final = [turn for turn in sent_body["contents"] if turn["role"] == "model"]
    model_parts: Final = chain.from_iterable(turn["parts"] for turn in model_turns)
    return [part["thoughtSignature"] for part in model_parts if "function_call" in part]


def _returned_tool_calls(
    native_id: str | None, stream: bool, request_params: Mapping[str, object]
) -> tuple[list[Mapping[str, object]], Mapping[str, object]]:
    with respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_response(native_id, stream))
        response: Final = litellm.completion(
            model="gemini/gemini-3.5-flash",
            messages=[USER_TURN],
            tools=[WEATHER_TOOL],
            stream=stream,
            api_key="test-gemini-key",
            **request_params,
        )
        assert isinstance(response, CustomStreamWrapper) == stream
        returned_calls: Final = (
            chain.from_iterable(chunk.choices[0].delta.tool_calls or () for chunk in response)
            if isinstance(response, CustomStreamWrapper)
            else response.choices[0].message.tool_calls
        )
        tool_calls: Final = [call.model_dump() for call in returned_calls]
        sent_body: Final = json.loads(route.calls.last.request.content)
    return tool_calls, sent_body


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("native_id", [None, "kq1z0x7p"])
def test_tool_call_id_stays_bounded_when_thought_signature_kept_out_of_it(stream: bool, native_id: str | None):
    tool_calls, sent_body = _returned_tool_calls(native_id, stream, {"thought_signature_in_tool_call_id": False})

    tool_call_ids: Final = [call["id"] for call in tool_calls if call["id"]]
    assert len(tool_call_ids) == 1
    assert _is_bounded(tool_call_ids[0])
    assert native_id is None or tool_call_ids[0] == native_id
    assert tool_calls[0]["provider_specific_fields"]["thought_signature"] == LONG_SIGNATURE
    assert "thought_signature_in_tool_call_id" not in json.dumps(sent_body)


@pytest.mark.parametrize("stream", [False, True])
def test_tool_call_id_carries_thought_signature_by_default(stream: bool):
    tool_calls, _ = _returned_tool_calls(None, stream, {})

    tool_call_ids: Final = [call["id"] for call in tool_calls if call["id"]]
    assert len(tool_call_ids) == 1
    assert get_thought_signature_from_tool({"id": tool_call_ids[0]}) == LONG_SIGNATURE


@pytest.mark.parametrize("client_keeps_provider_fields", [True, False])
def test_bounded_tool_call_id_round_trips_to_gemini(client_keeps_provider_fields: bool):
    tool_calls, _ = _returned_tool_calls(None, False, {"thought_signature_in_tool_call_id": False})
    returned_call: Final = tool_calls[0]
    replayed_call: Final = {
        "id": returned_call["id"],
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        **(
            {"provider_specific_fields": returned_call["provider_specific_fields"]}
            if client_keeps_provider_fields
            else {}
        ),
    }

    with respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        litellm.completion(
            model="gemini/gemini-3.5-flash",
            messages=[
                USER_TURN,
                {"role": "assistant", "content": None, "tool_calls": [replayed_call]},
                {"role": "tool", "tool_call_id": returned_call["id"], "content": '{"temp_c": 21}'},
            ],
            tools=[WEATHER_TOOL],
            api_key="test-gemini-key",
            thought_signature_in_tool_call_id=False,
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    replayed_signatures: Final = _replayed_signatures(sent_body)
    assert len(replayed_signatures) == 1
    assert (replayed_signatures[0] == LONG_SIGNATURE) is client_keeps_provider_fields
    assert replayed_signatures[0]


def test_tool_result_with_bare_id_matches_call_whose_id_the_client_re_signed():
    bare_id: Final = "call_601401"
    with respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        litellm.completion(
            model="gemini/gemini-3.5-flash",
            messages=[
                USER_TURN,
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": encode_tool_call_id_with_signature(bare_id, LONG_SIGNATURE),
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": bare_id, "content": '{"temp_c": 21}'},
            ],
            tools=[WEATHER_TOOL],
            api_key="test-gemini-key",
            thought_signature_in_tool_call_id=False,
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    parts: Final = list(chain.from_iterable(turn["parts"] for turn in sent_body["contents"]))
    function_calls: Final = [part for part in parts if "function_call" in part]
    function_responses: Final = [part["function_response"] for part in parts if "function_response" in part]
    assert [part["thoughtSignature"] for part in function_calls] == [LONG_SIGNATURE]
    assert [response["name"] for response in function_responses] == ["get_weather"]


ANTHROPIC_WEATHER_TOOL: Final = {
    "name": "get_weather",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}


def _is_tool_use_start(event: Mapping[str, object]) -> bool:
    block: Final = event.get("content_block")
    return event.get("type") == "content_block_start" and isinstance(block, dict) and block.get("type") == "tool_use"


async def _messages_tool_use_blocks(stream: bool) -> list[Mapping[str, object]]:
    with respx.mock:
        respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_response(None, stream))
        response: Final = await litellm.anthropic.messages.acreate(
            max_tokens=256,
            messages=[USER_TURN],
            model="gemini/gemini-3.5-flash",
            tools=[ANTHROPIC_WEATHER_TOOL],
            stream=stream,
            api_key="test-gemini-key",
            thought_signature_in_tool_call_id=False,
        )
        if not stream:
            return [block for block in response["content"] if block["type"] == "tool_use"]
        assert isinstance(response, AsyncIterator)
        relayed: Final = b"".join([chunk async for chunk in response])
    events: Final = [
        json.loads(line.removeprefix(b"data: ")) for line in relayed.splitlines() if line.startswith(b"data:")
    ]
    return [event["content_block"] for event in events if _is_tool_use_start(event)]


@pytest.mark.parametrize("stream", [False, True])
async def test_messages_tool_use_keeps_thought_signature_kept_out_of_its_id(
    stream: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    tool_uses: Final = await _messages_tool_use_blocks(stream)

    assert len(tool_uses) == 1
    assert _is_bounded(tool_uses[0]["id"])
    assert tool_uses[0]["provider_specific_fields"]["signature"] == LONG_SIGNATURE


RESPONSES_WEATHER_TOOL: Final = {"type": "function", **WEATHER_FUNCTION}
CUSTOM_WEATHER_TOOL: Final = {"type": "custom", "name": "get_weather"}
SHORT_IDS: Final = MappingProxyType({"thought_signature_in_tool_call_id": False})


def _responses_function_call_items(
    stream: bool,
    request_params: Mapping[str, object] = SHORT_IDS,
    tool: Mapping[str, object] = RESPONSES_WEATHER_TOOL,
) -> list[object]:
    with respx.mock:
        respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_response(None, stream))
        response: Final = litellm.responses(
            model="gemini/gemini-3.5-flash",
            input=USER_TURN["content"],
            tools=[tool],
            stream=stream,
            api_key="test-gemini-key",
            **request_params,
        )
        assert isinstance(response, Iterator) == stream
        items: Final = (
            [event.item for event in response if event.type == "response.output_item.done"]
            if isinstance(response, Iterator) and not isinstance(response, ResponsesAPIResponse)
            else response.output
        )
    return [item for item in items if getattr(item, "type", None) in ("function_call", "custom_tool_call")]


@pytest.mark.parametrize("stream", [False, True])
def test_responses_function_call_keeps_thought_signature_kept_out_of_its_id(stream: bool):
    function_calls: Final = _responses_function_call_items(stream)

    assert len(function_calls) == 1
    assert _is_bounded(function_calls[0].call_id)
    assert function_calls[0].provider_specific_fields["thought_signature"] == LONG_SIGNATURE


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("tool", "item_type"),
    [(RESPONSES_WEATHER_TOOL, "function_call"), (CUSTOM_WEATHER_TOOL, "custom_tool_call")],
)
def test_responses_tool_call_keeps_its_thought_signature_in_its_item_id_by_default(
    stream: bool, tool: Mapping[str, object], item_type: str
):
    tool_calls: Final = _responses_function_call_items(stream, {}, tool)

    assert [call.type for call in tool_calls] == [item_type]
    assert _is_bounded(tool_calls[0].call_id)
    assert get_thought_signature_from_tool({"id": tool_calls[0].id}) == LONG_SIGNATURE


def _chat_answer() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "chat-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Sunny"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
        },
    )


@pytest.mark.parametrize("request_params", [{}, SHORT_IDS])
@pytest.mark.parametrize(
    ("model", "api_base", "forwards_provider_fields"),
    [
        ("custom_openai/gemini-3.5-flash", "https://downstream-litellm.invalid/v1", True),
        ("deepseek/deepseek-v4-flash", "https://api.deepseek.com/v1", False),
    ],
    ids=["downstream-litellm-proxy", "strict-provider"],
)
def test_responses_function_call_provider_fields_reach_only_a_downstream_proxy_and_only_with_short_ids(
    request_params: Mapping[str, object], model: str, api_base: str, forwards_provider_fields: bool
):
    replayed_item: Final = {
        "type": "function_call",
        "call_id": "call_1",
        "name": "get_weather",
        "arguments": '{"city": "Paris"}',
        "provider_specific_fields": {"thought_signature": LONG_SIGNATURE},
    }

    with respx.mock:
        route: Final = respx.post(f"{api_base}/chat/completions").mock(return_value=_chat_answer())
        litellm.responses(
            model=model,
            input=[
                {"role": "user", "content": USER_TURN["content"]},
                replayed_item,
                {"type": "function_call_output", "call_id": "call_1", "output": '{"temp_c": 21}'},
            ],
            tools=[RESPONSES_WEATHER_TOOL],
            api_base=api_base,
            api_key="test-key",
            **request_params,
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    sent_tool_calls: Final = list(
        chain.from_iterable(message.get("tool_calls") or () for message in sent_body["messages"])
    )
    assert len(sent_tool_calls) == 1
    assert ("provider_specific_fields" in sent_tool_calls[0]) is (forwards_provider_fields and bool(request_params))


@pytest.mark.parametrize("client_keeps_provider_fields", [True, False])
def test_responses_function_call_replays_its_thought_signature_to_gemini(client_keeps_provider_fields: bool):
    function_call: Final = _responses_function_call_items(False)[0]
    replayed_item: Final = {
        "type": "function_call",
        "call_id": function_call.call_id,
        "name": function_call.name,
        "arguments": function_call.arguments,
        **(
            {"provider_specific_fields": function_call.provider_specific_fields} if client_keeps_provider_fields else {}
        ),
    }

    with respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        litellm.responses(
            model="gemini/gemini-3.5-flash",
            input=[
                {"role": "user", "content": USER_TURN["content"]},
                replayed_item,
                {"type": "function_call_output", "call_id": function_call.call_id, "output": '{"temp_c": 21}'},
            ],
            tools=[RESPONSES_WEATHER_TOOL],
            api_key="test-gemini-key",
            thought_signature_in_tool_call_id=False,
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    replayed_signatures: Final = _replayed_signatures(sent_body)
    assert len(replayed_signatures) == 1
    assert (replayed_signatures[0] == LONG_SIGNATURE) is client_keeps_provider_fields
    assert replayed_signatures[0]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("client_keeps_item_id", [True, False])
def test_responses_function_call_sent_back_by_default_replays_its_thought_signature_to_gemini(
    stream: bool, client_keeps_item_id: bool
):
    function_call: Final = _responses_function_call_items(stream, {})[0]
    replayed_item: Final = {
        "type": "function_call",
        "call_id": function_call.call_id,
        "name": function_call.name,
        "arguments": function_call.arguments,
        **({"id": function_call.id} if client_keeps_item_id else {}),
    }

    with respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        litellm.responses(
            model="gemini/gemini-3.5-flash",
            input=[
                {"role": "user", "content": USER_TURN["content"]},
                replayed_item,
                {"type": "function_call_output", "call_id": function_call.call_id, "output": '{"temp_c": 21}'},
            ],
            tools=[RESPONSES_WEATHER_TOOL],
            api_key="test-gemini-key",
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    replayed_signatures: Final = _replayed_signatures(sent_body)
    sent_parts: Final = chain.from_iterable(turn["parts"] for turn in sent_body["contents"])
    function_responses: Final = [part["function_response"] for part in sent_parts if "function_response" in part]
    assert len(replayed_signatures) == 1
    assert (replayed_signatures[0] == LONG_SIGNATURE) is client_keeps_item_id
    assert replayed_signatures[0]
    assert [response["name"] for response in function_responses] == ["get_weather"]


def test_mcp_follow_up_turn_replays_the_gemini_thought_signature():
    function_call: Final = _responses_function_call_items(False, {})[0]
    follow_up_input: Final = LiteLLM_Proxy_MCP_Handler.create_follow_up_input(
        response=ResponsesAPIResponse.model_construct(output=[function_call]),
        tool_results=[{"tool_call_id": function_call.call_id, "result": '{"temp_c": 21}'}],
        original_input=USER_TURN["content"],
    )

    with respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        litellm.responses(
            model="gemini/gemini-3.5-flash",
            input=follow_up_input,
            tools=[RESPONSES_WEATHER_TOOL],
            api_key="test-gemini-key",
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    assert _replayed_signatures(sent_body) == [LONG_SIGNATURE]


@pytest.mark.parametrize("sent_to_a_model", [True, False])
def test_responses_signature_sent_once_is_restored_only_on_its_call_and_first_output(sent_to_a_model: bool):
    signed_call: Final = _responses_function_call_items(False, {})[0]
    unsigned_call: Final = {
        "type": "function_call",
        "call_id": signed_call.call_id,
        "name": signed_call.name,
        "arguments": signed_call.arguments,
    }
    output: Final = {"type": "function_call_output", "call_id": signed_call.call_id, "output": '{"temp_c": 21}'}

    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=[
            {"role": "user", "content": USER_TURN["content"]},
            {**unsigned_call, "id": signed_call.id},
            output,
            *[unsigned_call, output] * 3,
        ],
        responses_api_request={},
        replay_reasoning=sent_to_a_model,
    )

    tool_calls: Final = chain.from_iterable(message.get("tool_calls") or () for message in messages)
    call_ids: Final = [str(call["id"]) for call in tool_calls]
    output_ids: Final = [str(message.get("tool_call_id")) for message in messages if message.get("role") == "tool"]
    assert [LONG_SIGNATURE in call_id for call_id in call_ids] == [sent_to_a_model, False, False, False]
    assert [LONG_SIGNATURE in output_id for output_id in output_ids] == [sent_to_a_model, False, False, False]


def _stored_spend_log(function_call: object) -> dict[str, object]:
    return {
        "request_id": "resp_stored",
        "call_type": "aresponses",
        "response": {"object": "response", "output": [function_call.model_dump(exclude_none=True)]},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("output_count", [1, 3])
async def test_tool_output_sent_with_previous_response_id_answers_the_stored_signed_call(output_count: int):
    function_call: Final = _responses_function_call_items(False, {})[0]
    history: Final = ResponsesSessionHandler.extend_chat_completion_message_with_spend_log_payload(
        _stored_spend_log(function_call), {"input": USER_TURN["content"]}, []
    )
    new_messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=[
            {"type": "function_call_output", "call_id": function_call.call_id, "output": f'{{"temp_c": {21 + n}}}'}
            for n in range(output_count)
        ],
        responses_api_request={},
    )

    async def stored_session(previous_response_id: str) -> ChatCompletionSession:
        return ChatCompletionSession(messages=history, litellm_session_id=None)

    request: Final = await LiteLLMCompletionResponsesConfig.async_responses_api_session_handler(
        previous_response_id="resp_stored",
        litellm_completion_request={"model": "gemini-3.5-flash", "messages": new_messages},
        instructions=None,
        session_lookup=stored_session,
    )
    contents: Final = _gemini_convert_messages_with_history(messages=request["messages"], model="gemini-3.5-flash")

    parts: Final = list(chain.from_iterable(content["parts"] for content in contents))
    calls: Final = [part for part in parts if "function_call" in part]
    responses: Final = [part["function_response"] for part in parts if "function_response" in part]
    assert [call["thoughtSignature"] for call in calls] == [LONG_SIGNATURE]
    assert [response["name"] for response in responses] == ["get_weather"]
    assert responses[0]["id"] == calls[0]["function_call"]["id"]
    tool_message_ids: Final = [
        str(message.get("tool_call_id")) for message in request["messages"] if message.get("role") == "tool"
    ]
    assert sum(LONG_SIGNATURE in tool_message_id for tool_message_id in tool_message_ids) == 1


def _gemini_tool_search_call() -> httpx.Response:
    function_call: Final = {"name": "tool_search", "args": {"query": "deploy"}}
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"functionCall": function_call, "thoughtSignature": LONG_SIGNATURE}],
                    },
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 7, "totalTokenCount": 12},
        },
    )


CLIENT_TOOL_SEARCH_TOOLS: Final = [
    {"type": "tool_search", "execution": "client"},
    {**RESPONSES_WEATHER_TOOL, "defer_loading": True},
]


@pytest.mark.parametrize("stream", [False, True])
def test_client_tool_search_call_gets_a_bounded_call_id_and_replays_its_signature(stream: bool):
    with respx.mock:
        respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_tool_search_call())
        response: Final = litellm.responses(
            model="gemini/gemini-3.5-flash",
            input=USER_TURN["content"],
            tools=CLIENT_TOOL_SEARCH_TOOLS,
            stream=stream,
            api_key="test-gemini-key",
        )
        items: Final = (
            [event.item for event in response if event.type == "response.output_item.done"]
            if isinstance(response, Iterator) and not isinstance(response, ResponsesAPIResponse)
            else response.output
        )
    search_calls: Final = [item for item in items if item.type == "tool_search_call"]
    assert len(search_calls) == 1
    assert _is_bounded(search_calls[0].call_id)

    with respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        litellm.responses(
            model="gemini/gemini-3.5-flash",
            input=[
                {"role": "user", "content": USER_TURN["content"]},
                search_calls[0].model_dump(exclude_none=True),
                {
                    "type": "tool_search_output",
                    "call_id": search_calls[0].call_id,
                    "execution": "client",
                    "status": "completed",
                    "tools": [RESPONSES_WEATHER_TOOL],
                },
            ],
            tools=CLIENT_TOOL_SEARCH_TOOLS,
            api_key="test-gemini-key",
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    sent_parts: Final = chain.from_iterable(turn["parts"] for turn in sent_body["contents"])
    function_responses: Final = [part["function_response"] for part in sent_parts if "function_response" in part]
    assert _replayed_signatures(sent_body) == [LONG_SIGNATURE]
    assert [response["name"] for response in function_responses] == ["tool_search"]


def test_responses_output_sent_before_its_signed_call_keeps_its_short_call_id():
    signed_call: Final = _responses_function_call_items(False, {})[0]
    output: Final = {"type": "function_call_output", "call_id": signed_call.call_id, "output": '{"temp_c": 21}'}
    signed_item: Final = {
        "type": "function_call",
        "id": signed_call.id,
        "call_id": signed_call.call_id,
        "name": signed_call.name,
        "arguments": signed_call.arguments,
    }

    messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=[{"role": "user", "content": USER_TURN["content"]}, output, signed_item],
        responses_api_request={},
        replay_reasoning=True,
    )

    output_ids: Final = [str(message.get("tool_call_id")) for message in messages if message.get("role") == "tool"]
    assert output_ids == [signed_call.call_id]


def _gemini_calls_sharing_a_native_id(stream: bool) -> httpx.Response:
    function_call: Final = {"name": "get_weather", "args": {"city": "Paris"}, "id": "kq1z0x7p"}
    call_parts: Final = [
        {"functionCall": function_call, "thoughtSignature": LONG_SIGNATURE},
        {"functionCall": function_call},
    ]
    text_part: Final = {"text": "Checking Paris."}
    usage: Final = {"promptTokenCount": 5, "candidatesTokenCount": 7, "totalTokenCount": 12}
    calls_chunk: Final = {"candidates": [{"content": {"role": "model", "parts": call_parts}, "index": 0}]}
    text_chunk: Final = {
        "candidates": [{"content": {"role": "model", "parts": [text_part]}, "finishReason": "STOP", "index": 0}],
        "usageMetadata": usage,
    }
    if stream:
        sse: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in (calls_chunk, text_chunk))
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
    whole: Final = {"role": "model", "parts": [*call_parts, text_part]}
    return httpx.Response(
        200, json={"candidates": [{"content": whole, "finishReason": "STOP", "index": 0}], "usageMetadata": usage}
    )


@pytest.mark.parametrize("stream", [False, True])
def test_responses_calls_whose_ids_differ_only_by_signature_keep_distinct_call_ids_in_stream_order(stream: bool):
    with respx.mock:
        respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_calls_sharing_a_native_id(stream))
        response: Final = litellm.responses(
            model="gemini/gemini-3.5-flash",
            input=USER_TURN["content"],
            tools=[RESPONSES_WEATHER_TOOL],
            stream=stream,
            api_key="test-gemini-key",
        )
        events: Final = list(response) if isinstance(response, Iterator) else []

    done_events: Final = sorted(
        (event for event in events if event.type == "response.output_item.done"), key=lambda event: event.output_index
    )
    done_items: Final = [event.item for event in done_events]
    completed: Final = [event.response for event in events if event.type == "response.completed"]
    final_output: Final = completed[0].output if stream else response.output
    final_call_ids: Final = [item.call_id for item in final_output if item.type == "function_call"]
    assert len(final_call_ids) == 2
    assert len(set(final_call_ids)) == 2
    assert all(_is_bounded(call_id) for call_id in final_call_ids)
    if stream:
        assert [item.type for item in done_items] == [item.type for item in final_output]
        assert [item.call_id for item in done_items if item.type == "function_call"] == final_call_ids


@pytest.mark.parametrize("requested_value", ["false", "False", 0])
def test_request_setting_given_as_a_string_or_number_keeps_ids_bounded(requested_value: object):
    tool_calls, _ = _returned_tool_calls(None, False, {"thought_signature_in_tool_call_id": requested_value})

    assert _is_bounded(tool_calls[0]["id"])
    assert tool_calls[0]["provider_specific_fields"]["thought_signature"] == LONG_SIGNATURE


async def _complete(use_async: bool, **request_params: object) -> litellm.ModelResponse:
    request: Final = {
        "model": "gemini/gemini-3.5-flash",
        "messages": [USER_TURN],
        "tools": [WEATHER_TOOL],
        "api_key": "test-gemini-key",
        **request_params,
    }
    return await litellm.acompletion(**request) if use_async else litellm.completion(**request)


@pytest.mark.parametrize("use_async", [False, True])
async def test_request_setting_that_is_not_a_boolean_answers_400(use_async: bool):
    with respx.mock(assert_all_called=False):
        respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_response(None, False))
        with pytest.raises(litellm.BadRequestError, match="thought_signature_in_tool_call_id") as raised:
            await _complete(use_async, thought_signature_in_tool_call_id="maybe")

    assert raised.value.status_code == 400


@pytest.mark.parametrize("use_async", [False, True])
async def test_request_setting_that_is_not_a_boolean_is_dropped_under_drop_params(
    use_async: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_response(None, False))
        response: Final = await _complete(use_async, thought_signature_in_tool_call_id="maybe", drop_params=True)

    tool_call_id: Final = response.choices[0].message.tool_calls[0].id
    assert get_thought_signature_from_tool({"id": tool_call_id}) == LONG_SIGNATURE


@pytest.mark.parametrize("configured_value", ["false", "False", 0, False])
def test_deployment_setting_given_as_a_string_or_number_keeps_ids_bounded(configured_value: object):
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gemini-agentcore",
                "litellm_params": {
                    "model": "gemini/gemini-3.5-flash",
                    "api_key": "test-gemini-key",
                    "thought_signature_in_tool_call_id": configured_value,
                },
            }
        ]
    )
    with respx.mock:
        respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_response(None, False))
        response: Final = router.completion(model="gemini-agentcore", messages=[USER_TURN], tools=[WEATHER_TOOL])

    assert _is_bounded(response.choices[0].message.tool_calls[0].id)


def test_deployment_setting_rejects_a_value_that_is_not_a_boolean():
    with pytest.raises(ValueError, match="thought_signature_in_tool_call_id"):
        litellm.Router(
            model_list=[
                {
                    "model_name": "gemini-agentcore",
                    "litellm_params": {
                        "model": "gemini/gemini-3.5-flash",
                        "thought_signature_in_tool_call_id": "maybe",
                    },
                }
            ]
        )


def test_deployment_setting_survives_a_request_value_that_drop_params_drops():
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gemini-agentcore",
                "litellm_params": {
                    "model": "gemini/gemini-3.5-flash",
                    "api_key": "test-gemini-key",
                    "thought_signature_in_tool_call_id": False,
                },
            }
        ]
    )
    with respx.mock:
        respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_response(None, False))
        response: Final = router.completion(
            model="gemini-agentcore",
            messages=[USER_TURN],
            tools=[WEATHER_TOOL],
            thought_signature_in_tool_call_id="maybe",
            drop_params=True,
        )

    assert _is_bounded(response.choices[0].message.tool_calls[0].id)


def test_responses_request_setting_that_is_not_a_boolean_answers_400():
    with pytest.raises(litellm.BadRequestError, match="thought_signature_in_tool_call_id") as raised:
        _responses_function_call_items(False, {"thought_signature_in_tool_call_id": "maybe"})

    assert raised.value.status_code == 400


def test_responses_request_setting_that_is_not_a_boolean_is_dropped_under_drop_params():
    function_calls: Final = _responses_function_call_items(
        False, {"thought_signature_in_tool_call_id": "maybe", "drop_params": True}
    )

    assert len(function_calls) == 1
    assert get_thought_signature_from_tool({"id": function_calls[0].id}) == LONG_SIGNATURE


@pytest.mark.parametrize("drop_params", [False, True])
async def test_messages_request_setting_that_is_not_a_boolean_follows_drop_params(
    drop_params: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=False) as mocked:
        mocked.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_response(None, False))
        request: Final = litellm.anthropic.messages.acreate(
            max_tokens=256,
            messages=[USER_TURN],
            model="gemini/gemini-3.5-flash",
            tools=[ANTHROPIC_WEATHER_TOOL],
            api_key="test-gemini-key",
            thought_signature_in_tool_call_id="maybe",
            drop_params=drop_params,
        )
        if not drop_params:
            with pytest.raises(litellm.BadRequestError, match="thought_signature_in_tool_call_id"):
                await request
            return
        response: Final = await request

    tool_uses: Final = [block for block in response["content"] if block["type"] == "tool_use"]
    assert len(tool_uses) == 1


def test_setting_that_is_not_a_boolean_is_ignored_where_nothing_reads_it():
    embedding_vector: Final = [0.25, 0.5]
    with respx.mock:
        route: Final = respx.post("https://api.openai.com/v1/embeddings").mock(
            return_value=httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": embedding_vector}],
                    "model": "text-embedding-3-small",
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        )
        response: Final = litellm.embedding(
            model="openai/text-embedding-3-small",
            input=["hi"],
            api_key="test-openai-key",
            thought_signature_in_tool_call_id="maybe",
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    assert response.data[0]["embedding"] == embedding_vector
    assert "thought_signature_in_tool_call_id" not in sent_body


TIME_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_time", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
}


@pytest.mark.parametrize(
    "tool_call_ids",
    [
        ("call_1__thought__S1", "call_1__thought__S2"),
        ("__thought__S1", "__thought__S2"),
    ],
)
def test_tool_results_keep_their_own_names_when_tool_call_ids_share_a_prefix(tool_call_ids: tuple[str, str]):
    called_tools: Final = (("get_weather", tool_call_ids[0]), ("get_time", tool_call_ids[1]))
    with respx.mock:
        route: Final = respx.post(url__regex=GEMINI_URL_PATTERN).mock(return_value=_gemini_answer())
        litellm.completion(
            model="gemini/gemini-3.5-flash",
            messages=[
                USER_TURN,
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": '{"city": "Paris"}'},
                        }
                        for name, call_id in called_tools
                    ],
                },
                *(
                    {"role": "tool", "tool_call_id": call_id, "content": f'{{"{name}": 1}}'}
                    for name, call_id in called_tools
                ),
            ],
            tools=[WEATHER_TOOL, TIME_TOOL],
            api_key="test-gemini-key",
        )
        sent_body: Final = json.loads(route.calls.last.request.content)

    parts: Final = chain.from_iterable(turn["parts"] for turn in sent_body["contents"])
    sent_names: Final = [part["function_response"]["name"] for part in parts if "function_response" in part]
    assert sent_names == ["get_weather", "get_time"]
