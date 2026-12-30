import asyncio
import base64
import binascii
import datetime
import itertools
import json
import re
import struct
import threading
import time
import urllib.parse
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import pytest
import respx
from botocore.credentials import Credentials

import litellm
from litellm import AmazonInvokeConfig
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import _get_provider_request_id
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.bedrock.application_inference_profile import FIRST_LOOKUP_WAIT_SECONDS, PROFILE_LOOKUP_TIMEOUT
from litellm.llms.bedrock.chat import inference_profile_pricing
from litellm.llms.bedrock.chat.inference_profile_pricing import application_profile_pricing
from litellm.llms.bedrock.chat.invoke_handler import (
    AmazonAnthropicClaudeStreamDecoder,
    AmazonOpenAICompatibleStreamDecoder,
    AWSEventStreamDecoder,
    _stream_decoder,
    make_call,
    make_sync_call,
    response_format_schema_from_request,
)
from litellm.llms.bedrock.common_utils import BedrockError, get_bedrock_stream_event_statuses
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.custom_httpx.stream_close import aclose_if_supported
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.types.llms.bedrock import BedrockInvokeNovaRequest
from litellm.litellm_core_utils import model_cost_table
from litellm.types.utils import CredentialItem, ModelResponseStream
from tests.unit.llms.bedrock.slow_upstream import (
    STREAM_TIMEOUT_SECONDS,
    slow_upstream_answer,
    slow_upstream_async_client,
    slow_upstream_sync_client,
)


@pytest.fixture
def bedrock_transformer() -> AmazonInvokeConfig:
    return AmazonInvokeConfig()


def test_transform_thinking_blocks_unwraps_converse_redacted_content_to_claude_native_data():
    """Converse streams Claude's redacted data base64-wrapped. Handing it out as is made the Anthropic API and
    Bedrock Invoke 400 with "Invalid `data` in `redacted_thinking` block" when the history was replayed there."""
    native_data: Final = "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3rAFBa8cr3qpP"
    decoder: Final = AWSEventStreamDecoder(model="test")

    thinking_blocks: Final = decoder.translate_thinking_blocks(
        {"redactedContent": base64.b64encode(native_data.encode()).decode()}
    )

    assert thinking_blocks == [{"type": "redacted_thinking", "data": native_data, "index": 0}]


def test_converse_reasoning_deltas_index_thinking_blocks_by_reasoning_block_for_the_openai_sdk():
    """The OpenAI SDK's `.stream()` accumulator needs a list-position `index` on every streamed `thinking_blocks`
    entry, stable across one reasoning block's fragments and sequential across blocks even when a text block sits
    between them (Converse `contentBlockIndex` 0 and 2 become thinking indexes 0 and 1)"""
    decoder: Final = AWSEventStreamDecoder(model="test")
    chunks: Final = (
        {"delta": {"reasoningContent": {"text": "Step 1. "}}, "contentBlockIndex": 0},
        {"delta": {"reasoningContent": {"text": "Step 2."}}, "contentBlockIndex": 0},
        {"delta": {"reasoningContent": {"signature": "sig-a"}}, "contentBlockIndex": 0},
        {"delta": {"text": "Paris"}, "contentBlockIndex": 1},
        {"delta": {"reasoningContent": {"text": "Step 3."}}, "contentBlockIndex": 2},
        {"delta": {"reasoningContent": {"signature": "sig-b"}}, "contentBlockIndex": 2},
    )

    deltas: Final = tuple(decoder.chunk_parser(chunk).choices[0].delta for chunk in chunks)
    streamed: Final = tuple(block for delta in deltas for block in (getattr(delta, "thinking_blocks", None) or []))

    assert streamed == (
        {"type": "thinking", "thinking": "Step 1. ", "index": 0},
        {"type": "thinking", "thinking": "Step 2.", "index": 0},
        {"type": "thinking", "thinking": "", "signature": "sig-a", "index": 0},
        {"type": "thinking", "thinking": "Step 3.", "index": 1, "text_offset": 5},
        {"type": "thinking", "thinking": "", "signature": "sig-b", "index": 1},
    )


def test_transform_tool_calls_index():
    chunks = [
        {
            "delta": {"text": "Certainly! I can help you with the"},
            "contentBlockIndex": 0,
        },
        {
            "delta": {"text": " current weather and time in Tokyo."},
            "contentBlockIndex": 0,
        },
        {"delta": {"text": " To get this information, I'll"}, "contentBlockIndex": 0},
        {"delta": {"text": " need to use two"}, "contentBlockIndex": 0},
        {"delta": {"text": " different tools: one"}, "contentBlockIndex": 0},
        {"delta": {"text": " for the weather and one for"}, "contentBlockIndex": 0},
        {"delta": {"text": " the time. Let me fetch"}, "contentBlockIndex": 0},
        {"delta": {"text": " that data for you."}, "contentBlockIndex": 0},
        {
            "start": {
                "toolUse": {
                    "toolUseId": "tooluse_JX1wqyUvRjyTcVSg_6-JwA",
                    "name": "Weather_Tool",
                }
            },
            "contentBlockIndex": 1,
        },
        {"delta": {"toolUse": {"input": ""}}, "contentBlockIndex": 1},
        {"delta": {"toolUse": {"input": '{"locatio'}}, "contentBlockIndex": 1},
        {"delta": {"toolUse": {"input": 'n": "Toky'}}, "contentBlockIndex": 1},
        {"delta": {"toolUse": {"input": 'o"}'}}, "contentBlockIndex": 1},
        {
            "start": {
                "toolUse": {
                    "toolUseId": "tooluse_rxDBNjDMQ-mqA-YOp9_3cQ",
                    "name": "Query_Time_Tool",
                }
            },
            "contentBlockIndex": 2,
        },
        {"delta": {"toolUse": {"input": ""}}, "contentBlockIndex": 2},
        {"delta": {"toolUse": {"input": '{"locati'}}, "contentBlockIndex": 2},
        {"delta": {"toolUse": {"input": 'on"'}}, "contentBlockIndex": 2},
        {"delta": {"toolUse": {"input": ': "Tokyo"}'}}, "contentBlockIndex": 2},
        {"stopReason": "tool_use"},
    ]
    decoder = AWSEventStreamDecoder(model="test")
    parsed_chunks = []
    for chunk in chunks:
        parsed_chunk = decoder.chunk_parser(chunk)
        parsed_chunks.append(parsed_chunk)
    tool_call_chunks1 = parsed_chunks[8:12]
    tool_call_chunks2 = parsed_chunks[13:17]
    for tool_call_hunk in tool_call_chunks1:
        tool_call_hunk_dict = tool_call_hunk.model_dump()
        for tool_call in tool_call_hunk_dict["choices"][0]["delta"]["tool_calls"]:
            assert tool_call["index"] == 0
    for tool_call_hunk in tool_call_chunks2:
        tool_call_hunk_dict = tool_call_hunk.model_dump()
        for tool_call in tool_call_hunk_dict["choices"][0]["delta"]["tool_calls"]:
            assert tool_call["index"] == 1


def test_transform_tool_calls_index_with_optional_arg_func():
    chunks = [
        {
            "contentBlockIndex": 0,
            "delta": {"text": "To"},
            "p": "abcdefghijklmnopqrstuv",
        },
        {
            "contentBlockIndex": 0,
            "delta": {"text": " get the current time, I"},
            "p": "abcdefghijklmnopqrstuvwxyzABCD",
        },
        {
            "contentBlockIndex": 0,
            "delta": {"text": ' can use the "get_time"'},
            "p": "abcdefghijkl",
        },
        {
            "contentBlockIndex": 0,
            "delta": {"text": " function. Since the user"},
            "p": "abcdefghijkl",
        },
        {
            "contentBlockIndex": 0,
            "delta": {"text": " didn't specify whether"},
            "p": "abcdefghijklmnopqrstuvw",
        },
        {
            "contentBlockIndex": 0,
            "delta": {"text": " they want UTC time or local time,"},
            "p": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUV",
        },
        {
            "contentBlockIndex": 0,
            "delta": {"text": " I'll assume they"},
            "p": "abcdefghijkl",
        },
        {
            "contentBlockIndex": 0,
            "delta": {"text": " want the local time. Here's"},
            "p": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMN",
        },
        {
            "contentBlockIndex": 0,
            "delta": {"text": " how I"},
            "p": "abcdefghijklmnopqrstuvw",
        },
        {
            "contentBlockIndex": 0,
            "delta": {"text": "'ll make the function call:"},
            "p": "abcdefghijklmnopqrstuvwxyzAB",
        },
        {
            "contentBlockIndex": 0,
            "p": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
        },
        {
            "contentBlockIndex": 1,
            "p": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNO",
            "start": {
                "toolUse": {
                    "name": "get_time",
                    "toolUseId": "tooluse_htgmgeJATsKTl4s_LW77sQ",
                }
            },
        },
        {
            "contentBlockIndex": 1,
            "delta": {"toolUse": {"input": ""}},
            "p": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUV",
        },
        {"contentBlockIndex": 1, "p": "abcdefghijklmnopqrstuvw"},
        {"p": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJK", "stopReason": "tool_use"},
    ]
    decoder = AWSEventStreamDecoder(model="test")
    parsed_chunks = []
    for chunk in chunks:
        parsed_chunk = decoder.chunk_parser(chunk)
        parsed_chunks.append(parsed_chunk)
    tool_call_chunks = parsed_chunks[11:14]
    for tool_call_hunk in tool_call_chunks:
        tool_call_hunk_dict = tool_call_hunk.model_dump()
        for tool_call in tool_call_hunk_dict["choices"][0]["delta"]["tool_calls"]:
            assert tool_call["index"] == 0


def test_bedrock_converse_streaming_consistent_id():
    """
    Tests that all chunks in a Bedrock Converse stream response share the same ID,
    capturing the ID from the initial 'messageStart' event.
    """
    # Simulate a realistic Bedrock Converse stream
    native_conversation_id = "a1b2c3d4-e5f6-7890-1234-56789abcdef0"
    mock_stream_chunks = [
        {
            "messageStart": {
                "conversationId": native_conversation_id,
                "role": "assistant",
            }
        },
        {"delta": {"text": "Hello"}, "contentBlockIndex": 0},
        {"delta": {"text": " world!"}, "contentBlockIndex": 0},
        {"stopReason": "stop"},
    ]

    decoder = AWSEventStreamDecoder(model="bedrock/anthropic.claude-3-sonnet-v1:0")

    # Process each chunk and collect the parsed responses
    parsed_responses = []
    for chunk in mock_stream_chunks:
        parsed_responses.append(decoder.converse_chunk_parser(chunk))

    # Verify that all parsed responses have the same, non-null ID derived from the native ID
    assert len(parsed_responses) > 1, "Should have processed multiple chunks"

    expected_id = f"chatcmpl-{native_conversation_id}"

    for response in parsed_responses:
        assert response.id == expected_id, "All chunk IDs must match the one captured from the messageStart event"


def test_converse_stream_citation_annotations_match_non_streaming_response():
    """Regression LIT-11832: ConverseStream sends a cited block as a citation delta followed by
    text deltas. The streamed content and annotations must equal the non-streaming translation."""
    first_citation: Final = {
        "title": "About XX",
        "source": "https://www.xx.com/about",
        "sourceContent": [{"text": "XX makes calls to Bedrock via LiteLLM."}],
        "location": {"searchResultLocation": {"searchResultIndex": 0, "start": 0, "end": 1}},
    }
    second_citation: Final = {
        "title": "About XX",
        "source": "https://www.xx.com/about",
        "sourceContent": [{"text": "It uses passthrough APIs."}],
        "location": {"searchResultLocation": {"searchResultIndex": 0, "start": 1, "end": 2}},
    }
    stream_events: Final = [
        {"delta": {"text": "Based on the documentation"}, "contentBlockIndex": 0},
        {"delta": {"text": ": "}, "contentBlockIndex": 0},
        {"contentBlockIndex": 0},
        {"delta": {"citation": first_citation}, "contentBlockIndex": 1},
        {"delta": {"text": "XX makes calls to Bedrock via"}, "contentBlockIndex": 1},
        {"delta": {"text": " LiteLLM"}, "contentBlockIndex": 1},
        {"contentBlockIndex": 1},
        {"delta": {"text": ", and "}, "contentBlockIndex": 2},
        {"contentBlockIndex": 2},
        {"delta": {"citation": second_citation}, "contentBlockIndex": 3},
        {"delta": {"text": "it uses passthrough"}, "contentBlockIndex": 3},
        {"delta": {"text": " APIs"}, "contentBlockIndex": 3},
        {"contentBlockIndex": 3},
        {"delta": {"text": "."}, "contentBlockIndex": 4},
        {"contentBlockIndex": 4},
        {"stopReason": "end_turn"},
    ]
    non_streaming_content: Final = [
        {"text": "Based on the documentation: "},
        {
            "citationsContent": {
                "content": [{"text": "XX makes calls to Bedrock via LiteLLM"}],
                "citations": [first_citation],
            }
        },
        {"text": ", and "},
        {"citationsContent": {"content": [{"text": "it uses passthrough APIs"}], "citations": [second_citation]}},
        {"text": "."},
    ]

    decoder: Final = AWSEventStreamDecoder(model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0")
    deltas: Final = [decoder.converse_chunk_parser(event).choices[0].delta for event in stream_events]
    streamed_content: Final = "".join(delta.content or "" for delta in deltas)
    streamed_annotations: Final = list(
        itertools.chain.from_iterable(getattr(delta, "annotations", None) or [] for delta in deltas)
    )

    non_streaming: Final = (
        litellm.AmazonConverseConfig()
        ._transform_response(
            model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            response=httpx.Response(
                200,
                json={
                    "output": {"message": {"role": "assistant", "content": non_streaming_content}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                },
            ),
            model_response=litellm.ModelResponse(),
            stream=False,
            logging_obj=None,
            optional_params={},
            api_key=None,
            data=None,
            messages=[],
            encoding=None,
        )
        .choices[0]
        .message
    )

    assert streamed_content == non_streaming.content
    assert streamed_annotations == non_streaming.annotations
    assert [
        streamed_content[a["url_citation"]["start_index"] : a["url_citation"]["end_index"]]
        for a in streamed_annotations
    ] == ["XX makes calls to Bedrock via LiteLLM", "it uses passthrough APIs"]


def test_converse_stream_text_less_web_citations_span_the_text_before_them():
    """Regression LIT-11833: Nova web grounding streams each citation in its own content block with no
    text, right after the text block it supports. Streamed annotations must span that text and match
    the non-streaming translation."""
    first_url: Final = {"location": {"web": {"url": "https://a.example.com/x", "domain": "a.example.com"}}}
    second_url: Final = {"location": {"web": {"url": "https://b.example.com/y", "domain": "b.example.com"}}}
    stream_events: Final = [
        {"delta": {"text": "The latest stable"}, "contentBlockIndex": 0},
        {"delta": {"text": " version is 3.15.3"}, "contentBlockIndex": 0},
        {"contentBlockIndex": 0},
        {"delta": {"citation": first_url}, "contentBlockIndex": 1},
        {"delta": {"citation": second_url}, "contentBlockIndex": 1},
        {"contentBlockIndex": 1},
        {"delta": {"text": ". It adds"}, "contentBlockIndex": 2},
        {"delta": {"text": " lazy imports"}, "contentBlockIndex": 2},
        {"contentBlockIndex": 2},
        {"delta": {"citation": second_url}, "contentBlockIndex": 3},
        {"contentBlockIndex": 3},
        {"delta": {"text": "."}, "contentBlockIndex": 4},
        {"contentBlockIndex": 4},
        {"stopReason": "end_turn"},
    ]
    non_streaming_content: Final = [
        {"text": "The latest stable version is 3.15.3"},
        {"citationsContent": {"citations": [first_url, second_url]}},
        {"text": ". It adds lazy imports"},
        {"citationsContent": {"citations": [second_url]}},
        {"text": "."},
    ]

    decoder: Final = AWSEventStreamDecoder(model="bedrock/us.amazon.nova-2-lite-v1:0")
    deltas: Final = [decoder.converse_chunk_parser(event).choices[0].delta for event in stream_events]
    streamed_content: Final = "".join(delta.content or "" for delta in deltas)
    streamed_annotations: Final = list(
        itertools.chain.from_iterable(getattr(delta, "annotations", None) or [] for delta in deltas)
    )

    non_streaming: Final = (
        litellm.AmazonConverseConfig()
        ._transform_response(
            model="bedrock/us.amazon.nova-2-lite-v1:0",
            response=httpx.Response(
                200,
                json={
                    "output": {"message": {"role": "assistant", "content": non_streaming_content}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                },
            ),
            model_response=litellm.ModelResponse(),
            stream=False,
            logging_obj=None,
            optional_params={},
            api_key=None,
            data=None,
            messages=[],
            encoding=None,
        )
        .choices[0]
        .message
    )

    assert streamed_content == non_streaming.content
    assert streamed_annotations == non_streaming.annotations
    assert [
        (streamed_content[a["url_citation"]["start_index"] : a["url_citation"]["end_index"]], a["url_citation"]["url"])
        for a in streamed_annotations
    ] == [
        ("The latest stable version is 3.15.3", "https://a.example.com/x"),
        ("The latest stable version is 3.15.3", "https://b.example.com/y"),
        (". It adds lazy imports", "https://b.example.com/y"),
    ]


def test_converse_streaming_usage_uses_provider_thinking_tokens():
    """Regression LIT-5714: the messageStop event carries provider thinking tokens
    under ``additionalModelResponseFields``; the usage chunk must report them instead
    of a token_counter estimate."""
    chunks = [
        {
            "contentBlockIndex": 0,
            "delta": {"reasoningContent": {"text": "thinking about it"}},
        },
        {
            "stopReason": "end_turn",
            "additionalModelResponseFields": {"usage": {"output_tokens_details": {"thinking_tokens": 1033}}},
        },
        {"usage": {"inputTokens": 40, "outputTokens": 3002, "totalTokens": 3042}},
    ]

    decoder = AWSEventStreamDecoder(model="bedrock/anthropic.claude-opus-4-7")
    parsed = [decoder.converse_chunk_parser(chunk) for chunk in chunks]

    usage = parsed[-1].usage
    assert usage.completion_tokens_details.reasoning_tokens == 1033


@pytest.mark.asyncio
async def test_make_call_does_not_rechunk_stream_by_default():
    """Re-chunking the event stream into fixed 1024-byte blocks holds small
    early events (messageStart, contentBlockStart) in httpx's ByteChunker until
    1024 bytes accumulate, delaying time-to-first-chunk by the whole generation
    when Bedrock trickles bytes (e.g. buffered tool-use streams)."""
    response = MagicMock()
    response.status_code = 200
    client = MagicMock()
    client.post = AsyncMock(return_value=response)

    await make_call(
        client=client,
        api_base="https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-sonnet-4-6/converse-stream",
        headers={},
        data="{}",
        model="anthropic.claude-sonnet-4-6",
        messages=[],
        logging_obj=MagicMock(),
    )

    response.aiter_bytes.assert_called_once_with(chunk_size=None)


@pytest.mark.asyncio
async def test_make_call_honors_explicit_stream_chunk_size():
    response = MagicMock()
    response.status_code = 200
    client = MagicMock()
    client.post = AsyncMock(return_value=response)

    await make_call(
        client=client,
        api_base="https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-sonnet-4-6/converse-stream",
        headers={},
        data="{}",
        model="anthropic.claude-sonnet-4-6",
        messages=[],
        logging_obj=MagicMock(),
        stream_chunk_size=2048,
    )

    response.aiter_bytes.assert_called_once_with(chunk_size=2048)


def test_make_sync_call_does_not_rechunk_stream_by_default():
    response = MagicMock()
    response.status_code = 200
    client = MagicMock()
    client.post = MagicMock(return_value=response)

    make_sync_call(
        client=client,
        api_base="https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-sonnet-4-6/converse-stream",
        headers={},
        data="{}",
        signed_json_body=None,
        model="anthropic.claude-sonnet-4-6",
        messages=[],
        logging_obj=MagicMock(),
    )

    response.iter_bytes.assert_called_once_with(chunk_size=None)


def test_make_sync_call_honors_explicit_stream_chunk_size():
    response = MagicMock()
    response.status_code = 200
    client = MagicMock()
    client.post = MagicMock(return_value=response)

    make_sync_call(
        client=client,
        api_base="https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-sonnet-4-6/converse-stream",
        headers={},
        data="{}",
        signed_json_body=None,
        model="anthropic.claude-sonnet-4-6",
        messages=[],
        logging_obj=MagicMock(),
        stream_chunk_size=2048,
    )

    response.iter_bytes.assert_called_once_with(chunk_size=2048)


CONVERSE_MODEL = "anthropic.claude-sonnet-4-6"
CONVERSE_METADATA_EVENT = {
    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    "metrics": {"latencyMs": 100},
}


def _converse_stream_wrapper(events, model=CONVERSE_MODEL):
    async def bedrock_stream():
        decoder = AWSEventStreamDecoder(model=model)
        for event in events:
            yield decoder.chunk_parser(chunk_data=event)

    return CustomStreamWrapper(
        completion_stream=bedrock_stream(),
        model=model,
        custom_llm_provider="bedrock",
        logging_obj=LiteLLMLoggingObj(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=datetime.datetime.now(),
            litellm_call_id="1234",
            function_id="1234",
        ),
    )


@pytest.mark.parametrize(
    "events, expected_finish_reason",
    [
        pytest.param(
            (
                {"role": "assistant"},
                {"contentBlockIndex": 0, "delta": {"text": "Hello"}},
                {"contentBlockIndex": 0, "delta": {"text": " world"}},
                {"contentBlockIndex": 0},
                {"stopReason": "end_turn"},
                CONVERSE_METADATA_EVENT,
            ),
            "stop",
            id="text",
        ),
        pytest.param(
            (
                {"role": "assistant"},
                {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "t1", "name": "get_weather"}}},
                {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '{"city": "SF"}'}}},
                {"contentBlockIndex": 0},
                {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "t2", "name": "get_time"}}},
                {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"tz": "PT"}'}}},
                {"contentBlockIndex": 1},
                {"stopReason": "tool_use"},
                CONVERSE_METADATA_EVENT,
            ),
            "tool_calls",
            id="multiple_tool_calls",
        ),
        pytest.param(
            (
                {"role": "assistant"},
                {"contentBlockIndex": 0, "start": {}},
                {"contentBlockIndex": 0, "delta": {"text": "Let me check."}},
                {"contentBlockIndex": 0},
                {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "t1", "name": "get_weather"}}},
                {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"city": "SF"}'}}},
                {"contentBlockIndex": 1},
                {"stopReason": "tool_use"},
                CONVERSE_METADATA_EVENT,
            ),
            "tool_calls",
            id="text_then_tool_call",
        ),
        pytest.param(
            (
                {"role": "assistant"},
                {"contentBlockIndex": 0, "start": {}},
                {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "thinking hard"}}},
                {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "sig123"}}},
                {"contentBlockIndex": 0},
                {"contentBlockIndex": 1, "start": {}},
                {"contentBlockIndex": 1, "delta": {"text": "Answer"}},
                {"contentBlockIndex": 1},
                {"stopReason": "end_turn"},
                CONVERSE_METADATA_EVENT,
            ),
            "stop",
            id="reasoning_then_text",
        ),
    ],
)
@pytest.mark.asyncio
async def test_converse_stream_ends_on_finish_reason_chunk(events, expected_finish_reason):
    """The usage-only metadata event Bedrock sends after messageStop must not reach the caller as an extra
    assistant delta following the finish_reason chunk."""
    wrapper = _converse_stream_wrapper(events)

    chunks = [chunk async for chunk in wrapper]

    finish_reasons = [choice.finish_reason for chunk in chunks for choice in chunk.choices if choice.finish_reason]
    assert finish_reasons == [expected_finish_reason]
    assert chunks[-1].choices[0].finish_reason == expected_finish_reason, (
        f"stream must end on the finish_reason chunk, got trailing {chunks[-1].model_dump(exclude_none=True)}"
    )
    roles = [choice.delta.role for chunk in chunks for choice in chunk.choices if choice.delta.role]
    assert roles == ["assistant"]
    assert any(getattr(chunk, "usage", None) is not None for chunk in wrapper.chunks)


@pytest.mark.asyncio
async def test_nova_invoke_stream_reports_bedrock_usage_and_finish_reason():
    """InvokeModel Nova wraps every Converse event under its event-type key and reports usage
    without ``totalTokens``; the stream must end on Bedrock's finish reason and surface the
    cached tokens instead of a token-count estimate."""
    events = (
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"delta": {"text": "OK"}, "contentBlockIndex": 0}},
        {"contentBlockDelta": {"delta": {"text": "."}, "contentBlockIndex": 0}},
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "end_turn"}},
        {
            "metadata": {
                "usage": {
                    "inputTokens": 5,
                    "outputTokens": 3,
                    "cacheReadInputTokenCount": 12262,
                    "cacheWriteInputTokenCount": 0,
                },
                "metrics": {},
                "trace": {},
            }
        },
    )
    wrapper = _converse_stream_wrapper(events, model="bedrock/invoke/us.amazon.nova-pro-v1:0")

    chunks = [chunk async for chunk in wrapper]

    assert "".join(choice.delta.content or "" for chunk in chunks for choice in chunk.choices) == "OK."
    finish_reasons = [choice.finish_reason for chunk in chunks for choice in chunk.choices if choice.finish_reason]
    assert finish_reasons == ["stop"]
    assert chunks[-1].choices[0].finish_reason == "stop"
    usages = [chunk.usage for chunk in wrapper.chunks if getattr(chunk, "usage", None) is not None]
    assert len(usages) == 1
    assert usages[0].prompt_tokens == 12267
    assert usages[0].prompt_tokens_details.cached_tokens == 12262
    assert usages[0].completion_tokens == 3
    assert usages[0].total_tokens == 12270


def test_nova_invoke_remove_empty_system_messages():
    """Test that _remove_empty_system_messages removes empty system list."""
    input_request = BedrockInvokeNovaRequest(
        messages=[{"content": [{"text": "Hello"}], "role": "user"}],
        system=[],
        inferenceConfig={"temperature": 0.7},
    )

    litellm.AmazonInvokeNovaConfig()._remove_empty_system_messages(input_request)

    assert "system" not in input_request
    assert "messages" in input_request
    assert "inferenceConfig" in input_request


def test_nova_invoke_filter_allowed_fields():
    """
    Test that _filter_allowed_fields only keeps fields defined in BedrockInvokeNovaRequest.

    Nova Invoke does not allow `additionalModelRequestFields` and `additionalModelResponseFieldPaths` in the request body.
    This test ensures that these fields are not included in the request body.
    """
    _input_request = {
        "messages": [{"content": [{"text": "Hello"}], "role": "user"}],
        "system": [{"text": "System prompt"}],
        "inferenceConfig": {"temperature": 0.7},
        "additionalModelRequestFields": {"this": "should be removed"},
        "additionalModelResponseFieldPaths": ["this", "should", "be", "removed"],
    }

    input_request = BedrockInvokeNovaRequest(**_input_request)

    result = litellm.AmazonInvokeNovaConfig()._filter_allowed_fields(input_request)

    assert "additionalModelRequestFields" not in result
    assert "additionalModelResponseFieldPaths" not in result
    assert "messages" in result
    assert "system" in result
    assert "inferenceConfig" in result


def test_nova_invoke_streaming_chunk_parsing():
    """
    Test that the AWSEventStreamDecoder correctly handles Nova's /bedrock/invoke/ streaming format
    where content is nested under 'contentBlockDelta'.
    """
    from litellm.llms.bedrock.chat.invoke_handler import AWSEventStreamDecoder

    # Initialize the decoder with a Nova model
    decoder = AWSEventStreamDecoder(model="bedrock/invoke/us.amazon.nova-micro-v1:0")

    # Test case 1: Text content in contentBlockDelta
    nova_text_chunk = {
        "contentBlockDelta": {
            "delta": {"text": "Hello, how can I help?"},
            "contentBlockIndex": 0,
        }
    }
    result = decoder.chunk_parser(nova_text_chunk)
    assert result.choices[0].delta.content == "Hello, how can I help?"
    assert result.choices[0].index == 0
    assert not result.choices[0].finish_reason
    assert result.choices[0].delta.tool_calls is None

    # Test case 2: Tool use start in contentBlockDelta
    nova_tool_start_chunk = {
        "contentBlockDelta": {
            "start": {"toolUse": {"name": "get_weather", "toolUseId": "tool_1"}},
            "contentBlockIndex": 1,
        }
    }
    result = decoder.chunk_parser(nova_tool_start_chunk)
    assert result.choices[0].delta.content == ""
    assert result.choices[0].index == 0
    assert result.choices[0].delta.tool_calls is not None
    assert result.choices[0].delta.tool_calls[0].type == "function"
    assert result.choices[0].delta.tool_calls[0].function.name == "get_weather"
    assert result.choices[0].delta.tool_calls[0].id == "tool_1"

    # Test case 3: Tool use arguments in contentBlockDelta
    nova_tool_args_chunk = {
        "contentBlockDelta": {
            "delta": {"toolUse": {"input": '{"location": "New York"}'}},
            "contentBlockIndex": 2,
        }
    }
    result = decoder.chunk_parser(nova_tool_args_chunk)
    assert result.choices[0].delta.content == ""
    assert result.choices[0].index == 0
    assert result.choices[0].delta.tool_calls is not None
    assert result.choices[0].delta.tool_calls[0].function.arguments == '{"location": "New York"}'

    # Test case 4: Stop reason in contentBlockDelta
    nova_stop_chunk = {
        "contentBlockDelta": {
            "stopReason": "tool_use",
        }
    }
    result = decoder.chunk_parser(nova_stop_chunk)
    print(result)
    assert result.choices[0].finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_converse_stream_still_emits_guardrail_trace_after_finish_reason():
    """Guardrail metadata events carry a trace payload alongside usage; that chunk must still reach the caller
    after the finish_reason chunk, as it did before the regression."""
    trace = {"guardrail": {"inputAssessment": {"g1": {}}}}
    events = (
        {"role": "assistant"},
        {"contentBlockIndex": 0, "delta": {"text": "Hello"}},
        {"contentBlockIndex": 0},
        {"stopReason": "end_turn"},
        {**CONVERSE_METADATA_EVENT, "trace": trace},
    )
    wrapper = _converse_stream_wrapper(events)

    chunks = [chunk async for chunk in wrapper]

    finish_reasons = [choice.finish_reason for chunk in chunks for choice in chunk.choices if choice.finish_reason]
    assert finish_reasons == ["stop"]
    assert chunks[-1].provider_specific_fields == {"trace": trace}
    assert chunks[-1].choices[0].delta.content == ""
    assert chunks[-1].choices[0].delta.role == "assistant"


def test_invoke_streaming_forwards_bedrock_response_headers():
    response = MagicMock()
    response.status_code = 200
    response.iter_bytes = MagicMock(return_value=iter([]))
    response.headers = httpx.Headers({"x-amzn-requestid": "req-789"})
    client = HTTPHandler()
    client.post = MagicMock(return_value=response)

    stream = litellm.completion(
        model="bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        client=client,
        aws_access_key_id="fake",
        aws_secret_access_key="fake",
        aws_region_name="us-east-1",
    )

    assert stream._hidden_params["additional_headers"]["llm_provider-x-amzn-requestid"] == "req-789"


@pytest.mark.asyncio
async def test_async_invoke_streaming_forwards_bedrock_response_headers():
    async def _no_bytes(chunk_size=None):
        return
        yield b""

    response = MagicMock()
    response.status_code = 200
    response.aiter_bytes = _no_bytes
    response.headers = httpx.Headers({"x-amzn-requestid": "req-987"})
    client = AsyncHTTPHandler()
    client.post = AsyncMock(return_value=response)

    stream = await litellm.acompletion(
        model="bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        client=client,
        aws_access_key_id="fake",
        aws_secret_access_key="fake",
        aws_region_name="us-east-1",
    )

    assert stream._hidden_params["additional_headers"]["llm_provider-x-amzn-requestid"] == "req-987"


def _bedrock_stream_error_response(status_code: int, request_id: str) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        headers={
            "x-amzn-RequestId": request_id,
            "x-amzn-ErrorType": "InternalServerException",
        },
        text='{"message":"Amazon Bedrock is unable to process your request."}',
        request=httpx.Request("POST", "https://bedrock-runtime.us-east-1.amazonaws.com/"),
    )


def test_invoke_streaming_error_forwards_bedrock_response_headers():
    error_response = _bedrock_stream_error_response(500, "req-stream-err-1")
    client = HTTPHandler()
    client.post = MagicMock(
        side_effect=httpx.HTTPStatusError(
            "server error",
            request=error_response.request,
            response=error_response,
        )
    )

    with pytest.raises(litellm.ServiceUnavailableError) as exc_info:
        litellm.completion(
            model="bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            client=client,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
        )

    assert exc_info.value.response.headers["x-amzn-requestid"] == "req-stream-err-1"


@pytest.mark.asyncio
async def test_async_invoke_streaming_error_forwards_bedrock_response_headers():
    error_response = _bedrock_stream_error_response(500, "req-stream-err-2")
    client = AsyncHTTPHandler()
    client.post = AsyncMock(
        side_effect=httpx.HTTPStatusError(
            "server error",
            request=error_response.request,
            response=error_response,
        )
    )

    with pytest.raises(litellm.ServiceUnavailableError) as exc_info:
        await litellm.acompletion(
            model="bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            client=client,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
        )

    assert exc_info.value.response.headers["x-amzn-requestid"] == "req-stream-err-2"


def _unread_bedrock_stream_error_response(status_code: int, request_id: str) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        headers={
            "x-amzn-RequestId": request_id,
            "x-amzn-ErrorType": "InternalServerException",
        },
        stream=httpx.ByteStream(b'{"message":"Amazon Bedrock is unable to process your request."}'),
        request=httpx.Request("POST", "https://bedrock-runtime.us-east-1.amazonaws.com/"),
    )


def test_invoke_streaming_error_forwards_headers_when_body_was_never_read():
    """A retried streamed request raises HTTPStatusError over a body nobody read, so
    reading it for the error message throws and loses the request id (LIT-5428)."""
    error_response = _unread_bedrock_stream_error_response(500, "req-unread-sync")
    client = HTTPHandler()
    client.post = MagicMock(
        side_effect=httpx.HTTPStatusError(
            "server error",
            request=error_response.request,
            response=error_response,
        )
    )

    with pytest.raises(litellm.ServiceUnavailableError) as exc_info:
        litellm.completion(
            model="bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            client=client,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
        )

    assert exc_info.value.response.headers["x-amzn-requestid"] == "req-unread-sync"


@pytest.mark.asyncio
async def test_async_invoke_streaming_error_forwards_headers_when_body_was_never_read():
    error_response = _unread_bedrock_stream_error_response(500, "req-unread-async")
    client = AsyncHTTPHandler()
    client.post = AsyncMock(
        side_effect=httpx.HTTPStatusError(
            "server error",
            request=error_response.request,
            response=error_response,
        )
    )

    with pytest.raises(litellm.ServiceUnavailableError) as exc_info:
        await litellm.acompletion(
            model="bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            client=client,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
        )

    assert exc_info.value.response.headers["x-amzn-requestid"] == "req-unread-async"


def test_invoke_streaming_non_200_forwards_bedrock_response_headers():
    """A caller-supplied client that returns a failure instead of raising still reaches the
    provider's headers, and reading the streamed body for the message must not throw (LIT-5428)."""
    error_response = _unread_bedrock_stream_error_response(500, "req-non200-sync")
    client = HTTPHandler()
    client.post = MagicMock(return_value=error_response)

    with pytest.raises(litellm.ServiceUnavailableError) as exc_info:
        litellm.completion(
            model="bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            client=client,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
        )

    assert exc_info.value.response.headers["x-amzn-requestid"] == "req-non200-sync"


@pytest.mark.asyncio
async def test_async_invoke_streaming_non_200_forwards_bedrock_response_headers():
    error_response = _unread_bedrock_stream_error_response(500, "req-non200-async")
    client = AsyncHTTPHandler()
    client.post = AsyncMock(return_value=error_response)

    with pytest.raises(litellm.ServiceUnavailableError) as exc_info:
        await litellm.acompletion(
            model="bedrock/invoke/anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            client=client,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
        )

    assert exc_info.value.response.headers["x-amzn-requestid"] == "req-non200-async"


def _event_stream_frame(event_type: str, payload: bytes) -> bytes:
    return _typed_event_stream_frame(
        {":event-type": event_type, ":content-type": "application/json", ":message-type": "event"}, payload
    )


def _typed_event_stream_frame(frame_headers: Mapping[str, str], payload: bytes) -> bytes:
    def header(name: str, value: str) -> bytes:
        return bytes([len(name)]) + name.encode() + bytes([7]) + struct.pack(">H", len(value)) + value.encode()

    headers: Final = b"".join(header(name, value) for name, value in frame_headers.items())
    prelude: Final = struct.pack(">II", 12 + len(headers) + len(payload) + 4, len(headers))
    body: Final = prelude + struct.pack(">I", binascii.crc32(prelude)) + headers + payload
    return body + struct.pack(">I", binascii.crc32(body))


def _bedrock_event_stream_frame(chunk: Mapping[str, object]) -> bytes:
    return _event_stream_frame(
        "chunk", json.dumps({"bytes": base64.b64encode(json.dumps(chunk).encode()).decode()}).encode()
    )


def _converse_event_frame(event_type: str, body: Mapping[str, object]) -> bytes:
    return _event_stream_frame(event_type, json.dumps(body).encode())


def _openai_stream_chunk(delta: Mapping[str, str], finish_reason: str | None = None) -> Mapping[str, object]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "moonshot.kimi-k2-thinking",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


_MOONSHOT_RAW_STREAM: Final = b"".join(
    _bedrock_event_stream_frame(chunk)
    for chunk in (
        _openai_stream_chunk({"role": "assistant", "reasoning_content": "thinking"}),
        _openai_stream_chunk({"content": '{"city": '}),
        _openai_stream_chunk({"content": '"San Francisco"}'}),
        _openai_stream_chunk({}, "stop"),
    )
)


def _assert_moonshot_stream_content(chunks: Sequence[ModelResponseStream]) -> None:
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == '{"city": "San Francisco"}'
    assert "".join(getattr(chunk.choices[0].delta, "reasoning_content", None) or "" for chunk in chunks) == "thinking"
    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices[0].finish_reason] == ["stop"]


@pytest.fixture
def _aws_test_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")


@pytest.mark.parametrize("response_format", [None, {"type": "json_object"}])
def test_moonshot_invoke_stream_yields_openai_shaped_chunks(
    _aws_test_credentials: None, response_format: Mapping[str, str] | None
) -> None:
    raw_stream: Final = _MOONSHOT_RAW_STREAM
    response: Final = MagicMock(status_code=200, headers={})
    response.iter_bytes = lambda chunk_size=None: iter([raw_stream])
    client: Final = HTTPHandler()
    client.post = MagicMock(return_value=response)

    stream: Final = litellm.completion(
        model="bedrock/invoke/moonshot.kimi-k2-thinking",
        messages=[{"role": "user", "content": "weather as json"}],
        stream=True,
        client=client,
        **({"response_format": response_format} if response_format else {}),
    )
    _assert_moonshot_stream_content(list(stream))


@pytest.mark.asyncio
async def test_moonshot_invoke_async_stream_yields_openai_shaped_chunks(_aws_test_credentials: None) -> None:
    async def _aiter_bytes(chunk_size: int | None = None) -> AsyncIterator[bytes]:
        yield _MOONSHOT_RAW_STREAM

    response: Final = MagicMock(status_code=200, headers={})
    response.aiter_bytes = _aiter_bytes
    response.aclose = AsyncMock()
    client: Final = AsyncHTTPHandler()
    client.post = AsyncMock(return_value=response)

    stream: Final = await litellm.acompletion(
        model="bedrock/invoke/moonshot.kimi-k2-thinking",
        messages=[{"role": "user", "content": "weather as json"}],
        stream=True,
        response_format={"type": "json_object"},
        client=client,
    )

    _assert_moonshot_stream_content([chunk async for chunk in stream])
    response.aclose.assert_awaited_once()


def _openai_chat_chunk(
    model_id: str, choices: Sequence[Mapping[str, object]], usage: Mapping[str, int] | None
) -> Mapping[str, object]:
    return {
        "id": "chatcmpl-2",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model_id,
        "choices": list(choices),
        **({"usage": usage} if usage else {}),
    }


def _openai_tool_call_stream(model_id: str) -> bytes:
    tool_call_start: Final = {
        "role": "assistant",
        "tool_calls": [
            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ""}}
        ],
    }
    tool_call_arguments: Final = {"tool_calls": [{"index": 0, "function": {"arguments": '{"city": "Paris"}'}}]}
    return b"".join(
        _bedrock_event_stream_frame(_openai_chat_chunk(model_id, choices, usage))
        for choices, usage in (
            ([{"index": 0, "delta": tool_call_start, "finish_reason": None}], None),
            ([{"index": 0, "delta": tool_call_arguments, "finish_reason": None}], None),
            ([{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], None),
            ((), {"prompt_tokens": 21, "completion_tokens": 9, "total_tokens": 30}),
        )
    )


@pytest.mark.parametrize("model_id", ["qwen.qwen3-32b-v1:0", "mistral.mistral-large-3-675b-instruct"])
def test_openai_chat_body_invoke_stream_rebuilds_the_tool_call_and_usage(
    _aws_test_credentials: None, model_id: str
) -> None:
    requests: Final[list[httpx.Request]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, content=_openai_tool_call_stream(model_id))

    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handle)))
    stream: Final = litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        stream=True,
        stream_options={"include_usage": True},
        client=client,
    )
    response: Final = litellm.stream_chunk_builder(list(stream))

    body: Final = json.loads(requests[0].content)
    assert requests[0].url.raw_path.endswith(b"/invoke-with-response-stream")
    assert body["messages"] == [{"role": "user", "content": "weather in Paris"}]
    assert "prompt" not in body
    tool_call: Final = response.choices[0].message.tool_calls[0]
    assert (tool_call.function.name, tool_call.function.arguments) == ("get_weather", '{"city": "Paris"}')
    assert response.choices[0].finish_reason == "tool_calls"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (21, 9)


def _positional_tool_call_stream(model_id: str) -> bytes:
    tool_call_start: Final = {
        "role": "assistant",
        "tool_calls": [
            {"index": 0, "id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": ""}}
        ],
    }
    tool_call_arguments: Final = {
        "tool_calls": [{"index": 0, "id": "call_0", "function": {"arguments": '{"city": "Paris"}'}}]
    }
    return b"".join(
        _bedrock_event_stream_frame(_openai_chat_chunk(model_id, choices, None))
        for choices in (
            [{"index": 0, "delta": tool_call_start, "finish_reason": None}],
            [{"index": 0, "delta": tool_call_arguments, "finish_reason": None}],
            [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        )
    )


def _streamed_tool_call_ids(client: HTTPHandler, model_id: str) -> tuple[str | None, ...]:
    stream: Final = litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        stream=True,
        client=client,
    )
    tool_calls: Final = (chunk.choices[0].delta.tool_calls or () for chunk in stream if chunk.choices)
    return tuple(tool_call.id for tool_call in itertools.chain.from_iterable(tool_calls))


@pytest.mark.parametrize("model_id", ["qwen.qwen3-32b-v1:0", "mistral.mistral-large-3-675b-instruct"])
def test_openai_chat_body_invoke_stream_gives_each_call_its_own_tool_call_id(
    _aws_test_credentials: None, model_id: str
) -> None:
    client: Final = HTTPHandler(
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=_positional_tool_call_stream(model_id)))
        )
    )

    first: Final = _streamed_tool_call_ids(client, model_id)
    second: Final = _streamed_tool_call_ids(client, model_id)

    assert len(first) == 2
    assert len(set(first)) == 1
    assert "call_0" not in first
    assert set(first).isdisjoint(second)


def _truncated_frame() -> bytes:
    return _bedrock_event_stream_frame(_openai_stream_chunk({"role": "assistant"}))[:-8]


def _event_stream_headers() -> httpx.Headers:
    return httpx.Headers({"content-type": "application/vnd.amazon.eventstream", "x-amzn-RequestId": "req-empty-1"})


_UNDECODABLE_STREAM_BODIES: Final = (
    pytest.param(b"", id="empty"),
    pytest.param(b"\x00\x00\x00\x05", id="shorter-than-a-prelude"),
    pytest.param(_truncated_frame(), id="truncated-first-message"),
)


def _assert_no_events_error(error: BedrockError, body: bytes) -> None:
    assert error.status_code == 502
    assert "HTTP 200" in error.message
    assert "decoded to no events" in error.message
    assert f"{len(body)} bytes received" in error.message
    assert "application/vnd.amazon.eventstream" in error.message
    assert "req-empty-1" in error.message


@pytest.mark.parametrize("body", _UNDECODABLE_STREAM_BODIES)
def test_iter_bytes_raises_when_a_200_body_decodes_to_no_events(body: bytes) -> None:
    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")

    with pytest.raises(BedrockError) as exc_info:
        list(decoder.iter_bytes(iter([body]), response_headers=_event_stream_headers()))

    _assert_no_events_error(exc_info.value, body)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", _UNDECODABLE_STREAM_BODIES)
async def test_aiter_bytes_raises_when_a_200_body_decodes_to_no_events(body: bytes) -> None:
    async def _chunks() -> AsyncIterator[bytes]:
        yield body

    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")

    with pytest.raises(BedrockError) as exc_info:
        _ = [chunk async for chunk in decoder.aiter_bytes(_chunks(), response_headers=_event_stream_headers())]

    _assert_no_events_error(exc_info.value, body)


_NOT_AN_EVENT_STREAM_BODIES: Final = (
    pytest.param(b"<html><body>Service Unavailable</body></html>", "text/html", id="html-page"),
    pytest.param(b'{"message":"Service Unavailable"}', "application/json", id="json-body"),
    pytest.param(b"\x00" * 16, "application/vnd.amazon.eventstream", id="zero-bytes"),
)


def _assert_not_an_event_stream_error(error: BedrockError, body: bytes, content_type: str) -> None:
    assert error.status_code == 502
    assert "stopped decoding as an AWS event stream after 0 events" in error.message
    assert f"content-type='{content_type}'" in error.message
    assert f"{len(body)} bytes received" in error.message
    assert "req-empty-1" in error.message
    assert "Service Unavailable" not in error.message


@pytest.mark.parametrize(("body", "content_type"), _NOT_AN_EVENT_STREAM_BODIES)
def test_iter_bytes_raises_bad_gateway_when_a_200_body_is_not_an_event_stream(body: bytes, content_type: str) -> None:
    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")
    response_headers: Final = httpx.Headers({"content-type": content_type, "x-amzn-RequestId": "req-empty-1"})

    with pytest.raises(BedrockError) as exc_info:
        list(decoder.iter_bytes(iter([body]), response_headers=response_headers))

    _assert_not_an_event_stream_error(exc_info.value, body, content_type)


@pytest.mark.asyncio
@pytest.mark.parametrize(("body", "content_type"), _NOT_AN_EVENT_STREAM_BODIES)
async def test_aiter_bytes_raises_bad_gateway_when_a_200_body_is_not_an_event_stream(
    body: bytes, content_type: str
) -> None:
    async def _chunks() -> AsyncIterator[bytes]:
        yield body

    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")
    response_headers: Final = httpx.Headers({"content-type": content_type, "x-amzn-RequestId": "req-empty-1"})

    with pytest.raises(BedrockError) as exc_info:
        _ = [chunk async for chunk in decoder.aiter_bytes(_chunks(), response_headers=response_headers)]

    _assert_not_an_event_stream_error(exc_info.value, body, content_type)


def test_iter_bytes_raises_when_the_stream_ends_mid_message() -> None:
    decoder: Final = AmazonOpenAICompatibleStreamDecoder(model="moonshot.kimi-k2-thinking", sync_stream=True)
    stream: Final = decoder.iter_bytes(iter([_MOONSHOT_RAW_STREAM, _truncated_frame()]))

    chunks: Final = list(itertools.islice(stream, 4))
    with pytest.raises(BedrockError) as exc_info:
        next(stream)

    _assert_moonshot_stream_content(chunks)
    assert exc_info.value.status_code == 502
    assert f"{len(_truncated_frame())} undecoded bytes after 4 events" in exc_info.value.message


def test_iter_bytes_yields_a_complete_stream_without_raising() -> None:
    decoder: Final = AmazonOpenAICompatibleStreamDecoder(model="moonshot.kimi-k2-thinking", sync_stream=True)

    chunks: Final = list(decoder.iter_bytes(iter([_MOONSHOT_RAW_STREAM[:100], _MOONSHOT_RAW_STREAM[100:]])))

    _assert_moonshot_stream_content(chunks)


def _assert_empty_stream_surfaced_as_bad_gateway(error: MidStreamFallbackError) -> None:
    assert error.status_code == 502
    assert error.is_pre_first_chunk is True
    assert isinstance(error.original_exception, litellm.BadGatewayError)
    assert "decoded to no events" in str(error)
    assert "req-empty-1" in str(error)


def test_converse_stream_with_an_empty_200_body_raises_instead_of_an_empty_turn(_aws_test_credentials: None) -> None:
    response: Final = MagicMock(status_code=200, headers=_event_stream_headers())
    response.iter_bytes = lambda chunk_size=None: iter([b""])
    client: Final = HTTPHandler()
    client.post = MagicMock(return_value=response)

    with pytest.raises(MidStreamFallbackError) as exc_info:
        list(
            litellm.completion(
                model="bedrock/us.moonshotai.kimi-k3",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
                client=client,
            )
        )

    _assert_empty_stream_surfaced_as_bad_gateway(exc_info.value)


@pytest.mark.asyncio
async def test_async_converse_stream_with_an_empty_200_body_raises_instead_of_an_empty_turn(
    _aws_test_credentials: None,
) -> None:
    async def _aiter_bytes(chunk_size: int | None = None) -> AsyncIterator[bytes]:
        yield b""

    response: Final = MagicMock(status_code=200, headers=_event_stream_headers())
    response.aiter_bytes = _aiter_bytes
    response.aclose = AsyncMock()
    client: Final = AsyncHTTPHandler()
    client.post = AsyncMock(return_value=response)

    stream: Final = await litellm.acompletion(
        model="bedrock/us.moonshotai.kimi-k3",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        client=client,
    )
    with pytest.raises(MidStreamFallbackError) as exc_info:
        _ = [chunk async for chunk in stream]

    _assert_empty_stream_surfaced_as_bad_gateway(exc_info.value)


def _assert_converse_stream_text_and_finish_reason(chunks: Sequence[ModelResponseStream]) -> None:
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Streamed reply"
    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices[0].finish_reason] == ["stop"]


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_converse_streaming_completion_yields_text_and_finish_reason(
    _aws_test_credentials: None,
    async_mode: bool,
) -> None:
    event_stream_body: Final = b"".join(
        (
            _converse_event_frame("messageStart", {"role": "assistant"}),
            _converse_event_frame(
                "contentBlockDelta",
                {"contentBlockIndex": 0, "delta": {"text": "Streamed "}},
            ),
            _converse_event_frame(
                "contentBlockDelta",
                {"contentBlockIndex": 0, "delta": {"text": "reply"}},
            ),
            _converse_event_frame("contentBlockStop", {"contentBlockIndex": 0}),
            _converse_event_frame("messageStop", {"stopReason": "end_turn"}),
            _converse_event_frame(
                "metadata",
                {
                    "usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5},
                    "metrics": {"latencyMs": 1},
                },
            ),
        )
    )

    def handle_request(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/converse-stream")
        return httpx.Response(200, content=event_stream_body, headers=_event_stream_headers())

    transport: Final = httpx.MockTransport(handle_request)
    if async_mode:
        async_client: Final = AsyncHTTPHandler(transport=transport)
        async_stream: Final = await litellm.acompletion(
            model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            messages=[{"role": "user", "content": "Say hello"}],
            stream=True,
            client=async_client,
        )
        async_chunks: Final = tuple([chunk async for chunk in async_stream])
        _assert_converse_stream_text_and_finish_reason(async_chunks)
    else:
        sync_client: Final = HTTPHandler(client=httpx.Client(transport=transport))
        sync_stream: Final = litellm.completion(
            model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            messages=[{"role": "user", "content": "Say hello"}],
            stream=True,
            client=sync_client,
        )
        sync_chunks: Final = tuple(sync_stream)
        _assert_converse_stream_text_and_finish_reason(sync_chunks)


_CONVERSE_PROSE: Final = "Let me work this out. "


async def _stream_chunks(
    request: Mapping[str, object], transport: httpx.MockTransport, async_mode: bool
) -> tuple[ModelResponseStream, ...]:
    if not async_mode:
        return tuple(litellm.completion(**request, client=HTTPHandler(client=httpx.Client(transport=transport))))
    async_stream: Final = await litellm.acompletion(**request, client=AsyncHTTPHandler(transport=transport))
    return tuple([chunk async for chunk in async_stream])


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    ("tool_block", "stop_reason", "expected_content", "expected_tools", "expected_finish_reason"),
    [
        pytest.param(
            {"toolUse": {"toolUseId": "tooluse_1", "name": "json_tool_call", "input": {"answer": 120}}},
            "tool_use",
            '{"answer": 120}',
            (),
            "stop",
            id="prose_then_json_tool",
        ),
        pytest.param(
            {"toolUse": {"toolUseId": "tooluse_1", "name": "get_weather", "input": {"city": "Paris"}}},
            "tool_use",
            _CONVERSE_PROSE,
            (("get_weather", '{"city": "Paris"}'),),
            "tool_calls",
            id="prose_then_caller_tool",
        ),
        pytest.param(None, "end_turn", _CONVERSE_PROSE, (), "stop", id="json_tool_skipped"),
    ],
)
@pytest.mark.asyncio
async def test_converse_json_schema_stream_sends_claude_prose_only_when_claude_skips_the_json_tool(
    _aws_test_credentials: None,
    async_mode: bool,
    tool_block: Mapping[str, object] | None,
    stop_reason: str,
    expected_content: str,
    expected_tools: tuple[tuple[str, str], ...],
    expected_finish_reason: str,
) -> None:
    converse_reply: Final = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": _CONVERSE_PROSE}, *((tool_block,) if tool_block is not None else ())],
            }
        },
        "stopReason": stop_reason,
        "usage": {"inputTokens": 30, "outputTokens": 20, "totalTokens": 50},
        "metrics": {"latencyMs": 1},
    }

    def handle_request(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        assert "toolChoice" not in body["toolConfig"]
        assert "json_tool_call" in [tool["toolSpec"]["name"] for tool in body["toolConfig"]["tools"]]
        return httpx.Response(200, json=converse_reply)

    transport: Final = httpx.MockTransport(handle_request)
    request: Final = {
        "model": "bedrock/anthropic.claude-opus-5",
        "model_info": {"supports_native_structured_output": False},
        "messages": [{"role": "user", "content": "What is the LCM of 24 and 120? Reply in JSON."}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]},
            },
        },
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
        "stream": True,
    }
    chunks: Final = await _stream_chunks(request, transport, async_mode)

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == expected_content
    tool_calls: Final = tuple(
        itertools.chain.from_iterable(chunk.choices[0].delta.tool_calls or () for chunk in chunks)
    )
    named_calls: Final = tuple(
        (call.function.name, "".join(c.function.arguments or "" for c in tool_calls))
        for call in tool_calls
        if call.function.name
    )
    assert named_calls == expected_tools
    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices[0].finish_reason] == [
        expected_finish_reason
    ]


def test_mistral_invoke_stream_yields_text_and_finish_reason(
    _aws_test_credentials: None,
) -> None:
    event_stream_body: Final = b"".join(
        _bedrock_event_stream_frame(chunk)
        for chunk in (
            {"outputs": [{"text": "A court case moves ", "stop_reason": None}]},
            {"outputs": [{"text": "through the courts.", "stop_reason": "stop"}]},
        )
    )

    def handle_request(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/invoke-with-response-stream")
        return httpx.Response(
            200,
            content=event_stream_body,
            headers=_event_stream_headers(),
        )

    transport: Final = httpx.MockTransport(handle_request)
    client: Final = HTTPHandler(client=httpx.Client(transport=transport))
    stream: Final = litellm.completion(
        model="bedrock/mistral.mixtral-8x7b-instruct-v0:1",
        messages=[{"role": "user", "content": "Where does a court case go?"}],
        stream=True,
        client=client,
    )
    chunks: Final = tuple(stream)

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == (
        "A court case moves through the courts."
    )
    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices[0].finish_reason] == ["stop"]


def _pixtral_stream_chunk(
    content: str, stop_reason: str | None = None, usage: Mapping[str, int] | None = None
) -> Mapping[str, object]:
    return {
        "object": "chat.completion.chunk",
        "model": "pixtral-large-2502",
        "choices": [
            {
                "index": 0,
                "logprobs": None,
                "message": {"role": None, "tool_calls": None, "content": content},
                "stop_reason": stop_reason,
            }
        ],
        "usage": usage,
        "p": None,
    }


def _stream_mistral_invoke_events(
    model: str, events: tuple[Mapping[str, object], ...]
) -> tuple[ModelResponseStream, ...]:
    event_stream_body: Final = b"".join(_bedrock_event_stream_frame(event) for event in events)
    transport: Final = httpx.MockTransport(
        lambda request: httpx.Response(200, content=event_stream_body, headers=_event_stream_headers())
    )
    stream: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "Say hi in one word."}],
        stream=True,
        stream_options={"include_usage": True},
        client=HTTPHandler(client=httpx.Client(transport=transport)),
    )
    return tuple(stream)


_COST_MAP_ONLY_MISTRAL_MODEL: Final = "mistral.mistral-from-the-cost-map-v1:0"


@pytest.mark.parametrize(
    ("model", "events", "expected_text", "expected_finish_reason", "expected_usage"),
    [
        pytest.param(
            "bedrock/invoke/mistral.mistral-large-2407-v1:0",
            (
                {
                    "object": "chat.completion",
                    "model": "mistral-large-2407",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Hi.", "tool_calls": None},
                            "finish_reason": "stop",
                            "logprobs": None,
                        }
                    ],
                    "usage": {"prompt_tokens": 17, "total_tokens": 19, "completion_tokens": 2},
                    "amazon-bedrock-invocationMetrics": {"inputTokenCount": 17, "outputTokenCount": 2},
                },
            ),
            "Hi.",
            "stop",
            (17, 2, 19),
            id="large-2407-single-chat-completion-event",
        ),
        pytest.param(
            "bedrock/invoke/us.mistral.pixtral-large-2502-v1:0",
            (
                _pixtral_stream_chunk("Bon"),
                _pixtral_stream_chunk("jour"),
                _pixtral_stream_chunk(
                    " !", stop_reason="length", usage={"prompt_tokens": 17, "total_tokens": 81, "completion_tokens": 64}
                ),
            ),
            "Bonjour !",
            "length",
            (17, 64, 81),
            id="pixtral-large-chat-completion-chunks",
        ),
        pytest.param(
            "bedrock/invoke/mistral.mistral-large-2407-v1:0",
            (
                {
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Hi."},
                            "finish_reason": "length",
                            "stop_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 17, "total_tokens": 81, "completion_tokens": 64},
                },
            ),
            "Hi.",
            "length",
            (17, 64, 81),
            id="finish-reason-wins-over-stop-reason",
        ),
        pytest.param(
            "bedrock/invoke/mistral.mistral-large-2407-v1:0",
            (
                {
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": [{"type": "text", "text": "Hi."}]},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 17, "total_tokens": 19, "completion_tokens": 2},
                },
            ),
            "",
            "stop",
            (17, 2, 19),
            id="list-content-keeps-finish-reason-and-usage",
        ),
        pytest.param(
            f"bedrock/invoke/{_COST_MAP_ONLY_MISTRAL_MODEL}",
            (
                {
                    "object": "chat.completion.chunk",
                    "id": "chatcmpl-b8f67f24",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                },
                {
                    "object": "chat.completion.chunk",
                    "id": "chatcmpl-b8f67f24",
                    "choices": [{"index": 0, "delta": {"content": "Hey"}, "finish_reason": None}],
                },
                {
                    "object": "chat.completion.chunk",
                    "id": "chatcmpl-b8f67f24",
                    "choices": [{"index": 0, "delta": {"content": "!"}, "finish_reason": "stop"}],
                    "amazon-bedrock-invocationMetrics": {
                        "inputTokenCount": 9,
                        "outputTokenCount": 3,
                        "invocationLatency": 680,
                        "firstByteLatency": 451,
                    },
                },
            ),
            "Hey!",
            "stop",
            (9, 3, 12),
            id="delta-chunks-with-invocation-metrics-usage",
        ),
    ],
)
def test_mistral_chat_completion_invoke_stream_yields_text_finish_reason_and_usage(
    _aws_test_credentials: None,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    events: tuple[Mapping[str, object], ...],
    expected_text: str,
    expected_finish_reason: str,
    expected_usage: tuple[int, int, int],
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        _COST_MAP_ONLY_MISTRAL_MODEL,
        {"litellm_provider": "bedrock", "mode": "chat", "bedrock_invoke_takes_openai_chat_body": False},
    )
    chunks: Final = _stream_mistral_invoke_events(model, events)
    choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in chunks))

    assert "".join(choice.delta.content or "" for choice in choices) == expected_text
    assert [choice.finish_reason for choice in choices if choice.finish_reason] == [expected_finish_reason]
    usages: Final = tuple(chunk.usage for chunk in chunks if getattr(chunk, "usage", None) is not None)
    assert [(usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) for usage in usages] == [expected_usage]


@pytest.mark.parametrize(
    "events",
    [
        pytest.param(
            (
                {
                    "object": "chat.completion",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "Hi."}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 17, "completion_tokens": 2},
                },
            ),
            id="usage-without-total-tokens",
        ),
        pytest.param(
            (
                _pixtral_stream_chunk("Hi.", stop_reason="stop"),
                {"object": "chat.completion.chunk", "choices": []},
            ),
            id="trailing-chunk-with-empty-choices",
        ),
    ],
)
def test_mistral_chat_completion_invoke_stream_keeps_text_when_usage_or_choices_are_malformed(
    _aws_test_credentials: None, events: tuple[Mapping[str, object], ...]
) -> None:
    chunks: Final = _stream_mistral_invoke_events("bedrock/invoke/mistral.mistral-large-2407-v1:0", events)
    choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in chunks))

    assert "".join(choice.delta.content or "" for choice in choices) == "Hi."
    assert [choice.finish_reason for choice in choices if choice.finish_reason] == ["stop"]


def _mistral_tool_call(call_id: str, city: str, index: int | None) -> Mapping[str, object]:
    call: Final = {
        "id": call_id,
        "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps({"city": city})},
    }
    return call if index is None else {**call, "index": index}


def _mistral_parallel_tool_call_event(
    model: str, call_ids: tuple[str, str], indexed: bool, usage: tuple[int, int, int]
) -> Mapping[str, object]:
    return {
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [
            {
                "index": 0,
                "logprobs": None,
                "message": {
                    "role": None,
                    "content": None,
                    "tool_calls": [
                        _mistral_tool_call(call_ids[0], "Paris", 0 if indexed else None),
                        _mistral_tool_call(call_ids[1], "Tokyo", 1 if indexed else None),
                    ],
                    "index": None,
                    "tool_call_id": None,
                },
                "stop_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": usage[2]},
        "amazon-bedrock-invocationMetrics": {"inputTokenCount": usage[0], "outputTokenCount": usage[1]},
    }


@pytest.mark.parametrize(
    ("model", "event"),
    [
        pytest.param(
            "bedrock/invoke/mistral.mistral-large-2407-v1:0",
            _mistral_parallel_tool_call_event("mistral-large-2407", ("MAlCgoJKt", "Kurgp2bVc"), False, (79, 43, 122)),
            id="large-2407-calls-without-index",
        ),
        pytest.param(
            "bedrock/invoke/us.mistral.pixtral-large-2502-v1:0",
            _mistral_parallel_tool_call_event("pixtral-large-2502", ("MAlCgoJKt", "Kurgp2bVc"), True, (79, 43, 122)),
            id="pixtral-large-calls-with-index",
        ),
    ],
)
def test_mistral_chat_completion_invoke_stream_yields_parallel_tool_calls(
    _aws_test_credentials: None, model: str, event: Mapping[str, object]
) -> None:
    chunks: Final = _stream_mistral_invoke_events(model, (event,))
    choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in chunks))
    tool_calls: Final = tuple(itertools.chain.from_iterable(choice.delta.tool_calls or () for choice in choices))

    assert [(call.index, call.id, call.function.name, json.loads(call.function.arguments)) for call in tool_calls] == [
        (0, "MAlCgoJKt", "get_weather", {"city": "Paris"}),
        (1, "Kurgp2bVc", "get_weather", {"city": "Tokyo"}),
    ]
    assert [choice.finish_reason for choice in choices if choice.finish_reason] == ["tool_calls"]
    usages: Final = tuple(chunk.usage for chunk in chunks if getattr(chunk, "usage", None) is not None)
    assert [(usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) for usage in usages] == [(79, 43, 122)]


def test_converse_streaming_tool_call_arguments_are_valid_json(
    _aws_test_credentials: None,
) -> None:
    event_stream_body: Final = b"".join(
        _converse_event_frame(event_type, body)
        for event_type, body in (
            ("messageStart", {"role": "assistant"}),
            (
                "contentBlockStart",
                {
                    "contentBlockIndex": 0,
                    "start": {
                        "toolUse": {
                            "toolUseId": "toolu_weather",
                            "name": "get_current_weather",
                        }
                    },
                },
            ),
            (
                "contentBlockDelta",
                {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '{"location":"Bos'}}},
            ),
            (
                "contentBlockDelta",
                {"contentBlockIndex": 0, "delta": {"toolUse": {"input": 'ton","unit":"fahrenheit"}'}}},
            ),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "tool_use"}),
            ("metadata", {"usage": {"inputTokens": 4, "outputTokens": 7}}),
        )
    )

    def handle_request(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/converse-stream")
        return httpx.Response(
            200,
            content=event_stream_body,
            headers=_event_stream_headers(),
        )

    transport: Final = httpx.MockTransport(handle_request)
    client: Final = HTTPHandler(client=httpx.Client(transport=transport))
    messages: Final = [{"role": "user", "content": "What is the weather in Boston?"}]
    stream: Final = litellm.completion(
        model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=messages,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "description": "Get the weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                            "unit": {"type": "string"},
                        },
                        "required": ["location", "unit"],
                    },
                },
            }
        ],
        stream=True,
        client=client,
    )
    chunks: Final = tuple(stream)
    assembled: Final = litellm.stream_chunk_builder(chunks=list(chunks), messages=messages)
    assert assembled.choices[0].message.tool_calls[0].function.name == "get_current_weather"
    assert json.loads(assembled.choices[0].message.tool_calls[0].function.arguments) == {
        "location": "Boston",
        "unit": "fahrenheit",
    }
    assert assembled.choices[0].finish_reason == "tool_calls"


_UPSTREAM_REJECTION: Final = "structured output schema uses unsupported regex negative look-ahead"
_CUSTOMER_REJECTION_EVENT_TYPE: Final = "validationException"


def _modeled_exception_event_types() -> tuple[str, ...]:
    statuses: Final = get_bedrock_stream_event_statuses()
    assert statuses is not None
    return tuple(sorted(name for name, status in statuses.items() if status is not None))


def _modeled_status(event_type: str) -> int:
    statuses: Final = get_bedrock_stream_event_statuses()
    assert statuses is not None
    status: Final = statuses[event_type]
    assert status is not None
    return status


_CONVERSE_CONTENT_FRAMES: Final = (
    _converse_event_frame("messageStart", {"role": "assistant"}),
    _converse_event_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "hi"}}),
    _converse_event_frame("contentBlockStop", {"contentBlockIndex": 0}),
    _converse_event_frame("messageStop", {"stopReason": "end_turn"}),
)


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("served_tier", ["flex", None])
@pytest.mark.asyncio
async def test_converse_stream_bills_the_tier_reported_in_metadata(
    _aws_test_credentials: None,
    async_mode: bool,
    served_tier: str | None,
) -> None:
    model: Final = "bedrock/converse/qwen.qwen3-coder-next"
    rates: Final = litellm.get_model_info("bedrock/us-east-1/qwen.qwen3-coder-next")
    input_rate, output_rate = (
        (rates["input_cost_per_token_flex"], rates["output_cost_per_token_flex"])
        if served_tier == "flex"
        else (rates["input_cost_per_token_priority"], rates["output_cost_per_token_priority"])
    )
    assert input_rate is not None and output_rate is not None
    usage: Final = {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}
    tier_metadata: Final = {"serviceTier": {"type": served_tier}} if served_tier is not None else {}
    metadata: Final = _converse_event_frame("metadata", {"usage": usage, "metrics": {"latencyMs": 1}, **tier_metadata})

    def handle_request(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/converse-stream")
        assert json.loads(request.content)["serviceTier"] == {"type": "priority"}
        return httpx.Response(
            200, content=b"".join((*_CONVERSE_CONTENT_FRAMES, metadata)), headers=_event_stream_headers()
        )

    chunks: Final = await _stream_chunks(
        {
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "aws_region_name": "us-east-1",
            "stream": True,
            "stream_options": {"include_usage": True},
            "service_tier": "priority",
        },
        httpx.MockTransport(handle_request),
        async_mode,
    )

    expected_cost: Final = usage["inputTokens"] * input_rate + usage["outputTokens"] * output_rate
    assert tuple((chunk.choices[0].delta.content or "", chunk.choices[0].finish_reason) for chunk in chunks[:-1]) == (
        ("hi", None),
        ("", "stop"),
    )
    assert chunks[-1].choices == []
    assert chunks[-1].usage.cost == pytest.approx(expected_cost)
    assert chunks[-1].model_dump().get("service_tier") == served_tier


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_converse_stream_assembled_response_keeps_served_tier(
    _aws_test_credentials: None, async_mode: bool
) -> None:
    model: Final = "bedrock/converse/qwen.qwen3-coder-next"
    usage: Final = {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}
    metadata: Final = _converse_event_frame(
        "metadata", {"usage": usage, "metrics": {"latencyMs": 1}, "serviceTier": {"type": "flex"}}
    )

    def handle_request(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=b"".join((*_CONVERSE_CONTENT_FRAMES, metadata)), headers=_event_stream_headers()
        )

    request: Final = {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "aws_region_name": "us-east-1",
        "stream": True,
        "complete_response": True,
        "service_tier": "priority",
    }
    transport: Final = httpx.MockTransport(handle_request)
    response: Final = (
        await litellm.acompletion(**request, client=AsyncHTTPHandler(transport=transport))
        if async_mode
        else litellm.completion(**request, client=HTTPHandler(client=httpx.Client(transport=transport)))
    )
    rates: Final = litellm.get_model_info("bedrock/us-east-1/qwen.qwen3-coder-next")
    input_rate, output_rate = rates["input_cost_per_token_flex"], rates["output_cost_per_token_flex"]
    assert input_rate is not None and output_rate is not None
    assert response.choices[0].message.content == "hi"
    assert response.model_dump()["service_tier"] == "flex"
    assert response.usage.total_tokens == usage["totalTokens"]
    assert litellm.completion_cost(completion_response=response, model=model, region_name="us-east-1") == pytest.approx(
        usage["inputTokens"] * input_rate + usage["outputTokens"] * output_rate
    )


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_invoke_stream_with_empty_generation_assembles_a_complete_response(
    _aws_test_credentials: None, async_mode: bool
) -> None:
    empty_generation: Final = _bedrock_event_stream_frame({"generation": "", "stop_reason": "stop"})

    def handle_request(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=empty_generation, headers=_event_stream_headers())

    request: Final = {
        "model": "bedrock/invoke/meta.llama4-maverick-17b-instruct-v1:0",
        "messages": [{"role": "user", "content": "hi"}],
        "aws_region_name": "us-east-1",
        "stream": True,
        "complete_response": True,
    }
    transport: Final = httpx.MockTransport(handle_request)
    response: Final = (
        await litellm.acompletion(**request, client=AsyncHTTPHandler(transport=transport))
        if async_mode
        else litellm.completion(**request, client=HTTPHandler(client=httpx.Client(transport=transport)))
    )

    assert isinstance(response, litellm.ModelResponse), response
    assert (response.choices[0].finish_reason, response.choices[0].message.content) == ("stop", "")


async def _completed_llama_invoke_stream(
    events: Sequence[Mapping[str, object]], async_mode: bool
) -> litellm.ModelResponse:
    stream: Final = b"".join(_bedrock_event_stream_frame(event) for event in events)

    def handle_request(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=stream, headers=_event_stream_headers())

    request: Final = {
        "model": "bedrock/invoke/meta.llama4-maverick-17b-instruct-v1:0",
        "messages": [{"role": "user", "content": "Say hi in one word"}],
        "aws_region_name": "us-east-1",
        "stream": True,
        "complete_response": True,
    }
    transport: Final = httpx.MockTransport(handle_request)
    response: Final = (
        await litellm.acompletion(**request, client=AsyncHTTPHandler(transport=transport))
        if async_mode
        else litellm.completion(**request, client=HTTPHandler(client=httpx.Client(transport=transport)))
    )
    assert isinstance(response, litellm.ModelResponse), response
    return response


@pytest.mark.parametrize("stop_reason", ["stop", "length"])
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_llama_invoke_stream_reports_the_provider_counts_and_stop_reason(
    _aws_test_credentials: None, async_mode: bool, stop_reason: str
) -> None:
    response: Final = await _completed_llama_invoke_stream(
        (
            {"generation": "", "prompt_token_count": 25, "generation_token_count": 0, "stop_reason": None},
            {"generation": "Hi", "prompt_token_count": None, "generation_token_count": 1, "stop_reason": None},
            {"generation": "", "prompt_token_count": None, "generation_token_count": 2, "stop_reason": stop_reason},
        ),
        async_mode,
    )

    assert (
        response.choices[0].message.content,
        response.choices[0].finish_reason,
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        response.usage.total_tokens,
    ) == ("Hi", stop_reason, 25, 2, 27)


@pytest.mark.parametrize(
    "unreported_counts",
    [
        pytest.param({}, id="omitted"),
        pytest.param({"prompt_token_count": None, "generation_token_count": None}, id="null"),
    ],
)
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_llama_invoke_stream_without_provider_counts_still_estimates_usage(
    _aws_test_credentials: None, async_mode: bool, unreported_counts: Mapping[str, object]
) -> None:
    response: Final = await _completed_llama_invoke_stream(
        (
            {"generation": "Hi", **unreported_counts},
            {"generation": "", "stop_reason": "stop", **unreported_counts},
        ),
        async_mode,
    )

    assert response.choices[0].message.content == "Hi"
    assert response.usage.prompt_tokens > 0, response.usage
    assert response.usage.completion_tokens > 0, response.usage


def _llama_client_chunks(events: Sequence[Mapping[str, object]]) -> list[object]:
    stream: Final = b"".join(_bedrock_event_stream_frame(event) for event in events)
    reply: Final = httpx.Response(200, content=stream, headers=_event_stream_headers())
    chunks: Final = litellm.completion(
        model="bedrock/invoke/meta.llama4-maverick-17b-instruct-v1:0",
        messages=[{"role": "user", "content": "Say hi in one word"}],
        aws_region_name="us-east-1",
        stream=True,
        stream_options={"include_usage": True},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(lambda _request: reply))),
    )
    assert isinstance(chunks, CustomStreamWrapper)
    return [
        ([(choice.delta.content, choice.finish_reason) for choice in chunk.choices], _usage_counts(chunk))
        for chunk in chunks
    ]


def _usage_counts(chunk: ModelResponseStream) -> tuple[int, int] | None:
    usage: Final = chunk.get("usage")
    assert usage is None or isinstance(usage, litellm.Usage), usage
    return None if usage is None else (usage.prompt_tokens, usage.completion_tokens)


@pytest.mark.parametrize("generation", ["", "Hi"])
def test_llama_invoke_stream_reporting_stop_streams_like_one_that_reports_no_reason(
    _aws_test_credentials: None, generation: str
) -> None:
    assert _llama_client_chunks([{"generation": generation, "stop_reason": "stop"}]) == _llama_client_chunks(
        [{"generation": generation, "stop_reason": None}]
    )


def _unknown_event_frame() -> bytes:
    return _converse_event_frame("somethingBedrockAddedLater", {"message": _UPSTREAM_REJECTION})


@pytest.mark.parametrize("event_type", _modeled_exception_event_types())
def test_iter_bytes_raises_the_modeled_error_for_an_exception_named_event_frame(event_type: str) -> None:
    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")
    frame: Final = _converse_event_frame(event_type, {"message": _UPSTREAM_REJECTION})

    with pytest.raises(BedrockError) as exc_info:
        list(decoder.iter_bytes(iter([frame]), response_headers=_event_stream_headers()))

    assert exc_info.value.status_code == _modeled_status(event_type)
    assert exc_info.value.status_code != 200
    assert exc_info.value.message.startswith(event_type)
    assert _UPSTREAM_REJECTION in exc_info.value.message


@pytest.mark.asyncio
async def test_aiter_bytes_raises_the_modeled_error_for_an_exception_named_event_frame() -> None:
    event_type: Final = _CUSTOMER_REJECTION_EVENT_TYPE

    async def _chunks() -> AsyncIterator[bytes]:
        yield _converse_event_frame(event_type, {"message": _UPSTREAM_REJECTION})

    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")

    with pytest.raises(BedrockError) as exc_info:
        _ = [chunk async for chunk in decoder.aiter_bytes(_chunks(), response_headers=_event_stream_headers())]

    assert exc_info.value.status_code == _modeled_status(event_type)
    assert _UPSTREAM_REJECTION in exc_info.value.message


def _assert_unknown_event_stream_error(error: BedrockError, body: bytes) -> None:
    assert error.status_code == 502
    assert "HTTP 200" in error.message
    assert "none of its 1 events carried a known event type" in error.message
    assert "somethingBedrockAddedLater" in error.message
    assert _UPSTREAM_REJECTION in error.message
    assert f"{len(body)} bytes received" in error.message
    assert "req-empty-1" in error.message


def test_iter_bytes_raises_when_no_event_carries_a_known_event_type() -> None:
    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")
    body: Final = _unknown_event_frame()

    with pytest.raises(BedrockError) as exc_info:
        list(decoder.iter_bytes(iter([body]), response_headers=_event_stream_headers()))

    _assert_unknown_event_stream_error(exc_info.value, body)


@pytest.mark.asyncio
async def test_aiter_bytes_raises_when_no_event_carries_a_known_event_type() -> None:
    body: Final = _unknown_event_frame()

    async def _chunks() -> AsyncIterator[bytes]:
        yield body

    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")

    with pytest.raises(BedrockError) as exc_info:
        _ = [chunk async for chunk in decoder.aiter_bytes(_chunks(), response_headers=_event_stream_headers())]

    _assert_unknown_event_stream_error(exc_info.value, body)


def test_iter_bytes_keeps_a_stream_whose_unknown_event_sits_beside_known_frames() -> None:
    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")
    frames: Final = (_CONVERSE_CONTENT_FRAMES[0], _unknown_event_frame(), *_CONVERSE_CONTENT_FRAMES[1:])

    chunks: Final = list(decoder.iter_bytes(iter(frames), response_headers=_event_stream_headers()))

    texts: Final = [chunk.choices[0].delta.content for chunk in chunks if isinstance(chunk, ModelResponseStream)]
    assert "".join(text or "" for text in texts) == "hi"
    finish_reasons: Final = [
        chunk.choices[0].finish_reason for chunk in chunks if isinstance(chunk, ModelResponseStream)
    ]
    assert "stop" in finish_reasons


_STREAM_FAILURE_BODIES: Final = (
    pytest.param(
        _converse_event_frame("internalServerException", {"message": _UPSTREAM_REJECTION}), 500, id="exception-event"
    ),
    pytest.param(
        _typed_event_stream_frame(
            {
                ":exception-type": "throttlingException",
                ":content-type": "application/json",
                ":message-type": "exception",
            },
            json.dumps({"message": _UPSTREAM_REJECTION}).encode(),
        ),
        429,
        id="exception-message",
    ),
    pytest.param(_unknown_event_frame(), 502, id="no-known-event"),
    pytest.param(b"", 502, id="no-events"),
    pytest.param(_CONVERSE_CONTENT_FRAMES[0] + _truncated_frame(), 502, id="undecoded-tail"),
)


def _stream_headers(request_id: str | None) -> httpx.Headers:
    request_id_header: Final = {} if request_id is None else {"x-amzn-RequestId": request_id}
    return httpx.Headers(
        {"content-type": "application/vnd.amazon.eventstream", "retry-after": "7", **request_id_header}
    )


def _assert_carries_only_the_request_id(error: BedrockError, status: int, request_id: str | None) -> None:
    assert error.status_code == status
    assert _get_provider_request_id(error) == request_id
    if request_id is None:
        assert error.headers is None
        return
    assert dict(error.headers or {}) == {"x-amzn-requestid": request_id}
    assert dict(error.response.headers) == {"x-amzn-requestid": request_id}


@pytest.mark.parametrize("request_id", ("req-stream-1", None))
@pytest.mark.parametrize(("body", "status"), _STREAM_FAILURE_BODIES)
def test_iter_bytes_stream_error_carries_only_the_provider_request_id_header(
    body: bytes, status: int, request_id: str | None
) -> None:
    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")

    with pytest.raises(BedrockError) as exc_info:
        list(decoder.iter_bytes(iter([body]), response_headers=_stream_headers(request_id)))

    _assert_carries_only_the_request_id(exc_info.value, status, request_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(("body", "status"), _STREAM_FAILURE_BODIES)
async def test_aiter_bytes_stream_error_carries_only_the_provider_request_id_header(body: bytes, status: int) -> None:
    async def _chunks() -> AsyncIterator[bytes]:
        yield body

    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")

    with pytest.raises(BedrockError) as exc_info:
        _ = [chunk async for chunk in decoder.aiter_bytes(_chunks(), response_headers=_stream_headers("req-stream-2"))]

    _assert_carries_only_the_request_id(exc_info.value, status, "req-stream-2")


@pytest.mark.parametrize("request_id", ("req-\u00fc-1", "req-\udcfc-1"), ids=("latin-1", "surrogate-escaped"))
def test_iter_bytes_streams_the_served_tier_and_fails_normally_with_a_non_ascii_provider_request_id(
    request_id: str,
) -> None:
    decoder: Final = AWSEventStreamDecoder(model="us.moonshotai.kimi-k3")
    headers: Final = {
        "content-type": "application/vnd.amazon.eventstream",
        "x-amzn-RequestId": request_id,
        "X-AMZN-BEDROCK-SERVICE-TIER": "flex",
    }

    chunks: Final = list(decoder.iter_bytes(iter(_CONVERSE_CONTENT_FRAMES), response_headers=headers))
    with pytest.raises(BedrockError) as exc_info:
        list(decoder.iter_bytes(iter([_unknown_event_frame()]), response_headers=headers))

    stream_chunks: Final = [chunk for chunk in chunks if isinstance(chunk, ModelResponseStream)]
    assert "".join(chunk.choices[0].delta.content or "" for chunk in stream_chunks) == "hi"
    assert {chunk.service_tier for chunk in stream_chunks} == {"flex"}
    assert exc_info.value.status_code == 502
    assert exc_info.value.headers is None


def _assert_exception_event_surfaced_with_its_modeled_status(error: BaseException, event_type: str) -> None:
    assert not isinstance(error, litellm.BadGatewayError)
    assert getattr(error, "status_code", None) == _modeled_status(event_type)
    assert event_type in str(error)
    assert _UPSTREAM_REJECTION in str(error)


def test_converse_stream_with_an_exception_event_frame_raises_instead_of_an_empty_turn(
    _aws_test_credentials: None,
) -> None:
    event_type: Final = _CUSTOMER_REJECTION_EVENT_TYPE
    frame: Final = _converse_event_frame(event_type, {"message": _UPSTREAM_REJECTION})
    response: Final = MagicMock(status_code=200, headers=_event_stream_headers())
    response.iter_bytes = lambda chunk_size=None: iter([frame])
    client: Final = HTTPHandler()
    client.post = MagicMock(return_value=response)

    with pytest.raises(Exception, match=re.escape(_UPSTREAM_REJECTION)) as exc_info:
        list(
            litellm.completion(
                model="bedrock/us.moonshotai.kimi-k3",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
                client=client,
            )
        )

    _assert_exception_event_surfaced_with_its_modeled_status(exc_info.value, event_type)


@pytest.mark.asyncio
async def test_async_converse_stream_with_an_exception_event_frame_raises_instead_of_an_empty_turn(
    _aws_test_credentials: None,
) -> None:
    event_type: Final = _CUSTOMER_REJECTION_EVENT_TYPE

    async def _aiter_bytes(chunk_size: int | None = None) -> AsyncIterator[bytes]:
        yield _converse_event_frame(event_type, {"message": _UPSTREAM_REJECTION})

    response: Final = MagicMock(status_code=200, headers=_event_stream_headers())
    response.aiter_bytes = _aiter_bytes
    response.aclose = AsyncMock()
    client: Final = AsyncHTTPHandler()
    client.post = AsyncMock(return_value=response)

    stream: Final = await litellm.acompletion(
        model="bedrock/us.moonshotai.kimi-k3",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        client=client,
    )
    with pytest.raises(Exception, match=re.escape(_UPSTREAM_REJECTION)) as exc_info:
        _ = [chunk async for chunk in stream]

    _assert_exception_event_surfaced_with_its_modeled_status(exc_info.value, event_type)
    response.aclose.assert_awaited_once()


def test_converse_stream_made_only_of_unknown_events_raises_instead_of_an_empty_turn(
    _aws_test_credentials: None,
) -> None:
    response: Final = MagicMock(status_code=200, headers=_event_stream_headers())
    response.iter_bytes = lambda chunk_size=None: iter([_unknown_event_frame()])
    client: Final = HTTPHandler()
    client.post = MagicMock(return_value=response)

    with pytest.raises(MidStreamFallbackError) as exc_info:
        list(
            litellm.completion(
                model="bedrock/us.moonshotai.kimi-k3",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
                client=client,
            )
        )

    assert exc_info.value.status_code == 502
    assert exc_info.value.is_pre_first_chunk is True
    assert isinstance(exc_info.value.original_exception, litellm.BadGatewayError)
    assert "somethingBedrockAddedLater" in str(exc_info.value)
    assert _UPSTREAM_REJECTION in str(exc_info.value)


def _invoke_streaming_kwargs() -> dict[str, object]:
    return {
        "model": "bedrock/invoke/anthropic.claude-sonnet-4-6",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "timeout": STREAM_TIMEOUT_SECONDS,
        "aws_access_key_id": "fake",
        "aws_secret_access_key": "fake",
        "aws_region_name": "us-east-1",
    }


@pytest.mark.asyncio
async def test_async_invoke_streaming_fails_at_the_request_timeout_not_the_upstreams_pace() -> None:
    with pytest.raises(litellm.Timeout):
        await litellm.acompletion(client=slow_upstream_async_client(), **_invoke_streaming_kwargs())


def test_sync_invoke_streaming_fails_at_the_request_timeout_not_the_upstreams_pace() -> None:
    with pytest.raises(litellm.Timeout):
        litellm.completion(client=slow_upstream_sync_client(), **_invoke_streaming_kwargs())


def test_get_complete_url_basic(bedrock_transformer):
    """Test basic URL construction for non-streaming request"""
    url = bedrock_transformer.get_complete_url(
        api_base="https://bedrock-runtime.us-east-1.amazonaws.com",
        api_key=None,
        model="anthropic.claude-v2",
        optional_params={},
        stream=False,
        litellm_params={},
    )
    assert url == "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-v2/invoke"


def test_get_complete_url_streaming(bedrock_transformer):
    """Test URL construction for streaming request"""
    url = bedrock_transformer.get_complete_url(
        api_base="https://bedrock-runtime.us-east-1.amazonaws.com",
        api_key=None,
        model="anthropic.claude-v2",
        optional_params={},
        stream=True,
        litellm_params={},
    )
    assert (
        url == "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-v2/invoke-with-response-stream"
    )


def test_transform_request_invalid_provider(bedrock_transformer):
    """Test request transformation with invalid provider"""
    messages = [{"role": "user", "content": "Hello"}]
    with pytest.raises(Exception, match="Bedrock Invoke HTTPX: Unknown provider=None") as exc_info:
        bedrock_transformer.transform_request(
            model="invalid.model", messages=messages, optional_params={}, litellm_params={}, headers={}
        )
    assert "Unknown provider" in str(exc_info.value)


def test_sign_request_basic(bedrock_transformer):
    bedrock_transformer.get_credentials = Mock(
        return_value=Credentials("<AWS_ACCESS_KEY_ID>", "<AWS_SECRET_ACCESS_KEY>")
    )

    result, body = bedrock_transformer.sign_request(
        headers={},
        optional_params={"aws_region_name": "us-east-1"},
        request_data={"prompt": "Hello"},
        api_base="https://bedrock-runtime.us-east-1.amazonaws.com",
    )

    assert result["Content-Type"] == "application/json"
    assert result["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=<AWS_ACCESS_KEY_ID>/")
    assert "/us-east-1/bedrock/aws4_request" in result["Authorization"]
    assert json.loads(body) == {"prompt": "Hello"}


def test_transform_request_cohere_command(bedrock_transformer):
    """Test request transformation for Cohere Command model"""
    messages = [{"role": "user", "content": "Hello"}]
    result = bedrock_transformer.transform_request(
        model="cohere.command-r", messages=messages, optional_params={"max_tokens": 2048}, litellm_params={}, headers={}
    )
    print("transformed request for invoke cohere command=", json.dumps(result, indent=4))
    expected_result = {"message": "Hello", "max_tokens": 2048, "chat_history": []}
    assert result == expected_result


def test_transform_request_ai21(bedrock_transformer):
    """Test request transformation for AI21"""
    messages = [{"role": "user", "content": "Hello"}]
    result = bedrock_transformer.transform_request(
        model="ai21.j2-ultra", messages=messages, optional_params={"max_tokens": 2048}, litellm_params={}, headers={}
    )
    print("transformed request for invoke ai21=", json.dumps(result, indent=4))
    expected_result = {"prompt": "Hello", "max_tokens": 2048}
    assert result == expected_result


def test_transform_request_mistral(bedrock_transformer):
    """Test request transformation for Mistral"""
    messages = [{"role": "user", "content": "Hello"}]
    result = bedrock_transformer.transform_request(
        model="mistral.mistral-7b-instruct-v0:2",
        messages=messages,
        optional_params={"max_tokens": 2048},
        litellm_params={},
        headers={},
    )
    print("transformed request for invoke mistral=", json.dumps(result, indent=4))
    expected_result = {"prompt": "<s>[INST] Hello [/INST]\n", "max_tokens": 2048}
    assert result == expected_result


def test_transform_request_amazon_titan(bedrock_transformer):
    """Test request transformation for Amazon Titan"""
    messages = [{"role": "user", "content": "Hello"}]
    result = bedrock_transformer.transform_request(
        model="amazon.titan-text-express-v1",
        messages=messages,
        optional_params={"maxTokenCount": 2048},
        litellm_params={},
        headers={},
    )
    print("transformed request for invoke amazon titan=", json.dumps(result, indent=4))
    expected_result = {"inputText": "\n\nUser: Hello\n\nBot: ", "textGenerationConfig": {"maxTokenCount": 2048}}
    assert result == expected_result


def test_filter_headers_for_aws_signature():
    """Test that header filtering works correctly for AWS signature calculation"""
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    aws_llm = BaseAWSLLM()
    test_headers = {
        "Content-Type": "application/json",
        "Host": "bedrock-runtime.us-east-1.amazonaws.com",
        "x-amz-date": "20240101T120000Z",
        "x-amz-security-token": "test-token",
        "x-custom-header": "custom-value",
        "x-litellm-user-id": "user123",
        "x-forwarded-for": "192.168.1.1",
        "authorization": "Bearer test-token",
        "user-agent": "test-agent",
        "x-envoy-expected-rq-timeout-ms": "300000",
        "x-envoy-external-address": "10.105.1.156",
    }
    filtered_headers = aws_llm._filter_headers_for_aws_signature(test_headers)
    expected_aws_headers = {
        "Content-Type": "application/json",
        "Host": "bedrock-runtime.us-east-1.amazonaws.com",
        "x-amz-date": "20240101T120000Z",
        "x-amz-security-token": "test-token",
    }
    assert filtered_headers == expected_aws_headers, f"Expected {expected_aws_headers}, got {filtered_headers}"
    excluded_headers = [
        "x-custom-header",
        "x-litellm-user-id",
        "x-forwarded-for",
        "user-agent",
        "x-envoy-expected-rq-timeout-ms",
        "x-envoy-external-address",
    ]
    for header in excluded_headers:
        assert header not in filtered_headers, f"Header {header} should not be in filtered headers"
    empty_filtered = aws_llm._filter_headers_for_aws_signature({})
    assert empty_filtered == {}
    non_aws_headers = {"x-custom-trace": "trace-123", "x-user-context": "premium", "x-request-source": "mobile-app"}
    filtered_non_aws = aws_llm._filter_headers_for_aws_signature(non_aws_headers)
    assert filtered_non_aws == {}


@pytest.mark.parametrize("missing", ["botocore", "unrelated_dependency"])
def test_invoke_decoder_reports_only_missing_aws_dependency(missing):
    from unittest.mock import patch

    from litellm.llms.bedrock.chat.invoke_handler import AWSEventStreamDecoder

    failure = ModuleNotFoundError("missing dependency", name=missing)
    with patch("builtins.__import__", side_effect=failure):
        with pytest.raises(ImportError) as error:
            AWSEventStreamDecoder(model="anthropic.claude-3-sonnet-20240229-v1:0")
    if missing == "botocore":
        assert "pip install boto3" in str(error.value)
        assert error.value.__cause__ is failure
    else:
        assert error.value is failure


_INVOKE_RISK_SCHEMA: Final = {
    "type": "object",
    "properties": {"tier": {"type": "integer"}, "summary": {"type": "string"}},
    "required": ["tier", "summary"],
}
_INVOKE_RISK_OBJECT: Final = {"tier": 2, "summary": "Weekend database migration with a tested rollback"}


def _invoke_json_mode_request(tools: Sequence[Mapping[str, object]]) -> str:
    return json.dumps(
        {
            "anthropic_version": "bedrock-2023-05-31",
            "messages": [{"role": "user", "content": "Assess this change request"}],
            "tools": list(tools),
            "tool_choice": {"type": "tool", "name": "json_tool_call"},
        }
    )


def _invoke_json_tool_events(fragments: Sequence[str]) -> tuple[dict[str, object], ...]:
    deltas = tuple(
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": fragment}}
        for fragment in fragments
    )
    return (
        {"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": 1, "output_tokens": 0}}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "t1", "name": "json_tool_call", "input": {}},
        },
        *deltas,
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}},
    )


def _invoke_streamed_json_mode_contents(data: str, fragments: Sequence[str], json_mode: bool = True) -> tuple[str, ...]:
    decoder = _stream_decoder(
        "anthropic",
        model="anthropic.claude-sonnet-4",
        json_mode=True,
        sync_stream=True,
        response_format_schema=response_format_schema_from_request(data, json_mode),
    )
    chunks = tuple(decoder._chunk_parser(event) for event in _invoke_json_tool_events(fragments))
    assert all(not chunk.choices[0].delta.tool_calls for chunk in chunks)
    return tuple(chunk.choices[0].delta.content or "" for chunk in chunks)


def test_invoke_streamed_json_mode_envelope_is_unwrapped_with_the_schema_from_the_request_body():
    envelope: Final = json.dumps({"tool_name": "json_tool_call", "parameters": _INVOKE_RISK_OBJECT})
    data: Final = _invoke_json_mode_request([{"name": "json_tool_call", "input_schema": _INVOKE_RISK_SCHEMA}])

    contents = _invoke_streamed_json_mode_contents(data, (envelope[:17], envelope[17:48], envelope[48:]))

    assert json.loads("".join(contents)) == _INVOKE_RISK_OBJECT


@pytest.mark.parametrize(
    ("data", "json_mode"),
    [
        pytest.param("not json", True, id="unparseable_body"),
        pytest.param(json.dumps([1, 2]), True, id="body_is_not_an_object"),
        pytest.param(
            _invoke_json_mode_request([{"name": "other_tool", "input_schema": _INVOKE_RISK_SCHEMA}]),
            True,
            id="no_json_tool",
        ),
        pytest.param(
            _invoke_json_mode_request([{"name": "json_tool_call", "input_schema": _INVOKE_RISK_SCHEMA}]),
            False,
            id="json_mode_off",
        ),
    ],
)
def test_invoke_stream_keeps_the_wrapper_when_the_request_body_carries_no_json_tool_schema(data: str, json_mode: bool):
    envelope: Final = json.dumps({"tool_name": "json_tool_call", "parameters": _INVOKE_RISK_OBJECT})

    assert response_format_schema_from_request(data, json_mode) is None
    contents = _invoke_streamed_json_mode_contents(data, (envelope[:17], envelope[17:]), json_mode)

    assert json.loads("".join(contents)) == {"tool_name": "json_tool_call", "parameters": _INVOKE_RISK_OBJECT}


@pytest.mark.asyncio
async def test_converse_stream_thinking_merges_into_content_with_think_tags() -> None:
    frames: Final = (
        _converse_event_frame("messageStart", {"role": "assistant"}),
        _converse_event_frame(
            "contentBlockDelta",
            {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "I am a helpful assistant, "}}},
        ),
        _converse_event_frame(
            "contentBlockDelta",
            {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "the user wants to know who I am"}}},
        ),
        _converse_event_frame(
            "contentBlockDelta", {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "c2lnbmF0dXJl"}}}
        ),
        _converse_event_frame("contentBlockStop", {"contentBlockIndex": 0}),
        _converse_event_frame("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "Hi I am Anthropic, "}}),
        _converse_event_frame(
            "contentBlockDelta", {"contentBlockIndex": 1, "delta": {"text": "I am a helpful assistant"}}
        ),
        _converse_event_frame("contentBlockStop", {"contentBlockIndex": 1}),
        _converse_event_frame("messageStop", {"stopReason": "end_turn"}),
        _converse_event_frame(
            "metadata",
            {"usage": {"inputTokens": 12, "outputTokens": 30, "totalTokens": 42}, "metrics": {"latencyMs": 100}},
        ),
    )
    requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            content=b"".join(frames),
            headers={"content-type": "application/vnd.amazon.eventstream"},
            request=request,
        )

    response: Final = await litellm.acompletion(
        model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[{"role": "user", "content": "Hello who is this?"}],
        stream=True,
        max_tokens=1080,
        thinking={"type": "enabled", "budget_tokens": 1024},
        merge_reasoning_content_in_choices=True,
        aws_access_key_id="AKIATHINKINGKEY",
        aws_secret_access_key="thinking-secret",
        aws_region_name="us-west-2",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
    )
    chunks: Final = [chunk async for chunk in response]

    assert requests[0].url.raw_path == b"/model/us.anthropic.claude-sonnet-4-5-20250929-v1%3A0/converse-stream"

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == (
        "<think>I am a helpful assistant, the user wants to know who I am</think>"
        "Hi I am Anthropic, I am a helpful assistant"
    )
    assert [getattr(chunk.choices[0].delta, "reasoning_content", None) for chunk in chunks] == [None] * len(chunks)


_PLACE_JSON_MODE_REQUEST: Final = json.dumps(
    {
        "tools": [
            {
                "name": "json_tool_call",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
                    "required": ["city", "country"],
                    "additionalProperties": True,
                },
            }
        ]
    }
)

_CUT_JSON_TOOL_STREAM: Final = b"".join(
    _bedrock_event_stream_frame(event)
    for event in (
        {
            "type": "message_start",
            "message": {
                "id": "msg_cut_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 528, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "toolu_cut_1", "name": "json_tool_call", "input": {}},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"city"'}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": ': "Paris", '},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '"country": "France"}'},
        },
    )
)


def _cut_json_tool_stream_decoder() -> AWSEventStreamDecoder:
    return _stream_decoder(
        "anthropic",
        model="anthropic.claude-haiku-5-5",
        json_mode=True,
        sync_stream=True,
        response_format_schema=response_format_schema_from_request(_PLACE_JSON_MODE_REQUEST, json_mode=True),
    )


def _streamed_content(chunks: Sequence[object]) -> str:
    return "".join(
        chunk.choices[0].delta.content or ""
        for chunk in chunks
        if isinstance(chunk, ModelResponseStream) and chunk.choices
    )


def test_anthropic_invoke_stream_cut_before_the_json_tool_block_ends_sends_the_held_close() -> None:
    chunks: Final = list(_cut_json_tool_stream_decoder().iter_bytes(iter([_CUT_JSON_TOOL_STREAM])))

    assert json.loads(_streamed_content(chunks)) == {"city": "Paris", "country": "France"}


@pytest.mark.asyncio
async def test_async_anthropic_invoke_stream_cut_before_the_json_tool_block_ends_sends_the_held_close() -> None:
    async def _chunks() -> AsyncIterator[bytes]:
        yield _CUT_JSON_TOOL_STREAM

    chunks: Final = [chunk async for chunk in _cut_json_tool_stream_decoder().aiter_bytes(_chunks())]

    assert json.loads(_streamed_content(chunks)) == {"city": "Paris", "country": "France"}


def test_invoke_stream_decoder_carries_the_guardrail_trace_of_the_message_stop_chunk() -> None:
    """Bedrock Invoke reports the native guardrail trace once, on the final ``message_stop`` chunk, under
    ``amazon-bedrock-trace``. The chunk keeps it so the stream builder and the spend log can price it."""
    decoder = AmazonAnthropicClaudeStreamDecoder(model="anthropic.claude-sonnet-5-v1:0", sync_stream=True)
    trace = {"guardrail": {"input": {"gid": {"invocationMetrics": {"usage": {"topicPolicyUnits": 1}}}}}}
    plain = decoder._chunk_parser({"type": "message_stop", "amazon-bedrock-invocationMetrics": {"inputTokenCount": 3}})
    traced = decoder._chunk_parser(
        {
            "type": "message_stop",
            "amazon-bedrock-invocationMetrics": {"inputTokenCount": 3},
            "amazon-bedrock-trace": trace,
        }
    )
    assert (plain.provider_specific_fields or {}).get("amazon-bedrock-trace") is None
    assert traced.provider_specific_fields is not None
    assert traced.provider_specific_fields["amazon-bedrock-trace"] == trace


_ARN_ACCOUNT: Final = "arn:aws:bedrock:us-east-1:123456789012"
_APPLICATION_PROFILE_ARN: Final = f"{_ARN_ACCOUNT}:application-inference-profile/a1b2c3d4e5f6"
_NOVA_LOOKING_PROFILE_ARN: Final = f"{_ARN_ACCOUNT}:application-inference-profile/nova1meta2ab"
_CLAUDE_INVOKE_ANSWER: Final = json.dumps(
    {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
).encode()
_CLAUDE_INVOKE_STREAM: Final = b"".join(
    _bedrock_event_stream_frame(chunk)
    for chunk in (
        {"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": 1, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    )
)
_UNKNOWN_OPERATION_BODY: Final = (
    b'{"Output":{"__type":"com.amazon.coral.service#UnknownOperationException"},"Version":"1.0"}'
)


def _claude_invoke_upstream(arn: str, stream: bool) -> httpx.MockTransport:
    operation: Final = "invoke-with-response-stream" if stream else "invoke"
    expected_path: Final = f"/model/{urllib.parse.quote(arn, safe='')}/{operation}"

    def answer(request: httpx.Request) -> httpx.Response:
        path: Final = request.url.raw_path.decode()
        body: Final = json.loads(request.content)
        if path != expected_path or "anthropic_version" not in body or body.get("stop_sequences") != ["END"]:
            return httpx.Response(404, json={"message": f"unexpected request {path} {body}"}, request=request)
        if stream:
            return httpx.Response(
                200,
                content=_CLAUDE_INVOKE_STREAM,
                headers={"content-type": "application/vnd.amazon.eventstream"},
                request=request,
            )
        return httpx.Response(
            200, content=_CLAUDE_INVOKE_ANSWER, headers={"content-type": "application/json"}, request=request
        )

    return httpx.MockTransport(answer)


def _answer_text(response: object) -> str:
    if isinstance(response, litellm.ModelResponse):
        return response.choices[0].message.content or ""
    assert isinstance(response, CustomStreamWrapper)
    return "".join(chunk.choices[0].delta.content or "" for chunk in response)


@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize(
    ("model", "arn", "deployment"),
    [
        pytest.param(
            f"bedrock/invoke/anthropic/{_APPLICATION_PROFILE_ARN}",
            _APPLICATION_PROFILE_ARN,
            {},
            id="application-profile",
        ),
        pytest.param(
            f"bedrock/invoke/anthropic/{_ARN_ACCOUNT}:provisioned-model/a1b2c3d4e5f6",
            f"{_ARN_ACCOUNT}:provisioned-model/a1b2c3d4e5f6",
            {},
            id="provisioned",
        ),
        pytest.param(
            f"bedrock/invoke/anthropic/{_ARN_ACCOUNT}:custom-model/anthropic.claude-haiku-5-5/a1b2c3d4e5f6",
            f"{_ARN_ACCOUNT}:custom-model/anthropic.claude-haiku-5-5/a1b2c3d4e5f6",
            {},
            id="custom-model",
        ),
        pytest.param(
            f"bedrock/invoke/{_APPLICATION_PROFILE_ARN}",
            _APPLICATION_PROFILE_ARN,
            {"base_model": "bedrock/us.anthropic.claude-haiku-5-5"},
            id="base-model",
        ),
        pytest.param(
            f"bedrock/invoke/{_APPLICATION_PROFILE_ARN}",
            _APPLICATION_PROFILE_ARN,
            {"model_info": {"base_model": "us.anthropic.claude-haiku-5-5"}},
            id="model-info-base-model",
        ),
        pytest.param(
            f"bedrock/invoke/{_APPLICATION_PROFILE_ARN}",
            _APPLICATION_PROFILE_ARN,
            {"base_model": "claude-haiku-5-5"},
            id="claude-base-model-without-a-bedrock-prefix",
        ),
        pytest.param(
            f"bedrock/invoke/{_ARN_ACCOUNT}:custom-model/anthropic.claude-haiku-5-5/a1b2c3d4e5f6",
            f"{_ARN_ACCOUNT}:custom-model/anthropic.claude-haiku-5-5/a1b2c3d4e5f6",
            {"base_model": "bedrock/meta.llama3-70b-instruct-v1:0"},
            id="custom-model-arn-over-other-base-model",
        ),
        pytest.param(
            f"bedrock/invoke/claude/{_ARN_ACCOUNT}:custom-model/anthropic.claude-haiku-5-5/a1b2c3d4e5f6",
            f"{_ARN_ACCOUNT}:custom-model/anthropic.claude-haiku-5-5/a1b2c3d4e5f6",
            {},
            id="custom-model-under-unlisted-spec",
        ),
        pytest.param(
            f"bedrock/invoke/anthropic/{_NOVA_LOOKING_PROFILE_ARN}",
            _NOVA_LOOKING_PROFILE_ARN,
            {},
            id="spec-over-provider-name-in-profile-id",
        ),
        pytest.param(
            f"bedrock/invoke/{_NOVA_LOOKING_PROFILE_ARN}",
            _NOVA_LOOKING_PROFILE_ARN,
            {"base_model": "bedrock/us.anthropic.claude-haiku-5-5"},
            id="base-model-over-provider-name-in-profile-id",
        ),
    ],
)
def test_an_arn_in_the_invoke_model_string_reaches_bedrock_as_the_encoded_model_id(
    _aws_test_credentials: None, model: str, arn: str, deployment: Mapping[str, object], stream: bool
) -> None:
    response: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=10,
        stop=["END"],
        stream=stream,
        client=HTTPHandler(client=httpx.Client(transport=_claude_invoke_upstream(arn, stream))),
        **deployment,
    )

    assert _answer_text(response) == "hi"


def _no_upstream_call() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(500, json={"message": f"unexpected call to {request.url}"}, request=request)
    )


@pytest.mark.parametrize(
    ("model", "deployment"),
    [
        pytest.param(f"bedrock/invoke/{_APPLICATION_PROFILE_ARN}", {}, id="arn-without-base-model"),
        pytest.param(
            "bedrock/invoke/my-imported-model",
            {"base_model": "bedrock/us.anthropic.claude-haiku-5-5"},
            id="non-arn-with-base-model",
        ),
    ],
)
def test_an_invoke_model_with_no_provider_to_route_by_keeps_the_unknown_provider_error(
    _aws_test_credentials: None, model: str, deployment: Mapping[str, object]
) -> None:
    with pytest.raises(litellm.NotFoundError, match="Unknown provider=None"):
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=10,
            client=HTTPHandler(client=httpx.Client(transport=_no_upstream_call())),
            **deployment,
        )


def _unknown_operation_upstream() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=_UNKNOWN_OPERATION_BODY, headers={"content-type": "application/json"}, request=request
        )
    )


def _assert_unknown_operation_is_a_bad_gateway(error: litellm.BadGatewayError) -> None:
    assert error.status_code == 502
    assert "com.amazon.coral.service#UnknownOperationException" in error.message


@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize(
    "model",
    [
        "bedrock/invoke/anthropic.claude-haiku-5-5",
        "bedrock/invoke/mistral.mistral-large-2407-v1:0",
        "bedrock/invoke/cohere.command-r-plus-v1:0",
        "bedrock/invoke/us.amazon.nova-pro-v1:0",
        "bedrock/invoke/us.twelvelabs.pegasus-1-2-v1:0",
        "bedrock/invoke/moonshot.kimi-k2-thinking",
        f"bedrock/invoke/qwen2/{_ARN_ACCOUNT}:imported-model/a1b2c3d4e5f6",
        f"bedrock/invoke/qwen3/{_ARN_ACCOUNT}:imported-model/a1b2c3d4e5f6",
        "bedrock/invoke/qwen.qwen3-32b-v1:0",
        "bedrock/invoke/mistral.mistral-large-3-675b-instruct",
        "bedrock/converse/us.anthropic.claude-haiku-5-5",
    ],
)
def test_a_200_unknown_operation_body_is_a_bad_gateway_error(
    _aws_test_credentials: None, model: str, stream: bool
) -> None:
    with pytest.raises(litellm.BadGatewayError) as exc_info:
        _answer_text(
            litellm.completion(
                model=model,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=10,
                stream=stream,
                client=HTTPHandler(client=httpx.Client(transport=_unknown_operation_upstream())),
            )
        )

    _assert_unknown_operation_is_a_bad_gateway(exc_info.value)


async def _drain_async_unknown_operation_stream() -> None:
    stream: Final = await litellm.acompletion(
        model="bedrock/invoke/anthropic.claude-haiku-5-5",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=10,
        stream=True,
        client=AsyncHTTPHandler(transport=_unknown_operation_upstream()),
    )
    _ = [chunk async for chunk in stream]


@pytest.mark.asyncio
async def test_a_200_unknown_operation_body_is_a_bad_gateway_error_on_an_async_stream(
    _aws_test_credentials: None,
) -> None:
    with pytest.raises(litellm.BadGatewayError) as exc_info:
        await _drain_async_unknown_operation_stream()

    _assert_unknown_operation_is_a_bad_gateway(exc_info.value)


def test_the_router_retries_a_200_unknown_operation_body(_aws_test_credentials: None) -> None:
    calls: Final = itertools.count()
    replies: Final = (_UNKNOWN_OPERATION_BODY, _CLAUDE_INVOKE_ANSWER)

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=replies[min(next(calls), 1)], headers={"content-type": "application/json"}, request=request
        )

    router: Final = litellm.Router(
        model_list=[{"model_name": "claude", "litellm_params": {"model": "bedrock/invoke/anthropic.claude-haiku-5-5"}}],
        num_retries=1,
        retry_after=0,
    )
    response: Final = router.completion(
        model="claude",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=10,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer))),
    )

    assert _answer_text(response) == "hi"
    assert next(calls) == 2


def test_a_tool_call_whose_arguments_carry_a_type_key_is_not_read_as_a_bedrock_error(
    _aws_test_credentials: None,
) -> None:
    arguments: Final = {"__type": "Document", "title": "notes"}
    tool_call_answer: Final = json.dumps(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "save", "input": arguments}],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    ).encode()
    upstream: Final = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=tool_call_answer, headers={"content-type": "application/json"}, request=request
        )
    )

    response: Final = litellm.completion(
        model="bedrock/invoke/anthropic.claude-haiku-5-5",
        messages=[{"role": "user", "content": "save my notes"}],
        max_tokens=10,
        client=HTTPHandler(client=httpx.Client(transport=upstream)),
    )

    assert isinstance(response, litellm.ModelResponse)
    tool_calls: Final = response.choices[0].message.tool_calls
    assert tool_calls is not None
    assert json.loads(tool_calls[0].function.arguments) == arguments


def _sent_body(model: str, answer: bytes, request: Mapping[str, object]) -> object:
    sent: Final[list[object]] = []  # mutable-ok: the scripted upstream records each body it receives

    def respond(upstream_request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(upstream_request.content))
        return httpx.Response(
            200, content=answer, headers={"content-type": "application/json"}, request=upstream_request
        )

    _ = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
        **request,
    )
    (body,) = sent
    return body


def _sent_invoke_body(model: str, deployment: Mapping[str, object]) -> object:
    return _sent_body(model, _CLAUDE_INVOKE_ANSWER, {"max_tokens": 3000, "reasoning_effort": "low", **deployment})


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    "model",
    [
        f"bedrock/invoke/{_APPLICATION_PROFILE_ARN}",
        f"bedrock/invoke/anthropic/{_APPLICATION_PROFILE_ARN}",
        f"bedrock/invoke/{_ARN_ACCOUNT}:provisioned-model/nova1meta2ab",
        f"bedrock/{_ARN_ACCOUNT}:provisioned-model/nova1meta2ab",
    ],
    ids=["arn", "arn-under-spec", "provisioned-arn", "provisioned-arn-without-a-route"],
)
def test_an_arn_with_base_model_sends_the_body_the_base_model_would_send(
    _aws_test_credentials: None, model: str
) -> None:
    base_model: Final = "us.anthropic.claude-haiku-5-5"

    arn_body: Final = _sent_invoke_body(model, {"base_model": f"bedrock/{base_model}"})

    assert arn_body == _sent_invoke_body(f"bedrock/invoke/{base_model}", {})


_OPENAI_CHAT_TOOL_CALL_ANSWER: Final = json.dumps(
    {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "devstral",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "save", "arguments": '{"a": 1}'}}
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
).encode()

_LLAMA_INVOKE_ANSWER: Final = json.dumps(
    {"generation": "hi", "prompt_token_count": 1, "generation_token_count": 1, "stop_reason": "stop"}
).encode()


@pytest.mark.usefixtures("local_model_cost_map")
def test_an_arn_whose_base_model_takes_an_openai_chat_body_returns_its_tool_calls(_aws_test_credentials: None) -> None:
    upstream: Final = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=_OPENAI_CHAT_TOOL_CALL_ANSWER, headers={"content-type": "application/json"}, request=request
        )
    )

    response: Final = litellm.completion(
        model=f"bedrock/invoke/{_APPLICATION_PROFILE_ARN}",
        base_model="mistral.devstral-2-123b",
        messages=[{"role": "user", "content": "save it"}],
        tools=[{"type": "function", "function": {"name": "save", "parameters": {"type": "object"}}}],
        client=HTTPHandler(client=httpx.Client(transport=upstream)),
    )

    assert isinstance(response, litellm.ModelResponse)
    tool_calls: Final = response.choices[0].message.tool_calls
    assert tool_calls is not None
    assert [(call.function.name, json.loads(call.function.arguments)) for call in tool_calls] == [("save", {"a": 1})]


_QWEN_BASE_MODEL: Final = "qwen.qwen3-32b-v1:0"
_QWEN_ARN_STREAM_REQUEST: Final = MappingProxyType(
    {
        "model": f"bedrock/invoke/{_APPLICATION_PROFILE_ARN}",
        "base_model": _QWEN_BASE_MODEL,
        "messages": [{"role": "user", "content": "weather in Paris"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
)


def _qwen_tool_call_stream_upstream() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(200, content=_openai_tool_call_stream(_QWEN_BASE_MODEL), request=request)
    )


def _assert_streamed_qwen_tool_call(response: litellm.ModelResponse) -> None:
    tool_call: Final = response.choices[0].message.tool_calls[0]
    assert (tool_call.function.name, tool_call.function.arguments) == ("get_weather", '{"city": "Paris"}')
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (21, 9)


@pytest.mark.usefixtures("local_model_cost_map")
def test_a_streamed_arn_whose_base_model_takes_an_openai_chat_body_returns_its_tool_call(
    _aws_test_credentials: None,
) -> None:
    stream: Final = litellm.completion(
        **_QWEN_ARN_STREAM_REQUEST, client=HTTPHandler(client=httpx.Client(transport=_qwen_tool_call_stream_upstream()))
    )

    _assert_streamed_qwen_tool_call(litellm.stream_chunk_builder(list(stream)))


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_model_cost_map")
async def test_an_async_streamed_arn_whose_base_model_takes_an_openai_chat_body_returns_its_tool_call(
    _aws_test_credentials: None,
) -> None:
    stream: Final = await litellm.acompletion(
        **_QWEN_ARN_STREAM_REQUEST, client=AsyncHTTPHandler(transport=_qwen_tool_call_stream_upstream())
    )

    _assert_streamed_qwen_tool_call(litellm.stream_chunk_builder([chunk async for chunk in stream]))


@pytest.mark.usefixtures("local_model_cost_map")
def test_per_request_roles_shape_the_prompt_of_an_arn_routed_by_base_model(_aws_test_credentials: None) -> None:
    base_model: Final = "meta.llama3-70b-instruct-v1:0"
    roles: Final = {"user": {"pre_message": "<<asks>>", "post_message": "<</asks>>"}}

    arn_body: Final = _sent_body(
        f"bedrock/invoke/{_APPLICATION_PROFILE_ARN}", _LLAMA_INVOKE_ANSWER, {"base_model": base_model, "roles": roles}
    )

    assert arn_body == _sent_body(f"bedrock/invoke/{base_model}", _LLAMA_INVOKE_ANSWER, {"roles": roles})
    assert "<<asks>>hi<</asks>>" in json.dumps(arn_body)


_CONVERSE_ANSWER: Final = json.dumps(
    {
        "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }
).encode()


def test_a_provider_spec_before_an_arn_on_converse_is_left_out_of_the_model_id(_aws_test_credentials: None) -> None:
    expected_path: Final = f"/model/{urllib.parse.quote(_APPLICATION_PROFILE_ARN, safe='')}/converse"

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.raw_path.decode() != expected_path:
            return httpx.Response(404, json={"message": f"unexpected path {request.url.raw_path}"}, request=request)
        return httpx.Response(
            200, content=_CONVERSE_ANSWER, headers={"content-type": "application/json"}, request=request
        )

    response: Final = litellm.completion(
        model=f"bedrock/anthropic/{_APPLICATION_PROFILE_ARN}",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=10,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer))),
    )

    assert _answer_text(response) == "hi"


def _sent_body_before_a_refusal(model: str, deployment: Mapping[str, object], request: Mapping[str, object]) -> object:
    sent: Final[list[object]] = []  # mutable-ok: the scripted upstream records each body it receives

    def refuse(upstream_request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(upstream_request.content))
        return httpx.Response(400, json={"message": "recorded"}, request=upstream_request)

    with pytest.raises(litellm.BadRequestError):
        litellm.completion(
            model=model,
            max_tokens=10,
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(refuse))),
            **{"messages": [{"role": "user", "content": "hi"}], **deployment, **request},
        )
    (body,) = sent
    return body


_STRICT_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}
_STRICT_JSON_SCHEMA: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
            "additionalProperties": False,
        },
    },
}
_HOUR_CACHED_SYSTEM_PROMPT: Final = [
    {
        "role": "system",
        "content": [{"type": "text", "text": "Be terse.", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
    },
    {"role": "user", "content": "hi"},
]


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    "resource",
    ["provisioned-model/abc123", "imported-model/abc123", "custom-model-deployment/abc123"],
    ids=["provisioned", "imported", "custom-deployment"],
)
@pytest.mark.parametrize(
    "request_params",
    [{"tools": [_STRICT_TOOL]}, {"response_format": _STRICT_JSON_SCHEMA}, {"messages": _HOUR_CACHED_SYSTEM_PROMPT}],
    ids=["strict-tools", "json-schema", "hour-cache"],
)
def test_a_converse_arn_that_names_no_model_sends_the_same_body_with_or_without_base_model(
    _aws_test_credentials: None, resource: str, request_params: Mapping[str, object]
) -> None:
    model: Final = f"bedrock/converse/{_ARN_ACCOUNT}:{resource}"

    with_base_model: Final = _sent_body_before_a_refusal(
        model, {"base_model": "bedrock/us.anthropic.claude-sonnet-4-6"}, request_params
    )

    assert with_base_model == _sent_body_before_a_refusal(model, {}, request_params)


@pytest.mark.parametrize(
    ("spec", "base_model"),
    [
        ("openai", "bedrock/meta.llama3-70b-instruct-v1:0"),
        ("nova", "bedrock/us.anthropic.claude-haiku-5-5"),
        ("anthropic", "bedrock/qwen.qwen3-coder-next"),
        ("anthropic", "bedrock/mistral.mistral-large-3-675b-instruct"),
        ("qwen2", "bedrock/qwen.qwen3-coder-next"),
        ("mistral", "bedrock/qwen.qwen3-coder-next"),
    ],
)
def test_a_provider_written_before_an_arn_wins_over_base_model(
    _aws_test_credentials: None, spec: str, base_model: str
) -> None:
    model: Final = f"bedrock/invoke/{spec}/{_ARN_ACCOUNT}:imported-model/abc123"

    with_base_model: Final = _sent_body_before_a_refusal(model, {"base_model": base_model}, {})

    assert with_base_model == _sent_body_before_a_refusal(model, {}, {})


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("spec", "base_model"),
    [
        ("mistral", "bedrock/mistral.mistral-large-3-675b-instruct"),
        ("qwen3", "bedrock/qwen.qwen3-coder-next"),
        ("llama", "bedrock/meta.llama3-70b-instruct-v1:0"),
        ("meta", "bedrock/meta.llama3-70b-instruct-v1:0"),
    ],
)
def test_a_provider_written_before_an_arn_that_base_model_agrees_with_sends_the_base_models_body(
    _aws_test_credentials: None, spec: str, base_model: str
) -> None:
    model: Final = f"bedrock/invoke/{spec}/{_ARN_ACCOUNT}:imported-model/abc123"

    with_base_model: Final = _sent_body_before_a_refusal(model, {"base_model": base_model}, {})

    assert with_base_model == _sent_body_before_a_refusal(f"bedrock/invoke/{base_model.removeprefix('bedrock/')}", {}, {})


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    "reasoning",
    [{"reasoning_effort": "low"}, {"thinking": {"type": "enabled", "budget_tokens": 1024}}],
    ids=["reasoning-effort", "thinking"],
)
def test_a_param_an_arn_without_base_model_cannot_map_names_base_model_in_the_error(
    _aws_test_credentials: None, reasoning: Mapping[str, object]
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="set `base_model` on the deployment"):
        litellm.completion(
            model=f"bedrock/invoke/anthropic/{_APPLICATION_PROFILE_ARN}",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=2048,
            client=HTTPHandler(client=httpx.Client(transport=_no_upstream_call())),
            **reasoning,
        )


NOVA_INVOKE_STREAM_EVENTS: Final = (
    {"messageStart": {"role": "assistant"}},
    {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "hi"}}},
    {"contentBlockStop": {"contentBlockIndex": 0}},
    {"messageStop": {"stopReason": "end_turn"}},
    {"metadata": {"usage": {"inputTokens": 1000, "outputTokens": 1000, "totalTokens": 2000}, "metrics": {}}},
)


def _nova_invoke(served_tier: str | None) -> httpx.MockTransport:
    tier_header: Final = {} if served_tier is None else {"X-Amzn-Bedrock-Service-Tier": served_tier}

    def reply(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/invoke-with-response-stream"):
            return httpx.Response(
                200,
                headers={"content-type": "application/vnd.amazon.eventstream", **tier_header},
                content=b"".join(_bedrock_event_stream_frame(event) for event in NOVA_INVOKE_STREAM_EVENTS),
            )
        return httpx.Response(
            200,
            headers=tier_header,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1000, "outputTokens": 1000, "totalTokens": 2000},
            },
        )

    return httpx.MockTransport(reply)


async def _nova_invoke_calls(
    requested_tier: Mapping[str, object], served_tier: str | None
) -> tuple[litellm.ModelResponse, Sequence[ModelResponseStream], Sequence[ModelResponseStream]]:
    def completion(stream: bool) -> object:
        return litellm.completion(
            model="bedrock/invoke/us.amazon.nova-pro-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            stream=stream,
            client=HTTPHandler(client=httpx.Client(transport=_nova_invoke(served_tier))),
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
            **requested_tier,
        )

    async_stream: Final = await litellm.acompletion(
        model="bedrock/invoke/us.amazon.nova-pro-v1:0",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        client=AsyncHTTPHandler(transport=_nova_invoke(served_tier)),
        aws_access_key_id="fake",
        aws_secret_access_key="fake",
        aws_region_name="us-east-1",
        **requested_tier,
    )
    non_streaming: Final = completion(stream=False)
    assert isinstance(non_streaming, litellm.ModelResponse)
    return non_streaming, tuple(completion(stream=True)), tuple([chunk async for chunk in async_stream])


@pytest.mark.parametrize(
    ("requested_tier", "served_tier"),
    [
        pytest.param({"serviceTier": {"type": "priority"}}, "flex", id="native"),
        pytest.param({"service_tier": "priority"}, "flex", id="openai"),
        pytest.param({"service_tier": "flex"}, "priority", id="openai-served-priority"),
    ],
)
@pytest.mark.asyncio
async def test_a_nova_invoke_stream_reports_and_bills_the_tier_bedrock_served_like_a_non_streaming_call(
    requested_tier: Mapping[str, object], served_tier: str
) -> None:
    non_streaming, sync_chunks, async_chunks = await _nova_invoke_calls(requested_tier, served_tier)
    sync_streamed: Final = litellm.stream_chunk_builder(list(sync_chunks))
    async_streamed: Final = litellm.stream_chunk_builder(list(async_chunks))

    assert {getattr(chunk, "service_tier", None) for chunk in (*sync_chunks, *async_chunks)} == {served_tier}
    assert sync_streamed.service_tier == async_streamed.service_tier == non_streaming.service_tier == served_tier
    assert (
        litellm.completion_cost(sync_streamed)
        == litellm.completion_cost(async_streamed)
        == non_streaming._hidden_params["response_cost"]
    )


@pytest.mark.parametrize(
    "requested_tier",
    [
        pytest.param({"serviceTier": {"type": "priority"}}, id="native"),
        pytest.param({"service_tier": "priority"}, id="openai"),
    ],
)
@pytest.mark.parametrize("served_tier", [pytest.param(None, id="no-header"), pytest.param("", id="empty-header")])
@pytest.mark.asyncio
async def test_a_nova_invoke_stream_without_a_served_tier_reports_no_tier(
    requested_tier: Mapping[str, object], served_tier: str | None
) -> None:
    non_streaming, sync_chunks, async_chunks = await _nova_invoke_calls(requested_tier, served_tier)

    assert {getattr(chunk, "service_tier", None) for chunk in (*sync_chunks, *async_chunks)} == {None}
    assert getattr(litellm.stream_chunk_builder(list(sync_chunks)), "service_tier", None) is None
    assert getattr(litellm.stream_chunk_builder(list(async_chunks)), "service_tier", None) is None
    assert getattr(non_streaming, "service_tier", None) is None


@pytest.mark.asyncio
async def test_aws_event_stream_decoder_aiter_bytes_closes_its_source_on_aclose() -> None:
    source_closed: Final = asyncio.Event()

    async def _byte_source() -> AsyncIterator[bytes]:
        try:
            yield _bedrock_event_stream_frame({"type": "message_start", "message": {"id": "msg_1"}})
            for _ in range(20):
                yield _bedrock_event_stream_frame({"type": "ping"})
        finally:
            source_closed.set()

    source: Final = _byte_source()
    stream: Final = AWSEventStreamDecoder(model="us.anthropic.claude-sonnet-4-6").aiter_bytes(source)
    await anext(stream)
    await aclose_if_supported(stream)
    assert source_closed.is_set()


class _LoggedCall(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final[asyncio.Future[Mapping[str, object]]] = asyncio.get_running_loop().create_future()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        if not self.logged.done():
            self.logged.set_result(kwargs)


@pytest.mark.parametrize(
    ("deployment", "served_url"),
    [
        pytest.param(
            {
                "model": "bedrock/amazon.nova-pro-v1:0",
                "api_base": "https://bedrock-runtime.eu-west-2.amazonaws.com",
                "aws_region_name": "us-east-1",
            },
            r"https://bedrock-runtime\.eu-west-2\.amazonaws\.com/model/amazon\.nova-pro-v1%3A0/converse-stream",
            id="aws-host-over-aws-region-name",
        ),
        pytest.param(
            {
                "model": "bedrock/converse/us-east-1/amazon.nova-pro-v1:0",
                "model_id": "arn:aws:bedrock:eu-west-2:123456789012:application-inference-profile/abc123",
            },
            r"https://bedrock-runtime\.eu-west-2\.amazonaws\.com/model/arn[^/]+/converse-stream",
            id="model-id-arn-region-over-the-model-path-region",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_streamed_converse_call_is_priced_for_the_region_that_served_it(
    deployment: Mapping[str, str], served_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.delenv("AWS_REGION_NAME", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    callback: Final = _LoggedCall()
    monkeypatch.setattr(litellm, "callbacks", [callback])
    served: Final[list[str]] = []
    events: Final = b"".join(
        (
            _converse_event_frame("messageStart", {"role": "assistant"}),
            _converse_event_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "hi"}}),
            _converse_event_frame("contentBlockStop", {"contentBlockIndex": 0}),
            _converse_event_frame("messageStop", {"stopReason": "end_turn"}),
            _converse_event_frame(
                "metadata", {"usage": {"inputTokens": 1000, "outputTokens": 1000, "totalTokens": 2000}, "metrics": {}}
            ),
        )
    )

    def reply(request: httpx.Request) -> httpx.Response:
        served.append(str(request.url))
        return httpx.Response(200, content=events, headers=_event_stream_headers())

    stream: Final = await litellm.acompletion(
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        client=AsyncHTTPHandler(transport=httpx.MockTransport(reply)),
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        **deployment,
    )
    text: Final = "".join([chunk.choices[0].delta.content or "" async for chunk in stream])
    logged: Final = await asyncio.wait_for(callback.logged, timeout=10)
    price: Final = litellm.model_cost["bedrock/eu-west-2/amazon.nova-pro-v1:0"]

    assert text == "hi"
    assert [url for url in served if re.fullmatch(served_url, url)] == served
    assert logged["response_cost"] == pytest.approx(
        1000 * (price["input_cost_per_token"] + price["output_cost_per_token"])
    )


_PROFILE_MODEL: Final = "anthropic.claude-sonnet-5-5"
_INDIA_ONLY_MODEL: Final = "anthropic.claude-sonnet-5-6"
_CONVERSE_STREAM: Final = b"".join(
    (
        _converse_event_frame("messageStart", {"role": "assistant"}),
        _converse_event_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "hi"}}),
        _converse_event_frame("contentBlockStop", {"contentBlockIndex": 0}),
        _converse_event_frame("messageStop", {"stopReason": "end_turn"}),
        _converse_event_frame("metadata", {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}}),
    )
)
_BEDROCK_ANSWERS: Final = MappingProxyType(
    {
        "invoke": (_CLAUDE_INVOKE_ANSWER, "application/json"),
        "invoke-with-response-stream": (_CLAUDE_INVOKE_STREAM, "application/vnd.amazon.eventstream"),
        "converse": (_CONVERSE_ANSWER, "application/json"),
        "converse-stream": (_CONVERSE_STREAM, "application/vnd.amazon.eventstream"),
    }
)


def _fresh_application_profile_arn(region: str = "us-east-1") -> str:
    return f"arn:aws:bedrock:{region}:123456789012:application-inference-profile/{uuid.uuid4().hex[:12]}"


def _bedrock_runtime(model_id: str) -> Callable[[httpx.Request], httpx.Response]:
    model_path: Final = f"/model/{urllib.parse.quote(model_id, safe='')}/"

    def answer(request: httpx.Request) -> httpx.Response:
        path: Final = request.url.raw_path.decode()
        operation: Final = path.removeprefix(model_path)
        if operation == path or operation not in _BEDROCK_ANSWERS:
            return httpx.Response(404, json={"message": f"unexpected request {path}"}, request=request)
        content, content_type = _BEDROCK_ANSWERS[operation]
        return httpx.Response(200, content=content, headers={"content-type": content_type}, request=request)

    return answer


def _profile_runs(*model_arns: str) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(
        200, json={"models": [{"modelArn": arn} for arn in model_arns], "type": "APPLICATION"}, request=request
    )


def _get_inference_profile_denied(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        403,
        json={"message": "User is not authorized to perform: bedrock:GetInferenceProfile"},
        headers={"x-amzn-ErrorType": "AccessDeniedException"},
        request=request,
    )


def _bedrock_with_control_plane(
    model_id: str, control_plane: Callable[[httpx.Request], httpx.Response], aws: respx.MockRouter
) -> tuple[httpx.MockTransport, Sequence[str]]:
    lookups: Final[list[str]] = []  # mutable-ok: the control plane records each lookup the test counts
    runtime: Final = _bedrock_runtime(model_id)

    def route(request: httpx.Request) -> httpx.Response:
        if not request.url.host.startswith("bedrock."):
            return runtime(request)
        region: Final = request.url.host.split(".")[1]
        assert f"/{region}/bedrock/aws4_request" in request.headers["authorization"]
        lookups.append(request.url.raw_path.decode())
        return control_plane(request)

    aws.get(path__startswith="/inference-profiles/").mock(side_effect=route)
    return httpx.MockTransport(route), lookups


async def _async_cost(request: Mapping[str, object], transport: httpx.MockTransport) -> object:
    response: Final = await litellm.acompletion(client=AsyncHTTPHandler(transport=transport), **request)
    if isinstance(response, CustomStreamWrapper):
        chunks: Final = [chunk async for chunk in response]
        assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "hi"
        return response.logging_obj.response_cost_calculator(litellm.stream_chunk_builder(chunks))
    assert _answer_text(response) == "hi"
    return response._hidden_params["response_cost"]


def _cost(request: Mapping[str, object], transport: httpx.MockTransport, is_async: bool) -> object:
    if is_async:
        return asyncio.run(_async_cost(request, transport))
    response: Final = litellm.completion(client=HTTPHandler(client=httpx.Client(transport=transport)), **request)
    if isinstance(response, CustomStreamWrapper):
        chunks: Final = list(response)
        assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "hi"
        return response.logging_obj.response_cost_calculator(litellm.stream_chunk_builder(chunks))
    assert _answer_text(response) == "hi"
    return response._hidden_params["response_cost"]


def _chat(model: str, stream: bool = False) -> Mapping[str, object]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 10,
        "stop": ["END"],
        "stream": stream,
    }


def _model_id_cost(route: str, model_id: str, stream: bool = False, is_async: bool = False) -> object:
    transport: Final = httpx.MockTransport(_bedrock_runtime(model_id))
    return _cost(_chat(route.format(model_id), stream), transport, is_async)


def _foundation_model_arn(region: str, model_id: str = _PROFILE_MODEL) -> str:
    return f"arn:aws:bedrock:{region}::foundation-model/{model_id}"


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize(
    ("arn_route", "model_id_route"),
    [
        pytest.param("bedrock/invoke/anthropic/{}", "bedrock/invoke/{}", id="invoke"),
        pytest.param("bedrock/converse/{}", "bedrock/converse/{}", id="converse"),
        pytest.param("bedrock/{}", "bedrock/{}", id="default-route"),
    ],
)
def test_an_application_profile_arn_without_base_model_costs_what_its_model_costs_after_one_lookup(
    arn_route: str, model_id_route: str, stream: bool, is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    transport, lookups = _bedrock_with_control_plane(arn, _profile_runs(_foundation_model_arn("us-east-1")), respx_mock)
    model_id_cost: Final = _model_id_cost(model_id_route, _PROFILE_MODEL, stream, is_async)

    costs: Final = tuple(_cost(_chat(arn_route.format(arn), stream), transport, is_async) for _ in range(2))

    assert isinstance(model_id_cost, float) and model_id_cost > 0
    assert costs == (pytest.approx(model_id_cost), pytest.approx(model_id_cost))
    assert lookups == [f"/inference-profiles/{urllib.parse.quote(arn, safe='')}"]


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize(
    ("profile_regions", "model_id", "priced_as"),
    [
        pytest.param(
            ("us-east-1", "us-east-2", "us-west-2"), _PROFILE_MODEL, f"us.{_PROFILE_MODEL}", id="us-geo"
        ),
        pytest.param(("ap-northeast-1", "ap-northeast-3"), _PROFILE_MODEL, f"jp.{_PROFILE_MODEL}", id="japan-geo"),
        pytest.param(
            ("ap-south-1", "ap-south-2"), _INDIA_ONLY_MODEL, f"in.{_INDIA_ONLY_MODEL}", id="india-geo-without-apac-row"
        ),
        pytest.param(("",), _PROFILE_MODEL, f"global.{_PROFILE_MODEL}", id="global"),
    ],
)
def test_a_profile_copied_from_a_cross_region_profile_costs_what_that_cross_region_model_costs(
    profile_regions: tuple[str, ...], model_id: str, priced_as: str, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn(profile_regions[0] or "us-east-1")
    profile: Final = _profile_runs(*(_foundation_model_arn(region, model_id) for region in profile_regions))
    transport, _ = _bedrock_with_control_plane(arn, profile, respx_mock)

    cost: Final = _cost(_chat(f"bedrock/converse/{arn}"), transport, is_async=False)

    assert cost == pytest.approx(_model_id_cost("bedrock/converse/{}", priced_as))


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_denied_profile_lookup_keeps_the_call_and_its_cost_and_warns_once_how_to_price_it(
    is_async: bool, caplog: pytest.LogCaptureFixture, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    transport, lookups = _bedrock_with_control_plane(arn, _get_inference_profile_denied, respx_mock)

    with caplog.at_level("WARNING", logger="LiteLLM"):
        costs: Final = tuple(_cost(_chat(f"bedrock/converse/{arn}"), transport, is_async) for _ in range(2))

    warnings: Final = [record.getMessage() for record in caplog.records if "GetInferenceProfile" in record.getMessage()]
    assert costs == (None, None)
    assert len(lookups) == 1
    assert len(warnings) == 1
    assert arn in warnings[0] and "bedrock:GetInferenceProfile" in warnings[0] and "base_model" in warnings[0]


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "deployment",
    [
        pytest.param({"base_model": "bedrock/anthropic.claude-haiku-5-5"}, id="base-model"),
        pytest.param(
            {"metadata": {"model_info": {"base_model": "bedrock/anthropic.claude-haiku-5-5"}}}, id="model-info"
        ),
    ],
)
def test_base_model_prices_an_application_profile_arn_without_a_lookup(
    deployment: Mapping[str, object], is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    transport, lookups = _bedrock_with_control_plane(arn, _profile_runs(_foundation_model_arn("us-east-1")), respx_mock)

    cost: Final = _cost({**_chat(f"bedrock/converse/{arn}"), **deployment}, transport, is_async)

    assert cost == pytest.approx(_model_id_cost("bedrock/converse/{}", "anthropic.claude-haiku-5-5"))
    assert lookups == []


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("key", "registered"),
    [("{}", True), ("bedrock/{}", True), ("bedrock/converse/{}", True), ("{}", False), ("bedrock/converse/{}", False)],
    ids=["registered-arn", "registered-bedrock-arn", "registered-model", "cost-map-arn", "cost-map-model"],
)
def test_a_price_set_for_an_application_profile_arn_prices_it_without_a_lookup(
    key: str, registered: bool, is_async: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    arn: Final = _fresh_application_profile_arn()
    transport, lookups = _bedrock_with_control_plane(arn, _profile_runs(_foundation_model_arn("us-east-1")), respx_mock)
    profile_model: Final = litellm.model_cost["anthropic.claude-haiku-5-5"]
    row: Final = {
        "input_cost_per_token": 10 * profile_model["input_cost_per_token"],
        "output_cost_per_token": 10 * profile_model["output_cost_per_token"],
        "litellm_provider": "bedrock",
        "mode": "chat",
    }
    if registered:
        litellm.register_model({key.format(arn): row})
    else:
        monkeypatch.setitem(litellm.model_cost, key.format(arn), row)

    cost: Final = _cost(_chat(f"bedrock/converse/{arn}"), transport, is_async)

    assert cost == pytest.approx(10 * _model_id_cost("bedrock/converse/{}", "anthropic.claude-haiku-5-5"))
    assert lookups == []


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("uplift", ["regional_endpoint_uplift_multiplier", "fedramp_uplift_multiplier"])
def test_an_uplift_alone_on_an_application_profile_arn_leaves_it_priced_by_its_lookup(
    uplift: str, is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    transport, lookups = _bedrock_with_control_plane(arn, _profile_runs(_foundation_model_arn("us-east-1")), respx_mock)

    cost: Final = _cost({**_chat(f"bedrock/converse/{arn}"), uplift: 1.5}, transport, is_async)

    assert cost == pytest.approx(_model_id_cost("bedrock/converse/{}", _PROFILE_MODEL))
    assert lookups == [f"/inference-profiles/{urllib.parse.quote(arn, safe='')}"]


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
def test_an_uplift_a_failed_attempt_left_on_a_reused_logger_leaves_an_application_profile_arn_priced_by_its_lookup(
    respx_mock: respx.MockRouter,
) -> None:
    arn: Final = _fresh_application_profile_arn()
    transport, lookups = _bedrock_with_control_plane(arn, _profile_runs(_foundation_model_arn("us-east-1")), respx_mock)
    client: Final = HTTPHandler(client=httpx.Client(transport=transport))
    reused: Final = {
        "litellm_call_id": "reused-call",
        "litellm_logging_obj": LiteLLMLoggingObj(
            model=arn,
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="completion",
            start_time=datetime.datetime.now(),
            litellm_call_id="reused-call",
            function_id="reused-call",
        ),
    }
    with pytest.raises(litellm.NotFoundError):
        litellm.completion(
            client=client,
            **_chat(f"bedrock/converse/{_PROFILE_MODEL}"),
            regional_endpoint_uplift_multiplier=1.5,
            num_retries=0,
            **reused,
        )

    fallback: Final = litellm.completion(client=client, **_chat(f"bedrock/converse/{arn}"), **reused)

    assert fallback._hidden_params["response_cost"] == pytest.approx(
        _model_id_cost("bedrock/converse/{}", _PROFILE_MODEL)
    )
    assert lookups == [f"/inference-profiles/{urllib.parse.quote(arn, safe='')}"]


def _profile_arn_model_id_cost(where: str, arn: str, transport: httpx.MockTransport) -> object:
    deployment: Final = _chat(f"bedrock/invoke/anthropic/my-claude-{uuid.uuid4().hex}")
    match where:
        case "call":
            return _cost({**deployment, "model_id": arn}, transport, is_async=False)
        case "named-credential":
            return _cost({**deployment, "litellm_credential_name": "bedrock-deployment"}, transport, is_async=False)
        case _:
            router: Final = litellm.Router(
                model_list=[{"model_name": "profile", "litellm_params": {"model": deployment["model"], "model_id": arn}}],
                num_retries=0,
            )
            response: Final = router.completion(
                client=HTTPHandler(client=httpx.Client(transport=transport)), **{**deployment, "model": "profile"}
            )
            assert _answer_text(response) == "hi"
            return response._hidden_params["response_cost"]


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("where", ["call", "named-credential", "router"])
def test_a_profile_arn_given_as_the_model_id_costs_what_its_model_costs_after_one_lookup(
    where: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    arn: Final = _fresh_application_profile_arn()
    transport, lookups = _bedrock_with_control_plane(arn, _profile_runs(_foundation_model_arn("us-east-1")), respx_mock)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="bedrock-deployment", credential_values={"model_id": arn}, credential_info={})],
    )

    cost: Final = _profile_arn_model_id_cost(where, arn, transport)

    model_id_cost: Final = _model_id_cost("bedrock/invoke/{}", _PROFILE_MODEL)
    assert isinstance(model_id_cost, float) and model_id_cost > 0
    assert cost == pytest.approx(model_id_cost)
    assert lookups == [f"/inference-profiles/{urllib.parse.quote(arn, safe='')}"]


_ROW_RATES: Final = MappingProxyType({"input_cost_per_token": 1e-03, "output_cost_per_token": 2e-03})


def _answering_any_model(
    answer: bytes, lookups: list[str], aws: respx.MockRouter  # mutable-ok: lookups records each lookup made
) -> httpx.MockTransport:
    def route(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/inference-profiles/"):
            lookups.append(request.url.raw_path.decode())
            return httpx.Response(500, json={"message": "no lookup expected"}, request=request)
        return httpx.Response(200, content=answer, headers={"content-type": "application/json"}, request=request)

    aws.get(path__startswith="/inference-profiles/").mock(side_effect=route)
    return httpx.MockTransport(route)


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize(
    ("route", "key", "given_as"),
    (
        *(
            ("invoke/anthropic/", key, given_as)
            for key, given_as in itertools.product(
                ("{arn}", "bedrock/{arn}", "bedrock/converse/{arn}"), ("model", "model_id")
            )
        ),
        ("invoke/anthropic/", "{model}", "model_id"),
        ("nova/", "bedrock/{arn}", "model"),
    ),
)
def test_a_profile_arn_chat_costs_the_cost_map_row_that_spares_it_the_lookup(
    route: str, key: str, given_as: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    arn: Final = _fresh_application_profile_arn()
    model: Final = f"bedrock/{route}{arn}" if given_as == "model" else f"bedrock/{route}my-claude-{uuid.uuid4().hex}"
    monkeypatch.setitem(
        litellm.model_cost,
        key.format(arn=arn, model=model),
        {**_ROW_RATES, "litellm_provider": "bedrock", "mode": "chat"},
    )
    model_cost_table.changed_in_place()
    lookups: Final[list[str]] = []  # mutable-ok: the transport records any lookup the test forbids
    answer: Final = _CONVERSE_ANSWER if route == "nova/" else _CLAUDE_INVOKE_ANSWER
    request: Final = {**_chat(model), **({"model_id": arn} if given_as == "model_id" else {})}

    cost: Final = _cost(request, _answering_any_model(answer, lookups, respx_mock), is_async=False)

    assert cost == pytest.approx(_ROW_RATES["input_cost_per_token"] + _ROW_RATES["output_cost_per_token"])
    assert lookups == []


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_model_id_target_prices_an_application_profile_arn_call_as_that_target_without_a_lookup(
    is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    transport, lookups = _bedrock_with_control_plane(
        "anthropic.claude-haiku-5-5", _profile_runs(_foundation_model_arn("us-east-1")), respx_mock
    )
    request: Final = {**_chat(f"bedrock/converse/{arn}"), "model_id": "anthropic.claude-haiku-5-5"}

    cost: Final = _cost(request, transport, is_async)

    assert cost == pytest.approx(_model_id_cost("bedrock/converse/{}", "anthropic.claude-haiku-5-5"))
    assert lookups == []


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_profile_lookup_goes_to_the_configured_control_plane_endpoint(
    is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    runtime: Final = _bedrock_runtime(arn)
    profile: Final = _profile_runs(_foundation_model_arn("us-east-1"))
    lookup_hosts: Final[list[str]] = []  # mutable-ok: the transport records which host each lookup reached

    def route(request: httpx.Request) -> httpx.Response:
        if not request.url.path.startswith("/inference-profiles/"):
            return runtime(request)
        lookup_hosts.append(request.url.host)
        return profile(request)

    respx_mock.get(path__startswith="/inference-profiles/").mock(side_effect=route)
    deployment: Final = {
        **_chat(f"bedrock/converse/{arn}"),
        "aws_bedrock_control_plane_endpoint": "https://bedrock-vpce.example.internal",
    }
    cost: Final = _cost(deployment, httpx.MockTransport(route), is_async)

    assert lookup_hosts == ["bedrock-vpce.example.internal"]
    assert cost == pytest.approx(_model_id_cost("bedrock/converse/{}", _PROFILE_MODEL))


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_responses_call_to_an_application_profile_arn_costs_what_its_model_costs(
    is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    transport, lookups = _bedrock_with_control_plane(arn, _profile_runs(_foundation_model_arn("us-east-1")), respx_mock)

    def responses_cost(model: str, model_transport: httpx.MockTransport) -> object:
        if is_async:
            response: Final = asyncio.run(
                litellm.aresponses(model=model, input="hi", client=AsyncHTTPHandler(transport=model_transport))
            )
            return response._hidden_params["response_cost"]
        sync_response: Final = litellm.responses(
            model=model, input="hi", client=HTTPHandler(client=httpx.Client(transport=model_transport))
        )
        return sync_response._hidden_params["response_cost"]

    model_id_cost: Final = responses_cost(
        f"bedrock/converse/{_PROFILE_MODEL}", httpx.MockTransport(_bedrock_runtime(_PROFILE_MODEL))
    )

    assert isinstance(model_id_cost, float) and model_id_cost > 0
    assert responses_cost(f"bedrock/converse/{arn}", transport) == pytest.approx(model_id_cost)
    assert len(lookups) == 1


_FIRST_OUTPUT_DEADLINE_SECONDS: Final = 5.0
_DEADLINE_SHORTER_THAN_THE_LOOKUP_TIMEOUT_SECONDS: Final = 0.8 * PROFILE_LOOKUP_TIMEOUT
_LONG_LOOKUP_WAIT_SECONDS: Final = 3 * _FIRST_OUTPUT_DEADLINE_SECONDS
_HANG_GUARD_SECONDS: Final = 60.0


@pytest.fixture
def _long_profile_lookup_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inference_profile_pricing, "INFERENCE_PROFILE_CALL_WAIT_SECONDS", _LONG_LOOKUP_WAIT_SECONDS)


def _never_answered(request: httpx.Request) -> httpx.ReadTimeout:
    return httpx.ReadTimeout("the control plane never answered", request=request)


def _hangs_until(released: threading.Event) -> Callable[[httpx.Request], httpx.Response]:
    profile: Final = _profile_runs(_foundation_model_arn("us-east-1"))

    def control_plane(request: httpx.Request) -> httpx.Response:
        if not released.wait(_HANG_GUARD_SECONDS):
            raise _never_answered(request)
        return profile(request)

    return control_plane


def _hung_then_answered(arn: str, is_async: bool, aws: respx.MockRouter) -> tuple[object, Sequence[str]]:
    released: Final = threading.Event()
    transport, lookups = _bedrock_with_control_plane(arn, _hangs_until(released), aws)
    _cost(_chat(f"bedrock/converse/{arn}"), transport, is_async)
    released.set()
    pricing: Final = application_profile_pricing(f"bedrock/converse/{arn}", {}, {}, None, None, None)
    assert pricing is not None
    settle_by: Final = time.monotonic() + _HANG_GUARD_SECONDS
    while pricing.settled_model_id() is None and time.monotonic() < settle_by:
        time.sleep(0.01)
    return _cost(_chat(f"bedrock/converse/{arn}"), transport, is_async), lookups


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_call_returns_while_its_profile_lookup_hangs_and_later_calls_are_priced_once_it_answers(
    is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    model_id_cost: Final = _model_id_cost("bedrock/converse/{}", _PROFILE_MODEL, is_async=is_async)

    later_cost, lookups = _hung_then_answered(arn, is_async, respx_mock)

    assert isinstance(model_id_cost, float) and model_id_cost > 0
    assert later_cost == pytest.approx(model_id_cost)
    assert len(lookups) == 1


def _bedrock_answering_once_its_profile_lookup_settles(
    arn: str, aws: respx.MockRouter
) -> tuple[httpx.MockTransport, Sequence[str]]:
    released: Final = threading.Event()
    control_plane, lookups = _bedrock_with_control_plane(arn, _hangs_until(released), aws)
    runtime: Final = _bedrock_runtime(arn)
    pricing: Final = application_profile_pricing(f"bedrock/converse/{arn}", {}, {}, None, None, None)
    assert pricing is not None

    def route(request: httpx.Request) -> httpx.Response:
        if request.url.host.startswith("bedrock."):
            return control_plane.handle_request(request)
        released.set()
        deadline: Final = time.monotonic() + _HANG_GUARD_SECONDS
        while pricing.settled_model_id() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        return runtime(request)

    return httpx.MockTransport(route), lookups


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
def test_a_profile_lookup_that_answers_after_the_wait_but_before_bedrock_answers_still_prices_the_call(
    stream: bool, is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    model_id_cost: Final = _model_id_cost("bedrock/converse/{}", _PROFILE_MODEL, stream, is_async)
    transport, lookups = _bedrock_answering_once_its_profile_lookup_settles(arn, respx_mock)

    cost: Final = _cost(_chat(f"bedrock/converse/{arn}", stream), transport, is_async)

    assert isinstance(model_id_cost, float) and model_id_cost > 0
    assert cost == pytest.approx(model_id_cost)
    assert len(lookups) == 1


def _router_with_a_first_output_deadline(model: str, deadline: float) -> litellm.Router:
    return litellm.Router(
        model_list=[{"model_name": "deployment", "litellm_params": {"model": model, "stream_ttft_timeout": deadline}}],
        num_retries=0,
    )


def _router_stream_cost(model: str, transport: httpx.MockTransport, is_async: bool, deadline: float) -> object:
    return _routed_stream_cost(_router_with_a_first_output_deadline(model, deadline), transport, is_async)


def _routed_stream_cost(
    router: litellm.Router, transport: httpx.MockTransport, is_async: bool, **request_params: object
) -> object:
    request: Final = {**_chat("deployment", stream=True), **request_params}

    async def async_stream() -> tuple[object, list[ModelResponseStream]]:
        response: Final = await router.acompletion(client=AsyncHTTPHandler(transport=transport), **request)
        assert isinstance(response, CustomStreamWrapper)
        return response, [chunk async for chunk in response]

    def sync_stream() -> tuple[object, list[ModelResponseStream]]:
        response: Final = router.completion(client=HTTPHandler(client=httpx.Client(transport=transport)), **request)
        assert isinstance(response, CustomStreamWrapper)
        return response, list(response)

    response, chunks = asyncio.run(async_stream()) if is_async else sync_stream()
    assert isinstance(response, CustomStreamWrapper)
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "hi"
    return response.logging_obj.response_cost_calculator(litellm.stream_chunk_builder(chunks))


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map", "_long_profile_lookup_wait")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_streamed_profile_call_answers_within_its_stream_ttft_timeout_while_its_lookup_is_slow_and_is_still_priced(
    is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    model_id_runtime: Final = httpx.MockTransport(_bedrock_runtime(_PROFILE_MODEL))
    model_id_cost: Final = _router_stream_cost(
        f"bedrock/converse/{_PROFILE_MODEL}", model_id_runtime, is_async, _FIRST_OUTPUT_DEADLINE_SECONDS
    )
    transport, lookups = _bedrock_answering_once_its_profile_lookup_settles(arn, respx_mock)

    cost: Final = _router_stream_cost(f"bedrock/converse/{arn}", transport, is_async, _FIRST_OUTPUT_DEADLINE_SECONDS)

    assert isinstance(model_id_cost, float) and model_id_cost > 0
    assert cost == pytest.approx(model_id_cost)
    assert len(lookups) == 1


def _streamed_cost(router: litellm.Router) -> object:
    response: Final = router.completion(**_chat("deployment", stream=True))
    assert isinstance(response, CustomStreamWrapper)
    chunks: Final = list(response)
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "hi"
    return response.logging_obj.response_cost_calculator(litellm.stream_chunk_builder(chunks))


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
def test_a_profile_lookup_slower_than_a_sync_streamed_calls_first_output_deadline_still_prices_the_next_call(
    respx_mock: respx.MockRouter,
) -> None:
    arn: Final = _fresh_application_profile_arn()
    model_id_runtime: Final = httpx.MockTransport(_bedrock_runtime(_PROFILE_MODEL))
    model_id_cost: Final = _router_stream_cost(
        f"bedrock/converse/{_PROFILE_MODEL}", model_id_runtime, is_async=False, deadline=_FIRST_OUTPUT_DEADLINE_SECONDS
    )
    profile: Final = json.dumps({"models": [{"modelArn": _foundation_model_arn("us-east-1")}], "type": "APPLICATION"})
    _, lookups = _bedrock_with_control_plane(
        arn, slow_upstream_answer(profile.encode(), first_byte_seconds=PROFILE_LOOKUP_TIMEOUT), respx_mock
    )
    respx_mock.post(path__startswith="/model/").mock(side_effect=_bedrock_runtime(arn))
    router: Final = _router_with_a_first_output_deadline(
        f"bedrock/converse/{arn}", _DEADLINE_SHORTER_THAN_THE_LOOKUP_TIMEOUT_SECONDS
    )
    pricing: Final = application_profile_pricing(f"bedrock/converse/{arn}", {}, {}, None, None, None)
    assert pricing is not None

    _streamed_cost(router)
    settle_by: Final = time.monotonic() + FIRST_LOOKUP_WAIT_SECONDS
    while pricing.settled_model_id() is None and time.monotonic() < settle_by:
        time.sleep(0.01)
    next_cost: Final = _streamed_cost(router)

    assert isinstance(model_id_cost, float) and model_id_cost > 0
    assert next_cost == pytest.approx(model_id_cost)
    assert len(lookups) == 1


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map", "_long_profile_lookup_wait")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_streamed_profile_call_does_not_wait_on_its_lookup_under_a_default_stream_ttft_timeout_given_as_a_string(
    is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    model_id_runtime: Final = httpx.MockTransport(_bedrock_runtime(_PROFILE_MODEL))
    model_id_cost: Final = _router_stream_cost(
        f"bedrock/converse/{_PROFILE_MODEL}", model_id_runtime, is_async, _FIRST_OUTPUT_DEADLINE_SECONDS
    )
    transport, lookups = _bedrock_answering_once_its_profile_lookup_settles(arn, respx_mock)
    router: Final = litellm.Router(
        model_list=[{"model_name": "deployment", "litellm_params": {"model": f"bedrock/converse/{arn}"}}],
        default_litellm_params={"stream_ttft_timeout": str(_FIRST_OUTPUT_DEADLINE_SECONDS)},
        num_retries=0,
    )

    cost: Final = _routed_stream_cost(router, transport, is_async)

    assert isinstance(model_id_cost, float) and model_id_cost > 0
    assert cost == pytest.approx(model_id_cost)
    assert len(lookups) == 1


def _bedrock_answering_while_its_profile_lookup_waits_for_it(
    arn: str, aws: respx.MockRouter, released: threading.Event
) -> tuple[httpx.MockTransport, Sequence[str]]:
    bedrock_called: Final = threading.Event()
    profile: Final = _profile_runs(_foundation_model_arn("us-east-1"))

    def control_plane(request: httpx.Request) -> httpx.Response:
        if bedrock_called.wait(_LONG_LOOKUP_WAIT_SECONDS / 4) and not released.wait(_HANG_GUARD_SECONDS):
            raise _never_answered(request)
        return profile(request)

    bedrock, lookups = _bedrock_with_control_plane(arn, control_plane, aws)

    def route(request: httpx.Request) -> httpx.Response:
        if not request.url.host.startswith("bedrock."):
            bedrock_called.set()
        return bedrock.handle_request(request)

    return httpx.MockTransport(route), lookups


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map", "_long_profile_lookup_wait")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_streamed_profile_call_still_waits_on_its_lookup_under_a_stream_ttft_timeout_sent_through_the_proxy(
    is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    model_id_runtime: Final = httpx.MockTransport(_bedrock_runtime(_PROFILE_MODEL))
    model_id_cost: Final = _router_stream_cost(
        f"bedrock/converse/{_PROFILE_MODEL}", model_id_runtime, is_async, _FIRST_OUTPUT_DEADLINE_SECONDS
    )
    released: Final = threading.Event()
    transport, lookups = _bedrock_answering_while_its_profile_lookup_waits_for_it(arn, respx_mock, released)
    router: Final = litellm.Router(
        model_list=[{"model_name": "deployment", "litellm_params": {"model": f"bedrock/converse/{arn}"}}],
        num_retries=0,
    )
    request_data: Final = {"stream_ttft_timeout": 2 * _LONG_LOOKUP_WAIT_SECONDS}
    proxy_data: Final = LiteLLMProxyRequestSetup.add_litellm_data_for_backend_llm_call(
        headers={}, request_data=request_data, user_api_key_dict=UserAPIKeyAuth()
    )

    cost: Final = _routed_stream_cost(router, transport, is_async, **request_data, **proxy_data)
    released.set()

    assert isinstance(model_id_cost, float) and model_id_cost > 0
    assert cost == pytest.approx(model_id_cost)
    assert len(lookups) == 1


def _profile_readable_only_with(access_key_id: str) -> Callable[[httpx.Request], httpx.Response]:
    profile: Final = _profile_runs(_foundation_model_arn("us-east-1"))

    def control_plane(request: httpx.Request) -> httpx.Response:
        if f"Credential={access_key_id}/" in request.headers["authorization"]:
            return profile(request)
        return _get_inference_profile_denied(request)

    return control_plane


@pytest.mark.usefixtures("_aws_test_credentials", "local_model_cost_map")
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_a_profile_lookup_denied_to_one_aws_identity_prices_every_identity_once_another_identity_reads_it(
    is_async: bool, respx_mock: respx.MockRouter
) -> None:
    arn: Final = _fresh_application_profile_arn()
    transport, lookups = _bedrock_with_control_plane(arn, _profile_readable_only_with("allowed-key-id"), respx_mock)
    model_id_cost: Final = _model_id_cost("bedrock/converse/{}", _PROFILE_MODEL, is_async=is_async)

    def cost_as(access_key_id: str) -> object:
        request: Final = {
            **_chat(f"bedrock/converse/{arn}"),
            "aws_access_key_id": access_key_id,
            "aws_secret_access_key": "test-secret",
        }
        return _cost(request, transport, is_async)

    costs: Final = (cost_as("denied-key-id"), cost_as("allowed-key-id"), cost_as("denied-key-id"))

    assert isinstance(model_id_cost, float) and model_id_cost > 0
    assert costs == (None, pytest.approx(model_id_cost), pytest.approx(model_id_cost))
    assert len(lookups) == 2


_NOVA_STREAM_MODEL: Final = "us.amazon.nova-2-lite-v1:0"
_NOVA_STREAM_MESSAGES: Final = ({"role": "user", "content": "What is the capital of France?"},)
_ALL_ZERO_USAGE: Final = {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}
_NovaStreamEvent = tuple[str, Mapping[str, object]]


def _converse_route_body(events: Sequence[_NovaStreamEvent]) -> bytes:
    return b"".join(_converse_event_frame(event_type, body) for event_type, body in events)


def _invoke_route_body(events: Sequence[_NovaStreamEvent]) -> bytes:
    return b"".join(_bedrock_event_stream_frame({event_type: body}) for event_type, body in events)


_CONVERSE_ROUTE: Final = (f"bedrock/converse/{_NOVA_STREAM_MODEL}", _converse_route_body)
_INVOKE_ROUTE: Final = (f"bedrock/invoke/{_NOVA_STREAM_MODEL}", _invoke_route_body)


def _nova_stream_events(
    grounded: bool, usage: Mapping[str, int] | None, stop_reason: str = "end_turn"
) -> tuple[_NovaStreamEvent, ...]:
    grounding_search: Final[tuple[_NovaStreamEvent, ...]] = (
        (
            "contentBlockStart",
            {
                "contentBlockIndex": 0,
                "start": {"toolUse": {"toolUseId": "grounding-1", "name": "nova_grounding", "type": "server_tool_use"}},
            },
        ),
        ("contentBlockStop", {"contentBlockIndex": 0}),
    )
    text_index: Final = 1 if grounded else 0
    metadata: Final[tuple[_NovaStreamEvent, ...]] = (
        (("metadata", {"usage": usage, "metrics": {"latencyMs": 333}}),) if usage is not None else ()
    )
    return (
        ("messageStart", {"role": "assistant"}),
        *(grounding_search if grounded else ()),
        ("contentBlockDelta", {"contentBlockIndex": text_index, "delta": {"text": "The capital of France"}}),
        ("contentBlockDelta", {"contentBlockIndex": text_index, "delta": {"text": " is Paris."}}),
        ("contentBlockStop", {"contentBlockIndex": text_index}),
        ("messageStop", {"stopReason": stop_reason}),
        *metadata,
    )


async def _nova_stream(
    model: str, body: bytes, async_mode: bool
) -> tuple[CustomStreamWrapper, tuple[ModelResponseStream, ...]]:
    def reply(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers=_event_stream_headers())

    transport: Final = httpx.MockTransport(reply)
    request: Final = {
        "model": model,
        "messages": list(_NOVA_STREAM_MESSAGES),
        "aws_region_name": "us-east-1",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not async_mode:
        sync_stream: Final = litellm.completion(**request, client=HTTPHandler(client=httpx.Client(transport=transport)))
        assert isinstance(sync_stream, CustomStreamWrapper)
        return sync_stream, tuple(sync_stream)
    async_stream: Final = await litellm.acompletion(**request, client=AsyncHTTPHandler(transport=transport))
    assert isinstance(async_stream, CustomStreamWrapper)
    return async_stream, tuple([chunk async for chunk in async_stream])


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    ("model", "stream_body", "grounded"),
    [
        pytest.param(*_CONVERSE_ROUTE, False, id="converse"),
        pytest.param(*_CONVERSE_ROUTE, True, id="converse-grounded"),
        pytest.param(*_INVOKE_ROUTE, False, id="invoke"),
    ],
)
@pytest.mark.asyncio
async def test_a_nova_stream_reporting_all_zero_usage_is_estimated_like_one_reporting_none(
    _aws_test_credentials: None,
    model: str,
    stream_body: Callable[[Sequence[_NovaStreamEvent]], bytes],
    grounded: bool,
    async_mode: bool,
) -> None:
    zero_report_stream, zero_report_chunks = await _nova_stream(
        model, stream_body(_nova_stream_events(grounded, _ALL_ZERO_USAGE)), async_mode
    )
    _, no_report_chunks = await _nova_stream(model, stream_body(_nova_stream_events(grounded, None)), async_mode)

    usage: Final = zero_report_chunks[-1].usage
    estimate: Final = no_report_chunks[-1].usage
    server_tool_use: Final = getattr(usage, "server_tool_use", None)
    assert usage.prompt_tokens > 0 and usage.completion_tokens > 0
    assert (usage.prompt_tokens, usage.completion_tokens) == (estimate.prompt_tokens, estimate.completion_tokens)
    assert (server_tool_use and server_tool_use.web_search_requests) == (1 if grounded else None)
    assert zero_report_stream.final_usage() is None


@pytest.mark.parametrize(
    ("usage_block", "grounded", "expected_prompt_cached_and_completion_tokens"),
    [
        pytest.param({"inputTokens": 12, "outputTokens": 7, "totalTokens": 19}, False, (12, 0, 7), id="uncached"),
        pytest.param(
            {"inputTokens": 12, "outputTokens": 7, "totalTokens": 19}, True, (12, 0, 7), id="uncached-grounded"
        ),
        pytest.param(
            {"inputTokens": 0, "cacheReadInputTokens": 1500, "outputTokens": 7, "totalTokens": 1507},
            False,
            (1500, 1500, 7),
            id="full-cache-hit",
        ),
        pytest.param({"inputTokens": 12, "outputTokens": 0, "totalTokens": 12}, False, (12, 0, 0), id="no-output"),
    ],
)
@pytest.mark.asyncio
async def test_a_nova_stream_reporting_usage_keeps_the_bedrock_counts(
    _aws_test_credentials: None,
    usage_block: Mapping[str, int],
    grounded: bool,
    expected_prompt_cached_and_completion_tokens: tuple[int, int, int],
) -> None:
    model, stream_body = _CONVERSE_ROUTE
    stream, chunks = await _nova_stream(model, stream_body(_nova_stream_events(grounded, usage_block)), True)

    usage: Final = chunks[-1].usage
    final_usage: Final = stream.final_usage()
    server_tool_use: Final = getattr(usage, "server_tool_use", None)
    assert (
        usage.prompt_tokens,
        usage.prompt_tokens_details.cached_tokens,
        usage.completion_tokens,
    ) == expected_prompt_cached_and_completion_tokens
    assert (server_tool_use and server_tool_use.web_search_requests) == (1 if grounded else None)
    assert isinstance(final_usage, litellm.Usage)
    assert (final_usage.prompt_tokens, final_usage.completion_tokens) == (usage.prompt_tokens, usage.completion_tokens)


@pytest.mark.parametrize("include_usage", [False, True])
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_a_traced_nova_stream_reporting_all_zero_usage_rebuilds_from_dumped_chunks_as_an_estimate(
    _aws_test_credentials: None, async_mode: bool, include_usage: bool
) -> None:
    model, stream_body = _CONVERSE_ROUTE
    traced_zero_report: Final = (
        "metadata",
        {"usage": _ALL_ZERO_USAGE, "metrics": {"latencyMs": 1}, "trace": {"guardrail": {"inputAssessment": {}}}},
    )
    body: Final = stream_body((*_nova_stream_events(False, None), traced_zero_report))

    def reply(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers=_event_stream_headers())

    request: Final = {
        "model": model,
        "messages": list(_NOVA_STREAM_MESSAGES),
        "aws_region_name": "us-east-1",
        "stream": True,
        **({"stream_options": {"include_usage": True}} if include_usage else {}),
    }
    transport: Final = httpx.MockTransport(reply)
    chunks: Final = (
        [chunk async for chunk in await litellm.acompletion(**request, client=AsyncHTTPHandler(transport=transport))]
        if async_mode
        else list(litellm.completion(**request, client=HTTPHandler(client=httpx.Client(transport=transport))))
    )
    _, no_report_chunks = await _nova_stream(model, stream_body(_nova_stream_events(False, None)), async_mode)

    rebuilt: Final = litellm.stream_chunk_builder(
        chunks=[chunk.model_dump() for chunk in chunks], messages=list(_NOVA_STREAM_MESSAGES)
    )
    estimate: Final = no_report_chunks[-1].usage
    assert not any(getattr(chunk, "usage", None) is not None and chunk.usage.prompt_tokens == 0 for chunk in chunks)
    assert (rebuilt.usage.prompt_tokens, rebuilt.usage.completion_tokens) == (
        estimate.prompt_tokens,
        estimate.completion_tokens,
    )
    assert rebuilt.usage.prompt_tokens > 0


@pytest.mark.parametrize(
    ("stop_reason", "estimated"),
    [
        ("end_turn", True),
        ("tool_use", True),
        ("max_tokens", True),
        ("stop_sequence", True),
        ("model_context_window_exceeded", True),
        ("malformed_model_output", True),
        ("malformed_tool_use", True),
        ("guardrail_intervened", False),
        ("content_filtered", False),
    ],
)
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.asyncio
async def test_a_nova_stream_reporting_all_zero_usage_is_estimated_unless_a_filter_blocked_it(
    _aws_test_credentials: None, async_mode: bool, stop_reason: str, estimated: bool
) -> None:
    model, stream_body = _CONVERSE_ROUTE
    stream, chunks = await _nova_stream(
        model, stream_body(_nova_stream_events(False, _ALL_ZERO_USAGE, stop_reason=stop_reason)), async_mode
    )
    _, no_report_chunks = await _nova_stream(model, stream_body(_nova_stream_events(False, None)), async_mode)

    usage: Final = chunks[-1].usage
    no_report: Final = no_report_chunks[-1].usage
    final_usage: Final = stream.final_usage()
    assert (usage.prompt_tokens, usage.completion_tokens) == (
        (no_report.prompt_tokens, no_report.completion_tokens) if estimated else (0, 0)
    )
    assert final_usage is None if estimated else (final_usage.prompt_tokens, final_usage.completion_tokens) == (0, 0)


@pytest.mark.asyncio
async def test_a_logged_nova_stream_reporting_all_zero_usage_is_billed_on_estimated_tokens(
    _aws_test_credentials: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    callback: Final = _LoggedCall()
    monkeypatch.setattr(litellm, "callbacks", [callback])
    model, stream_body = _CONVERSE_ROUTE
    body: Final = stream_body(_nova_stream_events(False, _ALL_ZERO_USAGE))

    def reply(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers=_event_stream_headers())

    stream: Final = await litellm.acompletion(
        model=model,
        messages=list(_NOVA_STREAM_MESSAGES),
        aws_region_name="us-east-1",
        stream=True,
        client=AsyncHTTPHandler(transport=httpx.MockTransport(reply)),
    )
    text: Final = "".join([chunk.choices[0].delta.content or "" async for chunk in stream])
    logged: Final = await asyncio.wait_for(callback.logged, timeout=10)
    standard_logging_object: Final = logged["standard_logging_object"]
    prompt_tokens: Final = standard_logging_object["prompt_tokens"]
    completion_tokens: Final = standard_logging_object["completion_tokens"]
    prompt_cost, completion_cost = litellm.cost_per_token(
        model=_NOVA_STREAM_MODEL,
        custom_llm_provider="bedrock",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )

    assert prompt_tokens == litellm.token_counter(model=_NOVA_STREAM_MODEL, messages=list(_NOVA_STREAM_MESSAGES))
    assert completion_tokens == litellm.token_counter(model=_NOVA_STREAM_MODEL, text=text, count_response_tokens=True)
    assert completion_tokens > 0
    assert logged["response_cost"] == pytest.approx(prompt_cost + completion_cost)
    assert logged["response_cost"] > 0
