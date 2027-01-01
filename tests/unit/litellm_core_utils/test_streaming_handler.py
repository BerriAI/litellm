import asyncio
import datetime
import itertools
import json
import logging
import queue
import sys
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, islice
from types import CodeType, FrameType, MappingProxyType, TracebackType
from typing import AsyncIterator, Callable, Final, Iterator, Literal, NoReturn, Optional, Tuple, cast
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import anyio
import httpx
import pytest
import respx
from openai import AsyncOpenAI, AsyncStream, OpenAI, Stream
from openai.types.chat import ChatCompletionChunk, ChatCompletionStreamOptionsParam
from openai.types.completion import Completion
from pydantic import BaseModel, ConfigDict, TypeAdapter

import litellm
from litellm import completion, verbose_logger
from litellm._logging import session_id_var, trace_id_var
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
from litellm.litellm_core_utils.litellm_logging import BilledRoundsSpend, Logging
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
    convert_to_streaming_response,
    convert_to_streaming_response_async,
)
from litellm.litellm_core_utils.streaming_handler import (
    CustomStreamWrapper,
    _ProviderChunkEarlyReturn,
    _ProviderChunkParsed,
    convert_generic_chunk_to_model_response_stream,
)
from litellm.llms.anthropic.chat.handler import ModelResponseIterator as AnthropicModelResponseIterator
from litellm.llms.azure_ai.chat.transformation import AzureAIChatCompletionResponseIterator
from litellm.llms.base_llm.base_model_iterator import UPSTREAM_ABORT_MESSAGE
from litellm.llms.custom_httpx.http_handler import HTTPHandler, MaskedHTTPStatusError
from litellm.llms.databricks.chat.transformation import DatabricksChatResponseIterator
from litellm.llms.databricks.streaming_utils import ModelResponseIterator as OpenAILikeModelResponseIterator
from litellm.llms.hosted_vllm.chat.transformation import HostedVLLMChatConfig
from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler
from litellm.llms.openrouter.chat.transformation import OpenRouterChatCompletionStreamingHandler
from litellm.llms.vertex_ai.common_utils import VertexAIError
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    ModelResponseIterator as GeminiModelResponseIterator,
)
from litellm.responses.mcp.chat_completions_handler import _add_mcp_metadata_to_response
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.llms.openai import ChatCompletionToolCallChunk, ChatCompletionToolCallFunctionChunk
from litellm.types.utils import (
    ChatCompletionTokenLogprob,
    ChoiceLogprobs,
    CompletionTokensDetailsWrapper,
    CostBreakdown,
    Delta,
    GenericStreamingChunk,
    ModelResponse,
    ModelResponseStream,
    PromptTokensDetailsWrapper,
    StandardLoggingPayload,
    StreamingChoices,
    Usage,
)
from litellm.utils import ModelResponseListIterator
from tests.unit.litellm_core_utils.weakly_parked_logger import weakly_parked_logger


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("transport", ["sdk", "http_handler"])
@pytest.mark.parametrize("fingerprint", ["fp_ollama", "fp_openai", None])
async def test_ollama_stream_ids_match_usage_and_spend_logs(
    async_stream: bool,
    transport: str,
    fingerprint: str | None,
) -> None:
    from datetime import datetime

    from openai.types.chat import ChatCompletionChunk

    from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import convert_to_model_response_object
    from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    parser: Final = OpenAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    bodies: Final = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "h"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": "i"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}},
    ]
    raw_chunks: Final = [
        {
            "id": "chatcmpl-0",
            "object": "chat.completion.chunk",
            "model": "gpt-oss:20b",
            "created": 1,
            "system_fingerprint": fingerprint,
            **body,
        }
        for body in bodies
    ]
    chunks: Final = [
        ChatCompletionChunk(**body) if transport == "sdk" else parser.chunk_parser(body) for body in raw_chunks
    ]
    streams: Final = [
        CustomStreamWrapper(
            completion_stream=ModelResponseListIterator(model_responses=chunks),
            model="gpt-oss:20b",
            custom_llm_provider="openai",
            stream_options={"include_usage": True},
            logging_obj=Logging(
                model="gpt-oss:20b",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
                call_type="acompletion",
                start_time=1.0,
                litellm_call_id="same-client-call-id",
                function_id="test",
            ),
        )
        for _ in range(2)
    ]
    received_streams: Final = (
        [chunk async for chunk in streams[0]] if async_stream else list(streams[0]),
        [chunk async for chunk in streams[1]] if async_stream else list(streams[1]),
    )
    for received in received_streams:
        assembled: Final = litellm.stream_chunk_builder(chunks=received)
        assert assembled.choices[0].message.content == "hi"
        assert assembled.usage.total_tokens == 6
        assert len({chunk.id for chunk in received}) == 1
        assert received[-1].usage.total_tokens == 6
        assert assembled.id == received[0].id
        reparsed: Final = convert_to_model_response_object(
            response_object=assembled.model_dump(),
            model_response_object=ModelResponse(),
        )
        assert reparsed.id == assembled.id
        logged: Final = get_logging_payload(
            kwargs={"call_type": "acompletion", "litellm_call_id": "same-client-call-id", "response_cost": 0.01},
            response_obj=assembled,
            start_time=datetime(2025, 1, 1),
            end_time=datetime(2025, 1, 1),
        )
        assert logged["request_id"] == assembled.id
        if fingerprint == "fp_ollama":
            assert assembled.id != "chatcmpl-0"
            assert received[0].provider_specific_fields == {"original_response_id": "chatcmpl-0"}
            assert assembled.provider_specific_fields == {"original_response_id": "chatcmpl-0"}
        else:
            assert assembled.id == "chatcmpl-0"
    assert len({chunks[0].id for chunks in received_streams}) == (2 if fingerprint == "fp_ollama" else 1)
    assert all(chunk.id == "chatcmpl-0" for chunk in chunks)


@pytest.fixture
def initialized_custom_stream_wrapper() -> CustomStreamWrapper:
    streaming_handler = CustomStreamWrapper(
        completion_stream=None,
        model=None,
        logging_obj=MagicMock(),
        custom_llm_provider=None,
    )
    return streaming_handler


@pytest.fixture
def logging_obj() -> Logging:
    import time

    logging_obj = Logging(
        model="my-random-model",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="12345",
        function_id="1245",
    )
    return logging_obj


bedrock_chunks = [
    ModelResponseStream(
        id="chatcmpl-d249def8-a78b-464c-87b5-3a6f43565292",
        created=1742056047,
        model=None,
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="I'm Claude",
                    role="assistant",
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields={},
        usage=None,
    ),
    ModelResponseStream(
        id="chatcmpl-fe559823-b383-4249-ab87-52f6ad9d08c2",
        created=1742056047,
        model=None,
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content=", an AI",
                    role="assistant",
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields={},
        usage=None,
    ),
    ModelResponseStream(
        id="chatcmpl-c1c6cc2f-75b9-4a24-88b9-4e5aacd0268b",
        created=1742056047,
        model=None,
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="",
                    role="assistant",
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields={},
        usage=None,
    ),
]


def test_is_chunk_non_empty(initialized_custom_stream_wrapper: CustomStreamWrapper):
    """Unit test if non-empty when reasoning_content is present"""
    chunk = {
        "id": "e89b6501-8ac2-464c-9550-7cd3daf94350",
        "object": "chat.completion.chunk",
        "created": 1741037890,
        "model": "deepseek-reasoner",
        "system_fingerprint": "fp_5417b77867_prod0225",
        "choices": [
            {
                "index": 0,
                "delta": {"content": None, "reasoning_content": "."},
                "logprobs": None,
                "finish_reason": None,
            }
        ],
    }
    assert initialized_custom_stream_wrapper.is_chunk_non_empty(
        completion_obj=MagicMock(),
        model_response=ModelResponseStream(**chunk),
        response_obj=MagicMock(),
    )


def test_is_chunk_non_empty_keeps_thinking_blocks_without_other_content(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Encrypted reasoning arrives as thinking_blocks and nothing else, so that delta has to be yielded."""
    chunk: Final = ModelResponseStream(
        id="chunk-thinking",
        object="chat.completion.chunk",
        created=1,
        model="chatgpt/gpt-6.1-sol",
        choices=[
            StreamingChoices(
                index=0,
                finish_reason=None,
                delta=Delta(
                    thinking_blocks=[
                        {"type": "redacted_thinking", "data": "litellm_encrypted_reasoning:gAAAA"}
                    ]
                ),
            )
        ],
    )
    assert (
        initialized_custom_stream_wrapper.is_chunk_non_empty(
            completion_obj={},
            model_response=chunk,
            response_obj={},
        )
        is True
    )


def test_is_chunk_non_empty_with_annotations(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Unit test if non-empty when annotations are present"""
    chunk = {
        "id": "e89b6501-8ac2-464c-9550-7cd3daf94350",
        "object": "chat.completion.chunk",
        "created": 1741037890,
        "model": "deepseek-reasoner",
        "system_fingerprint": "fp_5417b77867_prod0225",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "content": None,
                    "annotations": [
                        {"type": "url_citation", "url": "https://www.google.com"}
                    ],
                },
                "logprobs": None,
                "finish_reason": None,
            }
        ],
    }
    assert (
        initialized_custom_stream_wrapper.is_chunk_non_empty(
            completion_obj=MagicMock(),
            model_response=ModelResponseStream(**chunk),
            response_obj=MagicMock(),
        )
        is True
    )


def test_optional_combine_thinking_block_in_choices(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Test that reasoning_content is properly combined with content using <think> tags"""
    # Setup the wrapper to use the merge feature
    initialized_custom_stream_wrapper.merge_reasoning_content_in_choices = True

    # First chunk with reasoning_content - should add <think> tag
    first_chunk = {
        "id": "chunk1",
        "object": "chat.completion.chunk",
        "created": 1741037890,
        "model": "deepseek-reasoner",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "content": "",
                    "reasoning_content": "Let me think about this",
                },
                "finish_reason": None,
            }
        ],
    }

    # Middle chunk with more reasoning_content
    middle_chunk = {
        "id": "chunk2",
        "object": "chat.completion.chunk",
        "created": 1741037891,
        "model": "deepseek-reasoner",
        "choices": [
            {
                "index": 0,
                "delta": {"content": "", "reasoning_content": " step by step"},
                "finish_reason": None,
            }
        ],
    }

    # Final chunk with actual content - should add </think> tag
    final_chunk = {
        "id": "chunk3",
        "object": "chat.completion.chunk",
        "created": 1741037892,
        "model": "deepseek-reasoner",
        "choices": [
            {
                "index": 0,
                "delta": {"content": "The answer is 42", "reasoning_content": None},
                "finish_reason": None,
            }
        ],
    }

    # Process first chunk
    first_response = ModelResponseStream(**first_chunk)
    initialized_custom_stream_wrapper._optional_combine_thinking_block_in_choices(
        first_response
    )
    print("first_response", json.dumps(first_response, indent=4, default=str))
    assert first_response.choices[0].delta.content == "<think>Let me think about this"
    # assert the response does not have attribute reasoning_content
    assert not hasattr(first_response.choices[0].delta, "reasoning_content")

    assert initialized_custom_stream_wrapper.sent_first_thinking_block is True

    # Process middle chunk
    middle_response = ModelResponseStream(**middle_chunk)
    initialized_custom_stream_wrapper._optional_combine_thinking_block_in_choices(
        middle_response
    )
    print("middle_response", json.dumps(middle_response, indent=4, default=str))
    assert middle_response.choices[0].delta.content == " step by step"
    assert not hasattr(middle_response.choices[0].delta, "reasoning_content")

    # Process final chunk
    final_response = ModelResponseStream(**final_chunk)
    initialized_custom_stream_wrapper._optional_combine_thinking_block_in_choices(
        final_response
    )
    print("final_response", json.dumps(final_response, indent=4, default=str))
    assert final_response.choices[0].delta.content == "</think>The answer is 42"
    assert initialized_custom_stream_wrapper.sent_last_thinking_block is True
    assert not hasattr(final_response.choices[0].delta, "reasoning_content")


def test_multi_chunk_reasoning_and_content(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Test handling of multiple reasoning chunks followed by multiple content chunks"""
    # Setup the wrapper to use the merge feature
    initialized_custom_stream_wrapper.merge_reasoning_content_in_choices = True
    initialized_custom_stream_wrapper.sent_first_thinking_block = False
    initialized_custom_stream_wrapper.sent_last_thinking_block = False

    # Create test chunks
    chunks = [
        # Chunk 1: First reasoning chunk
        {
            "id": "chunk1",
            "object": "chat.completion.chunk",
            "created": 1741037890,
            "model": "deepseek-reasoner",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "content": "",
                        "reasoning_content": "To solve this problem",
                    },
                    "finish_reason": None,
                }
            ],
        },
        # Chunk 2: Second reasoning chunk
        {
            "id": "chunk2",
            "object": "chat.completion.chunk",
            "created": 1741037891,
            "model": "deepseek-reasoner",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "content": "",
                        "reasoning_content": ", I need to calculate 6 * 7",
                    },
                    "finish_reason": None,
                }
            ],
        },
        # Chunk 3: Third reasoning chunk
        {
            "id": "chunk3",
            "object": "chat.completion.chunk",
            "created": 1741037892,
            "model": "deepseek-reasoner",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "", "reasoning_content": " which equals 42"},
                    "finish_reason": None,
                }
            ],
        },
        # Chunk 4: First content chunk (transition from reasoning to content)
        {
            "id": "chunk4",
            "object": "chat.completion.chunk",
            "created": 1741037893,
            "model": "deepseek-reasoner",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "content": "The answer to your question",
                        "reasoning_content": None,
                    },
                    "finish_reason": None,
                }
            ],
        },
        # Chunk 5: Second content chunk
        {
            "id": "chunk5",
            "object": "chat.completion.chunk",
            "created": 1741037894,
            "model": "deepseek-reasoner",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": " is 42.", "reasoning_content": None},
                    "finish_reason": None,
                }
            ],
        },
    ]

    # Expected content after processing each chunk
    expected_contents = [
        "<think>To solve this problem",
        ", I need to calculate 6 * 7",
        " which equals 42",
        "</think>The answer to your question",
        " is 42.",
    ]

    # Process each chunk and verify results
    for i, (chunk, expected_content) in enumerate(zip(chunks, expected_contents)):
        response = ModelResponseStream(**chunk)
        initialized_custom_stream_wrapper._optional_combine_thinking_block_in_choices(
            response
        )

        # Check content
        assert (
            response.choices[0].delta.content == expected_content
        ), f"Chunk {i+1}: content mismatch"

        # Check reasoning_content was removed
        assert not hasattr(
            response.choices[0].delta, "reasoning_content"
        ), f"Chunk {i+1}: reasoning_content should be removed"

    # Verify final state
    assert initialized_custom_stream_wrapper.sent_first_thinking_block is True
    assert initialized_custom_stream_wrapper.sent_last_thinking_block is True


def _stream_chunk(delta: dict[str, object], finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(choices=[{"index": 0, "delta": delta, "finish_reason": finish_reason}])


def _content_through_first_call(deltas: Sequence[Delta]) -> str:
    first_call: Final = next(
        (index for index, delta in enumerate(deltas) if delta.tool_calls or delta.function_call), len(deltas)
    )
    return "".join(delta.content or "" for delta in deltas[: first_call + 1])


_GET_WEATHER_CALL: Final = {
    "index": 0,
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.parametrize(
    "chunks,expected_content,expected_tool_calls",
    [
        (
            (
                _stream_chunk({"reasoning_content": "Check the weather"}),
                _stream_chunk({"tool_calls": [_GET_WEATHER_CALL]}),
                _stream_chunk({}, "tool_calls"),
            ),
            "<think>Check the weather</think>",
            1,
        ),
        (
            (
                _stream_chunk({"reasoning_content": "Pick a function"}),
                _stream_chunk({"function_call": {"name": "get_weather", "arguments": "{}"}}),
                _stream_chunk({}, "function_call"),
            ),
            "<think>Pick a function</think>",
            0,
        ),
        (
            (
                _stream_chunk({"reasoning_content": "Step one"}),
                _stream_chunk({"reasoning_content": ", step two"}),
                _stream_chunk({}, "length"),
            ),
            "<think>Step one, step two</think>",
            0,
        ),
        (
            (
                _stream_chunk({"reasoning_content": "a"}),
                _stream_chunk({"content": "b"}),
                _stream_chunk({"reasoning_content": "c"}),
                _stream_chunk({"content": "d"}),
                _stream_chunk({}, "stop"),
            ),
            "<think>a</think>b<think>c</think>d",
            0,
        ),
        (
            (_stream_chunk({"content": "hi"}), _stream_chunk({}, "stop")),
            "hi",
            0,
        ),
    ],
    ids=[
        "reasoning_then_tool_call",
        "reasoning_then_function_call",
        "reasoning_cut_by_length",
        "reasoning_after_answer",
        "answer_without_reasoning",
    ],
)
async def test_merged_reasoning_stream_keeps_think_tags_balanced(
    logging_obj: Logging,
    is_async: bool,
    chunks: tuple[ModelResponseStream, ...],
    expected_content: str,
    expected_tool_calls: int,
) -> None:
    response: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=[chunk.model_copy(deep=True) for chunk in chunks]),
        model="deepseek-reasoner",
        logging_obj=logging_obj,
    )
    response.merge_reasoning_content_in_choices = True

    deltas: Final = (
        tuple([chunk.choices[0].delta async for chunk in response])
        if is_async
        else tuple(chunk.choices[0].delta for chunk in response)
    )
    logged: Final = litellm.stream_chunk_builder(chunks=response.chunks)

    assert "".join(delta.content or "" for delta in deltas) == expected_content
    assert _content_through_first_call(deltas) == expected_content
    assert sum(len(delta.tool_calls or ()) for delta in deltas) == expected_tool_calls
    assert logged.choices[0].message.content == (expected_content or None)
    assert any(chunk.choices[0].finish_reason for chunk in response.chunks if chunk.choices) == any(
        chunk.choices[0].finish_reason for chunk in chunks
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_merged_reasoning_stream_cut_mid_reasoning_fails_instead_of_closing_the_think_block(
    logging_obj: Logging, sync_mode: bool
) -> None:
    response: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[_stream_chunk({"reasoning_content": "Still thinking"})]
        ),
        model="deepseek-reasoner",
        logging_obj=logging_obj,
    )
    response.merge_reasoning_content_in_choices = True

    with pytest.raises(MidStreamFallbackError) as excinfo:
        await _collect(response, sync_mode)

    assert excinfo.value.generated_content == "<think>Still thinking"


@pytest.mark.parametrize(
    "chunks",
    [
        (_stream_chunk({"content": ""}, "stop"),),
        (_stream_chunk({"content": "Hi"}), _stream_chunk({"content": ""}, "stop")),
    ],
    ids=["no_content_before_finish", "content_before_finish"],
)
def test_stream_sends_the_assistant_role_exactly_once(
    logging_obj: Logging, chunks: tuple[ModelResponseStream, ...]
) -> None:
    response: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=[chunk.model_copy(deep=True) for chunk in chunks]),
        model="grok-4.20-non-reasoning",
        logging_obj=logging_obj,
    )

    emitted: Final = tuple(response)

    assert [chunk.choices[0].delta.role for chunk in emitted if chunk.choices] == ["assistant"] + [None] * (
        len(chunks) - 1
    ), emitted
    assert emitted[-1].choices[0].finish_reason == "stop", emitted


def test_finish_chunk_of_another_choice_leaves_the_role_for_the_first_content_chunk(logging_obj: Logging) -> None:
    response: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[
                ModelResponseStream(choices=[{"index": 1, "delta": {"content": "A"}, "finish_reason": None}]),
                ModelResponseStream(choices=[{"index": 1, "delta": {"content": ""}, "finish_reason": "stop"}]),
                ModelResponseStream(choices=[{"index": 0, "delta": {"content": "B"}, "finish_reason": None}]),
            ]
        ),
        model="gpt-4.1-mini",
        logging_obj=logging_obj,
    )

    emitted: Final = tuple(response)

    assert [
        (chunk.choices[0].delta.content, chunk.choices[0].delta.role) for chunk in emitted if chunk.choices
    ] == [("A", "assistant"), (None, None), ("B", "assistant"), (None, None)], emitted


def test_finish_only_stream_keeps_mcp_list_tools_next_to_the_assistant_role(logging_obj: Logging) -> None:
    mcp_list_tools: Final = [{"name": "get_weather"}]
    response: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=[_stream_chunk({"content": ""}, "stop")]),
        model="grok-4.20-non-reasoning",
        logging_obj=logging_obj,
    )
    response._hidden_params = {"mcp_metadata": {"mcp_list_tools": mcp_list_tools}}

    emitted: Final = tuple(response)

    assert [chunk.choices[0].delta.model_dump(exclude_none=True) for chunk in emitted if chunk.choices] == [
        {"role": "assistant", "provider_specific_fields": {"mcp_list_tools": mcp_list_tools}}
    ], emitted


def test_strip_sse_data_from_chunk():
    """Test the static method that strips 'data: ' prefix from SSE chunks"""
    # Test with string inputs
    assert CustomStreamWrapper.strip_sse_data_from_chunk("data: content") == "content"
    assert (
        CustomStreamWrapper.strip_sse_data_from_chunk("data:  spaced content")
        == " spaced content"
    )
    assert (
        CustomStreamWrapper.strip_sse_data_from_chunk("regular content")
        == "regular content"
    )
    assert (
        CustomStreamWrapper.strip_sse_data_from_chunk("regular content with data:")
        == "regular content with data:"
    )

    # Test with None input
    assert CustomStreamWrapper.strip_sse_data_from_chunk(None) is None


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_streaming_handler_with_usage(
    sync_mode: bool, final_usage_block: Optional[Usage] = None
):
    import time

    final_usage_block = final_usage_block or Usage(
        completion_tokens=392,
        prompt_tokens=1799,
        total_tokens=2191,
        completion_tokens_details=CompletionTokensDetailsWrapper(  # <-- This has a value
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=0,
            rejected_prediction_tokens=None,
            text_tokens=None,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None, cached_tokens=1796, text_tokens=None, image_tokens=None
        ),
    )

    final_chunk = ModelResponseStream(
        id="chatcmpl-87291500-d8c5-428e-b187-36fe5a4c97ab",
        created=1742056047,
        model=None,
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="",
                    role="assistant",
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields={},
        usage=final_usage_block,
    )
    test_chunks = bedrock_chunks + [final_chunk]
    completion_stream = ModelResponseListIterator(model_responses=test_chunks)

    response = CustomStreamWrapper(
        completion_stream=completion_stream,
        model="bedrock/claude-haiku-4-5-20251001-v1:0",
        custom_llm_provider="bedrock",
        logging_obj=Logging(
            model="bedrock/claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "Hey"}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="12345",
            function_id="1245",
        ),
        stream_options={"include_usage": True},
    )

    chunk_has_usage = False
    if sync_mode:
        for chunk in response:
            if hasattr(chunk, "usage"):
                assert chunk.usage == final_usage_block
            chunk_has_usage = True
    else:
        async for chunk in response:
            if hasattr(chunk, "usage"):
                assert chunk.usage == final_usage_block
            chunk_has_usage = True
    assert chunk_has_usage


def _usage_test_logging(
    caller_stream_options: dict[str, bool] | None, stream_usage_injected: bool = False, stream_usage_stripped: bool = False
) -> Logging:
    logging_obj: Final = Logging(
        model="hosted_vllm/m",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=1_790_000_000.0,
        litellm_call_id="12345",
        function_id="1245",
        kwargs={
            **({"_litellm_stream_usage_injected": True} if stream_usage_injected else {}),
            **({"_litellm_strip_stream_usage": True} if stream_usage_stripped else {}),
        },
    )
    logging_obj.update_environment_variables(
        litellm_params={}, optional_params={}, model="hosted_vllm/m", stream_options=caller_stream_options
    )
    return logging_obj


@pytest.mark.parametrize(
    ("caller_stream_options", "stream_usage_injected", "usage_chunk_choice_count"),
    [
        ({"include_usage": True}, False, 0),
        (None, False, 1),
        ({"include_usage": True}, True, 1),
    ],
    ids=["caller-asked", "provider-handler-injected", "proxy-injected"],
)
@pytest.mark.parametrize("plain_iterator", [False, True])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_usage_chunk_has_empty_choices_only_for_callers_that_asked(
    sync_mode: bool,
    plain_iterator: bool,
    caller_stream_options: dict[str, bool] | None,
    stream_usage_injected: bool,
    usage_chunk_choice_count: int,
):
    usage: Final = Usage(prompt_tokens=5, completion_tokens=1, total_tokens=6)
    provider_chunks: Final = [
        ModelResponseStream(id="c1", choices=[StreamingChoices(index=0, delta=Delta(role="assistant", content="ok"))]),
        ModelResponseStream(id="c1", choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")]),
        ModelResponseStream(id="c1", choices=[], provider_specific_fields={"citations": ["a"]}),
        ModelResponseStream(id="c1", choices=[], usage=usage),
    ]
    wrapper: Final = CustomStreamWrapper(
        completion_stream=(
            iter(provider_chunks) if plain_iterator else ModelResponseListIterator(model_responses=provider_chunks)
        ),
        model="hosted_vllm/m",
        custom_llm_provider="hosted_vllm",
        logging_obj=_usage_test_logging(caller_stream_options, stream_usage_injected),
        stream_options={"include_usage": True},
    )

    chunks: Final = list(wrapper) if sync_mode else [chunk async for chunk in wrapper]

    assert [len(chunk.choices) for chunk in chunks] == [1, 1, 0, usage_chunk_choice_count]
    assert chunks[2].provider_specific_fields == {"citations": ["a"]}
    assert [getattr(chunk, "usage", None) is not None for chunk in chunks] == [False, False, False, True]
    assert chunks[-1].usage.total_tokens == 6


@pytest.mark.asyncio
async def test_plain_iterator_stream_keeps_usage_on_its_chunk_when_usage_was_not_requested():
    usage: Final = Usage(prompt_tokens=5, completion_tokens=1, total_tokens=6)
    provider_chunks: Final = [
        ModelResponseStream(id="c1", choices=[StreamingChoices(index=0, delta=Delta(role="assistant", content="ok"))]),
        ModelResponseStream(
            id="c1", choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")], usage=usage
        ),
    ]
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(provider_chunks),
        model="hosted_vllm/m",
        custom_llm_provider="hosted_vllm",
        logging_obj=_usage_test_logging(None),
    )

    chunks: Final = [chunk async for chunk in wrapper]

    assert [chunk.choices[0].finish_reason for chunk in chunks] == [None, "stop"]
    assert chunks[-1].usage.total_tokens == 6


@pytest.mark.parametrize("sync_mode", [False])
@pytest.mark.asyncio
@pytest.mark.flaky(reruns=3)
async def test_streaming_with_usage_and_logging(sync_mode: bool):
    import time

    from litellm.integrations.custom_logger import CustomLogger

    class MockCallback(CustomLogger):
        pass

    mock_callback = MockCallback()
    litellm.success_callback = [mock_callback]
    litellm._async_success_callback = [mock_callback]

    final_usage_block = Usage(
        completion_tokens=392,
        prompt_tokens=1799,
        total_tokens=2191,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=0,
            rejected_prediction_tokens=None,
            text_tokens=None,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None,
            cached_tokens=1796,
            text_tokens=None,
            image_tokens=None,
        ),
        cache_creation_input_tokens=0,
        cache_read_input_tokens=1796,
    )

    with (
        patch.object(mock_callback, "log_success_event") as mock_log_success_event,
        patch.object(mock_callback, "log_stream_event") as mock_log_stream_event,
        patch.object(
            mock_callback, "async_log_success_event"
        ) as mock_async_log_success_event,
        patch.object(
            mock_callback, "async_log_stream_event"
        ) as mock_async_log_stream_event,
    ):
        existing_tasks = asyncio.all_tasks()
        await test_streaming_handler_with_usage(
            sync_mode=sync_mode, final_usage_block=final_usage_block
        )
        spawned_tasks = asyncio.all_tasks() - existing_tasks
        if sync_mode:
            time.sleep(1)
            mock_log_success_event.assert_called_once()
            # mock_log_stream_event.assert_called()
            assert (
                mock_log_success_event.call_args.kwargs["response_obj"].usage
                == final_usage_block
            )
        else:
            await asyncio.wait_for(asyncio.gather(*spawned_tasks, return_exceptions=True), timeout=5)
            mock_async_log_success_event.assert_called_once()
            # mock_async_log_stream_event.assert_called()
            assert (
                mock_async_log_success_event.call_args.kwargs["response_obj"].usage
                == final_usage_block
            )


def test_streaming_handler_with_stop_chunk(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    args = {
        "completion_obj": {"content": ""},
        "response_obj": {
            "text": "",
            "is_finished": True,
            "finish_reason": "length",
            "logprobs": None,
            "original_chunk": ModelResponseStream(
                id="chatcmpl-ad517c2e-c197-48de-a2e6-a559cca48124",
                created=1742093326,
                model=None,
                object="chat.completion.chunk",
                system_fingerprint=None,
                choices=[
                    StreamingChoices(
                        finish_reason="length",
                        index=0,
                        delta=Delta(
                            provider_specific_fields=None,
                            content="",
                            role="assistant",
                            function_call=None,
                            tool_calls=None,
                            audio=None,
                        ),
                        logprobs=None,
                    )
                ],
                provider_specific_fields={},
                usage=None,
            ),
            "usage": None,
        },
    }

    returned_chunk = initialized_custom_stream_wrapper.return_processed_chunk_logic(
        **args, model_response=ModelResponseStream()
    )
    assert returned_chunk is None


def test_finish_reason_chunk_preserves_non_openai_attributes(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    Regression test for #23444:
    Preserve upstream non-OpenAI attributes on final finish_reason chunk.
    """
    initialized_custom_stream_wrapper.received_finish_reason = "stop"

    original_chunk = ModelResponseStream(
        id="chatcmpl-test",
        created=1742093326,
        model=None,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content=""),
                logprobs=None,
            )
        ],
    )
    setattr(original_chunk, "custom_field", {"key": "value"})

    returned_chunk = initialized_custom_stream_wrapper.return_processed_chunk_logic(
        completion_obj={"content": ""},
        response_obj={"original_chunk": original_chunk},
        model_response=ModelResponseStream(),
    )

    assert returned_chunk is not None
    assert getattr(returned_chunk, "custom_field", None) == {"key": "value"}


def test_finish_reason_with_holding_chunk_preserves_non_openai_attributes(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    Regression test for #23444 holding-chunk path:
    preserve custom attributes when _is_delta_empty is False after flushing
    holding_chunk.
    """
    initialized_custom_stream_wrapper.received_finish_reason = "stop"
    initialized_custom_stream_wrapper.holding_chunk = "filtered text"

    original_chunk = ModelResponseStream(
        id="chatcmpl-test-2",
        created=1742093327,
        model=None,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content=""),
                logprobs=None,
            )
        ],
    )
    setattr(original_chunk, "custom_field", {"key": "value"})

    returned_chunk = initialized_custom_stream_wrapper.return_processed_chunk_logic(
        completion_obj={"content": ""},
        response_obj={"original_chunk": original_chunk},
        model_response=ModelResponseStream(),
    )

    assert returned_chunk is not None
    assert returned_chunk.choices[0].delta.content == "filtered text"
    assert getattr(returned_chunk, "custom_field", None) == {"key": "value"}


def test_set_response_id_propagation_empty_to_valid(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Test that response_id is properly set when first chunk has empty ID and second chunk has valid ID"""

    model_response1 = ModelResponseStream(id="", created=1742056047, model=None)
    model_response1 = initialized_custom_stream_wrapper.set_model_id(
        model_response1.id, model_response1
    )
    assert model_response1.id == ""

    model_response2 = ModelResponseStream(
        id="valid-id-123", created=1742056048, model=None
    )
    model_response2 = initialized_custom_stream_wrapper.set_model_id(
        "valid-id-123", model_response2
    )
    assert model_response2.id == "valid-id-123"
    assert initialized_custom_stream_wrapper.response_id == "valid-id-123"


def test_set_response_id_propagation_valid_to_invalid(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Test that response_id is maintained when first chunk has valid ID and second chunk has invalid ID"""

    model_response1 = ModelResponseStream(
        id="first-valid-id", created=1742056049, model=None
    )
    model_response1 = initialized_custom_stream_wrapper.set_model_id(
        "first-valid-id", model_response1
    )
    assert model_response1.id == "first-valid-id"
    assert initialized_custom_stream_wrapper.response_id == "first-valid-id"

    model_response2 = ModelResponseStream(id="", created=1742056050, model=None)
    model_response2 = initialized_custom_stream_wrapper.set_model_id(
        "", model_response2
    )
    assert model_response2.id == "first-valid-id"
    assert initialized_custom_stream_wrapper.response_id == "first-valid-id"


@pytest.mark.parametrize(
    "last_delta",
    [
        Delta(content="Hello"),
        Delta(provider_specific_fields={"stop_reason": "refusal"}),
    ],
    ids=["content", "provider_specific_fields"],
)
def test_logged_response_keeps_received_model_id_when_the_finish_chunk_is_synthesized(
    logging_obj: Logging, last_delta: Delta
):
    upstream_id: Final = "chatcmpl-upstream-id"
    wrapper: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[
                ModelResponseStream(
                    id=upstream_id,
                    model="gpt-4o-mini",
                    choices=[StreamingChoices(index=0, delta=last_delta, finish_reason="content_filter")],
                )
            ]
        ),
        model="gpt-4o-mini",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )

    emitted: Final = list(wrapper)
    logged: Final = litellm.stream_chunk_builder(chunks=wrapper.chunks)

    assert len(emitted) == 2
    assert [chunk._hidden_params.get("received_model_id") for chunk in emitted] == [upstream_id, upstream_id]
    assert logged is not None
    assert logged._hidden_params.get("received_model_id") == upstream_id


@pytest.mark.asyncio
async def test_streaming_completion_start_time(logging_obj: Logging):
    """Test that the start time is set correctly"""
    from litellm.integrations.custom_logger import CustomLogger

    class MockCallback(CustomLogger):
        pass

    mock_callback = MockCallback()
    litellm.success_callback = [mock_callback, "langfuse"]

    completion_stream = ModelResponseListIterator(
        model_responses=bedrock_chunks, delay=0.1
    )

    response = CustomStreamWrapper(
        completion_stream=completion_stream,
        model="bedrock/claude-haiku-4-5-20251001-v1:0",
        logging_obj=logging_obj,
    )

    existing_tasks = asyncio.all_tasks()
    async for chunk in response:
        print(chunk)

    spawned_tasks = asyncio.all_tasks() - existing_tasks
    await asyncio.wait_for(asyncio.gather(*spawned_tasks, return_exceptions=True), timeout=5)

    assert logging_obj.model_call_details["completion_start_time"] is not None
    assert (
        logging_obj.model_call_details["completion_start_time"]
        < logging_obj.model_call_details["end_time"]
    )


@pytest.mark.asyncio
async def test_vertex_streaming_bad_request_not_midstream(logging_obj: Logging):
    """Ensure Vertex bad request errors surface as 400, not mid-stream fallbacks."""
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    async def _raise_bad_request(**kwargs):
        raise VertexAIError(
            status_code=400, message="invalid maxOutputTokens", headers=None
        )

    response = CustomStreamWrapper(
        completion_stream=None,
        model="gemini-3-pro-preview",
        logging_obj=logging_obj,
        custom_llm_provider="vertex_ai_beta",
        make_call=_raise_bad_request,
    )

    with pytest.raises(litellm.BadRequestError) as excinfo:
        await response.__anext__()

    assert getattr(excinfo.value, "status_code", None) == 400
    assert "invalid maxOutputTokens" in str(excinfo.value)


@pytest.mark.asyncio
async def test_vertex_streaming_rate_limit_triggers_midstream_fallback(
    logging_obj: Logging,
):
    """Ensure Vertex 429 rate-limit errors raise MidStreamFallbackError, not RateLimitError.

    Regression test for https://github.com/BerriAI/litellm/issues/20870
    """
    from litellm.exceptions import MidStreamFallbackError
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    async def _raise_rate_limit(**kwargs):
        raise VertexAIError(
            status_code=429, message="Resource exhausted.", headers=None
        )

    response = CustomStreamWrapper(
        completion_stream=None,
        model="gemini-3-flash-preview",
        logging_obj=logging_obj,
        custom_llm_provider="vertex_ai_beta",
        make_call=_raise_rate_limit,
    )

    with pytest.raises(MidStreamFallbackError) as excinfo:
        await response.__anext__()

    assert excinfo.value.is_pre_first_chunk is True
    assert excinfo.value.generated_content == ""


def test_sync_streaming_rate_limit_triggers_midstream_fallback(logging_obj: Logging):
    """Ensure __next__ raises MidStreamFallbackError on 429, not RateLimitError.

    This is the sync-streaming equivalent of the async test above.  Before
    this fix, __next__ would raise RateLimitError directly, bypassing the
    Router's fallback chain entirely.
    """
    from litellm.exceptions import MidStreamFallbackError
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    def _raise_rate_limit(**kwargs):
        raise VertexAIError(
            status_code=429, message="Resource exhausted.", headers=None
        )

    response = CustomStreamWrapper(
        completion_stream=None,
        model="gemini-3-flash-preview",
        logging_obj=logging_obj,
        custom_llm_provider="vertex_ai_beta",
        make_call=_raise_rate_limit,
    )

    with pytest.raises(MidStreamFallbackError) as excinfo:
        next(response)

    assert excinfo.value.is_pre_first_chunk is True
    assert excinfo.value.generated_content == ""


@pytest.mark.asyncio
async def test_bridged_stream_mid_stream_fallback_error_is_rebuilt_around_the_provider_error(logging_obj: Logging):
    """A MidStreamFallbackError raised by an inner stream (the chat-to-Responses bridge consumes a
    Responses stream) is raised once around the provider's RateLimitError, so the Router's one-level
    unwrap surfaces it, and carries the outer wrapper's bookkeeping: the inner stream counted the
    lifecycle event it yielded as its first chunk, while this wrapper's consumer received nothing."""
    from litellm.exceptions import MidStreamFallbackError, RateLimitError

    rate_limit_error: Final = RateLimitError(
        message="Your requests to gpt-6.1-sol have exceeded token rate limit.",
        llm_provider="azure",
        model="gpt-6.1-sol",
    )
    inner_error: Final = MidStreamFallbackError(
        message=str(rate_limit_error),
        model="gpt-6.1-sol",
        llm_provider="azure",
        original_exception=rate_limit_error,
        is_pre_first_chunk=False,
    )

    async def _raise_inner_error(**kwargs: object) -> NoReturn:
        raise inner_error

    response: Final = CustomStreamWrapper(
        completion_stream=None,
        model="gpt-6.1-sol",
        logging_obj=logging_obj,
        custom_llm_provider="azure",
        make_call=_raise_inner_error,
    )

    with pytest.raises(MidStreamFallbackError) as excinfo:
        await response.__anext__()

    assert excinfo.value.original_exception is rate_limit_error
    assert excinfo.value.status_code == 429
    assert excinfo.value.message == f"litellm.MidStreamFallbackError: {rate_limit_error}"
    assert excinfo.value.is_pre_first_chunk is True
    assert excinfo.value.generated_content == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("merge_reasoning", [True, False], ids=["merged_into_content", "kept_as_reasoning"])
@pytest.mark.parametrize(
    "leading_delta", [{"reasoning_content": "Let me think"}, {"refusal": "I can't"}], ids=["reasoning", "refusal"]
)
async def test_mid_stream_break_after_reasoning_or_refusal_disqualifies_continuation(
    logging_obj: Logging, merge_reasoning: bool, leading_delta: dict[str, str]
):
    import httpx

    from litellm.exceptions import MidStreamFallbackError

    class _ReasoningThenCut:
        def __init__(self) -> None:
            self.chunks = iter(
                (
                    ModelResponseStream(choices=[{"index": 0, "delta": leading_delta}]),
                    ModelResponseStream(choices=[{"index": 0, "delta": {"content": "The answer"}}]),
                )
            )

        def __aiter__(self) -> "_ReasoningThenCut":
            return self

        async def __anext__(self) -> ModelResponseStream:
            next_chunk: Final = next(self.chunks, None)
            if next_chunk is None:
                raise httpx.ReadTimeout("connection dropped")
            return next_chunk

    response: Final = CustomStreamWrapper(
        completion_stream=_ReasoningThenCut(), model="deepseek-reasoner", logging_obj=logging_obj
    )
    response.merge_reasoning_content_in_choices = merge_reasoning

    with pytest.raises(MidStreamFallbackError) as excinfo:
        async for _ in response:
            pass

    assert excinfo.value.is_pre_first_chunk is False
    assert excinfo.value.emitted_disqualifying_content is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outer_delta,inner_flag,expected",
    [
        ({"tool_calls": [{"index": 0}]}, False, True),
        ({"content": "Let me check."}, True, True),
        ({"content": "Let me check."}, False, False),
    ],
    ids=["bridge_wrapper_sent_a_tool_call", "inner_stream_sent_a_tool_call", "plain_text_only"],
)
async def test_bridged_stream_rebuild_keeps_the_continuation_disqualifier(
    logging_obj: Logging, outer_delta: dict[str, object], inner_flag: bool, expected: bool
):
    from litellm.exceptions import InternalServerError, MidStreamFallbackError

    provider_error: Final = InternalServerError(message="upstream 500", llm_provider="azure", model="gpt-6.1-sol")
    inner_error: Final = MidStreamFallbackError(
        message=str(provider_error),
        model="gpt-6.1-sol",
        llm_provider="azure",
        original_exception=provider_error,
        is_pre_first_chunk=False,
        emitted_disqualifying_content=inner_flag,
    )

    async def _raise_inner_error(**kwargs: object) -> NoReturn:
        raise inner_error

    response: Final = CustomStreamWrapper(
        completion_stream=None,
        model="gpt-6.1-sol",
        logging_obj=logging_obj,
        custom_llm_provider="azure",
        make_call=_raise_inner_error,
    )
    response._accumulate_streamed_delta(outer_delta)

    with pytest.raises(MidStreamFallbackError) as excinfo:
        await response.__anext__()

    assert excinfo.value.emitted_disqualifying_content is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_streaming_rate_limit_midstream_fallback_keeps_provider_headers(logging_obj: Logging, sync_mode: bool):
    """MidStreamFallbackError keeps the provider headers the non-streaming RateLimitError carries."""
    from litellm.exceptions import MidStreamFallbackError
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    provider_headers: Final = {"retry-after": "3", "x-request-id": "req-abc123"}

    def _raise_rate_limit(**kwargs: object) -> NoReturn:
        raise VertexAIError(status_code=429, message="Resource exhausted.", headers=provider_headers)

    async def _araise_rate_limit(**kwargs: object) -> NoReturn:
        _raise_rate_limit(**kwargs)

    response: Final = CustomStreamWrapper(
        completion_stream=None,
        model="gemini-3-flash-preview",
        logging_obj=logging_obj,
        custom_llm_provider="vertex_ai_beta",
        make_call=_raise_rate_limit if sync_mode else _araise_rate_limit,
    )

    async def _read_first_chunk() -> object:
        return next(response) if sync_mode else await response.__anext__()

    with pytest.raises(MidStreamFallbackError) as excinfo:
        await _read_first_chunk()

    assert excinfo.value.status_code == 429
    assert excinfo.value.litellm_response_headers.get("retry-after") == "3"
    assert excinfo.value.litellm_response_headers.get("x-request-id") == "req-abc123"


def test_sync_streaming_bad_request_not_midstream(logging_obj: Logging):
    """Ensure __next__ raises BadRequestError (400) directly, not MidStreamFallbackError.

    Non-retriable 4xx errors should surface immediately to the caller.
    """
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    def _raise_bad_request(**kwargs):
        raise VertexAIError(
            status_code=400, message="invalid maxOutputTokens", headers=None
        )

    response = CustomStreamWrapper(
        completion_stream=None,
        model="gemini-3-pro-preview",
        logging_obj=logging_obj,
        custom_llm_provider="vertex_ai_beta",
        make_call=_raise_bad_request,
    )

    with pytest.raises(litellm.BadRequestError) as excinfo:
        next(response)

    assert getattr(excinfo.value, "status_code", None) == 400
    assert "invalid maxOutputTokens" in str(excinfo.value)


def _gemini_stream_error(status_code: int, sync_mode: bool) -> Exception:
    if not sync_mode:
        return VertexAIError(status_code=status_code, message="upstream said no", headers=None)
    request: Final = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash")
    body: Final = b'{"error": {"message": "upstream said no"}}'
    response: Final = httpx.Response(status_code, request=request, content=body)
    return MaskedHTTPStatusError(
        httpx.HTTPStatusError("upstream said no", request=request, response=response),
        message=body.decode(),
        text=body.decode(),
    )


def _gemini_stream_opened_by(error: BaseException, sync_mode: bool, logging_obj: Logging) -> CustomStreamWrapper:
    def make_sync_call(client: object) -> NoReturn:
        raise error

    async def make_call(client: object) -> NoReturn:
        raise error

    return CustomStreamWrapper(
        completion_stream=None,
        model="gemini-2.5-flash",
        logging_obj=logging_obj,
        custom_llm_provider="gemini",
        make_call=make_sync_call if sync_mode else make_call,
    )


async def _fetch(stream: CustomStreamWrapper, sync_mode: bool) -> object:
    return stream.fetch_sync_stream() if sync_mode else await stream.fetch_stream()


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    ("status_code", "expected_error"),
    [
        (400, litellm.BadRequestError),
        (429, litellm.RateLimitError),
        (503, litellm.ServiceUnavailableError),
    ],
)
async def test_a_gemini_stream_that_fails_to_open_raises_the_mapped_error_from_fetch(
    logging_obj: Logging,
    sync_mode: bool,
    status_code: int,
    expected_error: type[litellm.BadRequestError | litellm.RateLimitError | litellm.ServiceUnavailableError],
) -> None:
    provider_error: Final = _gemini_stream_error(status_code, sync_mode)
    stream: Final = _gemini_stream_opened_by(provider_error, sync_mode, logging_obj)
    with pytest.raises(expected_error, match="upstream said no") as excinfo:
        await _fetch(stream, sync_mode)
    assert (excinfo.value.status_code, excinfo.value.llm_provider) == (status_code, "gemini")
    assert excinfo.value.__cause__ is provider_error


@pytest.mark.parametrize("sync_mode", [True, False])
async def test_a_stream_open_error_that_is_already_mapped_is_raised_as_is(
    logging_obj: Logging, sync_mode: bool
) -> None:
    already_mapped: Final = litellm.BadRequestError(
        message="already mapped", model="gemini-2.5-flash", llm_provider="gemini"
    )
    stream: Final = _gemini_stream_opened_by(already_mapped, sync_mode, logging_obj)
    with pytest.raises(litellm.BadRequestError) as excinfo:
        await _fetch(stream, sync_mode)
    assert excinfo.value is already_mapped
    assert excinfo.value.__cause__ is None


async def test_a_cancelled_stream_open_stays_cancelled(logging_obj: Logging) -> None:
    stream: Final = _gemini_stream_opened_by(asyncio.CancelledError(), False, logging_obj)
    with pytest.raises(asyncio.CancelledError):
        await stream.fetch_stream()


@pytest.mark.parametrize("sync_mode", [True, False])
async def test_a_stream_that_opens_is_opened_once(logging_obj: Logging, sync_mode: bool) -> None:
    def make_sync_call(client: object) -> ModelResponseListIterator:
        return ModelResponseListIterator(model_responses=[])

    async def make_call(client: object) -> ModelResponseListIterator:
        return ModelResponseListIterator(model_responses=[])

    stream: Final = CustomStreamWrapper(
        completion_stream=None,
        model="gemini-2.5-flash",
        logging_obj=logging_obj,
        custom_llm_provider="gemini",
        make_call=make_sync_call if sync_mode else make_call,
    )
    opened: Final = await _fetch(stream, sync_mode)
    assert isinstance(opened, ModelResponseListIterator)
    assert await _fetch(stream, sync_mode) is opened


def _bedrock_error_event(exception_type: str):
    """A mocked botocore event-stream error event: status_code is botocore's
    hard-coded 400, with the real type in the :exception-type header."""
    event = Mock()
    event.to_response_dict = Mock(
        return_value={
            "status_code": 400,
            "headers": {
                ":exception-type": exception_type,
                ":content-type": "application/json",
                ":message-type": "exception",
            },
            "body": b'{"message":"Bedrock had an internal error."}',
        }
    )
    return event


@pytest.mark.asyncio
async def test_bedrock_midstream_internal_server_error_wraps_for_fallback(
    logging_obj: Logging,
):
    """End-to-end regression for https://github.com/BerriAI/litellm/issues/24608:
    a Bedrock mid-stream internalServerException event (botocore stamps it 400)
    must flow through the real decoder, gain its modeled 500 status, and wrap
    into MidStreamFallbackError so the Router can run streaming fallback.

    Calls the real AWSEventStreamDecoder, so reverting the decoder status fix
    makes the decoder raise BedrockError(400) and the gate raises BadRequestError
    directly -> this test fails without the fix."""
    from litellm.exceptions import MidStreamFallbackError
    from litellm.llms.bedrock.chat.invoke_handler import AWSEventStreamDecoder

    decoder = AWSEventStreamDecoder(model="anthropic.claude-3-sonnet-20240229-v1:0")

    async def _bedrock_stream():
        decoder._parse_message_from_event(
            _bedrock_error_event("internalServerException")
        )
        yield  # unreachable; the line above raises

    async def _make_call(**kwargs):
        return _bedrock_stream()

    response = CustomStreamWrapper(
        completion_stream=None,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        logging_obj=logging_obj,
        custom_llm_provider="bedrock",
        make_call=_make_call,
    )

    with pytest.raises(MidStreamFallbackError):
        await response.__anext__()


@pytest.mark.asyncio
async def test_bedrock_5xx_wraps_for_midstream_fallback(logging_obj: Logging):
    """Gate contract: a Bedrock 5xx (here 503 serviceUnavailableException) wraps
    into MidStreamFallbackError so the Router can run streaming fallback."""
    from litellm.exceptions import MidStreamFallbackError
    from litellm.llms.bedrock.chat.invoke_handler import BedrockError

    async def _raise_503(**kwargs):
        raise BedrockError(
            status_code=503,
            message="serviceUnavailableException Bedrock is unavailable.",
        )

    response = CustomStreamWrapper(
        completion_stream=None,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        logging_obj=logging_obj,
        custom_llm_provider="bedrock",
        make_call=_raise_503,
    )

    with pytest.raises(MidStreamFallbackError):
        await response.__anext__()


@pytest.mark.asyncio
async def test_bedrock_validation_error_raises_directly(logging_obj: Logging):
    """Gate contract: a Bedrock validationException (400) is a client error and
    must surface directly, never wrapped into MidStreamFallbackError."""
    from litellm.exceptions import MidStreamFallbackError
    from litellm.llms.bedrock.chat.invoke_handler import BedrockError

    async def _raise_400(**kwargs):
        raise BedrockError(
            status_code=400,
            message="validationException malformed input.",
        )

    response = CustomStreamWrapper(
        completion_stream=None,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        logging_obj=logging_obj,
        custom_llm_provider="bedrock",
        make_call=_raise_400,
    )

    with pytest.raises(Exception, match='litellm\\.BadRequestError: BedrockException') as excinfo:
        await response.__anext__()
    assert not isinstance(excinfo.value, MidStreamFallbackError)
    assert getattr(excinfo.value, "status_code", None) == 400


_RAW_SSE_ITERATORS: Final = MappingProxyType(
    {
        "http_handler": ("hosted_vllm", OpenAIChatCompletionStreamingHandler),
        "azure_ai": ("azure_ai", AzureAIChatCompletionResponseIterator),
        "databricks": ("databricks", DatabricksChatResponseIterator),
        "openai_like": ("vertex_ai", OpenAILikeModelResponseIterator),
        "openrouter": ("openrouter", OpenRouterChatCompletionStreamingHandler),
    }
)
_TEXT_COMPLETION_PROVIDERS: Final = ("text-completion-openai", "azure_text")


def _chat_stream_wrapper(
    transport: str, raw_response: httpx.Response, client: OpenAI | AsyncOpenAI, logging_obj: Logging
) -> CustomStreamWrapper:
    if transport == "sdk":
        return CustomStreamWrapper(
            completion_stream=(
                AsyncStream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
                if isinstance(client, AsyncOpenAI)
                else Stream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
            ),
            model="test-model",
            logging_obj=logging_obj,
            custom_llm_provider="openai",
        )
    provider, iterator = _RAW_SSE_ITERATORS[transport]
    async_stream: Final = isinstance(client, AsyncOpenAI)
    return CustomStreamWrapper(
        completion_stream=iterator(
            streaming_response=raw_response.aiter_lines() if async_stream else raw_response.iter_lines(),
            sync_stream=not async_stream,
        ),
        model="test-model",
        logging_obj=logging_obj,
        custom_llm_provider=provider,
    )


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("transport", ["sdk", *_RAW_SSE_ITERATORS])
@pytest.mark.parametrize("prefix", ["", "Partial answer"])
@pytest.mark.parametrize("abort_index", [0, 1])
@pytest.mark.parametrize("abort_content", ["", "unfinished"])
async def test_aborted_stream_raises_instead_of_finishing_successfully(
    async_stream: bool, transport: str, prefix: str, abort_index: int, abort_content: str, logging_obj: Logging
) -> None:
    initial: Final = (
        (({"index": 0, "delta": {"role": "assistant", "content": prefix}, "finish_reason": None},),) if prefix else ()
    )
    final: Final = tuple(
        {
            "index": index,
            "delta": {"content": abort_content},
            "finish_reason": "abort" if index == abort_index else "stop",
        }
        for index in range(abort_index + 1)
    )
    body: Final = (
        "".join(
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-aborted",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test-model",
                    "choices": choices,
                }
            )
            + "\n\n"
            for choices in (*initial, final)
        )
        + "data: [DONE]\n\n"
    )
    raw_response: Final = httpx.Response(
        200,
        content=body,
        headers={"content-type": "text/event-stream"},
        request=httpx.Request("POST", "https://provider.example/v1/chat/completions"),
    )
    client: Final = AsyncOpenAI(api_key="unused") if async_stream else OpenAI(api_key="unused")
    response: Final = _chat_stream_wrapper(transport, raw_response, client, logging_obj)

    try:
        with pytest.raises(MidStreamFallbackError, match="abort") as excinfo:
            _chunks: Final = [chunk async for chunk in response] if async_stream else list(response)

        assert excinfo.value.is_pre_first_chunk is (not prefix)
        assert excinfo.value.generated_content == prefix
        assert getattr(excinfo.value.original_exception, "status_code", None) == 500
    finally:
        if isinstance(client, AsyncOpenAI):
            await client.close()
        else:
            client.close()


class _FailureErrorClassRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.error_classes: Final = queue.SimpleQueue[object]()

    def _record(self, kwargs: object) -> None:
        standard_logging_object: Final = cast(Mapping[str, Mapping[str, Mapping[str, object]]], kwargs)[
            "standard_logging_object"
        ]
        self.error_classes.put(standard_logging_object["error_information"]["error_class"])

    def log_failure_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        self._record(kwargs)

    async def async_log_failure_event(
        self, kwargs: object, response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._record(kwargs)


def _aborted_stream_wrapper(transport: str, client: OpenAI | AsyncOpenAI, logging_obj: Logging) -> CustomStreamWrapper:
    if transport in _TEXT_COMPLETION_PROVIDERS:
        return _text_completion_stream_wrapper(transport, "abort", client, logging_obj)
    sse_events: Final = (
        {
            "id": "chatcmpl-aborted",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test-model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        for delta, finish_reason in (({"role": "assistant", "content": "Partial answer"}, None), ({}, "abort"))
    )
    raw_response: Final = httpx.Response(
        200,
        content="".join(f"data: {json.dumps(event)}\n\n" for event in sse_events) + "data: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
        request=httpx.Request("POST", "https://provider.example/v1/chat/completions"),
    )
    return _chat_stream_wrapper(transport, raw_response, client, logging_obj)


def _transport_provider(transport: str) -> str:
    if transport == "sdk":
        return "openai"
    if transport in _TEXT_COMPLETION_PROVIDERS:
        return transport
    return _RAW_SSE_ITERATORS[transport][0]


_ABORT_ERRORS_SHIPPED_BEFORE_THIS_CHANGE: Final = MappingProxyType(
    {
        "http_handler": (
            f"litellm.InternalServerError: InternalServerError: Hosted_vllmException - {UPSTREAM_ABORT_MESSAGE}",
            "OpenAIError",
        ),
    }
)


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("transport", ["sdk", *_RAW_SSE_ITERATORS, *_TEXT_COMPLETION_PROVIDERS])
async def test_aborted_stream_raises_on_every_route_and_keeps_the_error_a_route_already_raised(
    async_stream: bool, transport: str
) -> None:
    provider: Final = _transport_provider(transport)
    recorder: Final = _FailureErrorClassRecorder()
    call_type: Final = "acompletion" if async_stream else "completion"
    logging_obj: Final = Logging(
        model="test-model",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type=call_type,
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id=f"aborted-error-class-{call_type}",
        function_id=f"aborted-error-class-{call_type}",
        dynamic_failure_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="test-model",
        optional_params={},
        litellm_params=get_litellm_params(custom_llm_provider=provider, acompletion=async_stream),
    )
    client: Final = AsyncOpenAI(api_key="unused") if async_stream else OpenAI(api_key="unused")
    response: Final = _aborted_stream_wrapper(transport, client, logging_obj)

    try:
        with pytest.raises(MidStreamFallbackError, match="abort") as excinfo:
            _chunks: Final = [chunk async for chunk in response] if async_stream else list(response)
        await response.wait_for_failure_logging(timeout=5)
    finally:
        if isinstance(client, AsyncOpenAI):
            await client.close()
        else:
            client.close()

    expected_message, expected_error_class = _ABORT_ERRORS_SHIPPED_BEFORE_THIS_CHANGE.get(
        transport, (f"litellm.InternalServerError: {UPSTREAM_ABORT_MESSAGE}", "InternalServerError")
    )
    assert isinstance(excinfo.value.original_exception, litellm.InternalServerError)
    assert str(excinfo.value.original_exception) == expected_message
    assert excinfo.value.original_exception.llm_provider == provider
    assert recorder.error_classes.get(timeout=5) == expected_error_class


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("transport", ["sdk", "http_handler"])
@pytest.mark.parametrize(
    "upstream_chunks",
    [
        pytest.param(
            (
                ({"index": 1, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},),
                ({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},),
                ({"index": 1, "delta": {"content": "Hi"}, "finish_reason": None},),
                ({"index": 0, "delta": {"content": "Hello"}, "finish_reason": None},),
                ({"index": 0, "delta": {}, "finish_reason": "stop"},),
                ({"index": 1, "delta": {}, "finish_reason": "stop"},),
            ),
            id="one_choice_per_chunk",
        ),
        pytest.param(
            (
                (
                    {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},
                    {"index": 1, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},
                ),
                ({"index": 1, "delta": {"content": "Hi"}, "finish_reason": None},),
                ({"index": 0, "delta": {"content": "Hello"}, "finish_reason": None},),
                ({"index": 0, "delta": {}, "finish_reason": "stop"},),
                ({"index": 1, "delta": {}, "finish_reason": "stop"},),
            ),
            id="choices_opened_in_one_chunk",
        ),
        pytest.param(
            (
                (
                    {"index": 0, "delta": {"content": "Hello"}, "finish_reason": None},
                    {"index": 1, "delta": {"content": "Hi"}, "finish_reason": None},
                ),
                (
                    {"index": 0, "delta": {"content": " there"}, "finish_reason": None},
                    {"index": 1, "delta": {"content": " there"}, "finish_reason": None},
                ),
                ({"index": 0, "delta": {}, "finish_reason": "stop"},),
                ({"index": 1, "delta": {}, "finish_reason": "stop"},),
            ),
            id="choices_batched_without_roles",
        ),
        pytest.param(
            (
                ({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},),
                ({"index": 1, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},),
                ({"index": 0, "delta": {"content": "Hello"}, "finish_reason": None},),
                ({"index": 0, "delta": {}, "finish_reason": "stop"},),
                ({"index": 1, "delta": {}, "finish_reason": "stop"},),
            ),
            id="choice_with_empty_answer",
        ),
        pytest.param(
            (
                ({"index": None, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},),
                ({"index": 1, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},),
                ({"index": 0, "delta": {"content": "Hello"}, "finish_reason": None},),
                ({"index": 1, "delta": {"content": "Hi"}, "finish_reason": None},),
                ({"index": 0, "delta": {}, "finish_reason": "stop"},),
                ({"index": 1, "delta": {}, "finish_reason": "stop"},),
            ),
            id="first_choice_opened_without_index",
        ),
        pytest.param(
            (
                (
                    {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},
                    {"index": 0, "delta": {"content": "Hello"}, "finish_reason": None},
                ),
                ({"index": 1, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},),
                ({"index": 1, "delta": {"content": "Hi"}, "finish_reason": None},),
                ({"index": 0, "delta": {}, "finish_reason": "stop"},),
                ({"index": 1, "delta": {}, "finish_reason": "stop"},),
            ),
            id="choice_repeated_in_one_chunk",
        ),
    ],
)
async def test_streamed_n_choices_each_open_with_one_assistant_role(
    async_stream: bool,
    transport: str,
    upstream_chunks: tuple[tuple[dict[str, object], ...], ...],
    logging_obj: Logging,
) -> None:
    body: Final = (
        "".join(
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-n2",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test-model",
                    "choices": list(chunk_choices),
                }
            )
            + "\n\n"
            for chunk_choices in upstream_chunks
        )
        + "data: [DONE]\n\n"
    )
    raw_response: Final = httpx.Response(
        200,
        content=body,
        headers={"content-type": "text/event-stream"},
        request=httpx.Request("POST", "https://provider.example/v1/chat/completions"),
    )
    client: Final = AsyncOpenAI(api_key="unused") if async_stream else OpenAI(api_key="unused")
    stream: Final = (
        (
            AsyncStream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
            if isinstance(client, AsyncOpenAI)
            else Stream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
        )
        if transport == "sdk"
        else OpenAIChatCompletionStreamingHandler(
            streaming_response=raw_response.aiter_lines() if async_stream else raw_response.iter_lines(),
            sync_stream=not async_stream,
        )
    )
    response: Final = CustomStreamWrapper(
        completion_stream=stream,
        model="test-model",
        logging_obj=logging_obj,
        custom_llm_provider="openai" if transport == "sdk" else "hosted_vllm",
    )

    try:
        received: Final = [chunk async for chunk in response] if async_stream else list(response)
    finally:
        if isinstance(client, AsyncOpenAI):
            await client.close()
        else:
            client.close()

    emitted_choices: Final = tuple(
        (0 if choice.index is None else choice.index, choice.delta.role)
        for choice in chain.from_iterable(chunk.choices for chunk in received)
    )
    role_indexes: Final = sorted(index for index, role in emitted_choices if role == "assistant")
    opening_roles: Final = {
        index: next(role for choice_index, role in emitted_choices if choice_index == index) for index in (0, 1)
    }
    assert role_indexes == [0, 1]
    assert opening_roles == {0: "assistant", 1: "assistant"}


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("transport", ["sdk", "http_handler", "azure_ai", "openai_like"])
async def test_stream_with_null_choices_chunk_finishes_normally(
    async_stream: bool, transport: str, logging_obj: Logging
) -> None:
    body: Final = (
        "".join(
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-null-choices",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test-model",
                    "choices": choices,
                    **extra,
                }
            )
            + "\n\n"
            for choices, extra in (
                ([{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}], {}),
                ([{"index": 0, "delta": {}, "finish_reason": "stop"}], {}),
                (None, {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}),
            )
        )
        + "data: [DONE]\n\n"
    )
    raw_response: Final = httpx.Response(
        200,
        content=body,
        headers={"content-type": "text/event-stream"},
        request=httpx.Request("POST", "https://provider.example/v1/chat/completions"),
    )
    client: Final = AsyncOpenAI(api_key="unused") if async_stream else OpenAI(api_key="unused")
    response: Final = _chat_stream_wrapper(transport, raw_response, client, logging_obj)

    try:
        chunks: Final = [chunk async for chunk in response] if async_stream else list(response)
    finally:
        if isinstance(client, AsyncOpenAI):
            await client.close()
        else:
            client.close()

    streamed_choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in chunks))
    assert "".join(choice.delta.content or "" for choice in streamed_choices) == "hi"
    assert [choice.finish_reason for choice in streamed_choices if choice.finish_reason] == ["stop"]


def _text_completion_stream_wrapper(
    provider: str, final_finish_reason: str, client: OpenAI | AsyncOpenAI, logging_obj: Logging
) -> CustomStreamWrapper:
    body: Final = (
        "".join(
            "data: "
            + json.dumps(
                {
                    "id": "cmpl-test",
                    "object": "text_completion",
                    "created": 1,
                    "model": "test-model",
                    "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}],
                }
            )
            + "\n\n"
            for text, finish_reason in (("Partial answer", None), ("", final_finish_reason))
        )
        + "data: [DONE]\n\n"
    )
    raw_response: Final = httpx.Response(
        200,
        content=body,
        headers={"content-type": "text/event-stream"},
        request=httpx.Request("POST", "https://provider.example/v1/completions"),
    )
    return CustomStreamWrapper(
        completion_stream=(
            AsyncStream(cast_to=Completion, response=raw_response, client=client)
            if isinstance(client, AsyncOpenAI)
            else Stream(cast_to=Completion, response=raw_response, client=client)
        ),
        model="test-model",
        logging_obj=logging_obj,
        custom_llm_provider=provider,
    )


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("provider", ["text-completion-openai", "azure_text"])
async def test_aborted_text_completion_stream_raises(async_stream: bool, provider: str, logging_obj: Logging) -> None:
    client: Final = AsyncOpenAI(api_key="unused") if async_stream else OpenAI(api_key="unused")
    response: Final = _text_completion_stream_wrapper(provider, "abort", client, logging_obj)

    try:
        with pytest.raises(MidStreamFallbackError, match="abort") as excinfo:
            _chunks: Final = [chunk async for chunk in response] if async_stream else list(response)

        assert excinfo.value.generated_content == "Partial answer"
        assert getattr(excinfo.value.original_exception, "status_code", None) == 500
    finally:
        if isinstance(client, AsyncOpenAI):
            await client.close()
        else:
            client.close()


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("provider", ["text-completion-openai", "azure_text"])
async def test_stopped_text_completion_stream_finishes_normally(async_stream: bool, provider: str, logging_obj: Logging) -> None:
    client: Final = AsyncOpenAI(api_key="unused") if async_stream else OpenAI(api_key="unused")
    response: Final = _text_completion_stream_wrapper(provider, "stop", client, logging_obj)

    try:
        chunks: Final = [chunk async for chunk in response] if async_stream else list(response)
    finally:
        if isinstance(client, AsyncOpenAI):
            await client.close()
        else:
            client.close()

    streamed_choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in chunks))
    assert "".join(choice.delta.content or "" for choice in streamed_choices) == "Partial answer"
    assert [choice.finish_reason for choice in streamed_choices if choice.finish_reason] == ["stop"]


_REFUSAL_PIECES: Final = ("I'm", " sorry", ", but", " I can't", " help", " with", " that", ".")
_REFUSAL_STREAMS: Final = MappingProxyType(
    {
        "refusal_only": (
            ({"role": "assistant", "content": None, "refusal": ""}, None),
            *(({"refusal": piece}, None) for piece in _REFUSAL_PIECES),
            ({}, "stop"),
        ),
        "empty_refusal_beside_text": (
            ({"role": "assistant", "content": "", "refusal": ""}, None),
            ({"content": "", "refusal": ""}, None),
            ({"content": "Hi", "refusal": ""}, None),
            ({"content": "", "refusal": ""}, None),
            ({}, "stop"),
        ),
    }
)


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("transport", ["sdk", "http_handler"])
@pytest.mark.parametrize(
    "stream_name,expected_refusal,expected_content",
    [("refusal_only", "".join(_REFUSAL_PIECES), ""), ("empty_refusal_beside_text", "", "Hi")],
)
async def test_stream_forwards_refusal_text_without_empty_chunks(
    async_stream: bool,
    transport: str,
    stream_name: str,
    expected_refusal: str,
    expected_content: str,
    logging_obj: Logging,
) -> None:
    deltas: Final = _REFUSAL_STREAMS[stream_name]
    body: Final = (
        "".join(
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-refusal",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
            )
            + "\n\n"
            for delta, finish_reason in deltas
        )
        + "data: [DONE]\n\n"
    )
    raw_response: Final = httpx.Response(
        200,
        content=body,
        headers={"content-type": "text/event-stream"},
        request=httpx.Request("POST", "https://provider.example/v1/chat/completions"),
    )
    client: Final = AsyncOpenAI(api_key="unused") if async_stream else OpenAI(api_key="unused")
    stream: Final = (
        (
            AsyncStream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
            if isinstance(client, AsyncOpenAI)
            else Stream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
        )
        if transport == "sdk"
        else OpenAIChatCompletionStreamingHandler(
            streaming_response=raw_response.aiter_lines() if async_stream else raw_response.iter_lines(),
            sync_stream=not async_stream,
        )
    )
    response: Final = CustomStreamWrapper(
        completion_stream=stream,
        model="test-model",
        logging_obj=logging_obj,
        custom_llm_provider="openai" if transport == "sdk" else "hosted_vllm",
    )

    try:
        chunks: Final = [chunk async for chunk in response] if async_stream else list(response)
    finally:
        if isinstance(client, AsyncOpenAI):
            await client.close()
        else:
            client.close()

    streamed_choices: Final = tuple(itertools.chain.from_iterable(chunk.choices for chunk in chunks))
    assert "".join(getattr(choice.delta, "refusal", None) or "" for choice in streamed_choices) == expected_refusal
    assert "".join(choice.delta.content or "" for choice in streamed_choices) == expected_content
    assert [choice.finish_reason for choice in streamed_choices if choice.finish_reason] == ["stop"]
    assert all(
        choice.delta.role or choice.delta.content or getattr(choice.delta, "refusal", None) or choice.finish_reason
        for choice in streamed_choices
    )


def _token_logprobs(token: str) -> dict[str, object]:
    return {
        "content": [{"token": token, "logprob": -0.5, "bytes": list(token.encode()), "top_logprobs": []}],
        "refusal": None,
    }


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("transport", ["sdk", "http_handler"])
@pytest.mark.parametrize(
    ("finish_chunk_extra", "stream_options", "expected_usage_totals"),
    [
        pytest.param({}, None, [], id="finish-chunk-with-logprobs"),
        pytest.param(
            {"usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}},
            {"include_usage": True},
            [6],
            id="finish-chunk-with-logprobs-and-usage",
        ),
    ],
)
async def test_stream_finish_chunk_with_logprobs_reaches_caller_as_litellm_logprobs(
    async_stream: bool,
    transport: str,
    finish_chunk_extra: dict[str, object],
    stream_options: dict[str, bool] | None,
    expected_usage_totals: list[int],
    logging_obj: Logging,
) -> None:
    upstream_tokens: Final = ("Hel", "lo", "<|return|>")
    upstream_chunks: Final = (
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hel"},
                    "logprobs": _token_logprobs("Hel"),
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {"index": 0, "delta": {"content": "lo"}, "logprobs": _token_logprobs("lo"), "finish_reason": None}
            ]
        },
        {
            "choices": [{"index": 0, "delta": {}, "logprobs": _token_logprobs("<|return|>"), "finish_reason": "stop"}],
            **finish_chunk_extra,
        },
    )
    body: Final = (
        "".join(
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-logprobs",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test-model",
                    **chunk,
                }
            )
            + "\n\n"
            for chunk in upstream_chunks
        )
        + "data: [DONE]\n\n"
    )
    raw_response: Final = httpx.Response(
        200,
        content=body,
        headers={"content-type": "text/event-stream"},
        request=httpx.Request("POST", "https://provider.example/v1/chat/completions"),
    )
    client: Final = AsyncOpenAI(api_key="unused") if async_stream else OpenAI(api_key="unused")
    stream: Final = (
        (
            AsyncStream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
            if isinstance(client, AsyncOpenAI)
            else Stream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
        )
        if transport == "sdk"
        else OpenAIChatCompletionStreamingHandler(
            streaming_response=raw_response.aiter_lines() if async_stream else raw_response.iter_lines(),
            sync_stream=not async_stream,
        )
    )
    response: Final = CustomStreamWrapper(
        completion_stream=stream,
        model="test-model",
        logging_obj=logging_obj,
        custom_llm_provider="openai" if transport == "sdk" else "hosted_vllm",
        stream_options=stream_options,
    )

    try:
        chunks: Final = [chunk async for chunk in response] if async_stream else list(response)
    finally:
        if isinstance(client, AsyncOpenAI):
            await client.close()
        else:
            client.close()

    wire_choices: Final = tuple(
        itertools.chain.from_iterable(
            json.loads(chunk.model_dump_json(exclude_none=True, exclude_unset=True))["choices"] for chunk in chunks
        )
    )
    finish_choices: Final = [choice for choice in wire_choices if choice.get("finish_reason")]
    streamed_logprobs: Final = tuple(
        choice.logprobs
        for choice in itertools.chain.from_iterable(chunk.choices for chunk in chunks)
        if choice.logprobs is not None
    )
    streamed_tokens: Final = tuple(
        entry.token for entry in itertools.chain.from_iterable(logprobs.content or () for logprobs in streamed_logprobs)
    )

    assert [choice["finish_reason"] for choice in finish_choices] == ["stop"]
    assert [entry["token"] for entry in finish_choices[0]["logprobs"]["content"]] == [upstream_tokens[-1]]
    assert all(isinstance(logprobs, ChoiceLogprobs) for logprobs in streamed_logprobs)
    assert streamed_tokens == upstream_tokens
    assert [chunk.usage.total_tokens for chunk in chunks if getattr(chunk, "usage", None)] == expected_usage_totals


async def _sdk_stream_chunks(
    upstream_chunks: Sequence[Mapping[str, object]],
    async_stream: bool,
    logging_obj: Logging,
    stream_options: dict[str, bool] | None = None,
) -> list[ModelResponseStream]:
    body: Final = (
        "".join(
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-logprobs",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test-model",
                    **chunk,
                }
            )
            + "\n\n"
            for chunk in upstream_chunks
        )
        + "data: [DONE]\n\n"
    )
    raw_response: Final = httpx.Response(
        200,
        content=body,
        headers={"content-type": "text/event-stream"},
        request=httpx.Request("POST", "https://provider.example/v1/chat/completions"),
    )
    client: Final = AsyncOpenAI(api_key="unused") if async_stream else OpenAI(api_key="unused")
    stream: Final = (
        AsyncStream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
        if isinstance(client, AsyncOpenAI)
        else Stream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
    )
    response: Final = CustomStreamWrapper(
        completion_stream=stream,
        model="test-model",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
        stream_options=stream_options,
    )
    try:
        return [chunk async for chunk in response] if async_stream else list(response)
    finally:
        if isinstance(client, AsyncOpenAI):
            await client.close()
        else:
            client.close()


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize(
    ("upstream_logprobs", "finish_chunk_extra", "stream_options", "expected_usage_totals"),
    [
        pytest.param(
            {"content": [{"token": "<|return|>", "bytes": None, "logprob": None, "top_logprobs": None}], "refusal": None},
            {},
            None,
            [],
            id="null-logprob",
        ),
        pytest.param(
            {"content": [{"token": "<|return|>", "logprob": None}]},
            {},
            None,
            [],
            id="null-logprob-keeps-only-the-keys-upstream-sent",
        ),
        pytest.param(-0.25, {}, None, [], id="scalar-logprobs"),
        pytest.param(
            {"content": [{"token": "<|return|>", "bytes": None, "logprob": None, "top_logprobs": None}], "refusal": None},
            {"usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
            {"include_usage": True},
            [5],
            id="null-logprob-and-usage",
        ),
    ],
)
async def test_stream_with_nonstandard_logprobs_passes_them_through_and_finishes(
    async_stream: bool,
    upstream_logprobs: object,
    finish_chunk_extra: dict[str, object],
    stream_options: dict[str, bool] | None,
    expected_usage_totals: list[int],
    logging_obj: Logging,
) -> None:
    chunks: Final = await _sdk_stream_chunks(
        (
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "hi"},
                        "logprobs": upstream_logprobs,
                        "finish_reason": None,
                    }
                ]
            },
            {
                "choices": [{"index": 0, "delta": {}, "logprobs": upstream_logprobs, "finish_reason": "stop"}],
                **finish_chunk_extra,
            },
        ),
        async_stream,
        logging_obj,
        stream_options,
    )

    wire_choices: Final = tuple(
        itertools.chain.from_iterable(
            json.loads(chunk.model_dump_json(exclude_none=True, exclude_unset=True))["choices"] for chunk in chunks
        )
    )
    logprobs_choices: Final = [choice for choice in wire_choices if "logprobs" in choice]

    assert [choice.get("finish_reason") for choice in logprobs_choices] == [None, "stop"]
    assert [choice["logprobs"] for choice in logprobs_choices] == [upstream_logprobs, upstream_logprobs]
    assert [chunk.usage.total_tokens for chunk in chunks if getattr(chunk, "usage", None)] == expected_usage_totals


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("logprobs_field", ["content", "refusal"])
async def test_stream_logprobs_without_top_logprobs_reach_caller_as_litellm_logprobs(
    async_stream: bool, logprobs_field: Literal["content", "refusal"], logging_obj: Logging
) -> None:
    chunks: Final = await _sdk_stream_chunks(
        tuple(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": delta,
                        "logprobs": {logprobs_field: [{"token": token, "logprob": -0.5}]},
                        "finish_reason": finish_reason,
                    }
                ]
            }
            for token, delta, finish_reason in (
                ("hi", {"role": "assistant", "content": "hi"}, None),
                ("<|return|>", {}, "stop"),
            )
        ),
        async_stream,
        logging_obj,
    )

    streamed_logprobs: Final = tuple(
        choice.logprobs
        for choice in itertools.chain.from_iterable(chunk.choices for chunk in chunks)
        if choice.logprobs is not None
    )
    streamed_entries: Final = tuple(
        itertools.chain.from_iterable(
            (logprobs.content if logprobs_field == "content" else logprobs.refusal) or ()
            for logprobs in streamed_logprobs
        )
    )

    assert [(entry.token, entry.logprob, entry.top_logprobs) for entry in streamed_entries] == [
        ("hi", -0.5, []),
        ("<|return|>", -0.5, []),
    ]


def _hosted_vllm_stream_wrapper(logging_obj: Logging, error_payload: dict) -> CustomStreamWrapper:
    """A CustomStreamWrapper over the real OpenAI-compatible line iterator,
    fed an HTTP 200 SSE body that carries an in-body error payload the way
    vLLM/sglang emit it."""
    from litellm.llms.openai.chat.gpt_transformation import (
        OpenAIChatCompletionStreamingHandler,
    )

    async def _stream():
        yield f"data: {json.dumps(error_payload)}"
        yield "data: [DONE]"

    completion_stream = OpenAIChatCompletionStreamingHandler(
        streaming_response=_stream(), sync_stream=False
    )
    return CustomStreamWrapper(
        completion_stream=completion_stream,
        model="qwen-vl",
        logging_obj=logging_obj,
        custom_llm_provider="hosted_vllm",
    )


@pytest.mark.asyncio
async def test_in_body_stream_error_400_raises_bad_request(logging_obj: Logging):
    """Regression for https://github.com/BerriAI/litellm/issues/25492: a 400
    error returned inside a 200 SSE body must surface as BadRequestError with
    the provider's message, not be parsed as an empty chunk that silently
    ends the stream (and never as an internal MidStreamFallbackError)."""
    from litellm.exceptions import MidStreamFallbackError

    response = _hosted_vllm_stream_wrapper(
        logging_obj,
        {
            "error": {
                "object": "error",
                "message": "The model is not multimodal. Please remove image inputs.",
                "type": "BadRequestError",
                "param": None,
                "code": 400,
            }
        },
    )

    with pytest.raises(litellm.BadRequestError) as excinfo:
        await response.__anext__()

    assert not isinstance(excinfo.value, MidStreamFallbackError)
    assert excinfo.value.status_code == 400
    assert "not multimodal" in str(excinfo.value)


@pytest.mark.asyncio
async def test_in_body_stream_error_500_wraps_for_midstream_fallback(
    logging_obj: Logging,
):
    """An in-body 5xx error wraps into MidStreamFallbackError so the Router's
    FallbackStreamWrapper can switch to a configured fallback deployment."""
    from litellm.exceptions import MidStreamFallbackError

    response = _hosted_vllm_stream_wrapper(
        logging_obj,
        {
            "error": {
                "object": "error",
                "message": "internal engine crash",
                "type": "InternalServerError",
                "param": None,
                "code": 500,
            }
        },
    )

    with pytest.raises(MidStreamFallbackError) as excinfo:
        await response.__anext__()

    assert excinfo.value.is_pre_first_chunk is True
    assert "internal engine crash" in str(excinfo.value)


@pytest.mark.parametrize("sync_mode", [True, False])
async def test_a_read_timeout_while_opening_the_stream_triggers_midstream_fallback(
    logging_obj: Logging, sync_mode: bool
) -> None:
    read_timeout: Final = httpx.ReadTimeout("Timeout on reading data from socket")

    def make_sync_call(client: object) -> NoReturn:
        raise read_timeout

    async def make_call(client: object) -> NoReturn:
        raise read_timeout

    response: Final = CustomStreamWrapper(
        completion_stream=None,
        model="gpt-4",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
        make_call=make_sync_call if sync_mode else make_call,
    )

    with pytest.raises(MidStreamFallbackError) as excinfo:
        next(response) if sync_mode else await response.__anext__()

    assert excinfo.value.is_pre_first_chunk is True
    assert isinstance(excinfo.value.original_exception, litellm.Timeout)
    assert excinfo.value.original_exception.__cause__ is read_timeout


def _raw_read_timeout() -> NoReturn:
    raise httpx.ReadTimeout("")


def _bridged_read_timeout() -> NoReturn:
    raise litellm.Timeout(
        message="APITimeoutError - Request timed out. Error_str: ReadTimeout", model="glm", llm_provider="hosted_vllm"
    ) from httpx.ReadTimeout("")


@pytest.mark.asyncio
@pytest.mark.parametrize("stall", [_raw_read_timeout, _bridged_read_timeout], ids=["raw", "responses_bridge"])
async def test_async_streaming_read_timeout_after_first_chunk_surfaces_timeout(
    logging_obj: Logging, stall: Callable[[], NoReturn]
):
    from litellm.exceptions import MidStreamFallbackError

    class _OneChunkThenStall:
        def __init__(self) -> None:
            self.sent = False

        def __aiter__(self) -> "_OneChunkThenStall":
            return self

        async def __anext__(self) -> ModelResponseStream:
            if self.sent:
                stall()
            self.sent = True
            return ModelResponseStream(choices=[{"index": 0, "delta": {"content": "hello"}}])

    response: Final = CustomStreamWrapper(
        completion_stream=_OneChunkThenStall(),
        model="glm",
        logging_obj=logging_obj,
        custom_llm_provider="hosted_vllm",
    )

    with pytest.raises(MidStreamFallbackError) as excinfo:
        async for _ in response:
            pass

    assert excinfo.value.is_pre_first_chunk is False
    assert isinstance(excinfo.value.original_exception, litellm.Timeout)
    assert excinfo.value.original_exception.status_code == 408


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("applied_timeout", "silence"),
    [(35, " for 35s"), (httpx.Timeout(600, read=2.5), " for 2.5s"), (None, "")],
    ids=["seconds", "httpx_timeout", "not_recorded"],
)
async def test_a_stalled_stream_timeout_names_the_deployment_and_the_silence_it_allowed(
    logging_obj: Logging, applied_timeout: float | httpx.Timeout | None, silence: str
):
    async def _one_chunk_then_stall() -> AsyncIterator[ModelResponseStream]:
        yield ModelResponseStream(choices=[{"index": 0, "delta": {"content": "hello"}}])
        raise httpx.ReadTimeout("Timeout on reading data from socket")

    if applied_timeout is not None:
        logging_obj.record_applied_timeout(applied_timeout)
    response: Final = CustomStreamWrapper(
        completion_stream=_one_chunk_then_stall(),
        model="z-ai/glm-5.3-flash",
        logging_obj=logging_obj,
        custom_llm_provider="nvidia_nim",
    )

    with pytest.raises(MidStreamFallbackError) as excinfo:
        async for _ in response:
            pass

    assert str(excinfo.value.original_exception) == (
        "litellm.Timeout: APITimeoutError - Request timed out. Error_str: Timeout on reading data from socket. "
        f"The stream from nvidia_nim/z-ai/glm-5.3-flash sent no data{silence}, the longest silence this request "
        "allows. Raise `stream_timeout` on the model to allow longer pauses between chunks."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transport_error", "explanation"),
    [
        (
            httpx.ReadTimeout("Timeout on reading data from socket"),
            ". The stream from openai/gpt-5 sent no data for 35s, the longest silence this request allows. "
            "Raise `stream_timeout` on the model to allow longer pauses between chunks.",
        ),
        (httpx.ConnectTimeout("Timeout connecting to the provider"), ""),
    ],
    ids=["read_timeout", "connect_timeout"],
)
async def test_a_timeout_an_inner_stream_already_mapped_is_explained_only_when_the_stream_stalled(
    logging_obj: Logging, transport_error: httpx.TimeoutException, explanation: str
):
    async def _stall_mapped_by_an_inner_stream() -> AsyncIterator[ModelResponseStream]:
        yield ModelResponseStream(choices=[{"index": 0, "delta": {"content": "hello"}}])
        raise litellm.Timeout(
            message="APITimeoutError - Request timed out", model="gpt-5", llm_provider="openai"
        ) from transport_error

    logging_obj.record_applied_timeout(35)
    response: Final = CustomStreamWrapper(
        completion_stream=_stall_mapped_by_an_inner_stream(),
        model="gpt-5",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )

    with pytest.raises(MidStreamFallbackError) as excinfo:
        async for _ in response:
            pass

    assert str(excinfo.value.original_exception) == (
        f"litellm.Timeout: APITimeoutError - Request timed out{explanation}"
    )


@pytest.mark.asyncio
async def test_a_stream_that_stalls_while_it_opens_is_explained_once(logging_obj: Logging):
    async def _stall_while_opening(client: object) -> NoReturn:
        raise httpx.ReadTimeout("Timeout on reading data from socket")

    logging_obj.record_applied_timeout(35)
    response: Final = CustomStreamWrapper(
        completion_stream=None,
        model="gemini-2.5-flash",
        logging_obj=logging_obj,
        custom_llm_provider="gemini",
        make_call=_stall_while_opening,
    )

    with pytest.raises(MidStreamFallbackError) as excinfo:
        async for _ in response:
            pass

    assert str(excinfo.value.original_exception) == (
        "litellm.Timeout: APITimeoutError - Request timed out. Error_str: Timeout on reading data from socket. "
        "The stream from gemini/gemini-2.5-flash sent no data for 35s, the longest silence this request allows. "
        "Raise `stream_timeout` on the model to allow longer pauses between chunks."
    )


def _stall_before_the_answer(request: httpx.Request) -> NoReturn:
    raise httpx.ReadTimeout("no answer in time", request=request)


async def _read_a_gemini_stream(api_base: str) -> None:
    response: Final = await litellm.acompletion(
        model="gemini/gemini-3.8-flash",
        api_base=api_base,
        api_key="test-key",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
    )
    async for _ in response:
        pass


@pytest.mark.asyncio
async def test_a_direct_gemini_stream_that_times_out_before_its_first_chunk_raises_timeout(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    api_base: Final = "https://gemini-stream-open-stall.test"
    respx_mock.post(url__startswith=api_base).mock(side_effect=_stall_before_the_answer)

    with pytest.raises(litellm.Timeout):
        await _read_a_gemini_stream(api_base)


_AZURE_DEPLOYMENT_API_BASE: Final = "https://mid-stream-debug.openai.azure.com"
_AZURE_DEPLOYMENT_REQUEST_URL: Final = (
    f"{_AZURE_DEPLOYMENT_API_BASE}/openai/deployments/gpt-5.4-mini/chat/completions?api-version=2025-04-01-preview"
)
_MID_STREAM_START_TIME: Final = 1_790_000_000.0


def _azure_deployment_logging_obj(logged_api_base: str | None, routed_api_base: str | None) -> Logging:
    logging_obj: Final = Logging(
        model="gpt-5.4-mini",
        messages=[{"role": "user", "content": "Count from 1 to 40"}],
        stream=True,
        call_type="acompletion",
        start_time=_MID_STREAM_START_TIME,
        litellm_call_id="mid-stream-debug-info",
        function_id="mid-stream-debug-info",
    )
    logging_obj.update_environment_variables(
        model="gpt-5.4-mini",
        optional_params={},
        litellm_params=get_litellm_params(
            api_base=logged_api_base,
            custom_llm_provider="azure",
            metadata={
                "model_group": "gpt-5.4-mini-azure",
                "deployment": "azure/gpt-5.4-mini",
                "api_base": routed_api_base,
            },
        ),
    )
    return logging_obj


def _content_then_failure(failure: Literal["transport_error", "unparseable_chunk"]) -> Iterator[object]:
    yield ModelResponseStream(
        model="gpt-5.4-mini-2026-03-17",
        choices=[StreamingChoices(index=0, delta=Delta(content="1", role="assistant"))],
    )
    if failure == "transport_error":
        raise httpx.ReadError("Response payload is not completed")
    yield object()


async def _as_async(chunks: Iterator[object]) -> AsyncIterator[object]:
    for chunk in chunks:
        yield chunk


async def _drain(wrapper: CustomStreamWrapper, sync_mode: bool) -> None:
    if sync_mode:
        for _ in wrapper:
            pass
        return
    async for _ in wrapper:
        pass


async def _mid_stream_debug_info(
    logged_api_base: str | None,
    routed_api_base: str | None,
    failure: Literal["transport_error", "unparseable_chunk"],
    sync_mode: bool,
) -> str:
    chunks: Final = _content_then_failure(failure)
    wrapper: Final = CustomStreamWrapper(
        completion_stream=chunks if sync_mode else _as_async(chunks),
        model="gpt-5.4-mini-2026-03-17",
        logging_obj=_azure_deployment_logging_obj(logged_api_base, routed_api_base),
        custom_llm_provider="azure",
    )
    with pytest.raises(MidStreamFallbackError) as excinfo:
        await _drain(wrapper, sync_mode)
    assert excinfo.value.is_pre_first_chunk is False
    debug_info: Final = getattr(excinfo.value.original_exception, "litellm_debug_info", None)
    assert isinstance(debug_info, str)
    return debug_info


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("failure", ["transport_error", "unparseable_chunk"])
@pytest.mark.parametrize(
    ("logged_api_base", "routed_api_base"),
    [
        (_AZURE_DEPLOYMENT_REQUEST_URL, _AZURE_DEPLOYMENT_API_BASE),
        (_AZURE_DEPLOYMENT_API_BASE, None),
        (_AZURE_DEPLOYMENT_API_BASE, ""),
    ],
    ids=["routed", "sdk", "empty_routed"],
)
async def test_mid_stream_error_reports_the_deployment_it_was_sent_to(
    logged_api_base: str,
    routed_api_base: str | None,
    failure: Literal["transport_error", "unparseable_chunk"],
    sync_mode: bool,
):
    debug_info: Final = await _mid_stream_debug_info(logged_api_base, routed_api_base, failure, sync_mode)

    assert f"API Base: `{_AZURE_DEPLOYMENT_API_BASE}`" in debug_info
    assert "model_group: `gpt-5.4-mini-azure`" in debug_info
    assert "deployment: `azure/gpt-5.4-mini`" in debug_info
    assert "Count from 1 to 40" not in debug_info
    assert "api.openai.com" not in debug_info


@pytest.mark.asyncio
async def test_mid_stream_error_leaves_out_an_api_base_it_cannot_resolve():
    debug_info: Final = await _mid_stream_debug_info(None, None, "transport_error", sync_mode=False)

    assert "model_group: `gpt-5.4-mini-azure`" in debug_info
    assert "API Base:" not in debug_info


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "routed_api_base",
    [
        f"{_AZURE_DEPLOYMENT_API_BASE}?subscription-key=deployment-secret-value",
        f"{_AZURE_DEPLOYMENT_API_BASE}?code=deployment-secret-value",
        _AZURE_DEPLOYMENT_API_BASE.replace("https://", "https://qa-user:deployment-secret-value@"),
    ],
    ids=["subscription_key", "function_code", "userinfo"],
)
async def test_mid_stream_error_keeps_credentials_in_the_api_base_out(routed_api_base: str):
    debug_info: Final = await _mid_stream_debug_info(
        _AZURE_DEPLOYMENT_REQUEST_URL, routed_api_base, "transport_error", sync_mode=False
    )

    assert f"API Base: `{_AZURE_DEPLOYMENT_API_BASE}`" in debug_info
    assert "deployment-secret" not in debug_info


def _incomplete_openai_chat_chunk() -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-incomplete-eof",
        created=1,
        model="gpt-5.6",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(content='{"findings":[{"title":"unfinished', role="assistant"),
                finish_reason=None,
            )
        ],
    )


@pytest.mark.parametrize("custom_llm_provider", ["openai", "custom_openai"])
@pytest.mark.parametrize(
    ("upstream_finish_reason", "expected"),
    [("repetition", "stop"), ("eos", "stop"), ("max_tokens", "length"), ("length", "length")],
)
def test_finish_reason_sent_with_the_last_content_delta_reaches_the_caller_as_an_openai_value(
    logging_obj: Logging, custom_llm_provider: str, upstream_finish_reason: str, expected: str
) -> None:
    logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
    last_content_chunk: Final = ModelResponseStream(
        id="chatcmpl-finish-with-content",
        created=1742056047,
        model="qwen",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices.model_construct(
                index=0, delta=Delta(content=" loop", role="assistant"), finish_reason=upstream_finish_reason
            )
        ],
    )
    response: Final = CustomStreamWrapper(
        completion_stream=iter([last_content_chunk]),
        model="qwen",
        logging_obj=logging_obj,
        custom_llm_provider=custom_llm_provider,
    )

    streamed: Final = [(chunk.choices[0].delta.content, chunk.choices[0].finish_reason) for chunk in response]

    assert streamed == [(" loop", None), (None, expected)]


def _stream_ending_with_content_and_finish_reason(
    logging_obj: Logging, upstream_finish_reason: object
) -> CustomStreamWrapper:
    logging_obj.model_call_details["custom_llm_provider"] = "openai"
    return CustomStreamWrapper(
        completion_stream=iter(
            [
                ModelResponseStream(
                    id="chatcmpl-finish-with-content",
                    created=1742056047,
                    model="qwen",
                    object="chat.completion.chunk",
                    choices=[
                        StreamingChoices.model_construct(
                            index=0,
                            delta=Delta(content=" loop", role="assistant"),
                            finish_reason=upstream_finish_reason,
                        )
                    ],
                )
            ]
        ),
        model="qwen",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )


@pytest.mark.parametrize(
    ("upstream_finish_reason", "expected"),
    [("repetition", {"native_finish_reason": "repetition"}), ("eos", {"native_finish_reason": "eos"}), ("stop", None)],
)
def test_rebuilt_response_keeps_the_backend_finish_reason_sent_with_the_last_content_delta(
    logging_obj: Logging, upstream_finish_reason: str, expected: dict[str, str] | None
) -> None:
    chunks: Final = list(_stream_ending_with_content_and_finish_reason(logging_obj, upstream_finish_reason))

    rebuilt: Final = litellm.stream_chunk_builder(chunks)

    assert (rebuilt.choices[0].finish_reason, getattr(rebuilt.choices[0], "provider_specific_fields", None)) == (
        "stop",
        expected,
    )


@pytest.mark.parametrize("upstream_finish_reason", [["stop"], {"reason": "stop"}], ids=["list", "dict"])
def test_non_string_finish_reason_sent_with_the_last_content_delta_still_ends_the_stream(
    logging_obj: Logging, upstream_finish_reason: object
) -> None:
    response: Final = _stream_ending_with_content_and_finish_reason(logging_obj, upstream_finish_reason)

    streamed: Final = [(chunk.choices[0].delta.content, chunk.choices[0].finish_reason) for chunk in response]

    assert streamed == [(" loop", None), (None, "stop")]


def test_non_dict_provider_fields_sent_with_a_backend_finish_reason_still_end_the_stream(logging_obj: Logging) -> None:
    logging_obj.model_call_details["custom_llm_provider"] = "openai"
    response: Final = CustomStreamWrapper(
        completion_stream=iter(
            [
                ModelResponseStream(
                    id="chatcmpl-finish-with-content",
                    created=1742056047,
                    model="qwen",
                    object="chat.completion.chunk",
                    choices=[
                        StreamingChoices.model_construct(
                            index=0,
                            delta=Delta(content=" loop", role="assistant"),
                            finish_reason="repetition",
                            provider_specific_fields="looping",
                        )
                    ],
                )
            ]
        ),
        model="qwen",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )

    streamed: Final = [(chunk.choices[0].delta.content, chunk.choices[0].finish_reason) for chunk in response]

    assert streamed == [(" loop", None), (None, "stop")]


@pytest.mark.parametrize(
    ("upstream_finish_reason", "expected"),
    [
        ("stop", "tool_calls"),
        ("eos", "tool_calls"),
        ("max_tokens", "length"),
        pytest.param("repetition", "stop", id="unmapped-reason-leaves-the-cut-off-call-unreported"),
        pytest.param("insufficient_system_resource", "stop", id="resource-failure-leaves-the-cut-off-call-unreported"),
        pytest.param("network_error", "stop", id="network-failure-leaves-the-cut-off-call-unreported"),
    ],
)
def test_finish_reason_sent_with_the_last_tool_call_delta_reaches_the_caller_as_an_openai_value(
    logging_obj: Logging, upstream_finish_reason: str, expected: str
) -> None:
    logging_obj.model_call_details["custom_llm_provider"] = "openai"
    last_tool_call_chunk: Final = ModelResponseStream(
        id="chatcmpl-finish-with-tool-arguments",
        created=1742056047,
        model="qwen",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices.model_construct(
                index=0,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "call_echo",
                            "type": "function",
                            "function": {"name": "echo", "arguments": '{"text": "ha ha'},
                        }
                    ],
                ),
                finish_reason=upstream_finish_reason,
            )
        ],
    )
    response: Final = CustomStreamWrapper(
        completion_stream=iter([last_tool_call_chunk]),
        model="qwen",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )

    assert [chunk.choices[0].finish_reason for chunk in response] == [None, expected]


@pytest.mark.parametrize(
    ("registered_custom_providers", "expected"),
    [
        pytest.param(["my-custom-llm"], "my_reason", id="registered-custom-provider-keeps-its-own-reason"),
        pytest.param([], "stop", id="built-in-provider-reason-is-mapped"),
    ],
)
def test_finish_reason_sent_with_the_last_generic_text_chunk_is_mapped_unless_a_custom_provider_sent_it(
    monkeypatch: pytest.MonkeyPatch, registered_custom_providers: list[str], expected: str
) -> None:
    monkeypatch.setattr(litellm, "_custom_providers", registered_custom_providers)
    response: Final = CustomStreamWrapper(
        completion_stream=iter(
            [GenericStreamingChunk(text=" loop", is_finished=True, finish_reason="my_reason", usage=None, index=0)]
        ),
        model="custom-model",
        logging_obj=MagicMock(),
        custom_llm_provider="my-custom-llm",
    )

    streamed: Final = [(chunk.choices[0].delta.content, chunk.choices[0].finish_reason) for chunk in response]

    assert streamed == [(" loop", None), (None, expected)]


@pytest.mark.parametrize("custom_llm_provider", ["openai", "azure", "hosted_vllm"])
@pytest.mark.asyncio
async def test_async_openai_compatible_chat_clean_eof_without_finish_reason_raises_midstream_fallback(
    logging_obj: Logging, custom_llm_provider: str
) -> None:
    """An OpenAI-compatible stream without a provider finish reason must fail at clean EOF."""

    logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
    response: Final = CustomStreamWrapper(
        completion_stream=_as_async(iter([_incomplete_openai_chat_chunk()])),
        model="gpt-5.6",
        logging_obj=logging_obj,
        custom_llm_provider=custom_llm_provider,
        stream_options={"include_usage": True},
    )

    first_chunk: Final = await response.__anext__()
    with pytest.raises(MidStreamFallbackError) as excinfo:
        await response.__anext__()

    assert first_chunk.choices[0].delta.content == '{"findings":[{"title":"unfinished'
    assert excinfo.value.generated_content == '{"findings":[{"title":"unfinished'
    assert excinfo.value.is_pre_first_chunk is False
    assert response.received_finish_reason is None


@pytest.mark.parametrize("custom_llm_provider", ["openai", "azure", "hosted_vllm"])
def test_sync_openai_compatible_chat_clean_eof_without_finish_reason_raises_midstream_fallback(
    logging_obj: Logging, custom_llm_provider: str
) -> None:
    """The synchronous OpenAI-compatible stream must fail at clean EOF too."""

    logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
    response: Final = CustomStreamWrapper(
        completion_stream=iter([_incomplete_openai_chat_chunk()]),
        model="gpt-5.6",
        logging_obj=logging_obj,
        custom_llm_provider=custom_llm_provider,
        stream_options={"include_usage": True},
    )

    first_chunk: Final = next(response)
    with pytest.raises(MidStreamFallbackError) as excinfo:
        next(response)

    assert first_chunk.choices[0].delta.content == '{"findings":[{"title":"unfinished'
    assert excinfo.value.generated_content == '{"findings":[{"title":"unfinished'
    assert excinfo.value.is_pre_first_chunk is False
    assert response.received_finish_reason is None


async def _collect(wrapper: CustomStreamWrapper, sync_mode: bool) -> list[ModelResponseStream]:
    if sync_mode:
        return list(wrapper)
    return [chunk async for chunk in wrapper]


@pytest.mark.parametrize("custom_llm_provider", ["openai", "azure", "hosted_vllm"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_stream_that_sends_no_chunks_keeps_the_default_stop(
    logging_obj: Logging, custom_llm_provider: str, sync_mode: bool
) -> None:
    """Gemini's OpenAI-compatible endpoint answers with only [DONE] when reasoning uses up max_tokens."""

    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()) if sync_mode else _as_async(iter(())),
        model="gemini-2.5-flash",
        logging_obj=logging_obj,
        custom_llm_provider=custom_llm_provider,
        stream_options={"include_usage": True},
    )

    received: Final = await _collect(wrapper, sync_mode)

    assert [c.choices[0].finish_reason for c in received if c.choices and c.choices[0].finish_reason] == ["stop"]


_ANTHROPIC_PARTIAL_EVENTS: Final[tuple[dict[str, object], ...]] = (
    {
        "type": "message_start",
        "message": {
            "id": "msg_incomplete_eof",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [],
            "stop_reason": None,
            "usage": {"input_tokens": 9, "output_tokens": 1},
        },
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": '{"findings":[{"title":"unfinished'},
    },
)
_ANTHROPIC_TERMINAL_EVENTS: Final[tuple[dict[str, object], ...]] = (
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 7}},
    {"type": "message_stop"},
)


def _anthropic_sse_lines(events: Sequence[Mapping[str, object]]) -> list[str]:
    return [line for event in events for line in (f"event: {event['type']}", f"data: {json.dumps(event)}", "")]


def _anthropic_stream(
    events: Sequence[Mapping[str, object]], sync_mode: bool, logging_obj: Logging
) -> CustomStreamWrapper:
    lines: Final = _anthropic_sse_lines(events)

    return CustomStreamWrapper(
        completion_stream=AnthropicModelResponseIterator(
            streaming_response=iter(lines) if sync_mode else _as_async(iter(lines)), sync_stream=sync_mode
        ),
        model="claude-sonnet-4-5",
        custom_llm_provider="anthropic",
        logging_obj=logging_obj,
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_anthropic_stream_that_ends_before_message_delta_fails_with_the_eof_message(
    sync_mode: bool, logging_obj: Logging
) -> None:
    wrapper: Final = _anthropic_stream(_ANTHROPIC_PARTIAL_EVENTS, sync_mode, logging_obj)

    with pytest.raises(MidStreamFallbackError) as excinfo:
        await _collect(wrapper, sync_mode)

    assert excinfo.value.generated_content == '{"findings":[{"title":"unfinished'
    assert excinfo.value.is_pre_first_chunk is False
    assert isinstance(excinfo.value.original_exception, litellm.APIConnectionError)
    assert "AnthropicException - Stream ended before a finish_reason was received" in str(excinfo.value)
    assert wrapper.received_finish_reason is None


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_anthropic_stream_with_message_stop_ends_with_its_finish_reason(
    sync_mode: bool, logging_obj: Logging
) -> None:
    wrapper: Final = _anthropic_stream(
        (*_ANTHROPIC_PARTIAL_EVENTS, *_ANTHROPIC_TERMINAL_EVENTS), sync_mode, logging_obj
    )

    received: Final = await _collect(wrapper, sync_mode)

    assert [c.choices[0].finish_reason for c in received if c.choices and c.choices[0].finish_reason] == ["stop"]
    assert "".join(c.choices[0].delta.content or "" for c in received if c.choices) == (
        '{"findings":[{"title":"unfinished'
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_generic_chunk_stream_without_a_finish_reason_keeps_the_default_stop(
    sync_mode: bool, logging_obj: Logging
) -> None:
    """Providers that stream GenericStreamingChunks and never mark the last one finished still end with stop,
    but the logged response built from ``chunks`` never gains that synthetic stop."""
    chunks: Final = [
        {"text": text, "tool_use": None, "is_finished": False, "finish_reason": "", "usage": None, "index": 0}
        for text in ("partial", " reply")
    ]
    wrapper: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=chunks),
        model="sagemaker/tgi-endpoint",
        custom_llm_provider="sagemaker",
        logging_obj=logging_obj,
    )

    received: Final = await _collect(wrapper, sync_mode)

    assert [c.choices[0].finish_reason for c in received if c.choices and c.choices[0].finish_reason] == ["stop"]
    assert "".join(c.choices[0].delta.content or "" for c in received if c.choices) == "partial reply"
    assert all(not (c.choices and c.choices[0].finish_reason) for c in wrapper.chunks)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_gemini_stream_with_a_usage_chunk_after_its_finish_reason_still_completes(
    sync_mode: bool, logging_obj: Logging
) -> None:
    """Gemini marks every chunk unfinished, so its finishReason only shows up mid-stream before the usage chunk."""
    lines: Final = [
        f"data: {json.dumps(event)}"
        for event in (
            {"candidates": [{"content": {"parts": [{"text": "Hello"}], "role": "model"}, "index": 0}]},
            {
                "candidates": [
                    {"content": {"parts": [{"text": " there"}], "role": "model"}, "finishReason": "STOP", "index": 0}
                ]
            },
            {"usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5}},
        )
    ]

    logging_obj.update_environment_variables(
        model="gemini-2.5-flash", user=None, optional_params={}, litellm_params={"litellm_call_id": "gemini-tail"}
    )
    iterator: Final = GeminiModelResponseIterator(
        streaming_response=iter(lines) if sync_mode else _as_async(iter(lines)), sync_stream=sync_mode, logging_obj=logging_obj
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(iterator) if sync_mode else iterator,
        model="gemini-2.5-flash",
        custom_llm_provider="gemini",
        logging_obj=logging_obj,
    )

    received: Final = await _collect(wrapper, sync_mode)

    assert "".join(c.choices[0].delta.content or "" for c in received if c.choices) == "Hello there"
    assert [c.choices[0].finish_reason for c in received if c.choices and c.choices[0].finish_reason] == ["stop"]


def test_streaming_handler_with_created_time_propagation(
    initialized_custom_stream_wrapper: CustomStreamWrapper, logging_obj: Logging
):
    """Test that the created time is consistent across chunks"""
    import time

    bad_chunk = ModelResponseStream(
        choices=[], created=int(time.time())
    )  # chunk with different created time

    completion_stream = ModelResponseListIterator(
        model_responses=bedrock_chunks + [bad_chunk]
    )

    response = CustomStreamWrapper(
        completion_stream=completion_stream,
        model="bedrock/claude-haiku-4-5-20251001-v1:0",
        logging_obj=logging_obj,
    )

    created: Optional[int] = None
    for chunk in response:
        if created is None:
            created = chunk.created
        else:
            assert created == chunk.created


def test_streaming_handler_with_stream_options(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Test that the stream options are propagated to the response"""

    mr = initialized_custom_stream_wrapper.model_response_creator()
    mr_dict = mr.model_dump()
    print(mr_dict)
    assert "stream_options" not in mr_dict


def test_optional_combine_thinking_block_with_none_content(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Test that reasoning_content is properly combined when delta.content is None"""
    # Setup the wrapper to use the merge feature
    initialized_custom_stream_wrapper.merge_reasoning_content_in_choices = True

    # First chunk with reasoning_content and None content - should handle None gracefully
    first_chunk = {
        "id": "chunk1",
        "object": "chat.completion.chunk",
        "created": 1741037890,
        "model": "deepseek-reasoner",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "content": None,  # This is None, not empty string
                    "reasoning_content": "Let me think about this problem",
                },
                "finish_reason": None,
            }
        ],
    }

    # Second chunk with reasoning_content and None content
    second_chunk = {
        "id": "chunk2",
        "object": "chat.completion.chunk",
        "created": 1741037891,
        "model": "deepseek-reasoner",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "content": None,  # This is None, not empty string
                    "reasoning_content": " step by step",
                },
                "finish_reason": None,
            }
        ],
    }

    # Final chunk with actual content - should add </think> tag
    final_chunk = {
        "id": "chunk3",
        "object": "chat.completion.chunk",
        "created": 1741037892,
        "model": "deepseek-reasoner",
        "choices": [
            {
                "index": 0,
                "delta": {"content": "The answer is 42", "reasoning_content": None},
                "finish_reason": None,
            }
        ],
    }

    # Process first chunk - should not raise TypeError
    first_response = ModelResponseStream(**first_chunk)
    initialized_custom_stream_wrapper._optional_combine_thinking_block_in_choices(
        first_response
    )
    assert (
        first_response.choices[0].delta.content
        == "<think>Let me think about this problem"
    )
    assert not hasattr(first_response.choices[0].delta, "reasoning_content")
    assert initialized_custom_stream_wrapper.sent_first_thinking_block is True

    # Process second chunk - should work with continued reasoning
    second_response = ModelResponseStream(**second_chunk)
    initialized_custom_stream_wrapper._optional_combine_thinking_block_in_choices(
        second_response
    )
    assert second_response.choices[0].delta.content == " step by step"
    assert not hasattr(second_response.choices[0].delta, "reasoning_content")

    # Process final chunk - should add </think> tag
    final_response = ModelResponseStream(**final_chunk)
    initialized_custom_stream_wrapper._optional_combine_thinking_block_in_choices(
        final_response
    )
    assert final_response.choices[0].delta.content == "</think>The answer is 42"
    assert initialized_custom_stream_wrapper.sent_last_thinking_block is True
    assert not hasattr(final_response.choices[0].delta, "reasoning_content")


def test_has_special_delta_content(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Test the _has_special_delta_content helper method"""

    # Test empty choices
    empty_response = ModelResponseStream(
        id="test", created=1742056047, model=None, choices=[]
    )
    assert not initialized_custom_stream_wrapper._has_special_delta_content(
        empty_response
    )

    # Test with tool_calls (simulate with mock object)
    tool_call_response = ModelResponseStream(
        id="test",
        created=1742056047,
        model=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    content=None,
                    tool_calls=[
                        {
                            "id": "test",
                            "function": {"arguments": "{}", "name": "test_func"},
                        }
                    ],
                ),
            )
        ],
    )
    assert initialized_custom_stream_wrapper._has_special_delta_content(
        tool_call_response
    )

    # Test with function_call (simulate with mock object)
    function_call_response = ModelResponseStream(
        id="test",
        created=1742056047,
        model=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    content=None, function_call={"name": "test_func", "arguments": "{}"}
                ),
            )
        ],
    )
    assert initialized_custom_stream_wrapper._has_special_delta_content(
        function_call_response
    )

    # Test with audio (simulate by adding audio attribute)
    audio_response = ModelResponseStream(
        id="test",
        created=1742056047,
        model=None,
        choices=[
            StreamingChoices(finish_reason=None, index=0, delta=Delta(content=None))
        ],
    )
    # Manually add audio attribute to delta
    audio_response.choices[0].delta.audio = {"transcript": "test"}
    assert initialized_custom_stream_wrapper._has_special_delta_content(audio_response)

    # Test with image (simulate by adding image attribute)
    image_response = ModelResponseStream(
        id="test",
        created=1742056047,
        model=None,
        choices=[
            StreamingChoices(finish_reason=None, index=0, delta=Delta(content=None))
        ],
    )
    # Manually add image attribute to delta
    image_response.choices[0].delta.images = [{"url": "test.jpg"}]
    assert initialized_custom_stream_wrapper._has_special_delta_content(image_response)

    # Test with regular content (should return False)
    regular_response = ModelResponseStream(
        id="test",
        created=1742056047,
        model=None,
        choices=[
            StreamingChoices(
                finish_reason=None, index=0, delta=Delta(content="Hello world")
            )
        ],
    )
    assert not initialized_custom_stream_wrapper._has_special_delta_content(
        regular_response
    )


def test_handle_special_delta_content(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Test the _handle_special_delta_content helper method"""
    test_response = ModelResponseStream(
        id="test",
        created=1742056047,
        model=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="test", role="assistant"),
            )
        ],
    )

    # The method should call strip_role_from_delta
    result = initialized_custom_stream_wrapper._handle_special_delta_content(
        test_response
    )

    # Should return the same response object (modified)
    assert result is test_response

    # Should have set sent_first_chunk to True
    assert initialized_custom_stream_wrapper.sent_first_chunk is True


def test_has_any_special_delta_attributes(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Test the _has_any_special_delta_attributes helper method"""

    # Test with delta that has audio attribute
    class MockDelta:
        def __init__(self):
            self.audio = {"transcript": "Hello world"}

    audio_delta = MockDelta()
    result = initialized_custom_stream_wrapper._has_any_special_delta_attributes(
        audio_delta
    )
    assert result is True

    # Test with delta that has image attribute
    class MockDeltaImage:
        def __init__(self):
            self.images = [{"url": "test.jpg"}]

    image_delta = MockDeltaImage()
    result = initialized_custom_stream_wrapper._has_any_special_delta_attributes(
        image_delta
    )
    assert result is True

    # Test with delta that has no special attributes
    class MockDeltaRegular:
        def __init__(self):
            self.content = "regular content"

    regular_delta = MockDeltaRegular()
    result = initialized_custom_stream_wrapper._has_any_special_delta_attributes(
        regular_delta
    )
    assert result is False


def test_calculate_total_usage_with_cost():
    from litellm.litellm_core_utils.streaming_handler import calculate_total_usage

    chunk1_usage = Usage(completion_tokens=1, prompt_tokens=10, total_tokens=11)
    chunk1 = ModelResponseStream(
        id="test-1",
        created=1745513206,
        model="openrouter/test",
        choices=[
            StreamingChoices(finish_reason=None, index=0, delta=Delta(content="Hi"))
        ],
        usage=chunk1_usage,
    )

    chunk2_usage = Usage(
        completion_tokens=5, prompt_tokens=10, total_tokens=15, cost=0.00025
    )
    chunk2 = ModelResponseStream(
        id="test-1",
        created=1745513207,
        model="openrouter/test",
        choices=[
            StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=""))
        ],
        usage=chunk2_usage,
    )

    usage = calculate_total_usage([chunk1, chunk2])

    assert hasattr(usage, "cost")
    assert usage.cost == 0.00025
    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 5


def test_calculate_total_usage_with_dict_usage_cost():
    """Regression: dict-shaped `usage` with a `cost` key must still surface
    provider cost even though `hasattr` on a dict does not consult its keys."""
    from litellm.litellm_core_utils.streaming_handler import calculate_total_usage

    chunk = {
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "cost": 0.00025,
        }
    }

    usage = calculate_total_usage([chunk])

    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 5
    assert getattr(usage, "cost", None) == 0.00025


def test_calculate_total_usage_preserves_prompt_cache_token_details():
    """Regression for #34801: dropping `prompt_tokens_details` here re-prices OpenAI
    cache-read tokens at the uncached input rate, overstating spend."""
    from litellm.litellm_core_utils.streaming_handler import calculate_total_usage

    usage_with_details = Usage(
        prompt_tokens=6017,
        completion_tokens=4,
        total_tokens=6021,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=6004, cache_write_tokens=10
        ),
        completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=2),
    )
    chunk_with_details = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513206,
        model="openai/gpt-5.6-sol",
        choices=[
            StreamingChoices(finish_reason=None, index=0, delta=Delta(content="Hi"))
        ],
        usage=usage_with_details,
    )
    chunk_without_details = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513207,
        model="openai/gpt-5.6-sol",
        choices=[
            StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=""))
        ],
        usage=Usage(prompt_tokens=6017, completion_tokens=4, total_tokens=6021),
    )

    usage = calculate_total_usage([chunk_with_details, chunk_without_details])

    assert usage.prompt_tokens == 6017
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 6004
    assert usage.prompt_tokens_details.cache_write_tokens == 10
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 2


def test_calculate_total_usage_preserves_anthropic_cache_creation_ttl_breakdown():
    """Anthropic sends the 5m/1h cache-write split only on `message_start`; the later
    `message_delta` repeats the flat count without the split. Losing it here bills 1h
    cache writes at the cheaper 5m rate."""
    from litellm.litellm_core_utils.streaming_handler import calculate_total_usage
    from litellm.types.utils import CacheCreationTokenDetails

    message_start_chunk = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513206,
        model="claude-sonnet-5",
        choices=[
            StreamingChoices(finish_reason=None, index=0, delta=Delta(content="Hi"))
        ],
        usage=Usage(
            prompt_tokens=120,
            completion_tokens=1,
            total_tokens=121,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=0,
                cache_creation_tokens=100,
                cache_creation_token_details=CacheCreationTokenDetails(
                    ephemeral_5m_input_tokens=20, ephemeral_1h_input_tokens=80
                ),
            ),
        ),
    )
    message_delta_chunk = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513207,
        model="claude-sonnet-5",
        choices=[
            StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=""))
        ],
        usage=Usage(
            prompt_tokens=120,
            completion_tokens=4,
            total_tokens=124,
            prompt_tokens_details=PromptTokensDetailsWrapper(
                cached_tokens=0, cache_creation_tokens=100
            ),
        ),
    )

    usage = calculate_total_usage([message_start_chunk, message_delta_chunk])

    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cache_creation_tokens == 100
    ttl_breakdown = usage.prompt_tokens_details.cache_creation_token_details
    assert ttl_breakdown is not None
    assert ttl_breakdown.ephemeral_5m_input_tokens == 20
    assert ttl_breakdown.ephemeral_1h_input_tokens == 80


@pytest.mark.asyncio
async def test_openrouter_streaming_cost_after_finish_reason(logging_obj: Logging):
    from litellm.utils import ModelResponseListIterator

    chunk1 = ModelResponseStream(
        id="chatcmpl-or",
        created=1742056047,
        model="openrouter/claude",
        choices=[
            StreamingChoices(
                finish_reason=None, index=0, delta=Delta(content="Hi", role="assistant")
            )
        ],
        usage=None,
    )
    chunk2 = ModelResponseStream(
        id="chatcmpl-or",
        created=1742056048,
        model="openrouter/claude",
        choices=[
            StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=""))
        ],
        usage=None,
    )
    chunk3_usage = Usage(
        completion_tokens=5, prompt_tokens=10, total_tokens=15, cost=0.00025
    )
    chunk3 = ModelResponseStream(
        id="chatcmpl-or",
        created=1742056049,
        model="openrouter/claude",
        choices=[
            StreamingChoices(finish_reason=None, index=0, delta=Delta(content=""))
        ],
        usage=chunk3_usage,
    )

    completion_stream = ModelResponseListIterator(
        model_responses=[chunk1, chunk2, chunk3]
    )
    response = CustomStreamWrapper(
        completion_stream=completion_stream,
        model="openrouter/claude",
        custom_llm_provider="openrouter",
        logging_obj=logging_obj,
        stream_options={"include_usage": True},
    )

    collected_chunks = []
    async for chunk in response:
        collected_chunks.append(chunk)

    usage_chunks = [c for c in collected_chunks if hasattr(c, "usage") and c.usage]
    assert len(usage_chunks) > 0
    assert hasattr(usage_chunks[-1].usage, "cost")
    assert usage_chunks[-1].usage.cost == 0.00025


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("iteration", "stream_options"),
    [
        ("sync", ChatCompletionStreamOptionsParam(include_usage=True)),
        ("sync", ChatCompletionStreamOptionsParam(include_usage=False)),
        ("sync", None),
        ("async", ChatCompletionStreamOptionsParam(include_usage=True)),
        ("async", ChatCompletionStreamOptionsParam(include_usage=False)),
        ("async", None),
        ("async_over_sync_stream", ChatCompletionStreamOptionsParam(include_usage=True)),
        ("async_over_sync_stream", ChatCompletionStreamOptionsParam(include_usage=False)),
        ("async_over_sync_stream", None),
    ],
)
async def test_openrouter_post_finish_usage_trailer_does_not_emit_empty_choice(
    logging_obj: Logging,
    iteration: Literal["sync", "async", "async_over_sync_stream"],
    stream_options: ChatCompletionStreamOptionsParam | None,
):
    model: Final = "openrouter/openai/gpt-4.1-mini"
    chunks: Final = (
        ModelResponseStream(
            id="chatcmpl-or",
            model=model,
            choices=[StreamingChoices(index=0, delta=Delta(content="OK", role="assistant"))],
        ),
        ModelResponseStream(
            id="chatcmpl-or",
            model=model,
            choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content="", role="assistant"))],
        ),
        ModelResponseStream(
            id="chatcmpl-or",
            model=model,
            choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content="", role="assistant"))],
            usage=Usage(completion_tokens=2, prompt_tokens=14, total_tokens=16, cost=0.0000088),
        ),
    )
    response: Final = CustomStreamWrapper(
        completion_stream=(
            iter(chunks)
            if iteration == "async_over_sync_stream"
            else ModelResponseListIterator(model_responses=list(chunks))
        ),
        model=model,
        custom_llm_provider="openrouter",
        logging_obj=logging_obj,
        stream_options=stream_options,
    )

    collected_chunks: Final = list(response) if iteration == "sync" else [chunk async for chunk in response]

    finish_index: Final = next(
        i for i, chunk in enumerate(collected_chunks) if chunk.choices and chunk.choices[0].finish_reason == "stop"
    )
    post_finish_chunks: Final = collected_chunks[finish_index + 1 :]
    assert all(getattr(chunk, "usage", None) is not None for chunk in post_finish_chunks), post_finish_chunks
    assert [chunk.usage.cost for chunk in post_finish_chunks] == (
        [0.0000088] if stream_options and stream_options.get("include_usage") else []
    )
    rebuilt_usage: Final = litellm.stream_chunk_builder(chunks=collected_chunks).usage
    assert (rebuilt_usage.prompt_tokens, rebuilt_usage.completion_tokens, rebuilt_usage.cost) == (14, 2, 0.0000088)


@pytest.mark.parametrize(
    ("trailer_choice", "read_payload"),
    [
        (
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="", role="assistant"),
                logprobs=ChoiceLogprobs(content=[ChatCompletionTokenLogprob(token="!", logprob=-0.5, top_logprobs=[])]),
            ),
            lambda choice: choice.logprobs,
        ),
        (
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    content="",
                    role="assistant",
                    images=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}, "index": 0}],
                ),
            ),
            lambda choice: getattr(choice.delta, "images", None),
        ),
        (
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    content="",
                    role="assistant",
                    thinking_blocks=[{"type": "thinking", "thinking": "done", "signature": "sig"}],
                ),
            ),
            lambda choice: getattr(choice.delta, "thinking_blocks", None),
        ),
    ],
    ids=["logprobs", "images", "thinking_blocks"],
)
def test_openrouter_post_finish_usage_trailer_keeps_a_choice_with_a_payload(
    logging_obj: Logging,
    trailer_choice: StreamingChoices,
    read_payload: Callable[[StreamingChoices], object],
):
    model: Final = "openrouter/openai/gpt-4.1-mini"
    expected_payload: Final = read_payload(trailer_choice)
    chunks: Final = (
        ModelResponseStream(
            id="chatcmpl-or",
            model=model,
            choices=[StreamingChoices(index=0, delta=Delta(content="OK", role="assistant"))],
        ),
        ModelResponseStream(
            id="chatcmpl-or",
            model=model,
            choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content="", role="assistant"))],
        ),
        ModelResponseStream(
            id="chatcmpl-or",
            model=model,
            choices=[trailer_choice],
            usage=Usage(completion_tokens=2, prompt_tokens=14, total_tokens=16, cost=0.0000088),
        ),
    )
    response: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=list(chunks)),
        model=model,
        custom_llm_provider="openrouter",
        logging_obj=logging_obj,
        stream_options=ChatCompletionStreamOptionsParam(include_usage=True),
    )

    streamed_choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in response))

    assert [read_payload(choice) for choice in streamed_choices if read_payload(choice)] == [expected_payload]


_OPENROUTER_REASONING_TEXT: Final = MappingProxyType(
    {"type": "reasoning.text", "text": "17 times 23", "format": "anthropic-claude-v1", "index": 0}
)
_OPENROUTER_REASONING_SIGNATURE: Final = MappingProxyType(
    {"type": "reasoning.text", "signature": "sig-abc", "format": "anthropic-claude-v1", "index": 0}
)
_OPENROUTER_REASONING_ENCRYPTED: Final = MappingProxyType(
    {"type": "reasoning.encrypted", "data": "blob-xyz", "id": "tool_1", "format": "google-gemini-v1", "index": 0}
)


def _openrouter_sse_line(delta: Mapping[str, object], finish_reason: str | None = None) -> str:
    chunk: Final = {
        "id": "gen-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "anthropic/claude-haiku-4.5",
        "choices": [{"index": 0, "delta": dict(delta), "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk)}"


_OPENROUTER_REASONING_STREAM: Final = (
    _openrouter_sse_line(
        {
            "content": "",
            "role": "assistant",
            "reasoning": _OPENROUTER_REASONING_TEXT["text"],
            "reasoning_details": [dict(_OPENROUTER_REASONING_TEXT)],
        }
    ),
    _openrouter_sse_line(
        {"content": "", "role": "assistant", "reasoning_details": [dict(_OPENROUTER_REASONING_SIGNATURE)]}
    ),
    _openrouter_sse_line({"content": "", "reasoning": None, "reasoning_details": [dict(_OPENROUTER_REASONING_ENCRYPTED)]}),
    _openrouter_sse_line({"content": "391", "role": "assistant"}),
    _openrouter_sse_line({"content": "", "role": "assistant"}, finish_reason="stop"),
    "data: [DONE]",
)


async def _async_lines(lines: Sequence[str]) -> AsyncIterator[str]:
    for line in lines:
        yield line


@pytest.mark.asyncio
@pytest.mark.parametrize("iteration", ["sync", "async"])
async def test_openrouter_stream_keeps_chunks_that_carry_only_reasoning_details(
    logging_obj: Logging, iteration: Literal["sync", "async"]
):
    response: Final = CustomStreamWrapper(
        completion_stream=OpenRouterChatCompletionStreamingHandler(
            streaming_response=(
                iter(_OPENROUTER_REASONING_STREAM) if iteration == "sync" else _async_lines(_OPENROUTER_REASONING_STREAM)
            ),
            sync_stream=iteration == "sync",
        ),
        model="anthropic/claude-haiku-4.5",
        custom_llm_provider="openrouter",
        logging_obj=logging_obj,
    )

    streamed_chunks: Final = list(response) if iteration == "sync" else [chunk async for chunk in response]

    streamed_reasoning_details: Final = tuple(
        chain.from_iterable(
            getattr(chunk.choices[0].delta, "reasoning_details", None) or () for chunk in streamed_chunks
        )
    )
    assert streamed_reasoning_details == (
        dict(_OPENROUTER_REASONING_TEXT),
        dict(_OPENROUTER_REASONING_SIGNATURE),
        dict(_OPENROUTER_REASONING_ENCRYPTED),
    )
    assert "".join(chunk.choices[0].delta.content or "" for chunk in streamed_chunks) == "391"


@pytest.mark.asyncio
async def test_openrouter_streaming_usage_only_chunk_without_stream_options():
    """
    Regression: OpenRouter's post-finish chunk has `choices: []`. When the caller did not
    pass stream_options.include_usage it was dropped before cost tracking, so the
    provider-reported cost never reached the assembled response.
    """
    import time

    from litellm.integrations.custom_logger import CustomLogger
    from litellm.utils import ModelResponseListIterator

    chunk1 = ModelResponseStream(
        id="chatcmpl-or",
        created=1742056047,
        model="openrouter/claude",
        choices=[
            StreamingChoices(
                finish_reason=None, index=0, delta=Delta(content="Hi", role="assistant")
            )
        ],
        usage=None,
    )
    chunk2 = ModelResponseStream(
        id="chatcmpl-or",
        created=1742056048,
        model="openrouter/claude",
        choices=[
            StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=""))
        ],
        usage=None,
    )
    usage_only_chunk = ModelResponseStream(
        id="chatcmpl-or",
        created=1742056049,
        model="openrouter/claude",
        choices=[],
        usage=Usage(
            completion_tokens=5, prompt_tokens=10, total_tokens=15, cost=0.00025
        ),
    )

    class MockCallback(CustomLogger):
        pass

    mock_callback = MockCallback()
    previous_success_callback = litellm.success_callback
    previous_async_success_callback = litellm._async_success_callback
    litellm.success_callback = [mock_callback]
    litellm._async_success_callback = [mock_callback]

    stream_logging_obj = Logging(
        model="openrouter/claude",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="12345",
        function_id="1245",
    )
    stream_logging_obj.update_environment_variables(
        model="openrouter/claude",
        optional_params={},
        litellm_params={},
        custom_llm_provider="openrouter",
    )

    response = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[chunk1, chunk2, usage_only_chunk]
        ),
        model="openrouter/claude",
        custom_llm_provider="openrouter",
        logging_obj=stream_logging_obj,
    )

    success_logged = asyncio.Event()
    try:
        with patch.object(
            mock_callback,
            "async_log_success_event",
            new_callable=AsyncMock,
            side_effect=lambda *args, **kwargs: success_logged.set(),
        ) as mock_success_event:
            collected_chunks = [chunk async for chunk in response]
            await asyncio.wait_for(success_logged.wait(), timeout=30)
    finally:
        litellm.success_callback = previous_success_callback
        litellm._async_success_callback = previous_async_success_callback

    assert all(getattr(chunk, "usage", None) is None for chunk in collected_chunks)

    mock_success_event.assert_called_once()
    logged_kwargs = mock_success_event.call_args.kwargs["kwargs"]
    assert logged_kwargs["response_cost"] == 0.00025
    assert logged_kwargs["standard_logging_object"]["response_cost"] == 0.00025


def test_openrouter_streaming_cost_propagates_to_hidden_params():
    """
    Verify that provider-reported cost from usage.cost flows into
    _hidden_params["additional_headers"]["llm_provider-x-litellm-response-cost"]
    on the complete streaming response, so litellm's cost calculator uses it.
    """
    import litellm

    chunk1 = ModelResponseStream(
        id="chatcmpl-or",
        created=1742056047,
        model="openrouter/claude",
        choices=[
            StreamingChoices(
                finish_reason=None, index=0, delta=Delta(content="Hi", role="assistant")
            )
        ],
        usage=None,
    )
    chunk2 = ModelResponseStream(
        id="chatcmpl-or",
        created=1742056048,
        model="openrouter/claude",
        choices=[
            StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=""))
        ],
        usage=None,
    )
    chunk3 = ModelResponseStream(
        id="chatcmpl-or",
        created=1742056049,
        model="openrouter/claude",
        choices=[
            StreamingChoices(finish_reason=None, index=0, delta=Delta(content=""))
        ],
        usage=Usage(
            completion_tokens=5, prompt_tokens=10, total_tokens=15, cost=0.00025
        ),
    )

    # Build the complete response as stream_chunk_builder does
    complete_response = litellm.stream_chunk_builder(
        chunks=[chunk1, chunk2, chunk3],
        messages=[{"role": "user", "content": "test"}],
    )

    assert complete_response is not None
    assert hasattr(complete_response.usage, "cost")
    assert complete_response.usage.cost == 0.00025

    # Use the real propagation method from CustomStreamWrapper
    CustomStreamWrapper._propagate_usage_cost_to_hidden_params(complete_response, "openrouter")

    assert "additional_headers" in complete_response._hidden_params
    assert (
        complete_response._hidden_params["additional_headers"][
            "llm_provider-x-litellm-response-cost"
        ]
        == 0.00025
    )

    # Verify the cost calculator would pick this up
    from litellm.cost.entry import get_response_cost_from_hidden_params

    provider_cost = get_response_cost_from_hidden_params(
        complete_response._hidden_params
    )
    assert provider_cost == 0.00025


def test_perplexity_streaming_dict_cost_bills_through_its_own_calculator():
    import litellm
    from litellm.cost.entry import get_response_cost_from_hidden_params
    from litellm.cost.entry import response_cost_calculator

    chunks = [
        ModelResponseStream(
            id="chatcmpl-pplx",
            created=1742056047,
            model="perplexity/sonar",
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(content="Hi", role="assistant"),
                )
            ],
            usage=None,
        ),
        ModelResponseStream(
            id="chatcmpl-pplx",
            created=1742056048,
            model="perplexity/sonar",
            choices=[
                StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=""))
            ],
            usage=None,
        ),
        ModelResponseStream(
            id="chatcmpl-pplx",
            created=1742056049,
            model="perplexity/sonar",
            choices=[
                StreamingChoices(finish_reason=None, index=0, delta=Delta(content=""))
            ],
            usage=Usage(
                completion_tokens=18,
                prompt_tokens=12,
                total_tokens=30,
                cost={
                    "input_tokens_cost": 0.000012,
                    "output_tokens_cost": 0.000018,
                    "request_cost": 0.005,
                    "total_cost": 0.00503,
                },
            ),
        ),
    ]

    complete_response = litellm.stream_chunk_builder(
        chunks=chunks, messages=[{"role": "user", "content": "test"}]
    )

    assert complete_response is not None

    CustomStreamWrapper._propagate_usage_cost_to_hidden_params(complete_response, "perplexity")

    assert get_response_cost_from_hidden_params(complete_response._hidden_params) is None
    assert response_cost_calculator(
        response_object=complete_response,
        model="perplexity/sonar",
        custom_llm_provider="perplexity",
        call_type="completion",
        optional_params={},
    ) == pytest.approx(0.00503)


def test_openai_compatible_streaming_reported_cost_is_billed_instead_of_the_cost_map():
    import litellm
    from litellm.cost.entry import get_response_cost_from_hidden_params
    from litellm.cost.entry import response_cost_calculator

    model = "openai/streams-cost-in-nanodollars"
    litellm.register_model(
        {
            model: {
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "litellm_provider": "openai",
                "mode": "chat",
            }
        }
    )
    complete_response = ModelResponse(
        id="chatcmpl-openai-compatible",
        model=model,
        choices=[],
        usage=Usage(completion_tokens=5, prompt_tokens=10, total_tokens=15, cost=0.037),
    )

    CustomStreamWrapper._propagate_usage_cost_to_hidden_params(complete_response, "openai")

    assert get_response_cost_from_hidden_params(complete_response._hidden_params) is None
    assert response_cost_calculator(
        response_object=complete_response,
        model=model,
        custom_llm_provider="openai",
        call_type="completion",
        optional_params={},
    ) == pytest.approx(0.037)


def test_xai_streaming_reported_cost_still_takes_the_margin(monkeypatch):
    import litellm
    from litellm.cost.entry import get_response_cost_from_hidden_params
    from litellm.cost.entry import response_cost_calculator

    complete_response = ModelResponse(
        id="chatcmpl-xai",
        model="grok-4-latest",
        choices=[],
        usage=Usage(completion_tokens=353, prompt_tokens=198, total_tokens=551, cost=0.0009956),
    )

    CustomStreamWrapper._propagate_usage_cost_to_hidden_params(complete_response, "xai")

    assert get_response_cost_from_hidden_params(complete_response._hidden_params) is None
    monkeypatch.setattr(litellm, "cost_margin_config", {"xai": 0.5})
    assert response_cost_calculator(
        response_object=complete_response,
        model="xai/grok-4-latest",
        custom_llm_provider="xai",
        call_type="completion",
        optional_params={},
    ) == pytest.approx(0.0009956 * 1.5)


def test_provider_reported_cost_ignores_unusable_shapes():
    assert CustomStreamWrapper._resolve_provider_reported_cost(None) is None
    assert CustomStreamWrapper._resolve_provider_reported_cost({}) is None
    assert CustomStreamWrapper._resolve_provider_reported_cost({"total_cost": None}) is None
    assert CustomStreamWrapper._resolve_provider_reported_cost(0.5) == 0.5


def test_handle_special_delta_attributes(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Test the _handle_special_delta_attributes helper method"""

    # Create a model response
    model_response = ModelResponseStream(
        id="test",
        created=1742056047,
        model=None,
        choices=[
            StreamingChoices(finish_reason=None, index=0, delta=Delta(content="test"))
        ],
    )

    # Test with delta that has audio attribute
    class MockDelta:
        def __init__(self):
            self.audio = {"transcript": "Hello world"}

    audio_delta = MockDelta()
    initialized_custom_stream_wrapper._handle_special_delta_attributes(
        audio_delta, model_response
    )

    # Should copy the audio attribute
    assert hasattr(model_response.choices[0].delta, "audio")
    assert model_response.choices[0].delta.audio == {"transcript": "Hello world"}

    # Test with delta that has image attribute
    class MockDeltaImage:
        def __init__(self):
            self.images = [{"url": "test.jpg"}]

    image_delta = MockDeltaImage()
    model_response2 = ModelResponseStream(
        id="test",
        created=1742056047,
        model=None,
        choices=[
            StreamingChoices(finish_reason=None, index=0, delta=Delta(content="test"))
        ],
    )

    initialized_custom_stream_wrapper._handle_special_delta_attributes(
        image_delta, model_response2
    )

    # Should copy the image attribute
    print(f"delta: {model_response2.choices[0].delta}")
    assert hasattr(model_response2.choices[0].delta, "images")
    print(f"images: {model_response2.choices[0].delta.images}")
    assert model_response2.choices[0].delta.images[0] == {"url": "test.jpg"}


def test_has_special_delta_attribute(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Test the _has_special_delta_attribute helper method"""

    # Test with None delta
    assert not initialized_custom_stream_wrapper._has_special_delta_attribute(
        None, "audio"
    )

    # Test with delta that has the attribute
    class MockDelta:
        def __init__(self):
            self.audio = {"transcript": "test"}

    delta_with_audio = MockDelta()
    assert initialized_custom_stream_wrapper._has_special_delta_attribute(
        delta_with_audio, "audio"
    )

    # Test with delta that doesn't have the attribute
    class MockDeltaNoAudio:
        def __init__(self):
            self.content = "test"

    delta_without_audio = MockDeltaNoAudio()
    assert not initialized_custom_stream_wrapper._has_special_delta_attribute(
        delta_without_audio, "audio"
    )

    # Test with delta that has the attribute but it's None
    class MockDeltaNone:
        def __init__(self):
            self.audio = None

    delta_with_none = MockDeltaNone()
    assert not initialized_custom_stream_wrapper._has_special_delta_attribute(
        delta_with_none, "audio"
    )


def test_is_chunk_non_empty_with_empty_tool_calls(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    Test that is_chunk_non_empty returns False when tool_calls is an empty list.

    Regression test for https://github.com/BerriAI/litellm/issues/17425
    Empty tool_calls in delta should not be considered non-empty chunks.
    """
    chunk = {
        "id": "test-chunk-id",
        "object": "chat.completion.chunk",
        "created": 1741037890,
        "model": "claude-sonnet-4-20250514",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "content": None,
                    "tool_calls": [],  # Empty tool_calls list
                },
                "logprobs": None,
                "finish_reason": None,
            }
        ],
    }
    # Empty tool_calls should return False
    assert (
        initialized_custom_stream_wrapper.is_chunk_non_empty(
            completion_obj={},  # completion_obj has no tool_calls
            model_response=ModelResponseStream(**chunk),
            response_obj={},
        )
        is False
    )


def test_is_chunk_non_empty_with_valid_tool_calls(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    Test that is_chunk_non_empty returns True when tool_calls has valid entries.

    Companion test for https://github.com/BerriAI/litellm/issues/17425
    Non-empty tool_calls in delta should be considered non-empty chunks.
    """
    chunk = {
        "id": "test-chunk-id",
        "object": "chat.completion.chunk",
        "created": 1741037890,
        "model": "claude-sonnet-4-20250514",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_123",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location": "NYC"}',
                            },
                        }
                    ],
                },
                "logprobs": None,
                "finish_reason": None,
            }
        ],
    }
    # Non-empty tool_calls should return True
    assert (
        initialized_custom_stream_wrapper.is_chunk_non_empty(
            completion_obj={},
            model_response=ModelResponseStream(**chunk),
            response_obj={},
        )
        is True
    )


@pytest.mark.parametrize(
    ("tool_calls", "non_empty"),
    [([{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}], True), ([], False)],
)
def test_is_chunk_non_empty_reads_tool_calls_from_the_completion_obj(
    initialized_custom_stream_wrapper: CustomStreamWrapper, tool_calls: list[dict[str, object]], non_empty: bool
):
    assert (
        initialized_custom_stream_wrapper.is_chunk_non_empty(
            completion_obj={"tool_calls": tool_calls},
            model_response=ModelResponseStream(),
            response_obj={},
        )
        is non_empty
    )


def test_is_chunk_non_empty_rejects_completion_obj_tool_calls_without_a_length(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    with pytest.raises(TypeError, match="object of type 'generator' has no len"):
        initialized_custom_stream_wrapper.is_chunk_non_empty(
            completion_obj={"tool_calls": (tool_call for tool_call in ())},
            model_response=ModelResponseStream(),
            response_obj={},
        )


def _make_chunk(content: Optional[str]) -> ModelResponseStream:
    return ModelResponseStream(
        id="test",
        created=1741037890,
        model="test-model",
        choices=[StreamingChoices(index=0, delta=Delta(content=content))],
    )


def _build_chunks(pattern: list[str], N: int) -> list[ModelResponseStream]:
    """
    Build a list of chunks based on a pattern specification.
    """
    chunks = []
    for i, p in enumerate(pattern):
        if p == "same":
            chunks.append(_make_chunk("same_chunk"))
        elif p == "diff":
            chunks.append(_make_chunk(f"chunk_{i}"))
        else:
            chunks.append(_make_chunk(p))
    return chunks


_REPETITION_TEST_CASES = [
    # Basic cases
    pytest.param(
        ["same"] * litellm.REPEATED_STREAMING_CHUNK_LIMIT,
        True,
        id="all_identical_raises",
    ),
    pytest.param(
        ["same"] * (litellm.REPEATED_STREAMING_CHUNK_LIMIT - 1),
        False,
        id="below_threshold_no_raise",
    ),
    pytest.param(
        [None] * litellm.REPEATED_STREAMING_CHUNK_LIMIT,
        False,
        id="none_content_no_raise",
    ),
    pytest.param(
        [""] * litellm.REPEATED_STREAMING_CHUNK_LIMIT,
        False,
        id="empty_content_no_raise",
    ),
    # Short content (len <= 2) should not raise
    pytest.param(
        ["##"] * litellm.REPEATED_STREAMING_CHUNK_LIMIT,
        False,
        id="short_content_2chars_no_raise",
    ),
    pytest.param(
        ["{"] * litellm.REPEATED_STREAMING_CHUNK_LIMIT,
        False,
        id="short_content_1char_no_raise",
    ),
    pytest.param(
        ["ab"] * litellm.REPEATED_STREAMING_CHUNK_LIMIT,
        False,
        id="short_content_2chars_ab_no_raise",
    ),
    # All different chunks
    pytest.param(
        ["diff"] * litellm.REPEATED_STREAMING_CHUNK_LIMIT,
        False,
        id="all_different_no_raise",
    ),
    # One chunk different at various positions
    pytest.param(
        ["different_first"] + ["same"] * (litellm.REPEATED_STREAMING_CHUNK_LIMIT - 1),
        False,
        id="first_chunk_different_no_raise",
    ),
    pytest.param(
        ["same"] * (litellm.REPEATED_STREAMING_CHUNK_LIMIT - 1) + ["different_last"],
        False,
        id="last_chunk_different_no_raise",
    ),
    pytest.param(
        ["same"] * (litellm.REPEATED_STREAMING_CHUNK_LIMIT // 2 + 1)
        + ["different_mid"]
        + ["same"]
        * (
            litellm.REPEATED_STREAMING_CHUNK_LIMIT
            - litellm.REPEATED_STREAMING_CHUNK_LIMIT // 2
            + 1
        ),
        False,
        id="middle_chunk_different_no_raise",
    ),
    pytest.param(
        ["same"] * (litellm.REPEATED_STREAMING_CHUNK_LIMIT - 2) + ["diff", "diff"],
        False,
        id="last_two_different_no_raise",
    ),
    pytest.param(
        ["diff"] * litellm.REPEATED_STREAMING_CHUNK_LIMIT
        + ["same"] * litellm.REPEATED_STREAMING_CHUNK_LIMIT
        + ["diff"],
        True,
        id="in_between_same_and_diff_raise",
    ),
]


@pytest.mark.parametrize("chunks_pattern,should_raise", _REPETITION_TEST_CASES)
def test_raise_on_model_repetition(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
    chunks_pattern: list,
    should_raise: bool,
):
    wrapper = initialized_custom_stream_wrapper
    chunks = _build_chunks(chunks_pattern, len(chunks_pattern))

    if should_raise:
        def _feed():
            for chunk in chunks:
                wrapper.chunks.append(chunk)
                wrapper.raise_on_model_repetition()

        with pytest.raises(litellm.InternalServerError) as exc_info:
            _feed()
        assert "repeating the same chunk" in str(exc_info.value)
    else:
        for chunk in chunks:
            wrapper.chunks.append(chunk)
            wrapper.raise_on_model_repetition()


@pytest.mark.parametrize(
    "empty_chunk_index",
    [-1, -2],
    ids=["last_chunk_empty", "second_to_last_chunk_empty"],
)
def test_raise_on_model_repetition_tolerates_empty_choices(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
    empty_chunk_index: int,
):
    """
    Regression test for https://github.com/BerriAI/litellm/issues/28884

    Vertex Gemini Flash / Flash Lite with web search streaming emits
    metadata-only and usage-only chunks that carry no choices. These are
    appended to self.chunks, and raise_on_model_repetition() previously
    accessed choices[0] unconditionally, raising IndexError mid-stream
    (surfaced to users as MidStreamFallbackError -> APIConnectionError).
    """
    wrapper = initialized_custom_stream_wrapper

    chunks = [
        _make_chunk("hello world"),
        ModelResponseStream(
            id="usage-only",
            created=1741037890,
            model="vertex_ai/gemini-3.1-flash-lite",
            choices=[],
            usage=Usage(prompt_tokens=10, completion_tokens=0, total_tokens=10),
        ),
    ]
    if empty_chunk_index == -2:
        chunks.append(_make_chunk("hello world again"))

    for chunk in chunks:
        wrapper.chunks.append(chunk)
        wrapper.raise_on_model_repetition()


_STUCK_CHUNK: Final = "the model is stuck on this"
_STUCK_PROVIDER_CHUNK_CAP: Final = 10 * litellm.REPEATED_STREAMING_CHUNK_LIMIT


class _StuckProvider:
    def __init__(self) -> None:
        self.closed_early = threading.Event()
        self.chunks_sent = 0

    def _next_chunk(self) -> ModelResponseStream:
        self.chunks_sent += 1
        return _make_chunk(_STUCK_CHUNK)

    def sync_stream(self) -> Iterator[ModelResponseStream]:
        try:
            yield from (self._next_chunk() for _ in range(_STUCK_PROVIDER_CHUNK_CAP))
        except GeneratorExit:
            self.closed_early.set()
            raise

    async def async_stream(self) -> AsyncIterator[ModelResponseStream]:
        try:
            for _ in range(_STUCK_PROVIDER_CHUNK_CAP):
                yield self._next_chunk()
        except GeneratorExit:
            self.closed_early.set()
            raise


class _StuckStreamFailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: Final = queue.SimpleQueue[str]()

    def log_failure_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        self.failures.put(str(cast(Mapping[str, object], kwargs)["exception"]))

    async def async_log_failure_event(
        self, kwargs: object, response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failures.put(str(cast(Mapping[str, object], kwargs)["exception"]))


def _stuck_stream_wrapper(
    provider_stream: Iterator[ModelResponseStream] | AsyncIterator[ModelResponseStream],
    call_type: Literal["completion", "acompletion"],
    recorder: _StuckStreamFailureRecorder,
) -> CustomStreamWrapper:
    logging_obj: Final = Logging(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type=call_type,
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id=f"stuck-stream-{call_type}",
        function_id=f"stuck-stream-{call_type}",
        dynamic_failure_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="test-model",
        optional_params={},
        litellm_params=get_litellm_params(custom_llm_provider="openai", acompletion=call_type == "acompletion"),
    )
    return CustomStreamWrapper(
        completion_stream=provider_stream,
        model="test-model",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )


@pytest.mark.asyncio
async def test_async_stream_stuck_on_one_chunk_closes_the_provider_stream_and_logs_one_failure():
    """https://github.com/BerriAI/litellm/issues/19428 and https://github.com/BerriAI/litellm/issues/13786"""
    provider: Final = _StuckProvider()
    recorder: Final = _StuckStreamFailureRecorder()
    wrapper: Final = _stuck_stream_wrapper(provider.async_stream(), "acompletion", recorder)

    with pytest.raises(Exception, match="repeating the same chunk"):
        async for _ in wrapper:
            pass
    assert provider.closed_early.is_set()
    assert provider.chunks_sent <= litellm.REPEATED_STREAMING_CHUNK_LIMIT + 1
    chunks_sent_at_failure: Final = provider.chunks_sent

    with pytest.raises(StopAsyncIteration):
        await wrapper.__anext__()
    await wrapper.wait_for_failure_logging(timeout=5)

    assert provider.chunks_sent == chunks_sent_at_failure
    assert "repeating the same chunk" in recorder.failures.get_nowait()
    assert recorder.failures.empty()


def test_sync_stream_stuck_on_one_chunk_closes_the_provider_stream_and_logs_one_failure():
    """Sync counterpart of the async test above"""
    provider: Final = _StuckProvider()
    recorder: Final = _StuckStreamFailureRecorder()
    wrapper: Final = _stuck_stream_wrapper(provider.sync_stream(), "completion", recorder)

    with pytest.raises(Exception, match="repeating the same chunk"):
        for _ in wrapper:
            pass
    assert provider.closed_early.is_set()
    assert provider.chunks_sent <= litellm.REPEATED_STREAMING_CHUNK_LIMIT + 1
    chunks_sent_at_failure: Final = provider.chunks_sent
    assert "repeating the same chunk" in recorder.failures.get(timeout=5)

    with pytest.raises(StopIteration):
        next(wrapper)

    assert provider.chunks_sent == chunks_sent_at_failure
    with pytest.raises(queue.Empty):
        recorder.failures.get(timeout=0.5)


def test_usage_chunk_after_finish_reason_updates_hidden_params(logging_obj):
    """
    Test that provider-reported usage from a post-finish_reason chunk
    is surfaced in _hidden_params even when stream_options is NOT set.

    Reproduces issue #20760: OpenRouter sends a final chunk with usage data
    after the finish_reason chunk.  The hidden_params["usage"] on the last
    user-visible chunk was being calculated before this usage chunk arrived,
    resulting in zeros.  The fix recalculates it in the StopIteration handler
    after stream_chunk_builder processes all chunks.
    """
    # Simulate OpenRouter's actual streaming pattern:
    # 1) content chunk
    # 2) finish_reason chunk  (content="")
    # 3) usage chunk  (content="", finish_reason=None, usage={...})
    chunks = [
        ModelResponseStream(
            id="gen-abc",
            object="chat.completion.chunk",
            created=1000000,
            model="openrouter/openai/gpt-4o-mini",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(role="assistant", content="Hello"),
                    finish_reason=None,
                )
            ],
        ),
        ModelResponseStream(
            id="gen-abc",
            object="chat.completion.chunk",
            created=1000000,
            model="openrouter/openai/gpt-4o-mini",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content=""),
                    finish_reason="stop",
                )
            ],
        ),
        ModelResponseStream(
            id="gen-abc",
            object="chat.completion.chunk",
            created=1000000,
            model="openrouter/openai/gpt-4o-mini",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(role="assistant", content=""),
                    finish_reason=None,
                )
            ],
            usage=Usage(
                prompt_tokens=20,
                completion_tokens=135,
                total_tokens=155,
            ),
        ),
    ]

    # Create a CustomStreamWrapper with NO stream_options
    wrapper = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=chunks),
        model="openrouter/openai/gpt-4o-mini",
        logging_obj=logging_obj,
        custom_llm_provider="openrouter",
        stream_options=None,
    )

    # Consume the stream
    collected = []
    for chunk in wrapper:
        collected.append(chunk)

    # The last user-visible chunk's _hidden_params["usage"] should
    # contain the provider-reported values, not zeros.
    last_chunk = collected[-1]
    hidden_usage = last_chunk._hidden_params.get("usage")
    assert hidden_usage is not None, "Expected usage in _hidden_params"
    assert (
        hidden_usage.prompt_tokens == 20
    ), f"Expected prompt_tokens=20 from provider, got {hidden_usage.prompt_tokens}"
    assert (
        hidden_usage.completion_tokens == 135
    ), f"Expected completion_tokens=135 from provider, got {hidden_usage.completion_tokens}"


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_stream_without_provider_usage_falls_back_to_the_token_estimate(sync_mode: bool) -> None:
    model: Final = "gpt-4o"
    messages: Final = [{"role": "user", "content": "Write a long sentence about a fox. " * 30}]
    text: Final = "The quick brown fox jumps over the lazy dog. " * 20
    content_chunk: Final = ModelResponseStream(
        id="chatcmpl-no-usage",
        created=1741037890,
        model=model,
        choices=[StreamingChoices(index=0, delta=Delta(role="assistant", content=text))],
    )
    finish_chunk: Final = ModelResponseStream(
        id="chatcmpl-no-usage",
        created=1741037890,
        model=model,
        choices=[StreamingChoices(index=0, delta=Delta(content=""), finish_reason="stop")],
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=[content_chunk, finish_chunk]),
        model=model,
        custom_llm_provider="openai",
        logging_obj=Logging(
            model=model,
            messages=messages,
            stream=True,
            call_type="completion",
            start_time=datetime.datetime(2025, 3, 3, 21, 38, 10),
            litellm_call_id="no-usage-call",
            function_id="no-usage-fn",
        ),
        stream_options=None,
    )

    yielded: Final = (
        [(chunk, chunk._hidden_params.get("usage")) for chunk in wrapper]
        if sync_mode
        else [(chunk, chunk._hidden_params.get("usage")) async for chunk in wrapper]
    )
    collected: Final = [chunk for chunk, _ in yielded]

    expected: Final = (
        litellm.token_counter(model=model, messages=messages),
        litellm.token_counter(model=model, text=text, count_response_tokens=True),
    )
    assembled: Final = litellm.stream_chunk_builder(chunks=collected, messages=messages)
    assert assembled is not None
    assert (assembled.usage.prompt_tokens, assembled.usage.completion_tokens) == expected
    last_chunk, usage_when_yielded = yielded[-1]
    assert usage_when_yielded is not None
    usage_after_drain: Final = last_chunk._hidden_params["usage"]
    assert (usage_after_drain.prompt_tokens, usage_after_drain.completion_tokens) == expected

    rates: Final = litellm.model_cost[model]
    spend: Final = expected[0] * rates["input_cost_per_token"] + expected[1] * rates["output_cost_per_token"]
    assert litellm.completion_cost(completion_response=assembled) == pytest.approx(spend)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_stream_cut_before_a_finish_chunk_bills_the_token_estimate_on_its_failure(sync_mode: bool) -> None:
    model: Final = "gpt-4o"
    messages: Final = [{"role": "user", "content": "Write a long sentence about a fox. " * 30}]
    text: Final = "The quick brown fox jumps over the lazy dog. " * 20
    logging_obj: Final = Logging(
        model=model,
        messages=messages,
        stream=True,
        call_type="completion",
        start_time=datetime.datetime(2025, 3, 3, 21, 38, 10),
        litellm_call_id="cut-no-usage-call",
        function_id="cut-no-usage-fn",
    )
    logging_obj.update_environment_variables(
        model=model, user=None, optional_params={}, litellm_params={"litellm_call_id": "cut-no-usage-call"}
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[
                ModelResponseStream(
                    id="chatcmpl-cut-no-usage",
                    created=1741037890,
                    model=model,
                    choices=[StreamingChoices(index=0, delta=Delta(role="assistant", content=text))],
                )
            ]
        ),
        model=model,
        custom_llm_provider="openai",
        logging_obj=logging_obj,
        stream_options=None,
    )

    with pytest.raises(MidStreamFallbackError):
        await _collect(wrapper, sync_mode)

    expected: Final = (
        litellm.token_counter(model=model, messages=messages),
        litellm.token_counter(model=model, text=text, count_response_tokens=True),
    )
    usage: Final = logging_obj.model_call_details["combined_usage_object"]
    assert (usage.prompt_tokens, usage.completion_tokens) == expected
    rates: Final = litellm.model_cost[model]
    spend: Final = expected[0] * rates["input_cost_per_token"] + expected[1] * rates["output_cost_per_token"]
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(spend)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_stream_aborted_after_content_bills_the_partial_output_on_its_failure(sync_mode: bool) -> None:
    model: Final = "gpt-4o"
    messages: Final = [{"role": "user", "content": "Write a long sentence about a fox. " * 30}]
    text: Final = "The quick brown fox jumps over the lazy dog. " * 20
    logging_obj: Final = Logging(
        model=model,
        messages=messages,
        stream=True,
        call_type="completion",
        start_time=datetime.datetime(2025, 3, 3, 21, 38, 10),
        litellm_call_id="aborted-call",
        function_id="aborted-fn",
    )
    logging_obj.update_environment_variables(
        model=model, user=None, optional_params={}, litellm_params={"litellm_call_id": "aborted-call"}
    )
    sse_events: Final = (
        {
            "id": "chatcmpl-aborted",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        for delta, finish_reason in (({"role": "assistant", "content": text}, None), ({}, "abort"))
    )
    raw_response: Final = httpx.Response(
        200,
        content="".join(f"data: {json.dumps(event)}\n\n" for event in sse_events),
        headers={"content-type": "text/event-stream"},
        request=httpx.Request("POST", "https://provider.example/v1/chat/completions"),
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=OpenAIChatCompletionStreamingHandler(
            streaming_response=raw_response.iter_lines() if sync_mode else raw_response.aiter_lines(),
            sync_stream=sync_mode,
        ),
        model=model,
        custom_llm_provider="openai",
        logging_obj=logging_obj,
    )

    with pytest.raises(MidStreamFallbackError, match="abort"):
        await _collect(wrapper, sync_mode)

    expected: Final = (
        litellm.token_counter(model=model, messages=messages),
        litellm.token_counter(model=model, text=text, count_response_tokens=True),
    )
    usage: Final = logging_obj.model_call_details["combined_usage_object"]
    assert (usage.prompt_tokens, usage.completion_tokens) == expected
    rates: Final = litellm.model_cost[model]
    spend: Final = expected[0] * rates["input_cost_per_token"] + expected[1] * rates["output_cost_per_token"]
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(spend)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_stream_with_usage_after_the_finish_chunk_bills_only_the_reported_usage(sync_mode: bool) -> None:
    model: Final = "gpt-4o"
    messages: Final = [{"role": "user", "content": "Write a long sentence about a fox. " * 30}]
    text: Final = "The quick brown fox jumps over the lazy dog. " * 20
    reported: Final = (6, 20)
    chunks: Final = [
        ModelResponseStream(id="cmpl-late-usage", created=1741037890, model=model, choices=choices, usage=usage)
        for choices, usage in (
            ([StreamingChoices(index=0, delta=Delta(role="assistant", content=text))], None),
            ([StreamingChoices(index=0, delta=Delta(content=""), finish_reason="length")], None),
            ([], Usage(prompt_tokens=reported[0], completion_tokens=reported[1], total_tokens=sum(reported))),
        )
    ]
    wrapper: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=chunks),
        model=model,
        custom_llm_provider="openai",
        logging_obj=Logging(
            model=model,
            messages=messages,
            stream=True,
            call_type="completion",
            start_time=datetime.datetime(2025, 3, 3, 21, 38, 10),
            litellm_call_id="late-usage-call",
            function_id="late-usage-fn",
        ),
        stream_options=None,
    )

    collected: Final = [chunk for chunk in wrapper] if sync_mode else [chunk async for chunk in wrapper]

    usage_after_drain: Final = collected[-1]._hidden_params["usage"]
    assert (usage_after_drain.prompt_tokens, usage_after_drain.completion_tokens) == reported
    assembled: Final = litellm.stream_chunk_builder(chunks=collected, messages=messages)
    assert assembled is not None
    rates: Final = litellm.model_cost[model]
    spend: Final = reported[0] * rates["input_cost_per_token"] + reported[1] * rates["output_cost_per_token"]
    assert litellm.completion_cost(completion_response=assembled) == pytest.approx(spend)


class _LoggedResponseRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.responses: list[object] = []
        self.logged: Final = threading.Event()

    def log_success_event(self, kwargs: object, response_obj: object, start_time: object, end_time: object) -> None:
        self.responses.append(response_obj)
        self.logged.set()

    async def async_log_success_event(
        self, kwargs: object, response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.responses.append(response_obj)
        self.logged.set()


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_stream_without_provider_usage_logs_the_estimate_with_the_final_chunk_mcp_metadata(
    sync_mode: bool,
) -> None:
    model: Final = "gpt-4o"
    messages: Final = [{"role": "user", "content": "Write a long sentence about a fox. " * 30}]
    text: Final = "The quick brown fox jumps over the lazy dog. " * 20
    tool_calls: Final = [{"name": "lookup_fox", "arguments": "{}"}]
    recorder: Final = _LoggedResponseRecorder()
    logging_obj: Final = Logging(
        model=model,
        messages=messages,
        stream=True,
        call_type="completion" if sync_mode else "acompletion",
        start_time=datetime.datetime(2025, 3, 3, 21, 38, 10),
        litellm_call_id="mcp-no-usage-call",
        function_id="mcp-no-usage-fn",
        dynamic_success_callbacks=[recorder],
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model=model, user=None, optional_params={}, litellm_params={"litellm_call_id": "mcp-no-usage-call"}
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[
                ModelResponseStream(id="chatcmpl-mcp", created=1741037890, model=model, choices=choices)
                for choices in (
                    [StreamingChoices(index=0, delta=Delta(role="assistant", content=text))],
                    [StreamingChoices(index=0, delta=Delta(content=""), finish_reason="stop")],
                )
            ]
        ),
        model=model,
        custom_llm_provider="openai",
        logging_obj=logging_obj,
        stream_options=None,
    )
    _add_mcp_metadata_to_response(wrapper, openai_tools=None, tool_calls=tool_calls)

    _ = [chunk for chunk in wrapper] if sync_mode else [chunk async for chunk in wrapper]

    assert await asyncio.to_thread(recorder.logged.wait, 5)
    assert len(recorder.responses) == 1
    logged: Final = recorder.responses[0]
    assert isinstance(logged, ModelResponse)
    assert logged.choices[0].message.provider_specific_fields == {"mcp_tool_calls": tool_calls}
    assert (logged.usage.prompt_tokens, logged.usage.completion_tokens) == (
        litellm.token_counter(model=model, messages=messages),
        litellm.token_counter(model=model, text=text, count_response_tokens=True),
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("ends_with_finish_chunk", [True, False])
@pytest.mark.parametrize("reported_tokens", [(30, 12), (0, 0)])
@pytest.mark.asyncio
async def test_stream_with_provider_usage_hands_that_usage_to_the_last_chunk(
    logging_obj: Logging, sync_mode: bool, ends_with_finish_chunk: bool, reported_tokens: tuple[int, int]
) -> None:
    model: Final = "gpt-4o"
    reported: Final = Usage(
        prompt_tokens=reported_tokens[0],
        completion_tokens=reported_tokens[1],
        total_tokens=sum(reported_tokens),
    )
    content_chunk: Final = ModelResponseStream(
        id="chatcmpl-with-usage",
        created=1741037890,
        model=model,
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(role="assistant", content="Hello there"),
                finish_reason=None if ends_with_finish_chunk else "stop",
            )
        ],
        **({} if ends_with_finish_chunk else {"usage": reported}),
    )
    finish_chunk: Final = ModelResponseStream(
        id="chatcmpl-with-usage",
        created=1741037890,
        model=model,
        choices=[StreamingChoices(index=0, delta=Delta(content=""), finish_reason="stop")],
        usage=reported,
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[content_chunk, finish_chunk] if ends_with_finish_chunk else [content_chunk]
        ),
        model=model,
        custom_llm_provider="openai",
        logging_obj=logging_obj,
        stream_options=None,
    )

    yielded: Final = (
        [(chunk, chunk._hidden_params.get("usage")) for chunk in wrapper]
        if sync_mode
        else [(chunk, chunk._hidden_params.get("usage")) async for chunk in wrapper]
    )

    last_chunk, usage_when_yielded = yielded[-1]
    assert usage_when_yielded is not None
    assert (usage_when_yielded.prompt_tokens, usage_when_yielded.completion_tokens) == reported_tokens
    usage_after_drain: Final = last_chunk._hidden_params["usage"]
    assert (usage_after_drain.prompt_tokens, usage_after_drain.completion_tokens) == reported_tokens


@pytest.mark.asyncio
async def test_custom_stream_wrapper_aclose():
    """Test that aclose() delegates to the underlying completion_stream's aclose()"""
    mock_stream = AsyncMock()
    mock_stream.aclose = AsyncMock()

    wrapper = CustomStreamWrapper(
        completion_stream=mock_stream,
        model=None,
        logging_obj=MagicMock(),
        custom_llm_provider=None,
    )

    await wrapper.aclose()
    mock_stream.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_custom_stream_wrapper_aclose_no_underlying():
    """Test that aclose() is safe when completion_stream has no aclose method"""
    mock_stream = MagicMock(spec=[])  # No aclose attribute

    wrapper = CustomStreamWrapper(
        completion_stream=mock_stream,
        model=None,
        logging_obj=MagicMock(),
        custom_llm_provider=None,
    )

    # Should not raise
    await wrapper.aclose()


@pytest.mark.asyncio
async def test_custom_stream_wrapper_aclose_none_stream():
    """Test that aclose() is safe when completion_stream is None"""
    wrapper = CustomStreamWrapper(
        completion_stream=None,
        model=None,
        logging_obj=MagicMock(),
        custom_llm_provider=None,
    )

    # Should not raise
    await wrapper.aclose()


def test_content_not_dropped_when_finish_reason_already_set(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    Regression test for #22098: Vertex AI Claude streaming truncation.

    When content_block_delta and message_delta arrive in rapid succession,
    received_finish_reason can be set BEFORE the last content chunk is
    processed. The old code raised StopIteration unconditionally, dropping
    content. The fix checks for text/tool_use content before stopping.
    """
    initialized_custom_stream_wrapper.received_finish_reason = "stop"
    initialized_custom_stream_wrapper.custom_llm_provider = "anthropic"

    content_chunk = {
        "text": "world!",
        "tool_use": None,
        "is_finished": False,
        "finish_reason": "",
        "usage": None,
        "index": 0,
    }

    result = initialized_custom_stream_wrapper.chunk_creator(chunk=content_chunk)

    assert (
        result is not None
    ), "chunk_creator() returned None — content was dropped (issue #22098)"
    assert result.choices[0].delta.content == "world!"


def test_empty_chunk_still_stops_after_finish_reason_set(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    Companion test for #22098: an empty GenericStreamingChunk must still
    raise StopIteration when received_finish_reason is already set.
    """
    initialized_custom_stream_wrapper.received_finish_reason = "stop"
    initialized_custom_stream_wrapper.custom_llm_provider = "anthropic"

    empty_chunk = {
        "text": "",
        "tool_use": None,
        "is_finished": False,
        "finish_reason": "",
        "usage": None,
        "index": 0,
    }

    with pytest.raises(StopIteration):
        initialized_custom_stream_wrapper.chunk_creator(chunk=empty_chunk)


def test_tool_use_not_dropped_when_finish_reason_already_set(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    Regression test for #22098: tool_use-only chunks must not be dropped
    when received_finish_reason is already set.
    """
    initialized_custom_stream_wrapper.received_finish_reason = "stop"
    initialized_custom_stream_wrapper.custom_llm_provider = "anthropic"

    tool_chunk = {
        "text": "",
        "tool_use": {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{}"},
        },
        "is_finished": False,
        "finish_reason": "",
        "usage": None,
        "index": 0,
    }

    result = initialized_custom_stream_wrapper.chunk_creator(chunk=tool_chunk)

    assert (
        result is not None
    ), "chunk_creator() returned None — tool_use data was dropped"

    tool_calls = result.choices[0].delta.tool_calls
    assert (
        tool_calls is not None and len(tool_calls) > 0
    ), "tool_calls should contain at least one tool call"
    assert tool_calls[0].id == "call_1"
    assert tool_calls[0].function.name == "get_weather"


def test_usage_only_chunk_not_dropped_when_finish_reason_already_set(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    Regression test: usage-only chunks must not be dropped once finish_reason
    is already set. Dropping these chunks can lose terminal finish_reason in
    downstream Responses API streaming translation.
    """
    initialized_custom_stream_wrapper.received_finish_reason = "content_filter"
    initialized_custom_stream_wrapper.custom_llm_provider = "anthropic"

    usage_only_chunk = {
        "text": "",
        "tool_use": None,
        "is_finished": False,
        "finish_reason": "",
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        "index": 0,
    }

    result = initialized_custom_stream_wrapper.chunk_creator(chunk=usage_only_chunk)

    assert result is not None, "usage-only chunk should not be dropped"
    assert result.choices[0].finish_reason == "content_filter"
    assert result.usage is not None


@pytest.mark.parametrize("custom_llm_provider", [None, "my-custom-llm"])
def test_stream_keeps_text_finish_reason_and_usage_from_incomplete_generic_chunks(
    monkeypatch: pytest.MonkeyPatch,
    custom_llm_provider: str | None,
):
    monkeypatch.setattr(litellm, "_custom_providers", [] if custom_llm_provider is None else [custom_llm_provider])
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(
            [
                {"text": "Hel"},
                {"is_finished": False},
                {"text": "lo", "is_finished": False},
                {"is_finished": True, "finish_reason": "length"},
                {"usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}},
            ]
        ),
        model="custom-model",
        logging_obj=MagicMock(),
        custom_llm_provider=custom_llm_provider,
        stream_options={"include_usage": True},
    )

    assembled: Final = litellm.stream_chunk_builder(chunks=list(wrapper))

    assert assembled.choices[0].message.content == "Hello"
    assert assembled.choices[0].finish_reason == "length"
    assert (assembled.usage.prompt_tokens, assembled.usage.completion_tokens, assembled.usage.total_tokens) == (3, 2, 5)


def test_stream_keeps_text_and_finish_reason_from_incomplete_generic_chunks_sent_as_mappings(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(
            [
                MappingProxyType({"text": "Hel"}),
                MappingProxyType({"is_finished": False}),
                MappingProxyType({"text": "lo", "is_finished": True, "finish_reason": "length"}),
            ]
        ),
        model="custom-model",
        logging_obj=MagicMock(),
        custom_llm_provider="my-custom-llm",
    )

    assembled: Final = litellm.stream_chunk_builder(chunks=list(wrapper))

    assert assembled.choices[0].message.content == "Hello"
    assert assembled.choices[0].finish_reason == "length"


@pytest.mark.parametrize(
    ("chunk", "message"),
    [
        pytest.param(
            {"content": "hello"},
            "missing ['finish_reason', 'is_finished', 'text', 'usage'], unexpected ['content']",
            id="content-key",
        ),
        pytest.param(
            OrderedDict(content="hello"),
            "missing ['finish_reason', 'is_finished', 'text', 'usage'], unexpected ['content']",
            id="dict-subclass-content-key",
        ),
        pytest.param(
            MappingProxyType({"content": "hello"}),
            "missing ['finish_reason', 'is_finished', 'text', 'usage'], unexpected ['content']",
            id="mapping-content-key",
        ),
        pytest.param(
            {"content": "hello", 1: "x"},
            "missing ['finish_reason', 'is_finished', 'text', 'usage'], unexpected [1, 'content']",
            id="mixed-type-keys",
        ),
        pytest.param(
            {"choices": [{"delta": {"content": "hello"}}], "usage": None},
            "missing ['finish_reason', 'is_finished', 'text'], unexpected ['choices']",
            id="openai-shaped",
        ),
        pytest.param(
            {"is_finished": False, "content": "hello"},
            "missing ['finish_reason', 'text', 'usage'], unexpected ['content']",
            id="placeholder-flag-with-foreign-key",
        ),
        pytest.param("hello", "str is missing ['finish_reason', 'is_finished', 'text', 'usage']", id="plain-string"),
        pytest.param(42, "expected a dict, got int", id="not-subscriptable"),
        pytest.param(
            litellm.ModelResponse(),
            "ModelResponse is missing ['finish_reason', 'is_finished', 'text', 'usage']",
            id="litellm-response-object",
        ),
    ],
)
def test_custom_provider_stream_names_the_keys_of_a_chunk_that_is_not_generic(
    monkeypatch: pytest.MonkeyPatch, chunk: object, message: str
):
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter([chunk]),
        model="custom-model",
        logging_obj=MagicMock(),
        custom_llm_provider="my-custom-llm",
    )

    with pytest.raises(MidStreamFallbackError) as excinfo:
        list(wrapper)

    assert f"from my-custom-llm is not a GenericStreamingChunk: {message}" in str(excinfo.value)


class _UnprintableKey:
    def __str__(self) -> str:
        raise TypeError("this key has no string form")


@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param(
            [{"text": "hello", "is_finished": True, "finish_reason": "length", "usage": None, "id": "chunk-1"}],
            id="complete",
        ),
        pytest.param(
            [{"text": "hello", "is_finished": True, "finish_reason": "length", "usage": None, 1: "x", "id": "chunk-1"}],
            id="complete-with-mixed-type-keys",
        ),
        pytest.param(
            [{"text": "hello", "is_finished": True, "finish_reason": "length", "usage": None, _UnprintableKey(): "x"}],
            id="complete-with-unprintable-key",
        ),
        pytest.param(
            [
                {"text": "hel", "logprobs": None},
                {"text": "lo", "id": "chunk-2"},
                {"is_finished": True, "finish_reason": "length", "id": "chunk-3"},
            ],
            id="partial",
        ),
        pytest.param(
            [
                {"text": None, "is_finished": None, "finish_reason": None, "usage": None, "id": "chunk-0"},
                {"text": "hello", "is_finished": True, "finish_reason": "length", "usage": None, "id": "chunk-1"},
            ],
            id="complete-with-null-values",
        ),
        pytest.param(
            [
                {"id": "evt-0", "text": ""},
                {"id": "evt-1", "text": "hello"},
                {"id": "evt-2", "is_finished": True, "finish_reason": "length"},
            ],
            id="empty-text-first",
        ),
        pytest.param(
            [
                {"id": "evt-0", "provider_specific_fields": {"citations": ["https://example.com"]}},
                {"id": "evt-1", "text": "hello"},
                {"id": "evt-2", "is_finished": True, "finish_reason": "length"},
            ],
            id="provider-fields-only",
        ),
    ],
)
def test_custom_provider_stream_keeps_generic_values_of_chunks_with_extra_keys(
    monkeypatch: pytest.MonkeyPatch, chunks: list[dict[str, object]]
):
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(chunks),
        model="custom-model",
        logging_obj=MagicMock(),
        custom_llm_provider="my-custom-llm",
    )

    assembled: Final = litellm.stream_chunk_builder(chunks=list(wrapper))

    assert assembled.choices[0].message.content == "hello"
    assert assembled.choices[0].finish_reason == "length"


def test_custom_provider_stream_keeps_tool_call_of_chunk_with_extra_keys(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])
    tool_call: Final = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{}"},
        "index": 0,
    }
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(
            [
                {"id": "evt-0", "tool_use": tool_call},
                {"id": "evt-1", "is_finished": True, "finish_reason": "tool_calls"},
            ]
        ),
        model="custom-model",
        logging_obj=MagicMock(),
        custom_llm_provider="my-custom-llm",
    )

    assembled: Final = litellm.stream_chunk_builder(chunks=list(wrapper))

    assert assembled.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert assembled.choices[0].finish_reason == "tool_calls"


class _DictLikeChunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str = ""
    is_finished: bool = False
    finish_reason: str | None = ""
    usage: dict[str, int] | None = None

    def get(self, key: str, default: object = None) -> object:
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> object:
        return getattr(self, key)


class _NoneAsDefaultChunk(_DictLikeChunk):
    def get(self, key: str, default: object = None) -> object:
        value: Final = getattr(self, key, None)
        return default if value is None else value


class _DelegatingChunk:
    def __init__(self, fields: dict[str, object]) -> None:
        self._fields: Final = fields

    def __getitem__(self, key: str) -> object:
        return self._fields[key]

    def __contains__(self, key: object) -> bool:
        return key in self._fields

    def __getattr__(self, name: str) -> object:
        if name != "get":
            raise AttributeError(name)
        return self._fields.get


class _ValueErrorForMissingKeyChunk(_DelegatingChunk):
    def __getitem__(self, key: str) -> object:
        if key not in self._fields:
            raise ValueError(f"no field {key}")
        return self._fields[key]


class _EmptyStringForMissingKeyChunk(_DelegatingChunk):
    def __init__(self, fields: dict[str, object]) -> None:
        super().__init__(defaultdict(str, fields))


class _NoneAsDefaultDict(dict[str, object]):
    def get(self, key: str, default: object = None, /) -> object:
        value: Final = super().get(key)
        return default if value is None else value


class _UnreadableIndexChunk(_DelegatingChunk):
    def __contains__(self, key: object) -> bool:
        return key == "index" or super().__contains__(key)

    def __getitem__(self, key: str) -> object:
        if key == "index":
            raise ValueError("index is not set")
        return super().__getitem__(key)


class _KeyIterableChunk:
    def __init__(self, fields: dict[str, object]) -> None:
        self._fields: Final = fields

    def __getitem__(self, key: str) -> object:
        return self._fields[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._fields)

    def get(self, key: str, default: object = None) -> object:
        return self._fields.get(key, default)


class _PopOnReadDict(dict[str, object]):
    def __getitem__(self, key: str) -> object:
        return self.pop(key)


class _NoneForMissingKeyDict(dict[str, object]):
    def __missing__(self, key: str) -> None:
        return None


class _SelfIteratingKeysChunk(_KeyIterableChunk):
    def __init__(self, fields: dict[str, object]) -> None:
        super().__init__(fields)
        self._keys: Final = iter(fields)

    def __iter__(self) -> Iterator[str]:
        return self

    def __next__(self) -> str:
        return next(self._keys)


@pytest.mark.parametrize(
    "as_chunk",
    [
        pytest.param(_DictLikeChunk.model_validate, id="object-with-get"),
        pytest.param(_ValueErrorForMissingKeyChunk, id="object-raising-value-error-for-missing-key"),
        pytest.param(_EmptyStringForMissingKeyChunk, id="object-returning-empty-string-for-missing-key"),
        pytest.param(_UnreadableIndexChunk, id="object-with-unreadable-index"),
    ],
)
def test_custom_provider_stream_reads_dict_like_chunk_objects(
    monkeypatch: pytest.MonkeyPatch,
    as_chunk: Callable[[dict[str, object]], object],
):
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])
    chunks: Final = (
        {"text": "hello", "is_finished": False, "finish_reason": "", "usage": None},
        {"text": "", "is_finished": True, "finish_reason": "length", "usage": None},
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter([as_chunk(chunk) for chunk in chunks]),
        model="custom-model",
        logging_obj=MagicMock(),
        custom_llm_provider="my-custom-llm",
    )

    assembled: Final = litellm.stream_chunk_builder(chunks=list(wrapper))

    assert assembled.choices[0].message.content == "hello"
    assert assembled.choices[0].finish_reason == "length"


@pytest.mark.parametrize(
    "as_chunk",
    [
        pytest.param(_DelegatingChunk, id="object-with-contains"),
        pytest.param(_KeyIterableChunk, id="object-iterating-its-keys"),
        pytest.param(_SelfIteratingKeysChunk, id="object-that-is-its-own-key-iterator"),
    ],
)
def test_custom_provider_stream_keeps_tool_call_and_provider_fields_of_chunk_objects(
    monkeypatch: pytest.MonkeyPatch,
    as_chunk: Callable[[dict[str, object]], object],
):
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])
    tool_call: Final = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{}"},
        "index": 0,
    }
    chunks: Final = (
        {
            "text": "",
            "is_finished": False,
            "finish_reason": "",
            "usage": None,
            "tool_use": tool_call,
            "provider_specific_fields": {"citations": ["https://example.com"]},
        },
        {"text": "", "is_finished": True, "finish_reason": "tool_calls", "usage": None},
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter([as_chunk(chunk) for chunk in chunks]),
        model="custom-model",
        logging_obj=MagicMock(),
        custom_llm_provider="my-custom-llm",
    )

    streamed: Final = list(wrapper)
    assembled: Final = litellm.stream_chunk_builder(chunks=streamed)

    assert ["https://example.com"] in [getattr(chunk, "citations", None) for chunk in streamed]
    assert assembled.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert assembled.choices[0].finish_reason == "tool_calls"


@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param(
            [
                _PopOnReadDict(text="hel", is_finished=False, finish_reason="", usage=None, id="evt-0"),
                {"text": "lo", "is_finished": True, "finish_reason": "length", "usage": None},
            ],
            id="dict-subclass-removing-keys-it-returns",
        ),
        pytest.param(
            [
                _NoneForMissingKeyDict(is_finished=False, finish_reason="", usage=None, role="assistant"),
                _NoneForMissingKeyDict(text="hello", is_finished=True, finish_reason="length", usage=None),
            ],
            id="dict-subclass-returning-none-for-missing-key",
        ),
    ],
)
def test_custom_provider_stream_keeps_values_read_from_dict_subclass_chunks_with_extra_keys(
    monkeypatch: pytest.MonkeyPatch, chunks: list[dict[str, object]]
):
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(chunks),
        model="custom-model",
        logging_obj=MagicMock(),
        custom_llm_provider="my-custom-llm",
    )

    assembled: Final = litellm.stream_chunk_builder(chunks=list(wrapper))

    assert assembled.choices[0].message.content == "hello"
    assert assembled.choices[0].finish_reason == "length"


@pytest.mark.parametrize(
    "as_chunk",
    [
        pytest.param(dict, id="dict"),
        pytest.param(MappingProxyType, id="mapping"),
        pytest.param(_NoneAsDefaultDict, id="dict-whose-get-skips-none"),
        pytest.param(_DictLikeChunk.model_validate, id="object-with-get"),
        pytest.param(_NoneAsDefaultChunk.model_validate, id="object-whose-get-skips-none"),
        pytest.param(_DelegatingChunk, id="object-with-get-from-getattr"),
    ],
)
def test_custom_provider_stream_keeps_streaming_after_finished_chunk_with_null_finish_reason(
    monkeypatch: pytest.MonkeyPatch,
    as_chunk: Callable[[dict[str, object]], object],
):
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])
    chunks: Final = (
        {"text": "The answer", "is_finished": True, "finish_reason": None, "usage": None},
        {"text": "", "is_finished": False, "finish_reason": "", "usage": None},
        {"text": " continues", "is_finished": True, "finish_reason": "length", "usage": None},
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter([as_chunk(chunk) for chunk in chunks]),
        model="custom-model",
        logging_obj=MagicMock(),
        custom_llm_provider="my-custom-llm",
    )

    assembled: Final = litellm.stream_chunk_builder(chunks=list(wrapper))

    assert assembled.choices[0].message.content == "The answer continues"
    assert assembled.choices[0].finish_reason == "length"


@pytest.mark.parametrize("custom_llm_provider", [None, "my-custom-llm"])
@pytest.mark.parametrize(
    ("chunks", "finish_reason"),
    [
        pytest.param(
            [{"text": "hello"}, {"is_finished": True}, {"is_finished": True, "finish_reason": "length"}],
            "stop",
            id="no-earlier-reason",
        ),
        pytest.param(
            [{"text": "hello", "finish_reason": "length"}, {"is_finished": True}],
            "length",
            id="partial-earlier-reason",
        ),
        pytest.param(
            [
                {"text": "hello", "is_finished": False, "finish_reason": "length", "usage": None},
                {"text": "", "is_finished": True, "finish_reason": "", "usage": None},
            ],
            "length",
            id="complete-earlier-reason",
        ),
    ],
)
def test_stream_finished_chunk_without_reason_keeps_earlier_reason_or_stop(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    chunks: list[dict[str, object]],
    finish_reason: str,
    custom_llm_provider: str | None,
):
    monkeypatch.setattr(litellm, "_custom_providers", [] if custom_llm_provider is None else [custom_llm_provider])
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(chunks),
        model="custom-model",
        logging_obj=MagicMock(),
        custom_llm_provider=custom_llm_provider,
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        assembled: Final = litellm.stream_chunk_builder(chunks=list(wrapper))

    assert assembled.choices[0].finish_reason == finish_reason
    assert "Unmapped finish_reason" not in caplog.text


@pytest.mark.parametrize(
    ("chunk", "content"),
    [
        pytest.param({"text": "hi"}, "hi", id="text-only"),
        pytest.param({"is_finished": True, "finish_reason": "length"}, "", id="finish-only"),
        pytest.param({"is_finished": True}, "", id="finished-without-reason"),
    ],
)
def test_convert_generic_chunk_reads_incomplete_chunk(chunk: dict[str, object], content: str):
    converted: Final = convert_generic_chunk_to_model_response_stream(
        cast(GenericStreamingChunk, chunk)  # cast-ok: the chunk under test omits required keys
    )

    assert converted.choices[0].delta.content == content


def _run_dispatch(wrapper: CustomStreamWrapper, chunk):
    model_response = wrapper.model_response_creator()
    completion_obj = {"content": ""}
    result = wrapper._dispatch_provider_chunk(
        chunk=chunk,
        model_response=model_response,
        completion_obj=completion_obj,
    )
    return result, model_response, completion_obj


def test_dispatch_vllm_extracts_output_text(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """vllm chunks expose text at chunk[0].outputs[0].text; the dispatch must
    surface that as the content and report a parsed result."""
    initialized_custom_stream_wrapper.custom_llm_provider = "vllm"

    class _Output:
        text = "hello from vllm"

    class _VLLMChunk:
        outputs = [_Output()]

    result, _, completion_obj = _run_dispatch(
        initialized_custom_stream_wrapper, [_VLLMChunk()]
    )

    assert isinstance(result, _ProviderChunkParsed)
    assert completion_obj["content"] == "hello from vllm"


def test_dispatch_petals_slices_completion_stream(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """petals fakes streaming by slicing 30 chars off the buffered completion
    stream each call, leaving the remainder for the next chunk."""
    initialized_custom_stream_wrapper.custom_llm_provider = "petals"
    initialized_custom_stream_wrapper.completion_stream = "A" * 50

    result, _, completion_obj = _run_dispatch(
        initialized_custom_stream_wrapper, chunk=None
    )

    assert isinstance(result, _ProviderChunkParsed)
    assert completion_obj["content"] == "A" * 30
    assert initialized_custom_stream_wrapper.completion_stream == "A" * 20
    assert initialized_custom_stream_wrapper.received_finish_reason is None


def test_dispatch_petals_empty_stream_sets_stop(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """An exhausted petals stream marks the turn finished with a stop reason."""
    initialized_custom_stream_wrapper.custom_llm_provider = "petals"
    initialized_custom_stream_wrapper.completion_stream = ""

    result, _, completion_obj = _run_dispatch(
        initialized_custom_stream_wrapper, chunk=None
    )

    assert isinstance(result, _ProviderChunkParsed)
    assert completion_obj["content"] == ""
    assert initialized_custom_stream_wrapper.received_finish_reason == "stop"


def test_dispatch_petals_empty_stream_after_finish_raises(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Once petals has already finished, an empty stream signals end-of-iteration."""
    initialized_custom_stream_wrapper.custom_llm_provider = "petals"
    initialized_custom_stream_wrapper.completion_stream = ""
    initialized_custom_stream_wrapper.received_finish_reason = "stop"

    with pytest.raises(StopIteration):
        _run_dispatch(initialized_custom_stream_wrapper, chunk=None)


def test_dispatch_cached_response_extracts_delta(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """cached_response replays a stored ModelResponseStream; the dispatch lifts
    its delta content, finish_reason and id back onto the live response."""
    initialized_custom_stream_wrapper.custom_llm_provider = "cached_response"
    chunk = ModelResponseStream(
        id="chatcmpl-cache-1",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(content="cached text"),
                finish_reason="stop",
            )
        ],
    )

    result, model_response, completion_obj = _run_dispatch(
        initialized_custom_stream_wrapper, chunk
    )

    assert isinstance(result, _ProviderChunkParsed)
    assert completion_obj["content"] == "cached text"
    assert initialized_custom_stream_wrapper.received_finish_reason == "stop"
    assert model_response.id == "chatcmpl-cache-1"
    assert initialized_custom_stream_wrapper.response_id == "chatcmpl-cache-1"


def test_dispatch_cached_response_without_choices_is_an_empty_chunk(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """A cached completion with no choices replays as an empty, unfinished chunk
    instead of raising IndexError on choices[0]."""
    initialized_custom_stream_wrapper.custom_llm_provider = "cached_response"
    chunk: Final = ModelResponseStream(id="chatcmpl-cache-empty", choices=[])

    result, model_response, completion_obj = _run_dispatch(
        initialized_custom_stream_wrapper, chunk
    )

    assert isinstance(result, _ProviderChunkParsed)
    assert completion_obj["content"] is None
    assert initialized_custom_stream_wrapper.received_finish_reason is None
    assert model_response.id == "chatcmpl-cache-empty"


@pytest.mark.asyncio
async def test_cached_response_without_choices_streams_a_single_stop_chunk(
    logging_obj: Logging,
):
    """A stream cache hit on a completion stored with choices == [] ends with one
    finish_reason=stop chunk, the same shape the live empty stream produced."""

    async def cached_chunks():
        yield ModelResponseStream(id="chatcmpl-cache-empty", choices=[])

    wrapper: Final = CustomStreamWrapper(
        completion_stream=cached_chunks(),
        model="test-model",
        logging_obj=logging_obj,
        custom_llm_provider="cached_response",
    )

    chunks: Final = tuple([chunk async for chunk in wrapper])

    assert len(chunks) == 1
    assert tuple(choice.finish_reason for chunk in chunks for choice in chunk.choices) == ("stop",)
    assert all(choice.delta.content in (None, "") for chunk in chunks for choice in chunk.choices)


@pytest.mark.parametrize("opening_chunk_sizes", [(1, 1), (2,)], ids=["separate-chunks", "one-shared-chunk"])
@pytest.mark.parametrize(
    ("tool_calling_choices", "expected"),
    [
        pytest.param((0, 1), [(0, "tool_calls"), (1, "tool_calls")], id="both-call-tools"),
        pytest.param((0,), [(0, "tool_calls"), (1, "stop")], id="only-choice-0-calls-tools"),
        pytest.param((1,), [(0, "stop"), (1, "tool_calls")], id="only-choice-1-calls-tools"),
    ],
)
def test_openai_stream_reports_tool_calls_only_for_a_later_choice_that_called_tools(
    logging_obj: Logging,
    opening_chunk_sizes: tuple[int, ...],
    tool_calling_choices: tuple[int, ...],
    expected: list[tuple[int, str]],
) -> None:
    opening_choices: Final = iter(
        [
            {
                "index": index,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"call_{index}",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ],
                }
                if index in tool_calling_choices
                else {"role": "assistant", "content": "Hi"},
                "finish_reason": None,
            }
            for index in (0, 1)
        ]
    )
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(_openai_chat_chunk(list(islice(opening_choices, size))) for size in opening_chunk_sizes),
            *(_openai_chat_chunk([{"index": index, "delta": {}, "finish_reason": "stop"}]) for index in (0, 1)),
        ),
    )

    assert sorted(
        (choice.index, choice.finish_reason)
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
        if choice.finish_reason
    ) == expected, emitted


@pytest.mark.parametrize("replay_order", [(0, 1), (1, 0)], ids=["zero-then-one", "one-then-zero"])
def test_cached_stream_with_two_choices_finishes_each_choice_once_with_its_own_reason(
    logging_obj: Logging, replay_order: tuple[int, int]
) -> None:
    cached_reasons: Final = {0: "stop", 1: "length"}
    emitted: Final = tuple(
        CustomStreamWrapper(
            completion_stream=iter(
                [
                    ModelResponseStream(
                        id="chatcmpl-cache-two-choices",
                        choices=[
                            StreamingChoices(
                                index=index, delta=Delta(content="Hi"), finish_reason=cached_reasons[index]
                            )
                        ],
                    )
                    for index in replay_order
                ]
            ),
            model="test-model",
            logging_obj=logging_obj,
            custom_llm_provider="cached_response",
        )
    )

    assert sorted(
        (choice.index, choice.finish_reason)
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
        if choice.finish_reason
    ) == [(0, "stop"), (1, "length")], emitted


def test_dispatch_vertex_ai_legacy_text_and_finish_reason(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """Legacy vertex_ai chunks (non-ModelResponseStream) expose .text and a
    candidate finish_reason enum that must be normalised to an OpenAI reason."""
    initialized_custom_stream_wrapper.custom_llm_provider = "vertex_ai"

    class _FinishReason:
        name = "STOP"

    class _Candidate:
        finish_reason = _FinishReason()

    class _VertexChunk:
        candidates = [_Candidate()]
        text = "vertex content"

    result, _, completion_obj = _run_dispatch(
        initialized_custom_stream_wrapper, _VertexChunk()
    )

    assert isinstance(result, _ProviderChunkParsed)
    assert completion_obj["content"] == "vertex content"
    assert initialized_custom_stream_wrapper.received_finish_reason == "stop"


def test_dispatch_vertex_ai_legacy_without_candidates_stringifies_chunk(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """A legacy vertex_ai chunk with no candidates falls back to str(chunk)."""
    initialized_custom_stream_wrapper.custom_llm_provider = "vertex_ai"

    class _RawChunk:
        def __str__(self) -> str:
            return "raw vertex blob"

    result, _, completion_obj = _run_dispatch(
        initialized_custom_stream_wrapper, _RawChunk()
    )

    assert isinstance(result, _ProviderChunkParsed)
    assert completion_obj["content"] == "raw vertex blob"


def test_dispatch_vertex_ai_legacy_function_call(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """A legacy vertex_ai chunk whose part has no text but carries a
    function_call is converted into an OpenAI tool-call delta."""
    initialized_custom_stream_wrapper.custom_llm_provider = "vertex_ai"

    class _FunctionCall:
        name = "get_weather"
        args = {"location": "SF"}

    class _Part:
        function_call = _FunctionCall()

    class _Content:
        parts = [_Part()]

    class _FinishReason:
        name = "STOP"

    class _Candidate:
        content = _Content()
        finish_reason = _FinishReason()

    class _VertexFunctionChunk:
        candidates = [_Candidate()]

        @property
        def text(self):
            raise RuntimeError("Part has no text.")

    result, _, _ = _run_dispatch(
        initialized_custom_stream_wrapper, _VertexFunctionChunk()
    )

    assert isinstance(result, _ProviderChunkParsed)
    tool_calls = result.response_obj["original_chunk"].choices[0].delta.tool_calls
    assert tool_calls[0].function.name == "get_weather"
    assert json.loads(tool_calls[0].function.arguments) == {"location": "SF"}
    assert initialized_custom_stream_wrapper.received_finish_reason == "stop"


def test_dispatch_custom_provider_returns_chunk_early(
    monkeypatch: pytest.MonkeyPatch,
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """A registered custom provider passes its already-OpenAI-shaped chunk
    straight through as an early return rather than re-parsing it."""
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])
    initialized_custom_stream_wrapper.custom_llm_provider = "my-custom-llm"
    chunk = ModelResponseStream(
        choices=[
            StreamingChoices(index=0, delta=Delta(content="hi"), finish_reason=None)
        ]
    )

    result, _, _ = _run_dispatch(initialized_custom_stream_wrapper, chunk)

    assert isinstance(result, _ProviderChunkEarlyReturn)
    assert result.value is chunk


def test_dispatch_custom_provider_finish_only_returns_none_early(
    monkeypatch: pytest.MonkeyPatch,
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """A custom-provider chunk that carries only a finish_reason (no content)
    records the reason and returns None so no empty delta is emitted."""
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])
    initialized_custom_stream_wrapper.custom_llm_provider = "my-custom-llm"
    chunk = ModelResponseStream(
        choices=[
            StreamingChoices(index=0, delta=Delta(content=None), finish_reason="stop")
        ]
    )

    result, _, _ = _run_dispatch(initialized_custom_stream_wrapper, chunk)

    assert isinstance(result, _ProviderChunkEarlyReturn)
    assert result.value is None
    assert initialized_custom_stream_wrapper.received_finish_reason == "stop"


def test_dispatch_text_completion_codestral_parses_chunk(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """text-completion-codestral streams raw SSE JSON strings that the dispatch
    routes through CodestralTextCompletionConfig to extract content/finish."""
    initialized_custom_stream_wrapper.custom_llm_provider = "text-completion-codestral"
    chunk = json.dumps(
        {"choices": [{"delta": {"content": "codestral text"}, "finish_reason": "stop"}]}
    )

    result, _, completion_obj = _run_dispatch(initialized_custom_stream_wrapper, chunk)

    assert isinstance(result, _ProviderChunkParsed)
    assert completion_obj["content"] == "codestral text"
    assert initialized_custom_stream_wrapper.received_finish_reason == "stop"


def test_dispatch_text_completion_codestral_requires_string(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """The codestral branch only knows how to parse raw strings; anything else
    is a programming error and must surface loudly."""
    initialized_custom_stream_wrapper.custom_llm_provider = "text-completion-codestral"

    with pytest.raises(ValueError, match="chunk is not a string: \\{'not': 'a string'\\}"):
        _run_dispatch(initialized_custom_stream_wrapper, {"not": "a string"})


def test_dispatch_triton_stream(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """triton stream chunks arrive as dicts keyed by text_output/stop_reason."""
    initialized_custom_stream_wrapper.custom_llm_provider = "triton"
    chunk = {"text_output": "triton text", "is_finished": True, "stop_reason": "stop"}

    result, _, completion_obj = _run_dispatch(initialized_custom_stream_wrapper, chunk)

    assert isinstance(result, _ProviderChunkParsed)
    assert completion_obj["content"] == "triton text"
    assert initialized_custom_stream_wrapper.received_finish_reason == "stop"


@pytest.mark.parametrize(
    "chunk",
    [
        'data: {"text_output": "triton text", "is_finished": true, "stop_reason": "stop", "generated_token_count": 2}',
        b'data: {"text_output": "triton text", "is_finished": true, "stop_reason": "stop", "generated_token_count": 2}',
    ],
)
def test_handle_triton_stream_parses_sse_text_output_lines(
    initialized_custom_stream_wrapper: CustomStreamWrapper, chunk: str | bytes
):
    assert initialized_custom_stream_wrapper.handle_triton_stream(chunk) == {
        "text": "triton text",
        "is_finished": True,
        "finish_reason": "stop",
        "prompt_tokens": 0,
        "completion_tokens": 2,
    }


def test_dispatch_text_completion_openai_with_usage(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """text-completion-openai chunks expose choices[].text and an optional usage
    block that the dispatch lifts onto the model response."""
    initialized_custom_stream_wrapper.custom_llm_provider = "text-completion-openai"

    class _Choice:
        text = "oai text"
        finish_reason = "stop"

    class _Usage:
        prompt_tokens = 5
        completion_tokens = 3
        total_tokens = 8

    class _TextChunk:
        choices = [_Choice()]
        usage = _Usage()

    result, model_response, completion_obj = _run_dispatch(
        initialized_custom_stream_wrapper, _TextChunk()
    )

    assert isinstance(result, _ProviderChunkParsed)
    assert completion_obj["content"] == "oai text"
    assert initialized_custom_stream_wrapper.received_finish_reason == "stop"
    assert model_response.usage.prompt_tokens == 5
    assert model_response.usage.total_tokens == 8


@pytest.mark.parametrize("custom_llm_provider", ["text-completion-openai", "azure_text"])
def test_text_completion_usage_chunk_keeps_provider_usage_as_litellm_usage(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
    custom_llm_provider: str,
):
    from openai.types.completion import Completion
    from openai.types.completion_usage import CompletionUsage

    initialized_custom_stream_wrapper.custom_llm_provider = custom_llm_provider
    initialized_custom_stream_wrapper.model = "gpt-3.5-turbo-instruct"
    initialized_custom_stream_wrapper.send_stream_usage = True
    initialized_custom_stream_wrapper.received_finish_reason = "length"
    provider_usage: Final = CompletionUsage.model_validate(
        {
            "prompt_tokens": 7,
            "completion_tokens": 4,
            "total_tokens": 11,
            "completion_tokens_details": {"reasoning_tokens": 3},
            "prompt_tokens_details": {"cached_tokens": 2},
            "cost": 0.0123,
        }
    )
    chunk: Final = Completion.model_construct(
        id="cmpl-usage",
        choices=[],
        created=1,
        model="gpt-3.5-turbo-instruct",
        object="text_completion",
        usage=provider_usage,
    )

    returned: Final = initialized_custom_stream_wrapper.chunk_creator(chunk=chunk)

    assert isinstance(returned.usage, Usage)
    dumped: Final = returned.model_dump()["usage"]
    assert (dumped["prompt_tokens"], dumped["completion_tokens"], dumped["total_tokens"]) == (7, 4, 11)
    assert dumped["cost"] == provider_usage.model_dump()["cost"]
    assert dumped["completion_tokens_details"]["reasoning_tokens"] == 3
    assert dumped["prompt_tokens_details"]["cached_tokens"] == 2


@pytest.mark.asyncio
async def test_custom_stream_wrapper_anext_does_not_block_event_loop_for_sync_iterators(
    logging_obj: Logging,
):
    """
    Regression test: __anext__ must not call blocking next() on a sync iterator on the
    event loop thread. This happens for some provider streams which are sync iterators
    but used in async contexts (e.g. boto3-style streaming).
    """

    class BlockingIterator:
        def __init__(self, chunks: list[ModelResponseStream]) -> None:
            self._it = iter(chunks)
            self.entered = threading.Event()
            self.release = threading.Event()
            self.returned = threading.Event()

        def __iter__(self) -> "BlockingIterator":
            return self

        def __next__(self) -> ModelResponseStream:
            self.entered.set()
            self.release.wait(timeout=5)
            self.returned.set()
            return next(self._it)

    test_chunk = ModelResponseStream(
        id="chatcmpl-test",
        created=int(time.time()),
        model="test-model",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="hello",
                    role="assistant",
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields={},
        usage=None,
    )

    blocking_iterator = BlockingIterator([test_chunk])
    wrapper = CustomStreamWrapper(
        completion_stream=blocking_iterator,
        model="test-model",
        logging_obj=logging_obj,
        custom_llm_provider="cached_response",
    )

    anext_task = asyncio.create_task(wrapper.__anext__())
    try:
        assert await asyncio.to_thread(blocking_iterator.entered.wait, 5)
        assert not blocking_iterator.returned.is_set(), "Event loop was blocked by the sync iterator"
    finally:
        blocking_iterator.release.set()

    out = await anext_task
    assert isinstance(out, ModelResponseStream)


@pytest.mark.asyncio
async def test_custom_stream_wrapper_anext_exhaustion_raises_stop_async_iteration(
    logging_obj: Logging,
):
    """
    PEP 479 regression: when a sync iterator is exhausted, asyncio.to_thread(next, it)
    raises StopIteration inside a coroutine, which Python converts to RuntimeError.
    The wrapper must catch StopIteration in the thread and raise StopAsyncIteration
    in the coroutine instead, so callers get clean stream termination.
    """

    class SingleChunkIterator:
        def __init__(self, chunk: ModelResponseStream):
            self._chunk = chunk
            self._done = False

        def __iter__(self):
            return self

        def __next__(self):
            if self._done:
                raise StopIteration
            self._done = True
            return self._chunk

    test_chunk = ModelResponseStream(
        id="chatcmpl-exhaustion-test",
        created=int(time.time()),
        model="test-model",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="done",
                    role="assistant",
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields={},
        usage=None,
    )

    wrapper = CustomStreamWrapper(
        completion_stream=SingleChunkIterator(test_chunk),
        model="test-model",
        logging_obj=logging_obj,
        custom_llm_provider="cached_response",
    )

    # Drain the wrapper fully.  The wrapper's except-handler calls finish_reason_handler()
    # on the first StopAsyncIteration (sent_last_chunk=False→True), then re-raises on the
    # next call.  What must NOT happen is a RuntimeError from PEP 479 converting
    # StopIteration (raised inside the thread) to RuntimeError inside the coroutine.
    try:
        while True:
            await wrapper.__anext__()
    except StopAsyncIteration:
        pass  # expected clean termination
    except RuntimeError as e:
        pytest.fail(f"PEP 479 regression: StopIteration leaked as RuntimeError: {e}")


# Azure streaming chunks that reproduce issue #24221:
# Azure sends an initial chunk with prompt_filter_results and choices=[],
# then a chunk with role='assistant' and content='', then content chunks.
# With stream_options.include_usage=True, the empty-choices chunk was
# forwarded with an inflated default choice, consuming the sent_first_chunk
# flag and causing strip_role_from_delta to strip the role from the real
# first chunk.
_AZURE_CHUNKS_WITH_PROMPT_FILTER = [
    # Chunk 1: prompt_filter_results, no choices (Azure-specific)
    ModelResponseStream(
        id="chatcmpl-abc123",
        created=1742056047,
        model=None,
        object="chat.completion.chunk",
        choices=[],
        usage=None,
    ),
    # Chunk 2: first real chunk with role='assistant' and empty content
    ModelResponseStream(
        id="chatcmpl-abc123",
        created=1742056047,
        model=None,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="", role="assistant"),
            )
        ],
        usage=None,
    ),
    # Chunk 3: content
    ModelResponseStream(
        id="chatcmpl-abc123",
        created=1742056047,
        model=None,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="Hello!"),
            )
        ],
        usage=None,
    ),
    # Chunk 4: finish_reason
    ModelResponseStream(
        id="chatcmpl-abc123",
        created=1742056047,
        model=None,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(),
            )
        ],
        usage=None,
    ),
    # Chunk 5: final usage chunk, no choices
    ModelResponseStream(
        id="chatcmpl-abc123",
        created=1742056047,
        model=None,
        object="chat.completion.chunk",
        choices=[],
        usage=Usage(
            completion_tokens=10,
            prompt_tokens=20,
            total_tokens=30,
        ),
    ),
]


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_azure_streaming_role_preserved_with_include_usage(sync_mode: bool):
    """
    Regression test for https://github.com/BerriAI/litellm/issues/24221

    Azure sends an initial chunk with choices=[] (prompt_filter_results)
    before the first content chunk. With stream_options.include_usage=True,
    this chunk was forwarded with an inflated default choice, which:
    1. Consumed the sent_first_chunk flag
    2. Caused strip_role_from_delta to strip role from the real first chunk

    The fix ensures:
    - Chunks with choices=[] are forwarded faithfully (no inflated choices)
    - sent_first_chunk is only marked for chunks with real choices
    - Chunks with role in delta are not discarded as empty
    """
    completion_stream = ModelResponseListIterator(
        model_responses=_AZURE_CHUNKS_WITH_PROMPT_FILTER
    )

    response = CustomStreamWrapper(
        completion_stream=completion_stream,
        model="azure/gpt-5-nano",
        custom_llm_provider="azure",
        logging_obj=Logging(
            model="azure/gpt-5-nano",
            messages=[{"role": "user", "content": "Hey"}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="12345",
            function_id="1245",
        ),
        stream_options={"include_usage": True},
    )

    chunks = []
    if sync_mode:
        for chunk in response:
            chunks.append(chunk)
    else:
        async for chunk in response:
            chunks.append(chunk)

    # The prompt_filter chunk should be forwarded with choices=[]
    assert (
        len(chunks[0].choices) == 0
    ), f"Expected prompt_filter chunk with choices=[], got {len(chunks[0].choices)} choices"

    # At least one chunk must have role='assistant' in its delta
    has_role = any(
        len(c.choices) > 0 and getattr(c.choices[0].delta, "role", None) == "assistant"
        for c in chunks
    )
    assert has_role, (
        "No chunk contained role='assistant' in delta (issue #24221). "
        "Chunk deltas: "
        + str([c.choices[0].delta if c.choices else "no choices" for c in chunks])
    )


def _anthropic_message_start_chunk() -> ModelResponseStream:
    from litellm.litellm_core_utils.hidden_params import set_hidden_params

    chunk = ModelResponseStream(
        id="msg_01",
        created=1742056047,
        model="claude-haiku-4-5-20251001",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content=""),
            )
        ],
        usage=Usage(prompt_tokens=10, completion_tokens=1, total_tokens=11),
    )
    set_hidden_params(chunk, {"anthropic_message_start": True})
    return chunk


def _anthropic_content_chunk(text: str) -> ModelResponseStream:
    return ModelResponseStream(
        id="msg_01",
        created=1742056047,
        model="claude-haiku-4-5-20251001",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content=text, role="assistant"),
            )
        ],
        usage=None,
    )


def _anthropic_overloaded_error() -> Exception:
    from litellm.llms.anthropic.common_utils import AnthropicError

    return AnthropicError(message="Overloaded", status_code=500)


async def _async_stream_then_error(
    chunks: Sequence[ModelResponseStream], error: Exception
) -> AsyncIterator[ModelResponseStream]:
    for chunk in chunks:
        yield chunk
    raise error


def _sync_stream_then_error(chunks: Sequence[ModelResponseStream], error: Exception) -> Iterator[ModelResponseStream]:
    yield from chunks
    raise error


def _anthropic_stream_wrapper(
    completion_stream: Iterator[ModelResponseStream] | AsyncIterator[ModelResponseStream],
) -> CustomStreamWrapper:
    return CustomStreamWrapper(
        completion_stream=completion_stream,
        model="anthropic/claude-sonnet-4-5",
        custom_llm_provider="anthropic",
        logging_obj=Logging(
            model="anthropic/claude-sonnet-4-5",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="55033",
            function_id="55033",
        ),
    )


async def _collect_stream_chunks(
    stream: CustomStreamWrapper, sync_mode: bool, received: list[ModelResponseStream]
) -> None:
    if sync_mode:
        for chunk in stream:
            received.append(chunk)
        return
    async for chunk in stream:
        received.append(chunk)


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_anthropic_message_start_then_error_is_post_first_chunk(sync_mode: bool):
    """
    Regression test for https://github.com/BerriAI/litellm/issues/55033

    Upstream sends `message_start` (it accepted the request and reported
    input tokens) and then an `error` event with no content in between. The
    consumer must receive the `message_start` chunk, and the error must be
    reported as past the first chunk so the router does not retry or fall
    back. `message_start` must not consume the first-chunk flag: the MCP
    list-tools injection still belongs to the first chunk with real content.
    """
    from litellm.litellm_core_utils.add_retry_fallback_headers import (
        get_hidden_params_dict,
    )

    error = _anthropic_overloaded_error()
    stream = (
        _sync_stream_then_error([_anthropic_message_start_chunk()], error)
        if sync_mode
        else _async_stream_then_error([_anthropic_message_start_chunk()], error)
    )
    wrapper = _anthropic_stream_wrapper(stream)

    received = []
    with pytest.raises(MidStreamFallbackError) as excinfo:
        await _collect_stream_chunks(wrapper, sync_mode, received)

    assert len(received) == 1, f"Expected the message_start chunk first, got {received}"
    assert get_hidden_params_dict(received[0]).get("anthropic_message_start") is True, (
        f"First chunk is not the message_start chunk: {received[0]}"
    )
    assert excinfo.value.is_pre_first_chunk is False
    assert excinfo.value.received_message_start is True
    assert isinstance(excinfo.value.original_exception, litellm.InternalServerError)
    assert wrapper.received_message_start is True
    assert wrapper.sent_first_chunk is False


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_anthropic_content_then_error_is_post_first_chunk(sync_mode: bool):
    """Control for #55033: content before the error keeps its behavior."""
    error = _anthropic_overloaded_error()
    stream = (
        _sync_stream_then_error([_anthropic_content_chunk("Hi")], error)
        if sync_mode
        else _async_stream_then_error([_anthropic_content_chunk("Hi")], error)
    )
    wrapper = _anthropic_stream_wrapper(stream)

    received = []
    with pytest.raises(MidStreamFallbackError) as excinfo:
        await _collect_stream_chunks(wrapper, sync_mode, received)

    assert len(received) == 1
    assert received[0].choices[0].delta.content == "Hi"
    assert excinfo.value.is_pre_first_chunk is False
    assert wrapper.sent_first_chunk is True


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_anthropic_message_start_does_not_stamp_first_token_time(sync_mode: bool):
    """`message_start` is a lifecycle chunk, not a token: first-token timing
    must wait for the first content chunk."""
    error = _anthropic_overloaded_error()
    chunks = [_anthropic_message_start_chunk(), _anthropic_content_chunk("Hi")]
    stream = _sync_stream_then_error(chunks, error) if sync_mode else _async_stream_then_error(chunks, error)
    wrapper = _anthropic_stream_wrapper(stream)

    first = next(wrapper) if sync_mode else await wrapper.__anext__()
    assert first.choices[0].delta.content == ""
    assert wrapper.logging_obj.completion_start_time is None

    second = next(wrapper) if sync_mode else await wrapper.__anext__()
    assert second.choices[0].delta.content == "Hi"
    assert wrapper.logging_obj.completion_start_time is not None


@pytest.mark.asyncio
async def test_router_anthropic_message_start_then_error_never_falls_back():
    """Regression test for https://github.com/BerriAI/litellm/issues/55033

    At the router level, a start-then-error stream must reach the primary
    upstream exactly once and never fall back: the `message_start` the
    primary already sent means the request was accepted, so re-issuing it
    on another deployment would duplicate an accepted request. Both
    upstreams are scripted in-process through an injected httpx transport,
    so the test binds no socket.
    """
    from litellm import Router
    from litellm.litellm_core_utils.add_retry_fallback_headers import (
        get_hidden_params_dict,
    )
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    def _sse(event: str, payload: dict) -> bytes:
        return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode()

    primary_body = b"".join(
        [
            _sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_01",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-haiku-4-5-20251001",
                        "content": [],
                        "stop_reason": None,
                        "usage": {"input_tokens": 10, "output_tokens": 1},
                    },
                },
            ),
            _sse(
                "error",
                {
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "Overloaded"},
                },
            ),
        ]
    )
    fallback_body = b"".join(
        [
            _sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_02",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-haiku-4-5-20251001",
                        "content": [],
                        "stop_reason": None,
                        "usage": {"input_tokens": 10, "output_tokens": 1},
                    },
                },
            ),
            _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "fallback hi"},
                },
            ),
            _sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
            _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 2},
                },
            ),
            _sse("message_stop", {"type": "message_stop"}),
        ]
    )

    requests_seen: dict[str, int] = {"primary": 0, "fallback": 0}

    def _upstream(request: httpx.Request) -> httpx.Response:
        upstream = "primary" if "primary" in request.url.host else "fallback"
        requests_seen[upstream] += 1
        body = primary_body if upstream == "primary" else fallback_body
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    router = Router(
        model_list=[
            {
                "model_name": "claude-sonnet-4-5",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-4-5",
                    "api_base": "http://primary.test",
                    "api_key": "test-key",
                },
            },
            {
                "model_name": "claude-fallback",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-4-5",
                    "api_base": "http://fallback.test",
                    "api_key": "test-key",
                },
            },
        ],
        fallbacks=[{"claude-sonnet-4-5": ["claude-fallback"]}],
    )

    received = []

    async def _collect_response() -> None:
        response = await router.acompletion(
            model="claude-sonnet-4-5",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=16,
            stream=True,
            client=AsyncHTTPHandler(transport=httpx.MockTransport(_upstream)),
        )
        async for chunk in response:
            received.append(chunk)

    with pytest.raises(litellm.InternalServerError):
        await _collect_response()

    assert requests_seen == {"primary": 1, "fallback": 0}, f"Upstreams were hit {requests_seen}"
    assert len(received) == 1, f"Expected the message_start chunk first, got {received}"
    assert get_hidden_params_dict(received[0]).get("anthropic_message_start") is True, (
        f"First chunk is not the message_start chunk: {received[0]}"
    )


@pytest.mark.asyncio
async def test_router_anthropic_message_start_then_context_window_error_never_falls_back():
    """Regression test for the Codex P2 on #55091.

    A `ContextWindowExceededError` raised directly after `message_start`
    must not be rebuilt as a pre-first-chunk error: the primary already
    accepted the request, so the `context_window_fallbacks` chain must not
    resubmit it on another deployment. The direct error carries no lifecycle
    state of its own, so the router has to read it off the stream wrapper.
    """
    from litellm import Router
    from litellm.litellm_core_utils.add_retry_fallback_headers import (
        get_hidden_params_dict,
    )
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    def _sse(event: str, payload: dict) -> bytes:
        return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode()

    primary_body = b"".join(
        [
            _sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_01",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-haiku-4-5-20251001",
                        "content": [],
                        "stop_reason": None,
                        "usage": {"input_tokens": 10, "output_tokens": 1},
                    },
                },
            ),
            _sse(
                "error",
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "prompt is too long: 200000 tokens > 200000 maximum",
                    },
                },
            ),
        ]
    )
    fallback_body = b"".join(
        [
            _sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_02",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-haiku-4-5-20251001",
                        "content": [],
                        "stop_reason": None,
                        "usage": {"input_tokens": 10, "output_tokens": 1},
                    },
                },
            ),
            _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "fallback hi"},
                },
            ),
            _sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
            _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 2},
                },
            ),
            _sse("message_stop", {"type": "message_stop"}),
        ]
    )

    requests_seen: dict[str, int] = {"primary": 0, "fallback": 0}

    def _upstream(request: httpx.Request) -> httpx.Response:
        upstream = "primary" if "primary" in request.url.host else "fallback"
        requests_seen[upstream] += 1
        body = primary_body if upstream == "primary" else fallback_body
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    router = Router(
        model_list=[
            {
                "model_name": "claude-sonnet-4-5",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-4-5",
                    "api_base": "http://primary.test",
                    "api_key": "test-key",
                },
            },
            {
                "model_name": "claude-fallback",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-4-5",
                    "api_base": "http://fallback.test",
                    "api_key": "test-key",
                },
            },
        ],
        context_window_fallbacks=[{"claude-sonnet-4-5": ["claude-fallback"]}],
    )

    received = []

    async def _collect_response() -> None:
        response = await router.acompletion(
            model="claude-sonnet-4-5",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=16,
            stream=True,
            client=AsyncHTTPHandler(transport=httpx.MockTransport(_upstream)),
        )
        async for chunk in response:
            received.append(chunk)

    with pytest.raises(litellm.ContextWindowExceededError):
        await _collect_response()

    assert requests_seen == {"primary": 1, "fallback": 0}, f"Upstreams were hit {requests_seen}"
    assert len(received) == 1, f"Expected the message_start chunk first, got {received}"
    assert get_hidden_params_dict(received[0]).get("anthropic_message_start") is True, (
        f"First chunk is not the message_start chunk: {received[0]}"
    )


_BRIDGED_MODEL: Final = "gpt-6.1-sol"
_BRIDGED_RESPONSE: Final = MappingProxyType(
    {"id": "resp_1", "object": "response", "created_at": 1, "model": _BRIDGED_MODEL, "status": "in_progress"}
)
_BRIDGED_MESSAGE: Final = MappingProxyType({"id": "msg_1", "type": "message", "role": "assistant"})
_BRIDGED_TOOL_CALL: Final = MappingProxyType(
    {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "get_weather"}
)
_BRIDGED_USAGE: Final = MappingProxyType({"input_tokens": 5, "output_tokens": 1, "total_tokens": 6})
_BRIDGED_TEXT_EVENTS: Final = (
    {"type": "response.created", "sequence_number": 0, "response": {**_BRIDGED_RESPONSE, "output": []}},
    {
        "type": "response.output_item.added",
        "sequence_number": 1,
        "output_index": 0,
        "item": {**_BRIDGED_MESSAGE, "status": "in_progress", "content": []},
    },
    {
        "type": "response.output_text.delta",
        "sequence_number": 2,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "delta": "hello",
    },
    {
        "type": "response.completed",
        "sequence_number": 3,
        "response": {
            **_BRIDGED_RESPONSE,
            "status": "completed",
            "output": [
                {
                    **_BRIDGED_MESSAGE,
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "hello", "annotations": []}],
                }
            ],
            "usage": dict(_BRIDGED_USAGE),
        },
    },
)
_BRIDGED_TOOL_EVENTS: Final = (
    {"type": "response.created", "sequence_number": 0, "response": {**_BRIDGED_RESPONSE, "output": []}},
    {
        "type": "response.output_item.added",
        "sequence_number": 1,
        "output_index": 0,
        "item": {**_BRIDGED_TOOL_CALL, "status": "in_progress", "arguments": ""},
    },
    {
        "type": "response.function_call_arguments.delta",
        "sequence_number": 2,
        "item_id": "fc_1",
        "output_index": 0,
        "delta": '{"city":"Berlin"}',
    },
    {
        "type": "response.completed",
        "sequence_number": 3,
        "response": {
            **_BRIDGED_RESPONSE,
            "status": "completed",
            "output": [{**_BRIDGED_TOOL_CALL, "status": "completed", "arguments": '{"city":"Berlin"}'}],
            "usage": dict(_BRIDGED_USAGE),
        },
    },
)


def _bridged_stream(
    events: Sequence[Mapping[str, object]], provider: str, sync_mode: bool, logging_obj: Logging
) -> CustomStreamWrapper:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    lines: Final = [f"data: {json.dumps(event)}" for event in events]
    logging_obj.model_call_details["custom_llm_provider"] = provider
    return CustomStreamWrapper(
        completion_stream=OpenAiResponsesToChatCompletionStreamIterator(
            streaming_response=iter(lines) if sync_mode else _as_async(iter(lines)), sync_stream=sync_mode
        ),
        model=_BRIDGED_MODEL,
        custom_llm_provider=provider,
        logging_obj=logging_obj,
    )


@pytest.mark.parametrize("provider", ["azure", "azure_ai", "openai"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_responses_bridged_text_stream_sets_the_model_on_every_chunk(
    provider: str, sync_mode: bool, logging_obj: Logging
) -> None:
    received: Final = await _collect(_bridged_stream(_BRIDGED_TEXT_EVENTS, provider, sync_mode, logging_obj), sync_mode)

    assert "".join(c.choices[0].delta.content or "" for c in received if c.choices) == "hello"
    assert [c.model for c in received] == [_BRIDGED_MODEL] * len(received), [c.model for c in received]


@pytest.mark.parametrize("provider", ["azure", "azure_ai", "openai"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_responses_bridged_tool_call_stream_sets_the_model_on_every_chunk(
    provider: str, sync_mode: bool, logging_obj: Logging
) -> None:
    received: Final = await _collect(_bridged_stream(_BRIDGED_TOOL_EVENTS, provider, sync_mode, logging_obj), sync_mode)
    tool_call_chunks: Final = [c for c in received if c.choices and c.choices[0].delta.tool_calls]

    assert tool_call_chunks, [c.choices[0].delta for c in received if c.choices]
    assert [c.choices[0].finish_reason for c in received if c.choices and c.choices[0].finish_reason] == [
        "tool_calls"
    ]
    assert [c.model for c in received] == [_BRIDGED_MODEL] * len(received), [c.model for c in received]


_BRIDGED_REFUSAL: Final = "I can't help with that."
_BRIDGED_REFUSAL_PART: Final = MappingProxyType({"type": "refusal", "refusal": _BRIDGED_REFUSAL})
_BRIDGED_REFUSAL_EVENTS: Final = (
    {"type": "response.created", "sequence_number": 0, "response": {**_BRIDGED_RESPONSE, "output": []}},
    {
        "type": "response.output_item.added",
        "sequence_number": 1,
        "output_index": 0,
        "item": {**_BRIDGED_MESSAGE, "status": "in_progress", "content": []},
    },
    *(
        {
            "type": "response.refusal.delta",
            "sequence_number": 2 + position,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": delta,
        }
        for position, delta in enumerate(("I can't ", "help ", "with that."))
    ),
    {
        "type": "response.refusal.done",
        "sequence_number": 5,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "refusal": _BRIDGED_REFUSAL,
    },
    {
        "type": "response.completed",
        "sequence_number": 6,
        "response": {
            **_BRIDGED_RESPONSE,
            "status": "completed",
            "output": [{**_BRIDGED_MESSAGE, "status": "completed", "content": [dict(_BRIDGED_REFUSAL_PART)]}],
            "usage": dict(_BRIDGED_USAGE),
        },
    },
)


@pytest.mark.parametrize("provider", ["azure", "azure_ai", "openai"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_responses_bridged_refusal_stream_reaches_the_client_once_as_content(
    provider: str, sync_mode: bool, logging_obj: Logging
) -> None:
    received: Final = await _collect(
        _bridged_stream(_BRIDGED_REFUSAL_EVENTS, provider, sync_mode, logging_obj), sync_mode
    )

    assert "".join(c.choices[0].delta.content or "" for c in received if c.choices) == _BRIDGED_REFUSAL
    assert [c.choices[0].finish_reason for c in received if c.choices and c.choices[0].finish_reason] == ["stop"]
    assert litellm.stream_chunk_builder(chunks=received).choices[0].message.content == _BRIDGED_REFUSAL


@pytest.mark.parametrize("provider", ["azure", "azure_ai"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_azure_stream_adopts_each_upstream_model_and_keeps_it_when_a_chunk_has_none(
    provider: str, sync_mode: bool, logging_obj: Logging
) -> None:
    upstream_models: Final = (None, "gpt-6.1-sol-2026-11-01", None, "")
    chunks: Final = [
        ModelResponseStream(
            model=upstream_model,
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content=f"part{index}"),
                    finish_reason="stop" if index == len(upstream_models) - 1 else None,
                )
            ],
        )
        for index, upstream_model in enumerate(upstream_models)
    ]
    logging_obj.model_call_details["custom_llm_provider"] = provider
    wrapper: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=chunks),
        model=_BRIDGED_MODEL,
        custom_llm_provider=provider,
        logging_obj=logging_obj,
    )

    received: Final = await _collect(wrapper, sync_mode)

    assert [(c.choices[0].delta.content, c.model) for c in received if c.choices and c.choices[0].delta.content] == [
        ("part0", _BRIDGED_MODEL),
        ("part1", "gpt-6.1-sol-2026-11-01"),
        ("part2", "gpt-6.1-sol-2026-11-01"),
        ("part3", ""),
    ]


def test_gemini_legacy_vertex_stop_finish_reason_normalised():
    """
    The legacy vertex_ai SDK streaming path sets finish_reason from a proto enum
    whose .name attribute is an uppercase string (e.g. "STOP", "MAX_TOKENS").
    Before the fix, received_finish_reason was stored as "STOP" which never
    matched "stop" in finish_reason_handler, silently breaking the tool_calls
    override.  After the fix, map_finish_reason() is applied so the value is
    always an OpenAI-normalised lowercase string.
    """
    wrapper = CustomStreamWrapper(
        completion_stream=None,
        model="gemini-1.5-pro",
        logging_obj=MagicMock(),
        custom_llm_provider="vertex_ai",
    )

    # Simulate a proto-like chunk: .candidates[0].finish_reason.name == "STOP"
    mock_finish_reason = MagicMock()
    mock_finish_reason.name = "STOP"
    mock_candidate = MagicMock()
    mock_candidate.finish_reason = mock_finish_reason
    mock_chunk = MagicMock()
    mock_chunk.candidates = [mock_candidate]
    # Ensure the chunk is not treated as a ModelResponseStream
    mock_chunk.__class__ = type("FakeProtoChunk", (), {})

    with patch("litellm.litellm_core_utils.streaming_handler.proto", create=True):
        wrapper.chunk_creator(chunk=mock_chunk)

    assert wrapper.received_finish_reason == "stop", (
        f"Expected 'stop' but got {wrapper.received_finish_reason!r}. "
        "map_finish_reason() was not applied to the Gemini enum name."
    )


def test_gemini_legacy_vertex_tool_calls_finish_reason_with_stop_enum():
    """
    When Gemini emits finish_reason STOP alongside tool-call content, the final
    chunk must report finish_reason='tool_calls'.  This requires that the raw
    "STOP" enum name is first normalised to lowercase "stop" by map_finish_reason()
    so that finish_reason_handler's equality check fires correctly.
    """
    wrapper = CustomStreamWrapper(
        completion_stream=None,
        model="gemini-1.5-pro",
        logging_obj=MagicMock(),
        custom_llm_provider="vertex_ai",
    )

    mock_finish_reason = MagicMock()
    mock_finish_reason.name = "STOP"
    mock_candidate = MagicMock()
    mock_candidate.finish_reason = mock_finish_reason
    mock_chunk = MagicMock()
    mock_chunk.candidates = [mock_candidate]
    mock_chunk.__class__ = type("FakeProtoChunk", (), {})

    with patch("litellm.litellm_core_utils.streaming_handler.proto", create=True):
        wrapper.chunk_creator(chunk=mock_chunk)

    # Signal that tool_calls were present in the stream
    wrapper.tool_call = True

    final = wrapper.finish_reason_handler()
    assert final.choices[0].finish_reason == "tool_calls", (
        f"Expected 'tool_calls' but got {final.choices[0].finish_reason!r}. "
        "STOP enum was not normalised through map_finish_reason()."
    )


@pytest.mark.parametrize(
    "finish_reason", ["stop", "tool_calls", "length", "content_filter"]
)
def test_chunk_creator_passes_through_model_response_stream(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
    finish_reason: str,
):
    """
    chunk_creator must pass ModelResponseStream chunks from custom providers
    straight through and preserve finish_reason exactly — not force-cast to GChunk.
    Regression test for issue #27389.
    """
    initialized_custom_stream_wrapper.custom_llm_provider = "my-custom-provider"
    litellm._custom_providers.append("my-custom-provider")

    chunk = ModelResponseStream(
        id="test-id",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(content="Hello", role="assistant"),
                finish_reason=finish_reason,
            )
        ],
    )

    result = initialized_custom_stream_wrapper.chunk_creator(chunk=chunk)

    litellm._custom_providers.remove("my-custom-provider")

    assert result is not None
    assert initialized_custom_stream_wrapper.received_finish_reason == finish_reason


def test_chunk_creator_drops_empty_finish_chunk(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    A ModelResponseStream chunk with finish_reason but no content should return
    None so finish_reason_handler() synthesises the final chunk — mirrors GChunk
    behaviour via is_chunk_non_empty.
    """
    initialized_custom_stream_wrapper.custom_llm_provider = "my-custom-provider"
    litellm._custom_providers.append("my-custom-provider")

    chunk = ModelResponseStream(
        id="test-id",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(content=""),
                finish_reason="stop",
            )
        ],
    )

    result = initialized_custom_stream_wrapper.chunk_creator(chunk=chunk)

    litellm._custom_providers.remove("my-custom-provider")

    assert result is None
    assert initialized_custom_stream_wrapper.received_finish_reason == "stop"


def test_chunk_creator_stops_iteration_on_trailing_chunk(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    After received_finish_reason is set, any empty trailing chunk (e.g. provider
    metadata flush) must raise StopIteration to end the stream cleanly.
    """
    initialized_custom_stream_wrapper.custom_llm_provider = "my-custom-provider"
    initialized_custom_stream_wrapper.received_finish_reason = "stop"
    litellm._custom_providers.append("my-custom-provider")

    trailing_chunk = ModelResponseStream(
        id="test-id",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(content=None),
                finish_reason="stop",
            )
        ],
    )

    with pytest.raises(StopIteration):
        initialized_custom_stream_wrapper.chunk_creator(chunk=trailing_chunk)

    litellm._custom_providers.remove("my-custom-provider")


def test_chunk_creator_strips_finish_reason_from_content_chunk(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    When content and finish_reason arrive in the same chunk, finish_reason must be
    stripped so finish_reason_handler() emits it on the synthetic terminal chunk —
    preventing two terminal chunks (double finish_reason bug).
    """
    initialized_custom_stream_wrapper.custom_llm_provider = "my-custom-provider"
    litellm._custom_providers.append("my-custom-provider")

    chunk = ModelResponseStream(
        id="test-id",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(content="Hello"),
                finish_reason="stop",
            )
        ],
    )

    result = initialized_custom_stream_wrapper.chunk_creator(chunk=chunk)

    litellm._custom_providers.remove("my-custom-provider")

    assert result is not None
    assert (
        result.choices[0].finish_reason is None
    ), "finish_reason must be stripped from content chunks to avoid double terminal chunks"
    assert initialized_custom_stream_wrapper.received_finish_reason == "stop"


def test_chunk_creator_tool_calls_not_dropped_on_finish(
    initialized_custom_stream_wrapper: CustomStreamWrapper,
):
    """
    A terminal chunk with finish_reason="tool_calls" and delta.tool_calls must NOT
    be silently dropped — tool_calls counts as content so the chunk is passed through
    (with finish_reason stripped) rather than returning None.
    """
    from litellm.types.utils import ChatCompletionDeltaToolCall, Function

    initialized_custom_stream_wrapper.custom_llm_provider = "my-custom-provider"
    litellm._custom_providers.append("my-custom-provider")

    chunk = ModelResponseStream(
        id="test-id",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(
                    content=None,
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            id="call_abc",
                            function=Function(
                                name="get_weather", arguments='{"city":"NYC"}'
                            ),
                            type="function",
                            index=0,
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
    )

    result = initialized_custom_stream_wrapper.chunk_creator(chunk=chunk)

    litellm._custom_providers.remove("my-custom-provider")

    assert result is not None, "tool_calls chunk must not be dropped"
    assert result.choices[0].delta.tool_calls is not None
    assert result.choices[0].finish_reason is None
    assert initialized_custom_stream_wrapper.received_finish_reason == "tool_calls"


def test_record_partial_usage_for_failure_stashes_usage_and_cost():
    """A stream that breaks mid-flight must surface the usage assembled from the
    chunks already delivered, plus its cost, on the logging object so the
    failure handler records the real partial spend instead of zero.
    """
    logging_obj = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="partial-usage-1",
        function_id="1245",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "openai"

    wrapper = CustomStreamWrapper(
        completion_stream=None,
        model="gpt-4o-mini",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )
    wrapper.chunks = [
        ModelResponseStream(
            id="chatcmpl-partial-1",
            created=1742056047,
            model="gpt-4o-mini",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        content="The Roman Empire began when", role="assistant"
                    ),
                )
            ],
            usage=Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31),
        )
    ]

    wrapper._record_partial_usage_for_failure()

    stashed = logging_obj.model_call_details["combined_usage_object"]
    assert stashed.prompt_tokens == 30
    assert stashed.completion_tokens == 1
    assert stashed.total_tokens == 31
    assert isinstance(logging_obj.model_call_details["response_cost"], float)


class _FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: tuple[tuple[int, int], ...] = ()
        self.logged: asyncio.Event = asyncio.Event()

    async def async_log_failure_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        payload: Final = TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"])
        self.failures = (*self.failures, (payload["prompt_tokens"], payload["completion_tokens"]))
        self.logged.set()


@pytest.mark.asyncio
async def test_log_stream_failure_bills_the_dropped_attempt_even_after_the_router_discards_its_usage() -> None:
    """The dropped attempt's failure log is queued, and the router discards the stashed usage as it opens the
    fallback hop before that log runs. The log must still bill what the dropped attempt consumed, and the shared
    logging object must not be marked as already failed, since the hop's own failure still has to reach the
    integrations."""
    recorder: Final = _FailureRecorder()
    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="completion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="partial-usage-copy",
        function_id="1245",
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.model_call_details["custom_llm_provider"] = "openai"
    wrapper: Final = CustomStreamWrapper(
        completion_stream=None,
        model="gpt-5.6",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )
    wrapper.chunks = [
        ModelResponseStream(
            id="chatcmpl-partial-copy",
            created=1742056047,
            model="gpt-5.6",
            object="chat.completion.chunk",
            choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="The", role="assistant"))],
            usage=Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31),
        )
    ]

    with pytest.raises(MidStreamFallbackError):
        await wrapper._log_stream_failure_and_raise(httpx.ReadError("connection dropped"))
    logging_obj.carry_failed_attempt_usage()
    await asyncio.wait_for(recorder.logged.wait(), timeout=10)

    assert recorder.failures == ((30, 1),)
    assert logging_obj.model_call_details.get("has_logged_async_failure") is not True


def test_record_partial_usage_for_failure_noop_without_chunks():
    """With no chunks delivered there is nothing billed to recover, so the
    failure stash must stay absent and not force a zero-usage row.
    """
    logging_obj = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="partial-usage-2",
        function_id="1245",
    )
    wrapper = CustomStreamWrapper(
        completion_stream=None,
        model="gpt-4o-mini",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )
    wrapper.chunks = []

    wrapper._record_partial_usage_for_failure()

    assert "combined_usage_object" not in logging_obj.model_call_details


def _wrapper_with_partial_chunks(
    chunk_model: str,
    usage: Optional[Usage] = None,
    model: str = "gpt-4o-mini",
    custom_llm_provider: str = "openai",
    failure_callbacks: Optional[list[str | Callable[..., object] | CustomLogger]] = None,
) -> tuple[CustomStreamWrapper, Logging]:
    logging_obj = Logging(
        model=model,
        messages=[{"role": "user", "content": "Tell me a long story"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="partial-usage-alias",
        function_id="1245",
        dynamic_async_failure_callbacks=failure_callbacks,
    )
    logging_obj.model_call_details["custom_llm_provider"] = custom_llm_provider
    logging_obj.optional_params = {}
    wrapper = CustomStreamWrapper(
        completion_stream=None,
        model=model,
        logging_obj=logging_obj,
        custom_llm_provider=custom_llm_provider,
    )
    wrapper.chunks = [
        ModelResponseStream(
            id="chatcmpl-partial-alias-1",
            created=1742056047,
            model=chunk_model,
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        content="The Roman Empire began when", role="assistant"
                    ),
                )
            ],
            usage=usage,
        )
    ]
    return wrapper, logging_obj


def _recorded_token_counts(logging_obj: Logging) -> tuple[int, int, int] | None:
    recorded: Final[object] = logging_obj.model_call_details.get("combined_usage_object")
    if not isinstance(recorded, Usage):
        return None
    return (recorded.prompt_tokens, recorded.completion_tokens, recorded.total_tokens)


@pytest.mark.parametrize("margin", ({}, {"global": {"fixed_amount": 0.001}}))
@pytest.mark.parametrize("provider", ("openai", "anthropic"))
def test_interrupted_stream_without_reported_usage_logs_the_usage_a_zero_usage_report_logs_when_counting_disabled(
    monkeypatch: pytest.MonkeyPatch, margin: dict[str, dict[str, float]], provider: str
) -> None:
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    monkeypatch.setattr(litellm, "cost_margin_config", margin)
    unreported, unreported_logging = _wrapper_with_partial_chunks(chunk_model="gpt-4o-mini", custom_llm_provider=provider)
    reported, reported_logging = _wrapper_with_partial_chunks(
        chunk_model="gpt-4o-mini",
        usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        custom_llm_provider=provider,
    )

    unreported._record_partial_usage_for_failure()
    reported._record_partial_usage_for_failure()

    logged: Final = tuple(
        (logging.model_call_details.get("combined_usage_object"), logging.model_call_details.get("response_cost"))
        for logging in (unreported_logging, reported_logging)
    )
    assert all(isinstance(usage, Usage) for usage, _ in logged)
    assert logged[0] == logged[1]


@pytest.mark.parametrize(
    "expected_tokens",
    (
        None,
        5,
        0,
    ),
)
@pytest.mark.parametrize("provider", ("openai", "anthropic", "bedrock"))
def test_interrupted_chat_stream_only_recovers_available_usage_when_counting_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
    expected_tokens: int | None,
    provider: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    reported: Final = (
        Usage(prompt_tokens=0, completion_tokens=expected_tokens, total_tokens=expected_tokens)
        if expected_tokens is not None
        else None
    )
    wrapper, logging_obj = _wrapper_with_partial_chunks(
        chunk_model="gpt-4o-mini",
        usage=reported,
        custom_llm_provider=provider,
    )

    wrapper._record_partial_usage_for_failure()

    recovered: Final[object] = logging_obj.model_call_details.get("combined_usage_object")
    assert isinstance(recovered, Usage)
    assert recovered.completion_tokens == (expected_tokens or 0)


@pytest.mark.parametrize("has_placeholder", (False, True))
@pytest.mark.parametrize("disable_counting", (False, True))
def test_interrupted_chat_preserves_provider_usage_kept_in_chunk_metadata(
    monkeypatch: pytest.MonkeyPatch,
    has_placeholder: bool,
    disable_counting: bool,
) -> None:
    from litellm.litellm_core_utils.hidden_params import set_hidden_param
    from litellm.types.utils import UnreportedUsage

    monkeypatch.setattr(litellm, "disable_token_counter", disable_counting)
    wrapper, logging_obj = _wrapper_with_partial_chunks(
        chunk_model="gpt-4o-mini",
        custom_llm_provider="anthropic",
    )
    chunk: Final = wrapper.chunks[0]
    chunk.usage = UnreportedUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0) if has_placeholder else None
    set_hidden_param(chunk, "usage", Usage(prompt_tokens=4, completion_tokens=6, total_tokens=10))

    wrapper._record_partial_usage_for_failure()

    recovered: Final[object] = logging_obj.model_call_details.get("combined_usage_object")
    assert isinstance(recovered, Usage)
    assert (recovered.prompt_tokens, recovered.completion_tokens, recovered.total_tokens) == (4, 6, 10)


@pytest.mark.parametrize(
    "delta_kwargs",
    (
        {"reasoning_content": "step by step"},
        {"tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{}"}}]},
    ),
)
def test_interrupted_chat_skips_rebuild_for_reasoning_and_tool_streams_when_counting_disabled(
    monkeypatch: pytest.MonkeyPatch,
    delta_kwargs: dict[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    wrapper, logging_obj = _wrapper_with_partial_chunks(chunk_model="gpt-4o-mini", custom_llm_provider="openai")
    wrapper._accumulate_streamed_delta(delta_kwargs)
    assert wrapper._emitted_disqualifying_content is True

    def fail_builder(*_args: object, **_kwargs: object) -> object:  # kwargs-ok: spies on untyped builder signature
        raise AssertionError("stream_chunk_builder should not run without provider usage")

    monkeypatch.setattr(litellm, "stream_chunk_builder", fail_builder)
    wrapper._record_partial_usage_for_failure()

    assert _recorded_token_counts(logging_obj) == (0, 0, 0)


@pytest.mark.parametrize(
    ("margin_scope", "expected_cost", "call_type"),
    (("openai", 0.001, "acompletion"), ("anthropic", 0.0, "aresponses"), ("global", 0.001, "anthropic_messages")),
)
def test_interrupted_stream_bills_the_fixed_margin_without_rebuilding_when_counting_disabled(
    monkeypatch: pytest.MonkeyPatch, margin_scope: str, expected_cost: float, call_type: str
) -> None:
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    monkeypatch.setattr(litellm, "cost_margin_config", {margin_scope: {"fixed_amount": 0.001}})
    wrapper, logging_obj = _wrapper_with_partial_chunks(chunk_model="gpt-4o-mini", custom_llm_provider="openai")
    logging_obj.call_type = call_type

    def fail_builder(*_args: object, **_kwargs: object) -> object:  # kwargs-ok: spies on untyped builder signature
        raise AssertionError("stream_chunk_builder should not run without provider usage")

    monkeypatch.setattr(litellm, "stream_chunk_builder", fail_builder)
    wrapper._record_partial_usage_for_failure()

    assert _recorded_token_counts(logging_obj) == (0, 0, 0)
    assert logging_obj.model_call_details.get("response_cost") == pytest.approx(expected_cost)


@pytest.mark.parametrize(
    ("source", "pricing_entry", "expects_cost"),
    (
        ("custom_model_info", {"input_cost_per_second": 0.05}, True),
        ("custom_model_info", {"input_cost_per_token": 0.001, "input_cost_per_second": 0.05}, False),
        ("catalog", {"output_cost_per_second": 0.02, "mode": "chat"}, True),
        ("pricing_provider", {"output_cost_per_second": 0.05, "mode": "chat"}, True),
        ("character_catalog", {"input_cost_per_character": 0.001, "output_cost_per_character": 0.002, "mode": "chat"}, True),
    ),
)
def test_interrupted_chat_preserves_per_second_model_pricing_when_counting_disabled(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    pricing_entry: dict[str, object],
    expects_cost: bool,
) -> None:
    model_name: Final = "per-second-test-model"
    provider: Final = "vertex_ai" if source == "character_catalog" else "openai"
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    wrapper, logging_obj = _wrapper_with_partial_chunks(
        chunk_model=model_name,
        model=model_name,
        custom_llm_provider=provider,
    )
    logging_obj.model_call_details.update(start_time=1.0, end_time=3.0)
    if source == "custom_model_info":
        logging_obj.set_per_call_pricing(pricing_entry, False)  # pyright: ignore[reportArgumentType]  # partial test ModelInfo
        logging_obj.litellm_params = {"metadata": {"model_info": pricing_entry}}
    elif source == "pricing_provider":
        monkeypatch.setitem(litellm.model_cost, f"custom_provider/{model_name}", pricing_entry)
        logging_obj.litellm_params = {"metadata": {"model_info": {"pricing_provider": "custom_provider"}}}
    elif source == "character_catalog":
        monkeypatch.setitem(litellm.model_cost, f"vertex_ai/{model_name}", pricing_entry)
    else:
        monkeypatch.setitem(litellm.model_cost, model_name, pricing_entry)

    wrapper._record_partial_usage_for_failure()

    cost: Final = logging_obj.model_call_details.get("response_cost")
    if expects_cost:
        assert isinstance(cost, float) and cost > 0
    else:
        assert cost == 0


@pytest.mark.parametrize("as_dict_chunk", (False, True))
def test_interrupted_chat_preserves_citation_search_cost_without_web_search_options(
    monkeypatch: pytest.MonkeyPatch, as_dict_chunk: bool
) -> None:
    model_name: Final = "default-search-test-model"
    expected_search_cost: Final = 0.025
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    monkeypatch.setattr(litellm, "cost_margin_config", {})
    monkeypatch.setitem(
        litellm.model_cost,
        model_name,
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "search_context_cost_per_query": {"search_context_size_medium": expected_search_cost},
        },
    )
    wrapper, logging_obj = _wrapper_with_partial_chunks(
        chunk_model=model_name,
        model=model_name,
        custom_llm_provider="openai",
    )
    annotations: Final = [
        {
            "type": "url_citation",
            "url_citation": {"url": "https://example.com", "title": "Example", "start_index": 0, "end_index": 7},
        }
    ]
    if as_dict_chunk:
        wrapper.chunks = [
            {
                "id": "chatcmpl-test",
                "created": 1,
                "model": model_name,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "finish_reason": None, "delta": {"content": "Example", "annotations": annotations}}],
            }
        ]
    else:
        wrapper.chunks[0].choices[0].delta.annotations = annotations

    wrapper._record_partial_usage_for_failure()

    assert logging_obj.model_call_details.get("response_cost") == pytest.approx(expected_search_cost)


def test_interrupted_chat_uses_local_pricing_for_a_catalog_model(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    model: Final = "stream-model-info-test/catalog-model"
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    monkeypatch.setitem(litellm.model_cost, f"huggingface/{model}", {"litellm_provider": "huggingface", "mode": "chat"})
    wrapper, logging_obj = _wrapper_with_partial_chunks(
        chunk_model=model, model=model, custom_llm_provider="huggingface"
    )
    remote_config: Final = respx_mock.get(f"https://huggingface.co/{model}/raw/main/config.json").respond(
        json={"max_position_embeddings": 512}
    )

    wrapper._record_partial_usage_for_failure()

    assert _recorded_token_counts(logging_obj) == (0, 0, 0)
    assert not remote_config.called


async def test_async_chat_stream_failure_keeps_cold_model_info_http_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    model: Final = "stream-model-info-test/cold-chat"
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    monkeypatch.setattr(litellm, "cost_margin_config", {})
    wrapper, logging_obj = _wrapper_with_partial_chunks(
        chunk_model=model, model=model, custom_llm_provider="huggingface"
    )
    event_loop_thread: Final = threading.get_ident()
    fetch_threads: Final = queue.SimpleQueue[int]()

    def fetch_model_config(_request: httpx.Request) -> httpx.Response:
        fetch_threads.put(threading.get_ident())
        return httpx.Response(200, json={"max_position_embeddings": 512})

    route: Final = respx_mock.get(f"https://huggingface.co/{model}/raw/main/config.json").mock(
        side_effect=fetch_model_config
    )

    async def interrupted_stream() -> AsyncIterator[None]:
        yield None
        raise httpx.ReadError("upstream stream closed")

    wrapper.completion_stream = interrupted_stream()
    with pytest.raises(MidStreamFallbackError):
        await anext(wrapper)
    await wrapper.wait_for_failure_logging(timeout=10)

    assert route.called
    assert fetch_threads.get_nowait() != event_loop_thread


async def _cancel_with_task_cancel(dispatch: Callable[[], Awaitable[None]], building: threading.Event) -> None:
    request: Final = asyncio.create_task(dispatch())
    assert await asyncio.to_thread(building.wait, 10)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request


async def _cancel_with_cancel_scope(dispatch: Callable[[], Awaitable[None]], building: threading.Event) -> None:
    async with anyio.create_task_group() as request:
        request.start_soon(dispatch)
        assert await asyncio.to_thread(building.wait, 10)
        request.cancel_scope.cancel()


@pytest.mark.parametrize(
    "cancel_request",
    (_cancel_with_task_cancel, _cancel_with_cancel_scope),
    ids=("task-cancel", "anyio-cancel-scope"),
)
async def test_client_cancel_during_threaded_partial_usage_logs_the_failure_with_its_usage(
    monkeypatch: pytest.MonkeyPatch,
    cancel_request: Callable[[Callable[[], Awaitable[None]], threading.Event], Awaitable[None]],
) -> None:
    monkeypatch.setattr(litellm, "disable_token_counter", True)
    recorder: Final = _FailureRecorder()
    wrapper, _logging_obj = _wrapper_with_partial_chunks(
        chunk_model="gpt-4o-mini",
        usage=Usage(prompt_tokens=11, completion_tokens=1, total_tokens=12),
        failure_callbacks=[recorder],
    )
    building: Final = threading.Event()
    build_chunks: Final = litellm.stream_chunk_builder

    def slow_builder(*args: object, **kwargs: object) -> object:  # kwargs-ok: spies on untyped builder signature
        building.set()
        time.sleep(0.3)
        return build_chunks(*args, **kwargs)

    monkeypatch.setattr(litellm, "stream_chunk_builder", slow_builder)

    await cancel_request(
        lambda: wrapper._dispatch_stream_failure(httpx.ReadError("upstream stream closed"), "traceback"), building
    )
    await asyncio.wait_for(recorder.logged.wait(), timeout=10)

    assert recorder.failures == ((11, 1),)


def test_record_partial_usage_for_failure_prices_alias_restamped_chunks_at_real_model():
    wrapper, logging_obj = _wrapper_with_partial_chunks(
        chunk_model="bedrock-claude-opus-5",
        usage=Usage(prompt_tokens=40, completion_tokens=5, total_tokens=45),
        model="us.anthropic.claude-opus-5",
        custom_llm_provider="bedrock",
    )
    assert "bedrock/bedrock-claude-opus-5" not in litellm.model_cost

    wrapper._record_partial_usage_for_failure()

    stashed = logging_obj.model_call_details["combined_usage_object"]
    assert stashed.completion_tokens == 5
    rates = litellm.model_cost["us.anthropic.claude-opus-5"]
    expected = 40 * rates["input_cost_per_token"] + 5 * rates["output_cost_per_token"]
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(expected)


def test_record_partial_usage_for_failure_counts_prompt_tokens_from_request_messages():
    wrapper, logging_obj = _wrapper_with_partial_chunks(chunk_model="my-public-alias")

    wrapper._record_partial_usage_for_failure()

    stashed = logging_obj.model_call_details["combined_usage_object"]
    assert stashed.prompt_tokens > 0


def test_record_partial_usage_for_failure_backfills_missing_cache_fields():
    wrapper, logging_obj = _wrapper_with_partial_chunks(chunk_model="gpt-4o-mini")

    wrapper._record_partial_usage_for_failure()

    stashed = logging_obj.model_call_details["combined_usage_object"]
    assert stashed.cache_creation_input_tokens == 0
    assert stashed.cache_read_input_tokens == 0
    assert stashed.prompt_tokens_details is not None
    assert stashed.prompt_tokens_details.cached_tokens == 0


def test_record_partial_usage_for_failure_prices_corrected_model_not_chunk_model():
    wrapper, logging_obj = _wrapper_with_partial_chunks(
        chunk_model="claude-opus-5",
        usage=Usage(prompt_tokens=40, completion_tokens=5, total_tokens=45),
        model="gpt-4o-mini",
        custom_llm_provider="openai",
    )

    wrapper._record_partial_usage_for_failure()

    rates = litellm.model_cost["gpt-4o-mini"]
    expected = 40 * rates["input_cost_per_token"] + 5 * rates["output_cost_per_token"]
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(expected)


def test_record_partial_usage_for_failure_carries_up_openai_style_cached_tokens():
    recovered = Usage(
        prompt_tokens=1000,
        completion_tokens=10,
        total_tokens=1010,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=500),
    )
    wrapper, logging_obj = _wrapper_with_partial_chunks(
        chunk_model="gpt-4o-mini", usage=recovered
    )

    wrapper._record_partial_usage_for_failure()

    stashed = logging_obj.model_call_details["combined_usage_object"]
    assert stashed.cache_read_input_tokens == 500
    assert stashed.cache_creation_input_tokens == 0


def test_record_partial_usage_for_failure_keeps_cache_values_recovered_from_chunks():
    recovered = Usage(
        prompt_tokens=40,
        completion_tokens=5,
        total_tokens=45,
        cache_read_input_tokens=7,
        cache_creation_input_tokens=3,
    )
    wrapper, logging_obj = _wrapper_with_partial_chunks(
        chunk_model="gpt-4o-mini", usage=recovered
    )

    wrapper._record_partial_usage_for_failure()

    stashed = logging_obj.model_call_details["combined_usage_object"]
    assert stashed.cache_read_input_tokens == 7
    assert stashed.cache_creation_input_tokens == 3
    assert stashed.prompt_tokens_details is not None
    assert stashed.prompt_tokens_details.cached_tokens == 7


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_stream_chunk_builder_raise_at_end_of_stream_still_recovers_usage(
    sync_mode,
):
    """stream_chunk_builder re-raises (as APIError) on large agentic tool-use
    streams. That raise originates inside the except-StopIteration handler, so
    before the fix it escaped __next__/__anext__ and the request was dropped from
    SpendLogs while the provider billed the tokens. The wrapper must catch it and
    recover usage from the raw chunks so cost is still tracked."""
    final_usage_block = Usage(
        completion_tokens=392, prompt_tokens=1799, total_tokens=2191
    )
    final_chunk = ModelResponseStream(
        id="chatcmpl-raise-test",
        created=1742056047,
        model=None,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="", role="assistant"),
            )
        ],
        usage=final_usage_block,
    )
    test_chunks = bedrock_chunks + [final_chunk]

    logging_obj = Logging(
        model="bedrock/claude-haiku-4-5-20251001-v1:0",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="raise-test",
        function_id="1245",
    )

    response = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=test_chunks),
        model="bedrock/claude-haiku-4-5-20251001-v1:0",
        custom_llm_provider="bedrock",
        logging_obj=logging_obj,
        stream_options={"include_usage": True},
    )

    seen_usage = []
    with patch.object(
        litellm,
        "stream_chunk_builder",
        side_effect=Exception("simulated assembly failure"),
    ):
        # before the fix this raised and dropped the request; it must not raise now
        if sync_mode:
            for chunk in response:
                if getattr(chunk, "usage", None) is not None:
                    seen_usage.append(chunk.usage)
        else:
            async for chunk in response:
                if getattr(chunk, "usage", None) is not None:
                    seen_usage.append(chunk.usage)

    assert any(
        u.total_tokens == final_usage_block.total_tokens for u in seen_usage
    ), "usage recovered from raw chunks was not emitted after stream_chunk_builder raised"


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_stream_chunk_builder_raise_and_usage_recovery_failure_does_not_crash(
    sync_mode,
):
    """If end-of-stream assembly raises AND best-effort usage recovery from the raw
    chunks also fails, the stream must still complete cleanly rather than propagate
    the exception to the consumer."""
    from litellm.litellm_core_utils import streaming_handler as sh_module

    final_chunk = ModelResponseStream(
        id="chatcmpl-raise-recover-fail",
        created=1742056047,
        model=None,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="", role="assistant"),
            )
        ],
        usage=Usage(completion_tokens=1, prompt_tokens=1, total_tokens=2),
    )

    response = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=bedrock_chunks + [final_chunk]
        ),
        model="bedrock/claude-haiku-4-5-20251001-v1:0",
        custom_llm_provider="bedrock",
        logging_obj=Logging(
            model="bedrock/claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "Hey"}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="raise-recover-fail",
            function_id="1245",
        ),
        stream_options={"include_usage": True},
    )

    with (
        patch.object(
            litellm, "stream_chunk_builder", side_effect=Exception("assembly failed")
        ),
        patch.object(
            sh_module, "calculate_total_usage", side_effect=Exception("recovery failed")
        ),
    ):
        # must not raise even though both assembly and recovery fail
        if sync_mode:
            chunks = [c for c in response]
        else:
            chunks = [c async for c in response]

    assert len(chunks) > 0


class TransportErrorAfterChunksIterator:
    """Yields the given chunks, then raises the given exception once, then StopAsyncIteration."""

    def __init__(self, model_responses, exception):
        self.model_responses = model_responses
        self.exception = exception
        self.index = 0
        self.raised = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.index < len(self.model_responses):
            chunk = self.model_responses[self.index]
            self.index += 1
            return chunk
        if not self.raised:
            self.raised = True
            raise self.exception
        raise StopAsyncIteration

    def __iter__(self):
        return self

    def __next__(self):
        if self.index < len(self.model_responses):
            chunk = self.model_responses[self.index]
            self.index += 1
            return chunk
        if not self.raised:
            self.raised = True
            raise self.exception
        raise StopIteration


def _reset_test_chunk(
    content: Optional[str] = None, finish_reason: Optional[str] = None, index: int = 0
) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-reset-test",
        created=1783458104,
        model="stub-model",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=index,
                delta=Delta(content=content),
                finish_reason=finish_reason,
            )
        ],
    )


@pytest.mark.asyncio
async def test_transport_read_error_after_finish_reason_ends_stream_gracefully(
    logging_obj: Logging,
):
    """A trailing connection reset after the provider's finish chunk must not fail the stream."""
    import httpx

    completion_stream = TransportErrorAfterChunksIterator(
        model_responses=[
            _reset_test_chunk(content="Hello"),
            _reset_test_chunk(finish_reason="stop"),
        ],
        exception=httpx.ReadError("Response payload is not completed"),
    )
    response = CustomStreamWrapper(
        completion_stream=completion_stream,
        model="hosted_vllm/stub-model",
        custom_llm_provider="hosted_vllm",
        logging_obj=logging_obj,
    )

    chunks = [chunk async for chunk in response]

    finish_reasons = [
        chunk.choices[0].finish_reason
        for chunk in chunks
        if chunk.choices and chunk.choices[0].finish_reason
    ]
    contents = [
        chunk.choices[0].delta.content
        for chunk in chunks
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content
    ]
    assert finish_reasons == ["stop"]
    assert contents == ["Hello"]


@pytest.mark.asyncio
async def test_transport_read_error_after_finish_reason_warns_operators(
    logging_obj: Logging,
    caplog: pytest.LogCaptureFixture,
):
    import httpx

    response: Final = CustomStreamWrapper(
        completion_stream=TransportErrorAfterChunksIterator(
            model_responses=[_reset_test_chunk(content="Hello"), _reset_test_chunk(finish_reason="stop")],
            exception=httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
        ),
        model="hosted_vllm/stub-model",
        custom_llm_provider="hosted_vllm",
        logging_obj=logging_obj,
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        _ = [chunk async for chunk in response]

    warnings: Final = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any(
        "hosted_vllm" in message
        and "finish_reason=stop" in message
        and "RemoteProtocolError: peer closed connection without sending complete message body" in message
        for message in warnings
    )


@pytest.mark.asyncio
async def test_transport_read_error_before_finish_reason_raises(logging_obj: Logging):
    """A connection reset before any finish chunk must surface, never end as a clean stop.

    Regression test for silent empty/truncated HTTP 200 streams: the aiohttp
    transport used to swallow mid-stream connection resets, so the wrapper saw a
    clean end-of-stream and fabricated finish_reason "stop".
    """
    import httpx

    from litellm.exceptions import MidStreamFallbackError

    completion_stream = TransportErrorAfterChunksIterator(
        model_responses=[_reset_test_chunk(content="Hel")],
        exception=httpx.ReadError("Response payload is not completed"),
    )
    response = CustomStreamWrapper(
        completion_stream=completion_stream,
        model="hosted_vllm/stub-model",
        custom_llm_provider="hosted_vllm",
        logging_obj=logging_obj,
    )

    received = []
    async def _drain():
        async for chunk in response:
            received.append(chunk)

    with pytest.raises(MidStreamFallbackError):
        await _drain()

    fabricated_finish_reasons = [
        chunk.choices[0].finish_reason
        for chunk in received
        if chunk.choices and chunk.choices[0].finish_reason
    ]
    assert fabricated_finish_reasons == []


def _dropped_stream(
    logging_obj: Logging,
    chunks: Sequence[ModelResponseStream],
    error: Exception,
    stream_options: Optional[dict[str, bool]] = None,
    custom_llm_provider: str = "hosted_vllm",
) -> CustomStreamWrapper:
    return CustomStreamWrapper(
        completion_stream=TransportErrorAfterChunksIterator(model_responses=list(chunks), exception=error),
        model=f"{custom_llm_provider}/stub-model",
        custom_llm_provider=custom_llm_provider,
        logging_obj=logging_obj,
        stream_options=stream_options,
    )


def _content_by_choice(chunks: Sequence[ModelResponseStream]) -> dict[int, str]:
    content: Final[dict[int, str]] = defaultdict(str)
    for choice in chain.from_iterable(chunk.choices for chunk in chunks):
        content[choice.index] += choice.delta.content or ""
    return dict(content)


def _finish_reason_by_choice(chunks: Sequence[ModelResponseStream]) -> dict[int, str]:
    return {
        choice.index: choice.finish_reason
        for choice in chain.from_iterable(chunk.choices for chunk in chunks)
        if choice.finish_reason
    }


_ONE_CHOICE_FINISH_IN_ITS_OWN_CHUNK: Final = (_reset_test_chunk(content="Hello"), _reset_test_chunk(finish_reason="stop"))
_ONE_CHOICE_FINISH_WITH_CONTENT: Final = (_reset_test_chunk(content="Hello", finish_reason="stop"),)
_TWO_CHOICES_BOTH_FINISHED: Final = (
    _reset_test_chunk(content="Hello"),
    _reset_test_chunk(content="World", index=1),
    _reset_test_chunk(finish_reason="stop"),
    _reset_test_chunk(finish_reason="length", index=1),
)
_TWO_CHOICES_SECOND_UNFINISHED: Final = (
    _reset_test_chunk(content="Hello"),
    _reset_test_chunk(content="Wor", index=1),
    _reset_test_chunk(finish_reason="stop"),
)
_TWO_CHOICES_FIRST_UNFINISHED: Final = (
    _reset_test_chunk(content="Hel"),
    _reset_test_chunk(content="World", index=1),
    _reset_test_chunk(finish_reason="stop", index=1),
)


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadError("Response payload is not completed"),
        httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
    ],
    ids=["read_error", "remote_protocol_error"],
)
@pytest.mark.parametrize(
    ("upstream_chunks", "expected_content", "expected_finish_reasons"),
    [
        (_ONE_CHOICE_FINISH_IN_ITS_OWN_CHUNK, {0: "Hello"}, {0: "stop"}),
        (_ONE_CHOICE_FINISH_WITH_CONTENT, {0: "Hello"}, {0: "stop"}),
        (_TWO_CHOICES_BOTH_FINISHED, {0: "Hello", 1: "World"}, {0: "stop", 1: "length"}),
    ],
    ids=["finish_in_its_own_chunk", "finish_with_content", "two_choices_both_finished"],
)
def test_sync_connection_drop_after_every_choice_finished_ends_stream_normally(
    logging_obj: Logging,
    error: Exception,
    upstream_chunks: Sequence[ModelResponseStream],
    expected_content: dict[int, str],
    expected_finish_reasons: dict[int, str],
):
    received: Final = list(_dropped_stream(logging_obj, upstream_chunks, error))

    assert _content_by_choice(received) == expected_content
    assert _finish_reason_by_choice(received) == expected_finish_reasons


def test_sync_connection_drop_after_finish_reason_still_sends_the_usage_chunk(logging_obj: Logging):
    received: Final = list(
        _dropped_stream(
            logging_obj,
            _ONE_CHOICE_FINISH_IN_ITS_OWN_CHUNK,
            httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
            stream_options={"include_usage": True},
        )
    )

    usages: Final = [chunk.usage for chunk in received if getattr(chunk, "usage", None) is not None]
    assert _finish_reason_by_choice(received) == {0: "stop"}
    assert len(usages) == 1, received
    assert usages[0].completion_tokens > 0


_CUSTOM_PROVIDER_ONLY_CHOICE_AT_INDEX_ONE: Final = (
    _reset_test_chunk(content="Hello", index=1),
    _reset_test_chunk(finish_reason="stop", index=1),
)


def test_sync_connection_drop_after_custom_provider_finished_a_nonzero_choice_ends_stream_normally(
    logging_obj: Logging, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])

    received: Final = list(
        _dropped_stream(
            logging_obj,
            _CUSTOM_PROVIDER_ONLY_CHOICE_AT_INDEX_ONE,
            httpx.ReadError("connection dropped"),
            custom_llm_provider="my-custom-llm",
        )
    )

    assert "Hello" in _content_by_choice(received).values()
    assert "stop" in _finish_reason_by_choice(received).values()


def test_sync_connection_drop_after_custom_provider_finished_both_choices_ends_stream_normally(
    logging_obj: Logging, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])

    received: Final = list(
        _dropped_stream(
            logging_obj,
            _TWO_CHOICES_BOTH_FINISHED,
            httpx.ReadError("connection dropped"),
            custom_llm_provider="my-custom-llm",
        )
    )

    assert _content_by_choice(received) == {0: "Hello", 1: "World"}


def test_sync_connection_drop_with_an_unfinished_custom_provider_choice_raises(
    logging_obj: Logging, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "_custom_providers", ["my-custom-llm"])
    received: Final[list[ModelResponseStream]] = []

    with pytest.raises(MidStreamFallbackError):
        received.extend(
            _dropped_stream(
                logging_obj,
                _TWO_CHOICES_SECOND_UNFINISHED,
                httpx.ReadError("connection dropped"),
                custom_llm_provider="my-custom-llm",
            )
        )

    assert 1 not in _finish_reason_by_choice(received)


@pytest.mark.parametrize(
    ("upstream_chunks", "unfinished_choice"),
    [
        ((_reset_test_chunk(content="Hel"),), 0),
        (_TWO_CHOICES_SECOND_UNFINISHED, 1),
        (_TWO_CHOICES_FIRST_UNFINISHED, 0),
    ],
    ids=["no_finish_reason", "second_choice_unfinished", "first_choice_unfinished"],
)
def test_sync_connection_drop_before_every_choice_finished_raises(
    logging_obj: Logging, upstream_chunks: Sequence[ModelResponseStream], unfinished_choice: int
):
    received: Final[list[ModelResponseStream]] = []

    with pytest.raises(MidStreamFallbackError):
        received.extend(_dropped_stream(logging_obj, upstream_chunks, httpx.ReadError("connection dropped")))

    assert unfinished_choice not in _finish_reason_by_choice(received)


def test_sync_connection_drop_before_a_requested_choice_started_raises(logging_obj: Logging):
    logging_obj.optional_params = {"n": 2}
    received: Final[list[ModelResponseStream]] = []

    with pytest.raises(MidStreamFallbackError):
        received.extend(
            _dropped_stream(
                logging_obj,
                (_reset_test_chunk(content="Hello"), _reset_test_chunk(finish_reason="stop")),
                httpx.ReadError("connection dropped"),
            )
        )

    assert _finish_reason_by_choice(received) == {0: "stop"}


def test_openai_custom_tool_call_stream_deltas_survive_conversion(logging_obj: Logging):
    """
    Regression test: OpenAI chat completions custom tool calls stream as
    delta.tool_calls entries with a `custom` payload and NO `function` key.
    Delta() used to raise on those dicts and chunk_creator's except branch
    replaced the choice with an empty Delta, silently dropping the entire
    tool call from the client stream.
    """
    from openai.types.chat.chat_completion_chunk import ChatCompletionChunk

    from litellm.types.utils import ChatCompletionDeltaCustomToolCall

    raw_chunks = [
        {
            "id": "chatcmpl-custom",
            "object": "chat.completion.chunk",
            "created": 1784657671,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_TBs",
                                "type": "custom",
                                "custom": {"name": "ApplyPatch", "input": ""},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-custom",
            "object": "chat.completion.chunk",
            "created": 1784657671,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "custom": {"input": "*** Begin Patch\n"}}]},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-custom",
            "object": "chat.completion.chunk",
            "created": 1784657671,
            "model": "gpt-5.6",
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "custom": {"input": "*** End Patch\n"}}]},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-custom",
            "object": "chat.completion.chunk",
            "created": 1784657671,
            "model": "gpt-5.6",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    ]
    sdk_chunks = [ChatCompletionChunk.construct(**raw) for raw in raw_chunks]
    first_dumped = sdk_chunks[0].choices[0].model_dump()
    assert first_dumped["delta"]["tool_calls"][0]["custom"] == {"name": "ApplyPatch", "input": ""}

    wrapper = CustomStreamWrapper(
        completion_stream=iter(sdk_chunks),
        model="gpt-5.6",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
    )

    emitted = list(wrapper)
    tool_call_deltas = [
        chunk.choices[0].delta.tool_calls[0]
        for chunk in emitted
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.tool_calls
    ]
    assert len(tool_call_deltas) == 3
    assert isinstance(tool_call_deltas[0], ChatCompletionDeltaCustomToolCall)
    assert tool_call_deltas[0].id == "call_TBs"
    assert tool_call_deltas[0].type == "custom"
    assert tool_call_deltas[0].custom.name == "ApplyPatch"
    combined_input = "".join(tc.custom.input or "" for tc in tool_call_deltas)
    assert combined_input == "*** Begin Patch\n*** End Patch\n"
    finish_reasons = [chunk.choices[0].finish_reason for chunk in emitted if chunk.choices]
    assert "tool_calls" in finish_reasons


def test_sync_completion_never_stamps_correlation_context(monkeypatch):
    """wrapper() (the sync entry point) does not participate in
    request_correlation_in_logs at all: Logging.__init__() is called with
    supports_correlation_logging=False for every sync call, so
    trace_id_var/session_id_var are never touched, regardless of whether the
    caller passes litellm_trace_id/litellm_session_id or the call streams.

    This is a deliberate scoping decision, not an oversight: a plain OS
    thread has no per-call isolation the way an asyncio Task does, and a
    thread pool's worker threads are recycled across unrelated requests, so
    safely supporting this for the sync path needs its own restore mechanism
    with its own tests - tracked as a separate, follow-up piece of work.
    Async (acompletion/wrapper_async, the only path the proxy uses) is
    unaffected - see test_async_streaming_completion_does_not_reset_context_before_iteration."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    # Reset explicitly rather than asserting a clean slate - this must hold
    # regardless of what any other test left behind in these module-level
    # contextvars.
    trace_id_var.set("")
    session_id_var.set("")
    try:
        litellm.completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello there!",
            litellm_trace_id="should-never-appear",
            litellm_session_id="should-never-appear-either",
            num_retries=0,
        )
        assert trace_id_var.get() == ""
        assert session_id_var.get() == ""

        response = litellm.completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello there!",
            stream=True,
            litellm_trace_id="should-never-appear-stream",
            litellm_session_id="should-never-appear-stream-either",
            num_retries=0,
        )
        for _ in response:
            pass
        assert trace_id_var.get() == ""
        assert session_id_var.get() == ""
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_abandoned_sync_stream_cannot_contaminate_a_later_call_on_the_same_thread(monkeypatch):
    """The maintainer-reported blocking bug reproduced live in this session -
    request A starts a sync stream, consumes one chunk, abandons it; request
    B runs next on the same forced-reuse ThreadPoolExecutor worker - is now
    structurally impossible rather than merely restored-after-the-fact: since
    sync calls never stamp trace_id_var/session_id_var at all
    (supports_correlation_logging=False), there is nothing for request A to
    leave behind for request B to inherit."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)

    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=1)
    try:

        def call_a_abandon_stream():
            response = litellm.completion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "call A"}],
                mock_response="call A response",
                stream=True,
                litellm_session_id="SESSION-AAA",
                litellm_trace_id="TRACE-AAA",
                num_retries=0,
            )
            next(response)  # consume exactly one chunk, then abandon it

        def call_b_non_streaming():
            litellm.completion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "call B"}],
                mock_response="call B response",
                litellm_session_id="SESSION-BBB",
                litellm_trace_id="TRACE-BBB",
                num_retries=0,
            )
            return trace_id_var.get(), session_id_var.get()

        pool.submit(call_a_abandon_stream).result()
        ids_after_b = pool.submit(call_b_non_streaming).result()

        assert ids_after_b == ("", "")
    finally:
        pool.shutdown(wait=True)


@pytest.mark.asyncio
async def test_async_streaming_completion_does_not_reset_context_before_iteration(monkeypatch):
    """Same as above for wrapper_async()/acompletion()."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-async-stream")
    session_id_var.set("outer-session-async-stream")
    try:
        response = await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello there!",
            stream=True,
            litellm_session_id="async-streaming-call-session",
            num_retries=0,
        )
        assert session_id_var.get() == "async-streaming-call-session"

        async for _ in response:
            pass

        # Once the stream is genuinely exhausted, the *consuming* task's own
        # context must be restored - async_success_handler's own dispatch (via
        # asyncio.create_task) only fixes up its own detached task, not this one.
        assert session_id_var.get() == "outer-session-async-stream"
        assert trace_id_var.get() == "outer-trace-async-stream"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_stream_wrapper_del_restores_correlation_context(monkeypatch):
    """CustomStreamWrapper.__del__ is the best-effort fallback for an abandoned
    stream (caller never exhausts it, so the normal terminal-handler restore
    never fires). Testing this via real garbage collection is unreliable in
    practice - CPython's per-chunk logging submits work to a thread pool
    executor whose worker thread transiently holds its own reference to the
    wrapper (a bound method argument) until that task completes, so refcount
    doesn't reliably hit zero on a deterministic schedule even with polling.
    Call __del__ directly instead: it's a plain method, calling it early
    doesn't run actual finalization, and this exercises exactly the logic that
    real garbage collection would eventually trigger.
    """
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-abandoned")
    session_id_var.set("outer-session-abandoned")
    try:
        log_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="abandoned-stream-call",
            function_id="fn-abandoned-stream",
            kwargs={"litellm_session_id": "abandoned-stream-session"},
        )
        wrapper = CustomStreamWrapper(
            completion_stream=iter([]),
            model="gpt-3.5-turbo",
            logging_obj=log_obj,
        )
        wrapper.__del__()

        assert trace_id_var.get() == "outer-trace-abandoned"
        assert session_id_var.get() == "outer-session-abandoned"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_stream_wrapper_del_never_raises_with_broken_logging_obj():
    """__del__ runs during garbage collection, possibly at interpreter
    shutdown - it must never raise regardless of what's wrong with logging_obj,
    or Python prints an ignored "exception in __del__" warning and, worse,
    could mask the real error a caller is in the middle of handling."""

    class ExplodingLogging:
        model_call_details: dict = {}

        def _restore_correlation_context(self):
            raise RuntimeError("logging_obj is in a bad state")

    wrapper = CustomStreamWrapper(
        completion_stream=iter([]),
        model="gpt-3.5-turbo",
        logging_obj=ExplodingLogging(),
    )
    wrapper.__del__()  # must not raise


def test_stream_wrapper_del_does_not_clobber_a_newer_active_call(monkeypatch):
    """A delayed finalizer must never stomp a different, still-active call's
    context. If an abandoned stream's __del__ fires late - after a new call
    has already started in the same Task/thread and claimed the contextvars -
    unconditionally restoring the abandoned stream's own pre-call snapshot
    would corrupt the active call's subsequent log lines with stale ids."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-before-abandoned-call")
    session_id_var.set("outer-session-before-abandoned-call")
    try:
        abandoned_log_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="abandoned-stream-call",
            function_id="fn-abandoned-stream",
            kwargs={"litellm_session_id": "abandoned-stream-session"},
        )
        wrapper = CustomStreamWrapper(
            completion_stream=iter([]),
            model="gpt-3.5-turbo",
            logging_obj=abandoned_log_obj,
        )

        # A new, unrelated call starts in this same Task/thread before the
        # abandoned stream's __del__ ever fires, and claims the contextvars.
        Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="newer-active-call",
            function_id="fn-newer-active-call",
            kwargs={"litellm_session_id": "newer-active-session"},
        )
        assert trace_id_var.get() != abandoned_log_obj.litellm_trace_id
        assert session_id_var.get() == "newer-active-session"

        # The delayed finalizer for the abandoned stream must not clobber
        # the newer call's still-active ids.
        wrapper.__del__()

        assert trace_id_var.get() != abandoned_log_obj.litellm_trace_id
        assert session_id_var.get() == "newer-active-session"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_stream_wrapper_del_restores_when_own_session_id_needed_sanitizing(monkeypatch):
    """The __del__ guard must compare against the *sanitized* id actually
    stored in the contextvar, not the raw litellm_session_id/litellm_trace_id
    - set_session_id()/set_trace_id() strip control characters before
    storing, so a caller-supplied id containing e.g. a newline would never
    equal the raw attribute, and the guard would wrongly conclude some other
    call has claimed the context and skip cleanup forever."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-needs-sanitizing")
    session_id_var.set("outer-session-needs-sanitizing")
    try:
        raw_session_id = "abandoned\nsession\rwith-control-chars"
        log_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="abandoned-stream-needs-sanitizing",
            function_id="fn-abandoned-stream-needs-sanitizing",
            kwargs={"litellm_session_id": raw_session_id},
        )
        # Sanity: the contextvar holds the sanitized value, which differs
        # from the raw litellm_session_id this test constructed it with.
        assert session_id_var.get() != raw_session_id
        assert log_obj.litellm_session_id == raw_session_id

        wrapper = CustomStreamWrapper(
            completion_stream=iter([]),
            model="gpt-3.5-turbo",
            logging_obj=log_obj,
        )
        wrapper.__del__()

        assert trace_id_var.get() == "outer-trace-needs-sanitizing"
        assert session_id_var.get() == "outer-session-needs-sanitizing"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_stream_wrapper_next_keeps_context_active_through_synthesized_finish_reason_chunk(monkeypatch):
    """When the underlying stream ends without ever emitting an explicit
    finish_reason chunk, __next__ synthesizes one via finish_reason_handler()
    and returns it. That chunk is still this call's own data - the caller's
    own (application-level) log statements processing it run immediately
    after this return, in the same synchronous frame, so context must NOT be
    restored yet or those log lines would carry the wrong ids. A caller that
    keeps iterating (the common, non-early-break pattern) still gets a
    correct, deterministic restore on the very next __next__() call, since
    completion_stream is already exhausted and immediately re-raises
    StopIteration."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-finish-reason")
    session_id_var.set("outer-session-finish-reason")
    try:
        log_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="finish-reason-call",
            function_id="fn-finish-reason",
            kwargs={"litellm_session_id": "finish-reason-session"},
        )
        wrapper = CustomStreamWrapper(
            completion_stream=iter([]),
            model="gpt-3.5-turbo",
            logging_obj=log_obj,
        )
        assert trace_id_var.get() == log_obj.litellm_trace_id
        assert session_id_var.get() == "finish-reason-session"

        chunk = next(wrapper)

        assert chunk.choices[0].finish_reason is not None
        # Still this call's own ids - not restored yet.
        assert trace_id_var.get() == log_obj.litellm_trace_id
        assert session_id_var.get() == "finish-reason-session"

        # A caller that keeps iterating (doesn't break early) still gets a
        # deterministic restore right here, on the next real StopIteration.
        with pytest.raises(StopIteration):
            next(wrapper)
        assert trace_id_var.get() == "outer-trace-finish-reason"
        assert session_id_var.get() == "outer-session-finish-reason"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_stream_wrapper_del_cleans_up_after_synthesized_finish_reason_chunk(monkeypatch):
    """A caller that breaks immediately after seeing finish_reason (the
    early-break pattern) never triggers the next()-driven restore above - it
    relies on the best-effort __del__ guard instead, same as any other
    abandoned stream. The guard must still recognize this call's own
    (unrestored) ids as unclaimed and clean them up."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-finish-reason-del")
    session_id_var.set("outer-session-finish-reason-del")
    try:
        log_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="finish-reason-del-call",
            function_id="fn-finish-reason-del",
            kwargs={"litellm_session_id": "finish-reason-del-session"},
        )
        wrapper = CustomStreamWrapper(
            completion_stream=iter([]),
            model="gpt-3.5-turbo",
            logging_obj=log_obj,
        )

        chunk = next(wrapper)
        assert chunk.choices[0].finish_reason is not None

        wrapper.__del__()

        assert trace_id_var.get() == "outer-trace-finish-reason-del"
        assert session_id_var.get() == "outer-session-finish-reason-del"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


@pytest.mark.asyncio
async def test_stream_wrapper_anext_keeps_context_active_through_synthesized_finish_reason_chunk(monkeypatch):
    """Async sibling of test_stream_wrapper_next_keeps_context_active_through_synthesized_finish_reason_chunk -
    _finalize_completed_stream()'s else branch must not restore before
    returning the synthesized chunk either."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-anext-finish-reason")
    session_id_var.set("outer-session-anext-finish-reason")
    try:
        log_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="anext-finish-reason-call",
            function_id="fn-anext-finish-reason",
            kwargs={"litellm_session_id": "anext-finish-reason-session"},
        )

        async def _empty_aiter():
            return
            yield  # pragma: no cover - makes this an async generator

        wrapper = CustomStreamWrapper(
            completion_stream=_empty_aiter(),
            model="gpt-3.5-turbo",
            logging_obj=log_obj,
        )
        assert trace_id_var.get() == log_obj.litellm_trace_id
        assert session_id_var.get() == "anext-finish-reason-session"

        chunk = await wrapper.__anext__()

        assert chunk.choices[0].finish_reason is not None
        # Still this call's own ids - not restored yet.
        assert trace_id_var.get() == log_obj.litellm_trace_id
        assert session_id_var.get() == "anext-finish-reason-session"

        # A caller that keeps iterating still gets a deterministic restore
        # right here, on the next real StopAsyncIteration.
        with pytest.raises(StopAsyncIteration):
            await wrapper.__anext__()
        assert trace_id_var.get() == "outer-trace-anext-finish-reason"
        assert session_id_var.get() == "outer-session-anext-finish-reason"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


@pytest.mark.asyncio
async def test_stream_wrapper_anext_max_duration_timeout_restores_consumer_correlation_context(monkeypatch):
    """_check_max_streaming_duration() raises litellm.Timeout when a client keeps
    an async stream open past LITELLM_MAX_STREAMING_DURATION_SECONDS. That raise
    must flow through the same except Exception -> _handle_stream_fallback_error
    path as every other failure so the consumer's outer correlation context gets
    restored - calling the check before entering __anext__()'s try block would
    let the Timeout bypass that restoration entirely."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    monkeypatch.setattr(litellm.constants, "LITELLM_MAX_STREAMING_DURATION_SECONDS", 1)
    trace_id_var.set("outer-trace-max-duration")
    session_id_var.set("outer-session-max-duration")
    try:
        log_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="max-duration-call",
            function_id="fn-max-duration",
            kwargs={"litellm_session_id": "max-duration-session"},
        )

        async def _empty_aiter():
            return
            yield  # pragma: no cover - makes this an async generator

        wrapper = CustomStreamWrapper(
            completion_stream=_empty_aiter(),
            model="gpt-3.5-turbo",
            logging_obj=log_obj,
        )
        assert trace_id_var.get() == log_obj.litellm_trace_id
        assert session_id_var.get() == "max-duration-session"

        wrapper._stream_created_time = time.time() - 10

        with pytest.raises(litellm.Timeout):
            await wrapper.__anext__()

        assert trace_id_var.get() == "outer-trace-max-duration"
        assert session_id_var.get() == "outer-session-max-duration"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


@pytest.mark.asyncio
async def test_stream_wrapper_aclose_restores_consumer_correlation_context(monkeypatch):
    """Explicit early termination (aclose(), e.g. on client disconnect or a
    router fallback aborting an in-progress stream) must restore the caller's
    correlation context too - not just __del__'s best-effort GC-timed fallback,
    since aclose() is normally called deterministically by the consumer/
    framework, unlike __del__."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-aclose")
    session_id_var.set("outer-session-aclose")
    try:
        log_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="aclose-call",
            function_id="fn-aclose",
            kwargs={"litellm_session_id": "aclose-session"},
        )

        async def _empty_aiter():
            return
            yield  # pragma: no cover - makes this an async generator

        wrapper = CustomStreamWrapper(
            completion_stream=_empty_aiter(),
            model="gpt-3.5-turbo",
            logging_obj=log_obj,
        )
        assert trace_id_var.get() == log_obj.litellm_trace_id
        assert session_id_var.get() == "aclose-session"

        await wrapper.aclose()

        assert trace_id_var.get() == "outer-trace-aclose"
        assert session_id_var.get() == "outer-session-aclose"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


@pytest.mark.asyncio
async def test_stream_wrapper_aclose_keeps_context_active_through_close_failure_diagnostic(monkeypatch):
    """If closing the underlying provider stream raises, aclose()'s except
    branch logs a debug diagnostic. That log line must still carry the
    closing stream's own trace_id/session_id - the outer context must not be
    restored until after the close attempt (and its diagnostic) completes."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-close-fail")
    session_id_var.set("outer-session-close-fail")
    try:
        log_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="close-fail-call",
            function_id="fn-close-fail",
            kwargs={"litellm_session_id": "close-fail-session"},
        )

        class _RaisingAsyncCloseStream:
            async def aclose(self):
                raise RuntimeError("boom closing stream")

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        wrapper = CustomStreamWrapper(
            completion_stream=_RaisingAsyncCloseStream(),
            model="gpt-3.5-turbo",
            logging_obj=log_obj,
        )
        assert trace_id_var.get() == log_obj.litellm_trace_id
        assert session_id_var.get() == "close-fail-session"

        captured_ids = {}
        real_debug = verbose_logger.debug

        def fake_debug(msg, *args, **kwargs):
            if "error closing completion_stream" in msg:
                captured_ids["trace_id"] = trace_id_var.get()
                captured_ids["session_id"] = session_id_var.get()
            return real_debug(msg, *args, **kwargs)

        monkeypatch.setattr(verbose_logger, "debug", fake_debug)

        await wrapper.aclose()

        assert captured_ids["trace_id"] == log_obj.litellm_trace_id
        assert captured_ids["session_id"] == "close-fail-session"
        assert trace_id_var.get() == "outer-trace-close-fail"
        assert session_id_var.get() == "outer-session-close-fail"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


def test_handle_stream_fallback_error_restores_context_only_after_exception_mapping(monkeypatch):
    """_map_anthropic_exception/_map_aleph_alpha_exception synchronously log a
    debug diagnostic (the raw status code) as part of exception_type()'s
    mapping. The consumer's outer context must not be restored until that
    mapping call returns, or the diagnostic log line would carry the outer
    (or empty) trace_id/session_id instead of the failing stream's own."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    trace_id_var.set("outer-trace-fallback")
    session_id_var.set("outer-session-fallback")
    try:
        log_obj = Logging(
            model="claude-3-opus",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="completion",
            start_time=None,
            litellm_call_id="fallback-error-call",
            function_id="fn-fallback-error",
            kwargs={"litellm_session_id": "fallback-error-session"},
        )
        wrapper = CustomStreamWrapper(
            completion_stream=iter([]),
            model="claude-3-opus",
            custom_llm_provider="anthropic",
            logging_obj=log_obj,
        )

        captured_ids = {}

        def fake_exception_type(**kwargs):
            captured_ids["trace_id"] = trace_id_var.get()
            captured_ids["session_id"] = session_id_var.get()
            return ValueError("mapped boom")

        monkeypatch.setattr("litellm.litellm_core_utils.streaming_handler.exception_type", fake_exception_type)

        from litellm.exceptions import MidStreamFallbackError

        with pytest.raises(MidStreamFallbackError):
            wrapper._handle_stream_fallback_error(RuntimeError("boom"))

        # The mapper ran while the stream's own ids were still active.
        assert captured_ids["trace_id"] == log_obj.litellm_trace_id
        assert captured_ids["session_id"] == "fallback-error-session"
        # Restored to the consumer's outer context once mapping/raise completes.
        assert trace_id_var.get() == "outer-trace-fallback"
        assert session_id_var.get() == "outer-session-fallback"
    finally:
        trace_id_var.set("")
        session_id_var.set("")


@dataclass(frozen=True, slots=True)
class _ProfiledCall:
    code: CodeType
    arguments: Mapping[str, object]


def _chunk_creator_calls(
    wrapper: CustomStreamWrapper,
    chunks: Sequence[ChatCompletionChunk | ModelResponseStream],
    codes: frozenset[CodeType],
) -> tuple[tuple[ModelResponseStream | None, ...], tuple[_ProfiledCall, ...]]:
    calls: Final[list[_ProfiledCall]] = []

    def record(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code in codes:
            arguments: Final = dict(cast(Mapping[str, object], frame.f_locals))
            calls.append(_ProfiledCall(code=frame.f_code, arguments=MappingProxyType(arguments)))

    previous_profiler: Final = sys.getprofile()
    sys.setprofile(record)
    try:
        outputs: Final = tuple(wrapper.chunk_creator(chunk=chunk) for chunk in chunks)
    finally:
        sys.setprofile(previous_profiler)
    return outputs, tuple(calls)


def test_openai_chunk_creator_skips_full_chunk_dump_and_delta_rebuild(
    logging_obj: Logging,
) -> None:
    chunks: Final[list[ChatCompletionChunk]] = [
        ChatCompletionChunk(
            id="chunk-1",
            created=1,
            model="gpt-4o",
            object="chat.completion.chunk",
            choices=[{"index": 0, "delta": {"role": "assistant", "content": "hello"}, "finish_reason": None}],
        ),
        ChatCompletionChunk(
            id="chunk-2",
            created=1,
            model="gpt-4o",
            object="chat.completion.chunk",
            choices=[{"index": 0, "delta": {"content": " world"}, "finish_reason": None}],
            service_tier="default",
            citations=["https://a"],
            custom_chunk_attribute="custom value",
        ),
    ]
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="gpt-4o",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
    )
    chunk_model_dump: Final = ChatCompletionChunk.model_dump.__code__
    delta_init: Final = Delta.__init__.__code__
    streaming_choices_init: Final = StreamingChoices.__init__.__code__

    outputs, calls = _chunk_creator_calls(
        wrapper, chunks, frozenset({chunk_model_dump, delta_init, streaming_choices_init})
    )
    emitted_chunks: Final = tuple(output for output in outputs if output is not None)
    choice_dumps: Final = tuple(
        call
        for call in calls
        if call.code is chunk_model_dump and not isinstance(call.arguments["self"], ChatCompletionChunk)
    )
    full_chunk_dumps: Final = tuple(
        call
        for call in calls
        if call.code is chunk_model_dump
        and isinstance(call.arguments["self"], ChatCompletionChunk)
        and call.arguments["include"] is None
    )
    delta_constructions: Final = tuple(call for call in calls if call.code is delta_init)
    streaming_choice_constructions: Final = tuple(call for call in calls if call.code is streaming_choices_init)

    assert len(emitted_chunks) == 2
    assert full_chunk_dumps == ()
    assert choice_dumps == ()
    assert len(delta_constructions) <= len(emitted_chunks) * 2
    assert len(streaming_choice_constructions) <= len(emitted_chunks)
    assert [chunk.choices[0].delta.content for chunk in emitted_chunks] == ["hello", " world"]
    assert emitted_chunks[0].choices[0].delta.role == "assistant"
    assert emitted_chunks[1].choices[0].delta.role is None
    assert getattr(emitted_chunks[1], "citations") == ["https://a"]
    assert getattr(emitted_chunks[1], "custom_chunk_attribute") == "custom value"

    assert getattr(emitted_chunks[1], "service_tier") == "default"
    chunk2_delta: Final = emitted_chunks[1].model_dump()["choices"][0]["delta"]
    assert "provider_specific_fields" in chunk2_delta
    assert chunk2_delta["provider_specific_fields"] is None

    finish_output: Final = wrapper.chunk_creator(
        chunk=ChatCompletionChunk(
            id="chunk-3",
            created=1,
            model="gpt-4o",
            object="chat.completion.chunk",
            choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
        )
    )

    assert finish_output is not None
    assert finish_output.choices[0].finish_reason == "stop"
    assert finish_output.choices[0].delta.content is None


def _openai_chunk(
    chunk_id: str,
    delta: Mapping[str, object],
    choice_extras: Mapping[str, object] = MappingProxyType({}),
    finish_reason: str | None = None,
    chunk_extras: Mapping[str, object] = MappingProxyType({}),
) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id=chunk_id,
        created=1,
        model="gpt-4o",
        object="chat.completion.chunk",
        choices=[{"index": 0, "delta": delta, "finish_reason": finish_reason, **choice_extras}],
        **chunk_extras,
    )


def _raised_attribute_errors(wrapper: CustomStreamWrapper, chunks: Sequence[ChatCompletionChunk]) -> tuple[str, ...]:
    raised: Final[list[str]] = []

    def record_raise(frame: FrameType, event: str, arg: object) -> Callable[[FrameType, str, object], object]:
        if event == "exception" and isinstance(arg, tuple):
            _, error, traceback = arg
            if isinstance(error, AttributeError) and isinstance(traceback, TracebackType) and traceback.tb_next is None:
                raised.append(f"{frame.f_code.co_qualname}: {error}")
        return record_raise

    previous_tracer: Final = sys.gettrace()
    sys.settrace(record_raise)
    try:
        tuple(wrapper.chunk_creator(chunk=chunk) for chunk in chunks)
    finally:
        sys.settrace(previous_tracer)
    return tuple(raised)


_AZURE_CHOICE_EXTRAS: Final = MappingProxyType(
    {"content_filter_results": {"hate": {"filtered": False, "severity": "safe"}}}
)
_OPENAI_AND_AZURE_CHOICE_EXTRAS: Final = (
    pytest.param("openai", MappingProxyType({}), id="openai"),
    pytest.param("azure", _AZURE_CHOICE_EXTRAS, id="azure"),
)


@pytest.mark.parametrize(("custom_llm_provider", "choice_extras"), _OPENAI_AND_AZURE_CHOICE_EXTRAS)
def test_openai_chunk_creator_builds_one_delta_and_raises_no_attribute_error_per_later_chunk(
    logging_obj: Logging, custom_llm_provider: str, choice_extras: Mapping[str, object]
) -> None:
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="gpt-4o",
        custom_llm_provider=custom_llm_provider,
        logging_obj=logging_obj,
    )

    def later_chunk(chunk_id: str, delta: Mapping[str, object]) -> ChatCompletionChunk:
        return _openai_chunk(
            chunk_id, delta, choice_extras, chunk_extras={"service_tier": "default", "obfuscation": chunk_id}
        )

    nested_delta: Final = {"content": "!", "reasoning_details": [{"type": "reasoning.text", "text": "thought"}]}
    first_chunk_of_each_shape: Final = (
        later_chunk("chunk-1", {"role": "assistant", "content": ""}),
        later_chunk("chunk-2", nested_delta),
    )
    tuple(wrapper.chunk_creator(chunk=chunk) for chunk in first_chunk_of_each_shape)
    plain_chunks: Final = (
        later_chunk("chunk-3", {"content": "hello"}),
        later_chunk("chunk-4", {"content": " world"}),
    )
    delta_init: Final = Delta.__init__.__code__
    streaming_choices_init: Final = StreamingChoices.__init__.__code__

    outputs, calls = _chunk_creator_calls(wrapper, plain_chunks, frozenset({delta_init, streaming_choices_init}))

    assert sum(call.code is delta_init for call in calls) == len(plain_chunks)
    assert sum(call.code is streaming_choices_init for call in calls) == len(plain_chunks)
    assert [output.choices[0].delta.content if output else None for output in outputs] == ["hello", " world"]
    assert _raised_attribute_errors(wrapper, (*plain_chunks, later_chunk("chunk-5", nested_delta))) == ()


_OPENAI_STREAM_JSON: Final = (
    (
        '{"id":"chatcmpl-1","created":1,"model":"gpt-4o","object":"chat.completion.chunk",'
        '"system_fingerprint":null,"choices":[{"finish_reason":null,"index":0,'
        '"delta":{"provider_specific_fields":null,"refusal":null,"content":"","role":"assistant",'
        '"function_call":null,"tool_calls":null,"audio":null},"logprobs":null}],'
        '"provider_specific_fields":null,"citations":null,"service_tier":"default","obfuscation":"o0"}'
    ),
    (
        '{"id":"chatcmpl-1","created":1,"model":"gpt-4o","object":"chat.completion.chunk",'
        '"system_fingerprint":null,"choices":[{"finish_reason":null,"index":0,'
        '"delta":{"provider_specific_fields":null,"refusal":null,"content":"one","role":null,'
        '"function_call":null,"tool_calls":null,"audio":null},"logprobs":null}],'
        '"provider_specific_fields":null,"citations":null,"service_tier":"default","obfuscation":"o1"}'
    ),
    (
        '{"id":"chatcmpl-1","created":1,"model":"gpt-4o","object":"chat.completion.chunk",'
        '"system_fingerprint":null,"choices":[{"finish_reason":null,"index":0,'
        '"delta":{"provider_specific_fields":null,"refusal":null,"content":" two","role":null,'
        '"function_call":null,"tool_calls":null,"audio":null},"logprobs":null}],'
        '"provider_specific_fields":null,"citations":null,"service_tier":"default","obfuscation":"o2"}'
    ),
    (
        '{"id":"chatcmpl-1","created":1,"model":"gpt-4o","object":"chat.completion.chunk",'
        '"system_fingerprint":null,"choices":[{"finish_reason":"stop","index":0,'
        '"delta":{"provider_specific_fields":null,"content":null,"role":null,"function_call":null,'
        '"tool_calls":null,"audio":null},"logprobs":null}],"provider_specific_fields":null,'
        '"service_tier":"default","obfuscation":"o3"}'
    ),
    (
        '{"id":"chatcmpl-1","created":1,"model":"gpt-4o","object":"chat.completion.chunk",'
        '"system_fingerprint":null,"choices":[],"provider_specific_fields":null,'
        '"usage":{"completion_tokens":3,"prompt_tokens":9,"total_tokens":12,"completion_tokens_details":null,'
        '"prompt_tokens_details":null}}'
    ),
)
_AZURE_STREAM_JSON: Final = (
    (
        '{"id":"chatcmpl-1","created":1,"model":"gpt-4o","object":"chat.completion.chunk",'
        '"system_fingerprint":null,"choices":[{"content_filter_results":{"hate":{"filtered":false,'
        '"severity":"safe"}},"finish_reason":null,"index":0,"delta":{"provider_specific_fields":null,'
        '"refusal":null,"content":"","role":"assistant","function_call":null,"tool_calls":null,"audio":null},'
        '"logprobs":null}],"provider_specific_fields":null,"citations":null,"service_tier":"default",'
        '"obfuscation":"o0"}'
    ),
    (
        '{"id":"chatcmpl-1","created":1,"model":"gpt-4o","object":"chat.completion.chunk",'
        '"system_fingerprint":null,"choices":[{"content_filter_results":{"hate":{"filtered":false,'
        '"severity":"safe"}},"finish_reason":null,"index":0,"delta":{"provider_specific_fields":null,'
        '"refusal":null,"content":"one","role":null,"function_call":null,"tool_calls":null,"audio":null},'
        '"logprobs":null}],"provider_specific_fields":null,"citations":null,"service_tier":"default",'
        '"obfuscation":"o1"}'
    ),
    (
        '{"id":"chatcmpl-1","created":1,"model":"gpt-4o","object":"chat.completion.chunk",'
        '"system_fingerprint":null,"choices":[{"content_filter_results":{"hate":{"filtered":false,'
        '"severity":"safe"}},"finish_reason":null,"index":0,"delta":{"provider_specific_fields":null,'
        '"refusal":null,"content":" two","role":null,"function_call":null,"tool_calls":null,"audio":null},'
        '"logprobs":null}],"provider_specific_fields":null,"citations":null,"service_tier":"default",'
        '"obfuscation":"o2"}'
    ),
    (
        '{"id":"chatcmpl-1","created":1,"model":"gpt-4o","object":"chat.completion.chunk",'
        '"system_fingerprint":null,"choices":[{"content_filter_results":{"hate":{"filtered":false,'
        '"severity":"safe"}},"finish_reason":"stop","index":0,'
        '"delta":{"provider_specific_fields":null,"content":null,"role":null,"function_call":null,'
        '"tool_calls":null,"audio":null},"logprobs":null}],"provider_specific_fields":null,'
        '"service_tier":"default","obfuscation":"o3"}'
    ),
    (
        '{"id":"chatcmpl-1","created":1,"model":"gpt-4o","object":"chat.completion.chunk",'
        '"system_fingerprint":null,"choices":[],"provider_specific_fields":null,'
        '"usage":{"completion_tokens":3,"prompt_tokens":9,"total_tokens":12,"completion_tokens_details":null,'
        '"prompt_tokens_details":null}}'
    ),
)


@pytest.mark.parametrize(
    ("custom_llm_provider", "choice_extras", "expected_json"),
    [
        pytest.param("openai", MappingProxyType({}), _OPENAI_STREAM_JSON, id="openai"),
        pytest.param("azure", _AZURE_CHOICE_EXTRAS, _AZURE_STREAM_JSON, id="azure"),
    ],
)
def test_openai_chunk_creator_emits_each_chunk_as_the_same_json(
    logging_obj: Logging,
    custom_llm_provider: str,
    choice_extras: Mapping[str, object],
    expected_json: tuple[str | None, ...],
) -> None:
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="gpt-4o",
        custom_llm_provider=custom_llm_provider,
        logging_obj=logging_obj,
        stream_options={"include_usage": True},
    )
    chunks: Final = (
        _openai_chunk(
            "chatcmpl-1",
            {"role": "assistant", "content": ""},
            choice_extras,
            chunk_extras={"service_tier": "default", "obfuscation": "o0"},
        ),
        _openai_chunk(
            "chatcmpl-1",
            {"content": "one"},
            choice_extras,
            chunk_extras={"service_tier": "default", "obfuscation": "o1"},
        ),
        _openai_chunk(
            "chatcmpl-1",
            {"content": " two"},
            choice_extras,
            chunk_extras={"service_tier": "default", "obfuscation": "o2"},
        ),
        _openai_chunk(
            "chatcmpl-1", {}, choice_extras, "stop", chunk_extras={"service_tier": "default", "obfuscation": "o3"}
        ),
        ChatCompletionChunk(
            id="chatcmpl-1",
            created=1,
            model="gpt-4o",
            object="chat.completion.chunk",
            choices=[],
            service_tier="default",
            obfuscation="o4",
            usage={"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
        ),
    )

    outputs: Final = tuple(wrapper.chunk_creator(chunk=chunk) for chunk in chunks)

    assert tuple(
        output.model_copy(update={"created": 1}).model_dump_json() if output else None for output in outputs
    ) == expected_json


def test_chunk_creator_skips_full_dump_of_model_response_stream_chunks(
    logging_obj: Logging,
) -> None:
    chunks: Final = (
        ModelResponseStream(
            id="chunk-1",
            created=1,
            model="claude-model",
            choices=[StreamingChoices(index=0, delta=Delta(role="assistant", content="hello"))],
        ),
        ModelResponseStream(
            id="chunk-2",
            created=1,
            model="claude-model",
            choices=[StreamingChoices(index=0, delta=Delta(content=" world"))],
            custom_chunk_attribute="custom value",
        ),
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="claude-model",
        custom_llm_provider="anthropic",
        logging_obj=logging_obj,
    )
    model_dump: Final = BaseModel.model_dump.__code__

    outputs, calls = _chunk_creator_calls(wrapper, chunks, frozenset({model_dump}))
    emitted_chunks: Final = tuple(output for output in outputs if output is not None)
    full_upstream_dumps: Final = tuple(
        call
        for call in calls
        if any(call.arguments["self"] is chunk for chunk in chunks) and call.arguments["include"] is None
    )

    assert full_upstream_dumps == ()
    assert [chunk.choices[0].delta.content for chunk in emitted_chunks] == ["hello", " world"]
    assert emitted_chunks[1].choices[0].delta.role is None
    assert getattr(emitted_chunks[1], "custom_chunk_attribute") == "custom value"


def test_openai_chunk_creator_keeps_multiple_choice_logprobs_and_extras(
    logging_obj: Logging,
) -> None:
    chunk: Final = ChatCompletionChunk(
        id="chunk-with-multiple-choices",
        created=1,
        model="gpt-4o",
        object="chat.completion.chunk",
        citations=["https://a"],
        choices=[
            {
                "index": 3,
                "delta": {"content": "first"},
                "finish_reason": None,
                "logprobs": {"content": []},
            },
            {
                "index": 7,
                "delta": {"content": "second"},
                "finish_reason": None,
                "custom_choice_attribute": "choice extra",
            },
        ],
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="gpt-4o",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
    )

    result: Final = wrapper.chunk_creator(chunk=chunk)

    assert result is not None
    assert [choice.index for choice in result.choices] == [3, 7]
    result_logprobs = result.choices[0].logprobs
    chunk_logprobs = chunk.choices[0].logprobs
    assert result_logprobs is not None
    assert chunk_logprobs is not None
    assert result_logprobs.model_dump() == chunk_logprobs.model_dump()
    assert getattr(result.choices[1], "custom_choice_attribute") == "choice extra"
    assert getattr(result, "citations") == ["https://a"]


@pytest.mark.parametrize(
    ("choice_extras", "expected_choice_keys", "expected_choice_constructions"),
    [
        pytest.param(
            {
                "content_filter_results": {"hate": {"filtered": False, "severity": "safe"}},
                "message": {"role": "assistant", "content": "hello"},
            },
            ["content_filter_results", "index", "delta"],
            1,
            id="azure-content-filter-results",
        ),
        pytest.param(
            {"enhancements": {"grounding": {"lines": []}}},
            ["index", "delta", "enhancements"],
            2,
            id="enhancements",
        ),
    ],
)
def test_chunk_creator_keeps_upstream_choice_extras_in_upstream_order(
    logging_obj: Logging,
    choice_extras: dict[str, object],
    expected_choice_keys: list[str],
    expected_choice_constructions: int,
) -> None:
    chunk: Final = ChatCompletionChunk(
        id="chunk-with-choice-extras",
        created=1,
        model="gpt-4o",
        object="chat.completion.chunk",
        choices=[{"index": 0, "delta": {"content": "hello"}, "finish_reason": None, **choice_extras}],
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="gpt-4o",
        custom_llm_provider="azure",
        logging_obj=logging_obj,
    )
    streaming_choices_init: Final = StreamingChoices.__init__.__code__

    outputs, calls = _chunk_creator_calls(wrapper, [chunk], frozenset({streaming_choices_init}))

    result: Final = outputs[0]
    assert result is not None
    choice_dump: Final = result.choices[0].model_dump(exclude_none=True)
    assert list(choice_dump) == expected_choice_keys
    assert choice_dump["delta"]["content"] == "hello"
    assert {key: choice_dump[key] for key in choice_extras if key != "message"} == {
        key: value for key, value in choice_extras.items() if key != "message"
    }
    assert len(calls) == expected_choice_constructions


def test_chunk_creator_keeps_upstream_index_on_single_choice_chunk(logging_obj: Logging) -> None:
    chunk: Final = ChatCompletionChunk(
        id="chunk-with-index-1",
        created=1,
        model="gpt-4o",
        object="chat.completion.chunk",
        choices=[{"index": 1, "delta": {"content": "hello"}, "finish_reason": None}],
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="gpt-4o",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
    )

    result: Final = wrapper.chunk_creator(chunk=chunk)

    assert result is not None
    assert result.choices[0].index == 1
    assert result.choices[0].delta.content == "hello"


_TOKEN_IDS: Final = TypeAdapter(list[int] | None)
_CHOICE_INDEX: Final = TypeAdapter(int)
_DELTA: Final = TypeAdapter(Mapping[str, object])


def _joined_token_ids(choices: Sequence[Mapping[str, object]]) -> tuple[int, ...]:
    return tuple(chain.from_iterable(_TOKEN_IDS.validate_python(choice.get("token_ids")) or () for choice in choices))


def _hosted_vllm_stream(
    logging_obj: Logging, upstream_choices: Sequence[Mapping[str, object]]
) -> CustomStreamWrapper:
    sse_lines: Final = (
        *(
            "data: " + json.dumps({"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "m", "choices": [c]})
            for c in upstream_choices
        ),
        "data: [DONE]",
    )
    completion_stream: Final = HostedVLLMChatConfig().get_model_response_iterator(
        streaming_response=iter(sse_lines), sync_stream=True, json_mode=False
    )
    return CustomStreamWrapper(
        completion_stream=completion_stream, model="m", custom_llm_provider="hosted_vllm", logging_obj=logging_obj
    )


def _hosted_vllm_stream_choices(
    logging_obj: Logging, upstream_choices: Sequence[Mapping[str, object]]
) -> tuple[dict[str, object], ...]:
    return tuple(chunk.choices[0].model_dump() for chunk in _hosted_vllm_stream(logging_obj, upstream_choices))


@pytest.mark.parametrize("stop_reason", [",5", 151645])
@pytest.mark.parametrize("final_content", [",3", ""], ids=["content-then-finish", "finish-only"])
def test_hosted_vllm_stream_keeps_stop_reason_and_every_token_id(
    logging_obj: Logging, final_content: str, stop_reason: str | int
) -> None:
    emitted: Final = _hosted_vllm_stream_choices(
        logging_obj,
        (
            {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},
            {"index": 0, "delta": {"content": ""}, "finish_reason": None, "token_ids": [16]},
            {"index": 0, "delta": {"content": "1,2"}, "finish_reason": None, "token_ids": [11, 17]},
            {
                "index": 0,
                "delta": {"content": final_content},
                "finish_reason": "stop",
                "stop_reason": stop_reason,
                "token_ids": [20],
            },
        ),
    )

    assert [choice.get("stop_reason") for choice in emitted if choice["finish_reason"] is not None] == [stop_reason]
    assert [
        (_DELTA.validate_python(choice["delta"]).get("content"), choice["stop_reason"])
        for choice in emitted
        if choice["finish_reason"] is None and choice.get("stop_reason") is not None
    ] == ([(final_content, stop_reason)] if final_content else [])
    assert _joined_token_ids(emitted) == (16, 11, 17, 20)


def test_hosted_vllm_stream_sends_empty_content_on_token_id_only_chunks(logging_obj: Logging) -> None:
    emitted: Final = _hosted_vllm_stream_choices(
        logging_obj,
        (
            {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},
            {"index": 0, "delta": {"content": ""}, "finish_reason": None, "token_ids": [11]},
            {"index": 0, "delta": {"content": ""}, "finish_reason": None, "token_ids": [220]},
            {"index": 0, "delta": {"content": "1"}, "finish_reason": None, "token_ids": [16]},
        ),
    )

    assert [
        (_DELTA.validate_python(choice["delta"]).get("content"), choice.get("token_ids"))
        for choice in emitted
        if choice.get("token_ids")
    ] == [("", [11]), ("", [220]), ("1", [16])]


def test_hosted_vllm_stream_keeps_held_back_token_ids_on_their_own_choice(logging_obj: Logging) -> None:
    emitted: Final = _hosted_vllm_stream_choices(
        logging_obj,
        (
            {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},
            {"index": 1, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},
            {"index": 1, "delta": {"content": ""}, "finish_reason": None, "token_ids": [16]},
            {"index": 0, "delta": {"content": "1"}, "finish_reason": None, "token_ids": [17]},
            {"index": 1, "delta": {"content": "2"}, "finish_reason": None, "token_ids": [18]},
        ),
    )

    assert [(choice["index"], choice.get("token_ids")) for choice in emitted if choice.get("token_ids")] == [
        (1, [16]),
        (0, [17]),
        (1, [18]),
    ]


def _rejects_a_two(text: str) -> bool:
    return "2" not in text


def _choices_sent_before_rule_failure(stream: CustomStreamWrapper) -> Iterator[dict[str, object]]:
    try:
        yield from (chunk.choices[0].model_dump() for chunk in stream)
    except MidStreamFallbackError:
        return


def test_hosted_vllm_stream_sends_no_token_ids_ahead_of_a_failing_post_call_rule(
    logging_obj: Logging, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "post_call_rules", [_rejects_a_two])
    stream: Final = _hosted_vllm_stream(
        logging_obj,
        (
            {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},
            {"index": 0, "delta": {"content": ""}, "finish_reason": None, "token_ids": [16]},
            {"index": 0, "delta": {"content": "1"}, "finish_reason": None, "token_ids": [11, 17]},
            {"index": 0, "delta": {"content": ",2"}, "finish_reason": "stop", "stop_reason": None, "token_ids": [20]},
        ),
    )

    assert [
        (_DELTA.validate_python(choice["delta"]).get("content"), choice.get("token_ids"))
        for choice in _choices_sent_before_rule_failure(stream)
    ] == [("", None), ("1", None)]


def _held_back_stop_string_stream(token_ids: Mapping[str, None]) -> tuple[Mapping[str, object], ...]:
    return (
        {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None},
        {"index": 0, "delta": {"content": ""}, "finish_reason": None, **token_ids},
        {"index": 0, "delta": {"content": "1,2"}, "finish_reason": None, **token_ids},
        {"index": 0, "delta": {"content": ""}, "finish_reason": "stop", "stop_reason": ",3", **token_ids},
    )


def test_hosted_vllm_stream_with_null_token_ids_emits_the_same_chunks_as_without_them(logging_obj: Logging) -> None:
    with_null_ids: Final = _hosted_vllm_stream_choices(logging_obj, _held_back_stop_string_stream({"token_ids": None}))
    without_ids: Final = _hosted_vllm_stream_choices(logging_obj, _held_back_stop_string_stream({}))

    assert [(c["delta"], c["finish_reason"]) for c in with_null_ids] == [
        (c["delta"], c["finish_reason"]) for c in without_ids
    ]


_TWO_CHOICE_STOP_REASONS: Final[Mapping[int, str | int]] = MappingProxyType({0: ", 3", 1: 151645})
_TWO_CHOICE_TOKEN_IDS: Final[Mapping[int, tuple[int, int]]] = MappingProxyType({0: (16, 17), 1: (26, 27)})


def _two_choice_stream(first_finished: int, finish_contents: tuple[str, str]) -> tuple[Mapping[str, object], ...]:
    return (
        *({"index": index, "delta": {"role": "assistant", "content": ""}, "finish_reason": None} for index in (0, 1)),
        *(
            {"index": index, "delta": {"content": "1"}, "finish_reason": None, "token_ids": [ids[0]]}
            for index, ids in _TWO_CHOICE_TOKEN_IDS.items()
        ),
        *(
            {
                "index": index,
                "delta": {"content": content},
                "finish_reason": "stop",
                "stop_reason": _TWO_CHOICE_STOP_REASONS[index],
                "token_ids": [_TWO_CHOICE_TOKEN_IDS[index][1]],
            }
            for index, content in zip((first_finished, 1 - first_finished), finish_contents)
        ),
    )


def _carries_another_choices_fields(choice: Mapping[str, object]) -> bool:
    own_index: Final = _CHOICE_INDEX.validate_python(choice["index"])
    token_ids: Final = _TOKEN_IDS.validate_python(choice.get("token_ids")) or ()
    return not set(token_ids) <= set(_TWO_CHOICE_TOKEN_IDS[own_index]) or choice.get("stop_reason") not in (
        None,
        _TWO_CHOICE_STOP_REASONS[own_index],
    )


@pytest.mark.parametrize("first_finished", [0, 1])
@pytest.mark.parametrize(
    "finish_contents",
    [("", ""), ("2", ""), ("2", "2")],
    ids=["both-finish-only", "content-then-finish-only", "both-content-then-finish"],
)
def test_hosted_vllm_stream_with_two_choices_keeps_ids_and_stop_reason_on_their_own_choice(
    logging_obj: Logging, first_finished: int, finish_contents: tuple[str, str]
) -> None:
    emitted: Final = _hosted_vllm_stream_choices(logging_obj, _two_choice_stream(first_finished, finish_contents))

    assert [
        (choice["index"], choice.get("token_ids"), choice.get("stop_reason"))
        for choice in emitted
        if _carries_another_choices_fields(choice)
    ] == []


@pytest.mark.parametrize("first_finished", [0, 1])
@pytest.mark.parametrize(
    "finish_contents", [("2", ""), ("2", "2")], ids=["content-then-finish-only", "both-content-then-finish"]
)
def test_hosted_vllm_stream_with_two_choices_keeps_each_stop_reason_on_its_final_content_chunk(
    logging_obj: Logging, first_finished: int, finish_contents: tuple[str, str]
) -> None:
    emitted: Final = _hosted_vllm_stream_choices(logging_obj, _two_choice_stream(first_finished, finish_contents))
    content_chunk_stop_reasons: Final = frozenset(
        (choice["index"], choice["stop_reason"])
        for choice in emitted
        if _DELTA.validate_python(choice["delta"]).get("content") and choice.get("stop_reason") is not None
    )
    finished_with_content: Final = frozenset(
        (index, _TWO_CHOICE_STOP_REASONS[index])
        for index, content in zip((first_finished, 1 - first_finished), finish_contents)
        if content
    )

    assert content_chunk_stop_reasons == finished_with_content


@pytest.mark.parametrize("first_finished", [0, 1])
@pytest.mark.parametrize(
    "finish_contents",
    [("", ""), ("2", ""), ("", "2"), ("2", "2")],
    ids=["both-finish-only", "content-then-finish-only", "finish-only-then-content", "both-content-then-finish"],
)
def test_hosted_vllm_stream_with_two_choices_delivers_every_token_id_and_stop_reason_of_each_choice(
    logging_obj: Logging, first_finished: int, finish_contents: tuple[str, str]
) -> None:
    emitted: Final = _hosted_vllm_stream_choices(logging_obj, _two_choice_stream(first_finished, finish_contents))

    assert {
        index: _joined_token_ids([choice for choice in emitted if choice["index"] == index])
        for index in _TWO_CHOICE_TOKEN_IDS
    } == _TWO_CHOICE_TOKEN_IDS
    assert frozenset(
        (choice["index"], choice["stop_reason"]) for choice in emitted if choice.get("stop_reason") is not None
    ) == frozenset(_TWO_CHOICE_STOP_REASONS.items())


def test_hosted_vllm_stream_with_two_choices_finishes_the_first_choice_before_the_other_choice_streams_on(
    logging_obj: Logging,
) -> None:
    emitted: Final = _hosted_vllm_stream_choices(
        logging_obj,
        (
            *({"index": index, "delta": {"role": "assistant", "content": ""}, "finish_reason": None} for index in (0, 1)),
            {"index": 0, "delta": {"content": "1"}, "finish_reason": "stop", "stop_reason": ",2", "token_ids": [16]},
            {"index": 1, "delta": {"content": ""}, "finish_reason": None, "token_ids": [26]},
            {"index": 1, "delta": {"content": ""}, "finish_reason": None, "token_ids": [11]},
            {"index": 1, "delta": {"content": "1,"}, "finish_reason": None, "token_ids": [27]},
            {"index": 1, "delta": {"content": "3"}, "finish_reason": "stop", "stop_reason": 151645, "token_ids": [28]},
        ),
    )
    first_choice_finish: Final = next(
        position for position, choice in enumerate(emitted) if choice["index"] == 0 and choice["finish_reason"]
    )

    assert emitted[first_choice_finish]["stop_reason"] == ",2"
    assert _joined_token_ids([choice for choice in emitted[first_choice_finish:] if choice["index"] == 1]) == (
        26,
        11,
        27,
        28,
    )


_CACHED_VLLM_TOKEN_IDS: Final = (16, 11, 220, 17, 11, 220, 18, 11, 220, 19)


def _cached_vllm_completion() -> dict[str, object]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "Qwen/Qwen3-0.6B",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "1, 2, 3, 4"},
                "finish_reason": "stop",
                "stop_reason": ", 5",
                "token_ids": list(_CACHED_VLLM_TOKEN_IDS),
            }
        ],
    }


async def _replayed_cache_hit_choices(logging_obj: Logging, replay: str) -> tuple[dict[str, object], ...]:
    if replay == "async":
        async_wrapper: Final = CustomStreamWrapper(
            completion_stream=convert_to_streaming_response_async(_cached_vllm_completion()),
            model="m",
            custom_llm_provider="cached_response",
            logging_obj=logging_obj,
        )
        return tuple([chunk.choices[0].model_dump() async for chunk in async_wrapper if chunk.choices])
    sync_wrapper: Final = CustomStreamWrapper(
        completion_stream=convert_to_streaming_response(_cached_vllm_completion()),
        model="m",
        custom_llm_provider="cached_response",
        logging_obj=logging_obj,
    )
    return tuple(chunk.choices[0].model_dump() for chunk in sync_wrapper if chunk.choices)


@pytest.mark.parametrize("replay", ["sync", "async"])
@pytest.mark.asyncio
async def test_a_streamed_cache_hit_keeps_the_vllm_stop_reason_and_every_token_id(
    logging_obj: Logging, replay: str
) -> None:
    emitted: Final = await _replayed_cache_hit_choices(logging_obj, replay)

    assert [
        (choice["finish_reason"], choice["stop_reason"]) for choice in emitted if choice.get("stop_reason") is not None
    ] == [("stop", ", 5")]
    assert _joined_token_ids(emitted) == _CACHED_VLLM_TOKEN_IDS


def _later_chunk_outputs(
    custom_llm_provider: str, later_chunks: Sequence[ChatCompletionChunk], logging_obj: Logging
) -> tuple[ModelResponseStream, ...]:
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="gpt-4o",
        custom_llm_provider=custom_llm_provider,
        logging_obj=logging_obj,
    )
    wrapper.chunk_creator(chunk=_openai_chunk("chunk-0", {"role": "assistant", "content": ""}))
    outputs: Final = tuple(wrapper.chunk_creator(chunk=chunk) for chunk in later_chunks)
    return tuple(output for output in outputs if output is not None)


def _wire_dump(chunk: ModelResponseStream) -> dict[str, object]:
    return chunk.model_dump(exclude_none=True, exclude_unset=True)


_AZURE_PROMPT_FILTER_RESULTS: Final = [
    {"prompt_index": 0, "content_filter_results": {"hate": {"filtered": False, "severity": "safe"}}}
]
_AZURE_FINISH_FILTER_RESULTS: Final = {"protected_material_text": {"detected": False, "filtered": False}}


def _azure_stream_chunks() -> tuple[ChatCompletionChunk, ...]:
    def chunk(choices: list[dict[str, object]], **extras: object) -> ChatCompletionChunk:
        return ChatCompletionChunk.model_validate(
            {"id": "c1", "created": 1, "model": "gpt-4o", "object": "chat.completion.chunk", "choices": choices, **extras}
        )

    return (
        chunk([], prompt_filter_results=_AZURE_PROMPT_FILTER_RESULTS, obfuscation="held"),
        chunk([{"index": 0, "delta": {"role": "assistant", "content": ""}, "content_filter_results": {}}], obfuscation="own"),
        chunk([{"index": 0, "delta": {"content": "Red"}, "content_filter_results": {}}]),
        chunk([{"index": 0, "delta": {}, "finish_reason": "stop", "content_filter_results": _AZURE_FINISH_FILTER_RESULTS}]),
    )


@pytest.mark.parametrize(
    (
        "caller_stream_options",
        "stream_usage_injected",
        "stream_usage_stripped",
        "wrapper_stream_options",
        "prompt_filter_frame",
    ),
    [
        (None, False, False, None, 0),
        ({"include_usage": True}, False, False, {"include_usage": True}, 0),
        (None, False, False, {"include_usage": True}, 0),
        ({"include_usage": True}, True, False, {"include_usage": True}, 0),
        ({"include_usage": True}, True, True, {"include_usage": True}, 1),
    ],
    ids=["no-usage", "caller-asked", "provider-handler-injected", "proxy-always-includes-usage", "proxy-strips-usage"],
)
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_azure_stream_passes_on_prompt_filter_results_and_finish_content_filter_results(
    sync_mode: bool,
    caller_stream_options: dict[str, bool] | None,
    stream_usage_injected: bool,
    stream_usage_stripped: bool,
    wrapper_stream_options: dict[str, bool] | None,
    prompt_filter_frame: int,
) -> None:
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(_azure_stream_chunks()),
        model="gpt-4o",
        custom_llm_provider="azure",
        logging_obj=_usage_test_logging(caller_stream_options, stream_usage_injected, stream_usage_stripped),
        stream_options=wrapper_stream_options,
    )

    chunks: Final = list(wrapper) if sync_mode else [chunk async for chunk in wrapper]
    frames: Final = [_wire_dump(chunk) for chunk in chunks]
    first_choice_frame: Final = next(frame for frame in frames if frame["choices"])
    finish_frame: Final = next(frame for frame in frames if frame["choices"] and frame["choices"][0].get("finish_reason"))

    assert [index for index, frame in enumerate(frames) if "prompt_filter_results" in frame] == [prompt_filter_frame]
    assert frames[prompt_filter_frame]["prompt_filter_results"] == _AZURE_PROMPT_FILTER_RESULTS
    assert first_choice_frame["obfuscation"] == "own"
    assert finish_frame["choices"][0]["content_filter_results"] == _AZURE_FINISH_FILTER_RESULTS


_GREENPT_IMPACT: Final = {"version": "20250922", "energy": {"total": 7234, "unit": "Wms"}}


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_stream_keeps_provider_fields_of_the_upstream_usage_chunk_on_the_final_usage_chunk(
    sync_mode: bool,
) -> None:
    def chunk(choices: list[dict[str, object]], **extras: object) -> ChatCompletionChunk:
        return ChatCompletionChunk.model_validate(
            {"id": "c1", "created": 1, "model": "gpt-4o", "object": "chat.completion.chunk", "choices": choices, **extras}
        )

    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(
            (
                chunk([{"index": 0, "delta": {"role": "assistant", "content": "Red"}}], service_tier="priority"),
                chunk([], heartbeat="sent between the choices"),
                chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}], service_tier="priority"),
                chunk(
                    [],
                    usage={"prompt_tokens": 31, "completion_tokens": 5, "total_tokens": 36},
                    service_tier="default",
                    impact=_GREENPT_IMPACT,
                    model_dump="shadows a method",
                    _hidden_params={"response_cost": 0},
                ),
                chunk([], provider_note="sent after the usage chunk"),
            )
        ),
        model="gpt-4o",
        custom_llm_provider="openai",
        logging_obj=_usage_test_logging({"include_usage": True}, False, False),
        stream_options={"include_usage": True},
    )

    chunks: Final = list(wrapper) if sync_mode else [chunk async for chunk in wrapper]
    usage_frames: Final = [frame for frame in map(_wire_dump, chunks) if "usage" in frame]

    assert [
        {key: value for key, value in frame.items() if key not in {"usage", "created", "model"}} for frame in usage_frames
    ] == [
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "choices": [],
            "service_tier": "priority",
            "impact": _GREENPT_IMPACT,
        }
    ], usage_frames
    assert chunks[-1].hidden_params.get("response_cost") != 0


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_azure_ai_stream_keeps_finish_content_filter_results(sync_mode: bool, logging_obj: Logging) -> None:
    parser: Final = AzureAIChatCompletionResponseIterator(streaming_response=iter(()), sync_stream=sync_mode)
    chunks: Final = tuple(
        parser.chunk_parser(
            {"id": "c1", "created": 1, "model": "gpt-4o", "object": "chat.completion.chunk", "choices": [choice]}
        )
        for choice in (
            {"index": 0, "delta": {"role": "assistant", "content": "Red"}, "content_filter_results": {}},
            {"index": 0, "delta": {}, "finish_reason": "stop", "content_filter_results": _AZURE_FINISH_FILTER_RESULTS},
        )
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(chunks), model="gpt-4o", custom_llm_provider="azure_ai", logging_obj=logging_obj
    )

    emitted: Final = list(wrapper) if sync_mode else [chunk async for chunk in wrapper]
    finish_choices: Final = [
        choice for frame in map(_wire_dump, emitted) for choice in frame["choices"] if choice.get("finish_reason")
    ]

    assert [(choice["finish_reason"], choice["content_filter_results"]) for choice in finish_choices] == [
        ("stop", _AZURE_FINISH_FILTER_RESULTS)
    ]


def _openai_sdk_stream_choices(
    logging_obj: Logging, upstream_choices: Sequence[Mapping[str, object]]
) -> tuple[dict[str, object], ...]:
    chunks: Final = tuple(
        ChatCompletionChunk.model_validate(
            {"id": "c1", "created": 1, "model": "m", "object": "chat.completion.chunk", "choices": [choice]}
        )
        for choice in upstream_choices
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(chunks), model="m", custom_llm_provider="openai", logging_obj=logging_obj
    )
    return tuple(chunk.choices[0].model_dump() for chunk in wrapper)


_TWO_CHOICE_ROLE_CHUNKS: Final = tuple(
    {"index": index, "delta": {"role": "assistant", "content": ""}, "finish_reason": None} for index in (0, 1)
)


@pytest.mark.parametrize(
    "upstream_choices",
    [
        pytest.param(
            (
                *_TWO_CHOICE_ROLE_CHUNKS,
                {"index": 0, "delta": {"content": "1"}, "finish_reason": None},
                {"index": 1, "delta": {"content": "1"}, "finish_reason": None},
                {"index": 1, "delta": {}, "finish_reason": "stop", "content_filter_results": {"choice": 1}},
                {"index": 0, "delta": {}, "finish_reason": "stop", "content_filter_results": {"choice": 0}},
            ),
            id="other-choice-finishes-first",
        ),
        pytest.param(
            (
                *_TWO_CHOICE_ROLE_CHUNKS,
                {"index": 0, "delta": {"content": "1"}, "finish_reason": "stop", "stop_reason": ", 3", "token_ids": [16]},
                {"index": 1, "delta": {"content": ""}, "finish_reason": None, "token_ids": [26]},
                {"index": 1, "delta": {"content": "1"}, "finish_reason": "stop", "stop_reason": 151645, "token_ids": [27]},
            ),
            id="other-choice-streams-after-a-finish",
        ),
    ],
)
def test_openai_sdk_stream_with_two_choices_keeps_choice_extras_on_their_own_choice(
    logging_obj: Logging, upstream_choices: tuple[Mapping[str, object], ...]
) -> None:
    emitted: Final = _openai_sdk_stream_choices(logging_obj, upstream_choices)

    assert [
        (choice["index"], choice.get("token_ids"), choice.get("stop_reason"), choice.get("content_filter_results"))
        for choice in emitted
        if _carries_another_choices_fields(choice)
        or choice.get("content_filter_results") not in (None, {"choice": choice["index"]})
    ] == []


@pytest.mark.parametrize(
    ("dropped_extras", "post_call_rules"),
    [
        pytest.param({"token_ids": None}, [], id="null-token-ids"),
        pytest.param({"content_filter_results": None}, [], id="null-content-filter-results"),
        pytest.param({"token_ids": [20]}, [_rejects_a_two], id="token-ids-under-post-call-rules"),
    ],
)
def test_openai_sdk_stream_sends_the_same_finish_frame_without_choice_extras_it_drops(
    logging_obj: Logging,
    monkeypatch: pytest.MonkeyPatch,
    dropped_extras: Mapping[str, object],
    post_call_rules: list[Callable[[str], bool]],
) -> None:
    monkeypatch.setattr(litellm, "post_call_rules", post_call_rules)

    def finish_frame(finish_extras: Mapping[str, object]) -> dict[str, object]:
        emitted: Final = _openai_sdk_stream_choices(
            logging_obj,
            (
                {"index": 0, "delta": {"role": "assistant", "content": "1"}, "finish_reason": None},
                {"index": 0, "delta": {}, "finish_reason": "stop", **finish_extras},
            ),
        )
        return emitted[-1]

    assert finish_frame(dropped_extras) == finish_frame({})


def test_openai_chunk_creator_keeps_single_choice_logprobs_on_later_chunks(logging_obj: Logging) -> None:
    logprobs: Final = {"content": [{"token": "hello", "logprob": -0.25, "bytes": [104], "top_logprobs": []}]}
    chunk: Final = ChatCompletionChunk(
        id="chunk-1",
        created=1,
        model="gpt-4o",
        object="chat.completion.chunk",
        choices=[{"index": 0, "delta": {"content": "hello"}, "finish_reason": None, "logprobs": logprobs}],
    )

    outputs: Final = _later_chunk_outputs("openai", [chunk], logging_obj)

    assert [_wire_dump(output)["choices"][0]["logprobs"] for output in outputs] == [logprobs]


def test_azure_chunk_creator_streams_choice_content_filter_results_on_later_chunks(logging_obj: Logging) -> None:
    filter_results: Final = {"hate": {"filtered": False, "severity": "safe"}}
    chunk: Final = ChatCompletionChunk(
        id="chunk-1",
        created=1,
        model="gpt-4o",
        object="chat.completion.chunk",
        choices=[
            {"index": 0, "delta": {"content": "hello"}, "finish_reason": None, "content_filter_results": filter_results}
        ],
    )

    outputs: Final = _later_chunk_outputs("azure", [chunk], logging_obj)

    assert [_wire_dump(output)["choices"][0]["content_filter_results"] for output in outputs] == [filter_results]
    assert ["content_filter_results" in output.choices[0].model_fields_set for output in outputs] == [True]


def _parsed_openai_like_chunk(
    chunk_id: str, delta: Mapping[str, object], finish_reason: str | None = None, **choice_extras: object
) -> ModelResponseStream:
    parser: Final = OpenAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    return parser.chunk_parser(
        {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "served-model",
            "choices": [{"index": 0, "delta": dict(delta), "finish_reason": finish_reason, **choice_extras}],
        }
    )


def _parsed_stream_wrapper(custom_llm_provider: str, logging_obj: Logging) -> CustomStreamWrapper:
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="served-model",
        custom_llm_provider=custom_llm_provider,
        logging_obj=logging_obj,
    )
    wrapper.chunk_creator(chunk=_parsed_openai_like_chunk("chunk-0", {"role": "assistant", "content": ""}))
    return wrapper


@pytest.mark.parametrize("custom_llm_provider", ["hosted_vllm", "deepseek", "groq"])
def test_parsed_openai_like_chunk_creator_builds_one_delta_and_choice_and_no_dump_per_later_chunk(
    logging_obj: Logging, custom_llm_provider: str
) -> None:
    wrapper: Final = _parsed_stream_wrapper(custom_llm_provider, logging_obj)
    later_chunks: Final = (
        _parsed_openai_like_chunk("chunk-1", {"content": "hello"}, stop_reason=None),
        _parsed_openai_like_chunk("chunk-2", {"reasoning": "thought"}, stop_reason=None),
        _parsed_openai_like_chunk("chunk-3", {"content": " world", "reasoning_content": None}, logprobs=None),
    )
    delta_init: Final = Delta.__init__.__code__
    streaming_choices_init: Final = StreamingChoices.__init__.__code__
    model_dump: Final = BaseModel.model_dump.__code__

    outputs, calls = _chunk_creator_calls(
        wrapper, later_chunks, frozenset({delta_init, streaming_choices_init, model_dump})
    )

    assert sum(call.code is delta_init for call in calls) == len(later_chunks)
    assert sum(call.code is streaming_choices_init for call in calls) == len(later_chunks)
    assert sum(call.code is model_dump for call in calls) == 0
    assert [_wire_dump(output)["choices"] for output in outputs if output is not None] == [
        [{"index": 0, "delta": {"content": "hello"}}],
        [{"index": 0, "delta": {"reasoning_content": "thought"}}],
        [{"index": 0, "delta": {"content": " world"}}],
    ]


def test_parsed_openai_like_chunk_creator_keeps_choice_extras_ahead_of_choice_keys(logging_obj: Logging) -> None:
    wrapper: Final = _parsed_stream_wrapper("hosted_vllm", logging_obj)
    later_chunks: Final = (
        _parsed_openai_like_chunk("chunk-1", {"content": "hi"}, stop_reason=None, token_ids=[7, 8]),
        _parsed_openai_like_chunk("chunk-2", {"content": "!"}, stop_reason=None, matched_stop=2),
    )

    outputs: Final = tuple(wrapper.chunk_creator(chunk=chunk) for chunk in later_chunks)

    choice_dumps: Final = [output.choices[0].model_dump() for output in outputs if output is not None]
    assert [list(choice_dump) for choice_dump in choice_dumps] == [
        ["stop_reason", "token_ids", "finish_reason", "index", "delta", "logprobs"],
        ["stop_reason", "matched_stop", "finish_reason", "index", "delta", "logprobs"],
    ]
    assert [choice_dump["token_ids"] for choice_dump in choice_dumps[:1]] == [[7, 8]]
    assert [choice_dump["matched_stop"] for choice_dump in choice_dumps[1:]] == [2]
    assert [choice_dump["delta"]["content"] for choice_dump in choice_dumps] == ["hi", "!"]


def test_parsed_openai_like_stream_still_emits_tool_calls_and_finish_after_reused_chunks(
    logging_obj: Logging,
) -> None:
    wrapper: Final = _parsed_stream_wrapper("deepseek", logging_obj)
    later_chunks: Final = (
        _parsed_openai_like_chunk("chunk-1", {"content": "checking"}),
        _parsed_openai_like_chunk(
            "chunk-2",
            {
                "tool_calls": [
                    {"index": 0, "id": "call_1", "type": "function", "function": {"name": "f", "arguments": ""}}
                ]
            },
        ),
        _parsed_openai_like_chunk("chunk-3", {"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}),
        _parsed_openai_like_chunk("chunk-4", {}, finish_reason="tool_calls"),
    )

    outputs: Final = tuple(wrapper.chunk_creator(chunk=chunk) for chunk in later_chunks)

    assert [_wire_dump(output)["choices"] for output in outputs if output is not None] == [
        [{"index": 0, "delta": {"content": "checking"}}],
        [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {"id": "call_1", "function": {"arguments": "", "name": "f"}, "type": "function", "index": 0}
                    ]
                },
            }
        ],
        [
            {
                "index": 0,
                "delta": {"tool_calls": [{"function": {"arguments": "{}"}, "type": "function", "index": 0}]},
            }
        ],
        [{"finish_reason": "tool_calls", "index": 0, "delta": {}}],
    ]


@pytest.mark.parametrize(
    "special_delta",
    [
        pytest.param({"audio": {"id": "audio_1", "data": "AAAA", "transcript": "hi"}}, id="audio"),
        pytest.param({"images": [{"type": "image_url", "image_url": {"url": "data:,"}, "index": 0}]}, id="images"),
    ],
)
def test_openai_chunk_creator_dumps_special_delta_attributes_like_other_deltas(
    logging_obj: Logging, special_delta: dict[str, object]
) -> None:
    chunk: Final = ChatCompletionChunk.model_construct(
        id="chunk-1",
        created=1,
        model="gpt-4o",
        object="chat.completion.chunk",
        choices=[{"index": 0, "delta": special_delta, "finish_reason": None}],
    )

    outputs: Final = _later_chunk_outputs("openai", [chunk], logging_obj)

    assert [output.model_dump()["choices"][0]["delta"] for output in outputs] == [
        {
            "audio": None,
            "content": None,
            "function_call": None,
            "provider_specific_fields": None,
            "role": None,
            "tool_calls": None,
            **special_delta,
        }
    ]


@pytest.mark.parametrize(
    "special_delta",
    [
        pytest.param({"audio": {"id": "audio_1", "data": "AAAA", "transcript": "hi"}}, id="audio"),
        pytest.param({"images": [{"type": "image_url", "image_url": {"url": "data:,"}, "index": 0}]}, id="images"),
    ],
)
def test_chunk_creator_keeps_provider_specific_fields_on_special_delta_chunks(
    logging_obj: Logging, special_delta: dict[str, object]
) -> None:
    provider_specific_fields: Final = {"thought_signatures": ["image-thought-signature"]}
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="gemini-3.1-flash-image-preview",
        custom_llm_provider="gemini",
        logging_obj=logging_obj,
    )
    chunk: Final = ModelResponseStream(
        choices=[
            StreamingChoices(index=0, delta=Delta(provider_specific_fields=provider_specific_fields, **special_delta))
        ]
    )

    output: Final = wrapper.chunk_creator(chunk=chunk)

    assert output is not None
    delta: Final = output.choices[0].delta.model_dump()
    assert {key: delta[key] for key in special_delta} == special_delta
    assert delta["provider_specific_fields"] == provider_specific_fields


def test_openai_chunk_creator_keeps_custom_tool_name_key_on_later_chunks(
    logging_obj: Logging,
) -> None:
    chunks: Final = (
        ChatCompletionChunk.model_construct(
            id="chunk-1",
            created=1,
            model="gpt-4o",
            object="chat.completion.chunk",
            choices=[
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {"index": 0, "id": "call_1", "type": "custom", "custom": {"name": "run_python", "input": ""}}
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        ),
        ChatCompletionChunk.model_construct(
            id="chunk-2",
            created=1,
            model="gpt-4o",
            object="chat.completion.chunk",
            choices=[
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "custom": {"input": "print"}}]},
                    "finish_reason": None,
                }
            ],
        ),
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=iter(()),
        model="gpt-4o",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
    )

    emitted_chunks: Final = tuple(
        output for output in (wrapper.chunk_creator(chunk=chunk) for chunk in chunks) if output is not None
    )

    assert [chunk.model_dump()["choices"][0]["delta"]["tool_calls"][0]["custom"] for chunk in emitted_chunks] == [
        {"name": "run_python", "input": ""},
        {"name": None, "input": "print"},
    ]


def test_chunk_creator_preserves_hidden_provider_specific_fields_from_parsed_chunk():
    wrapper = CustomStreamWrapper(
        completion_stream=None,
        model="gemini-3.5-flash",
        logging_obj=MagicMock(),
        custom_llm_provider="vertex_ai",
    )
    parsed_chunk = ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(content="hello", role="assistant"), finish_reason=None)],
    )
    parsed_chunk._hidden_params["provider_specific_fields"] = {"traffic_type": "ON_DEMAND_FLEX"}

    result = wrapper.chunk_creator(chunk=parsed_chunk)

    assert result is not None
    assert result._hidden_params["provider_specific_fields"] == {"traffic_type": "ON_DEMAND_FLEX"}
    assembled = litellm.stream_chunk_builder(chunks=[result])
    assert assembled is not None
    assert assembled._hidden_params["provider_specific_fields"] == {"traffic_type": "ON_DEMAND_FLEX"}


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    ("rates", "expected_cost"),
    [
        ({"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}, 0.0),
        ({"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}, 20e-6),
        ({"input_cost_per_token": 0.0}, None),
        ({}, None),
        (
            {
                "input_cost_per_token": 0.01,
                "output_cost_per_token": 0.02,
                "tiered_pricing": [
                    {"range": [0, 128000], "input_cost_per_token": 0.0, "output_cost_per_token": 0.0}
                ],
            },
            0.0,
        ),
        (
            {
                "tiered_pricing": [
                    {"range": [0, 128000], "input_cost_per_token": 0.0, "output_cost_per_token": 0.0}
                ]
            },
            0.0,
        ),
    ],
)
async def test_stream_usage_distinguishes_free_from_unpriced_calls(
    monkeypatch: pytest.MonkeyPatch, sync_mode: bool, rates: dict[str, object], expected_cost: float | None
) -> None:
    model: Final = "stream-zero-cost-regression"
    monkeypatch.setitem(litellm.model_cost, model, {"litellm_provider": "openai", "mode": "chat", **rates})
    logging_obj: Final = Logging(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion" if sync_mode else "acompletion",
        start_time=1.0,
        litellm_call_id="free-stream",
        function_id="test",
    )
    logging_obj.optional_params = {}
    logging_obj.litellm_params = {}
    logging_obj.stream_options = {"include_usage": True}
    logging_obj.model_call_details["custom_llm_provider"] = "openai"
    chunks: Final = [
        ModelResponseStream(
            id="free-stream",
            created=1,
            model=model,
            choices=[StreamingChoices(index=0, delta=Delta(content="hi"), finish_reason="stop")],
        ),
        ModelResponseStream(
            id="free-stream",
            created=1,
            model=model,
            choices=[],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        ),
    ]
    stream: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=chunks),
        model=model,
        custom_llm_provider="openai",
        logging_obj=logging_obj,
        stream_options={"include_usage": True},
    )
    emitted: Final = tuple(stream) if sync_mode else tuple([chunk async for chunk in stream])
    usage_chunks: Final = tuple(chunk for chunk in emitted if getattr(chunk, "usage", None) is not None)

    assert len(usage_chunks) == 1
    assert usage_chunks[0].usage.prompt_tokens == 10
    assert usage_chunks[0].usage.completion_tokens == 5
    assert getattr(usage_chunks[0].usage, "cost", None) == (
        pytest.approx(expected_cost) if expected_cost is not None else None
    )


def test_the_usage_chunk_carries_the_bill_the_builder_priced_for_the_spend_row() -> None:
    from litellm.litellm_core_utils.streaming_handler import (
        _stamp_usage_cost,  # pyright: ignore[reportPrivateUsage]  # the helper under test
    )

    complete: Final = ModelResponse(model="omni-model", usage=Usage(prompt_tokens=100, completion_tokens=20))
    complete.hidden_params = {"response_cost": 0.00032}
    chunk_usage: Final = Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120)
    setattr(chunk_usage, "cost", 0.037)
    usage_chunk: Final = ModelResponseStream(id="chunk-1", model="omni-model", choices=[], usage=chunk_usage)

    _stamp_usage_cost(usage_chunk, complete)

    assert usage_chunk.usage is not None and usage_chunk.usage.cost == 0.00032, "the client sees what the row bills"


@pytest.mark.parametrize("upstream_cost", [None, 0.001])
def test_rebuilding_a_priced_stream_bills_the_margin_once(monkeypatch: pytest.MonkeyPatch, upstream_cost: float | None) -> None:
    from litellm.litellm_core_utils.core_helpers import stamp_litellm_bill_on_usage
    from litellm.litellm_core_utils.streaming_handler import (
        _stamp_usage_cost,  # pyright: ignore[reportPrivateUsage]  # the helper under test
    )

    monkeypatch.setattr(litellm, "cost_margin_config", {"global": 0.5})
    model: Final = "anthropic/claude-sonnet-4-5"
    shared_usage: Final = Usage(prompt_tokens=9, completion_tokens=16, total_tokens=25)
    if upstream_cost is not None:
        setattr(shared_usage, "cost", upstream_cost)
    reference: Final = ModelResponse(model=model, usage=shared_usage.model_copy())
    billed_once: Final = litellm.completion_cost(reference, custom_llm_provider="anthropic")
    complete: Final = ModelResponse(model=model, usage=shared_usage)
    stamp_litellm_bill_on_usage(complete, shared_usage, billed_once)
    text_chunk: Final = ModelResponseStream(
        id="chunk-1", model=model, choices=[StreamingChoices(index=0, delta=Delta(content="hi"), finish_reason="stop")]
    )
    usage_chunk: Final = ModelResponseStream(id="chunk-1", model=model, choices=[], usage=shared_usage)

    _stamp_usage_cost(usage_chunk, complete)
    rebuilt: Final = litellm.stream_chunk_builder([text_chunk, usage_chunk], messages=[{"role": "user", "content": "hi"}])

    assert rebuilt is not None and rebuilt.usage is not None  # pyright: ignore[reportAttributeAccessIssue]  # ModelResponse carries usage at runtime
    assert usage_chunk.usage is not None and usage_chunk.usage.cost == pytest.approx(billed_once)
    assert litellm.completion_cost(rebuilt, custom_llm_provider="anthropic") == pytest.approx(billed_once), (
        "pricing the rebuilt stream must not margin litellm's own bill again"
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("has_served_model", [True, False])
@pytest.mark.parametrize(
    ("wrapper_provider", "logging_provider"),
    [("openrouter", "openrouter"), ("cached_response", "openrouter"),
     ("openai", "openai"), ("cached_response", "openai")],
)
@pytest.mark.asyncio
async def test_openrouter_served_model_survives_blank_chunks_usage_and_cache_replay(
    sync_mode: bool, has_served_model: bool, wrapper_provider: str, logging_provider: str
) -> None:
    selected_model: Final = "selected-model" if has_served_model else ""
    expected_model: Final = selected_model if logging_provider == "openrouter" and selected_model else "auto"
    logging_obj: Final = Logging(
        model="auto",
        messages=[{"role": "user", "content": "Say hi"}],
        stream=True,
        call_type="completion" if sync_mode else "acompletion",
        start_time=1.0,
        litellm_call_id="openrouter-model-identity",
        function_id="test",
    )
    logging_obj.stream_options = {"include_usage": True}
    logging_obj.model_call_details["custom_llm_provider"] = (
        None if wrapper_provider == "cached_response" else logging_provider
    )
    chunks: Final = [
        ModelResponseStream(
            id="served-stream", created=1, model=None,
            choices=[StreamingChoices(index=0, delta=Delta(role="assistant"))],
        ),
        ModelResponseStream(
            id="served-stream", created=1, model=selected_model,
            choices=[StreamingChoices(index=0, delta=Delta(content="hello"))],
            usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        ),
        ModelResponseStream(
            id="served-stream", created=1, model=None,
            choices=[StreamingChoices(index=0, delta=Delta(content=" world"))],
        ),
        ModelResponseStream(
            id="served-stream", created=1, model="",
            choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")],
        ),
        ModelResponseStream(
            id="served-stream", created=1, model=None, choices=[],
            usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        ),
    ]
    wrapper: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=chunks),
        model="auto", logging_obj=logging_obj, custom_llm_provider=wrapper_provider,
        stream_options={"include_usage": True},
    )
    logging_obj.update_environment_variables(
        litellm_params={}, optional_params={}, model="auto", custom_llm_provider=logging_provider,
    )
    first: Final = next(wrapper) if sync_mode else await wrapper.__anext__()
    second: Final = next(wrapper) if sync_mode else await wrapper.__anext__()
    partial: Final = wrapper.partial_response()
    emitted: Final = [first, second, *(await _collect(wrapper, sync_mode))]
    assembled: Final = litellm.stream_chunk_builder(chunks=emitted)

    assert first.model == "auto"
    assert {chunk.model for chunk in emitted[1:]} == {expected_model}
    assert partial is not None and partial.model == expected_model
    assert assembled is not None and assembled.model == expected_model
    assert assembled.choices[0].message.content == "hello world"
    assert emitted[-1].choices == []
    assert emitted[-1].usage is not None and emitted[-1].usage.total_tokens == 5
    assert second._hidden_params.get("provider_response_model") == (selected_model or None)
    assert wrapper.model == logging_obj.model == logging_obj.model_call_details["model"] == "auto"


def test_chunk_creator_keeps_provider_model_private_across_stream():
    from litellm.litellm_core_utils.add_retry_fallback_headers import (
        get_hidden_params_dict,
    )

    wrapper = CustomStreamWrapper(
        completion_stream=None,
        model="requested-route",
        logging_obj=MagicMock(),
        custom_llm_provider="openai",
    )
    selected_chunk = ModelResponseStream(
        id="chunk-1",
        model="selected-model",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="hello"),
            )
        ],
    )
    terminal_chunk = ModelResponseStream(
        id="chunk-1",
        model=None,
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(),
            )
        ],
    )

    first_result = wrapper.chunk_creator(chunk=selected_chunk)
    terminal_result = wrapper.chunk_creator(chunk=terminal_chunk)

    assert first_result is not None
    assert terminal_result is not None
    assert first_result.model == "requested-route"
    assert terminal_result.model == "requested-route"
    assert (
        get_hidden_params_dict(first_result)["provider_response_model"]
        == "selected-model"
    )
    assert (
        get_hidden_params_dict(terminal_result)["provider_response_model"]
        == "selected-model"
    )

    assembled = litellm.stream_chunk_builder(chunks=[first_result, terminal_result])
    assert assembled is not None
    assert assembled.model == "requested-route"
    assert (
        get_hidden_params_dict(assembled)["provider_response_model"]
        == "selected-model"
    )


def test_assembled_stream_uses_later_provider_model_for_cost(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.litellm_core_utils.add_retry_fallback_headers import (
        get_hidden_params_dict,
    )

    selected_model_info = {
        "input_cost_per_token": 0.000002,
        "output_cost_per_token": 0.000004,
        "litellm_provider": "azure",
    }
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/gpt-4.1-nano-2025-04-14",
        selected_model_info,
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/azure-model-router",
        {
            "input_cost_per_token": 0.00002,
            "output_cost_per_token": 0.00004,
            "litellm_provider": "azure",
        },
    )
    logging_obj = MagicMock()
    logging_obj.model_call_details = {"custom_llm_provider": "azure"}
    wrapper = CustomStreamWrapper(
        completion_stream=None,
        model="azure-model-router",
        logging_obj=logging_obj,
        custom_llm_provider="azure",
    )
    router_chunk = ModelResponseStream(
        id="chunk-1",
        model="azure-model-router",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="hello "),
            )
        ],
    )
    selected_chunk = ModelResponseStream(
        id="chunk-1",
        model="gpt-4.1-nano-2025-04-14",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="world"),
            )
        ],
    )
    terminal_chunk = ModelResponseStream(
        id="chunk-1",
        model="azure-model-router",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(),
            )
        ],
    )

    router_result = wrapper.chunk_creator(chunk=router_chunk)
    selected_result = wrapper.chunk_creator(chunk=selected_chunk)
    terminal_result = wrapper.chunk_creator(chunk=terminal_chunk)

    assert router_result is not None
    assert selected_result is not None
    assert terminal_result is not None
    assert (
        get_hidden_params_dict(router_result)["provider_response_model"]
        == "azure-model-router"
    )
    assert (
        get_hidden_params_dict(selected_result)["provider_response_model"]
        == "gpt-4.1-nano-2025-04-14"
    )
    assert (
        get_hidden_params_dict(terminal_result)["provider_response_model"]
        == "azure-model-router"
    )

    assembled = litellm.stream_chunk_builder(
        chunks=[router_result, selected_result, terminal_result]
    )
    assert assembled is not None
    assert assembled.model == "gpt-4.1-nano-2025-04-14"
    assert (
        get_hidden_params_dict(assembled)["provider_response_model"]
        == "gpt-4.1-nano-2025-04-14"
    )
    assembled.usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    assert litellm.completion_cost(
        completion_response=assembled,
        custom_llm_provider="azure",
    ) == pytest.approx(
        10 * selected_model_info["input_cost_per_token"]
        + 5 * selected_model_info["output_cost_per_token"]
    )


@pytest.mark.asyncio
async def test_async_stream_assembled_response_keeps_vertex_traffic_type(logging_obj: Logging):
    content_chunk = ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(content="hello", role="assistant"), finish_reason=None)],
    )
    final_chunk = ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(content=""), finish_reason="stop")],
    )
    setattr(final_chunk, "usage", Usage(prompt_tokens=7, completion_tokens=5, total_tokens=12))
    final_chunk._hidden_params["provider_specific_fields"] = {"traffic_type": "ON_DEMAND_FLEX"}

    async def _stream():
        yield content_chunk
        yield final_chunk

    wrapper = CustomStreamWrapper(
        completion_stream=_stream(),
        model="gemini-3.5-flash",
        logging_obj=logging_obj,
        custom_llm_provider="vertex_ai",
        stream_options={"include_usage": True},
    )

    received = [chunk async for chunk in wrapper]

    assembled = litellm.stream_chunk_builder(chunks=received, messages=[{"role": "user", "content": "hi"}])
    assert assembled is not None
    assert assembled._hidden_params["provider_specific_fields"]["traffic_type"] == "ON_DEMAND_FLEX"


@pytest.mark.asyncio
async def test_async_fake_stream_final_chunk_carries_hidden_usage(logging_obj: Logging):
    from litellm.llms.base_llm.base_model_iterator import MockResponseIterator
    from litellm.types.utils import ModelResponse

    model_response = ModelResponse(
        id="chatcmpl-fake-stream",
        model="my-random-model",
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hello world"},
                "finish_reason": "stop",
            }
        ],
    )
    model_response.usage = Usage(prompt_tokens=1234, completion_tokens=7, total_tokens=1241)

    wrapper = CustomStreamWrapper(
        completion_stream=MockResponseIterator(model_response=model_response),
        model="my-random-model",
        custom_llm_provider="anthropic",
        logging_obj=logging_obj,
    )

    final_chunk = None
    async for chunk in wrapper:
        final_chunk = chunk

    assert final_chunk is not None
    hidden_usage = final_chunk._hidden_params.get("usage")
    assert hidden_usage is not None
    assert hidden_usage.prompt_tokens == 1234
    assert hidden_usage.completion_tokens == 7
    assert hidden_usage.total_tokens == 1241


def _streaming_wrapper_for_unit_test(
    model: str,
    custom_llm_provider: str,
    chunks: list[ModelResponseStream],
) -> CustomStreamWrapper:
    return CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=chunks),
        model=model,
        custom_llm_provider=custom_llm_provider,
        logging_obj=Logging(
            model=model,
            messages=[{"role": "user", "content": "unit test"}],
            stream=True,
            call_type="completion",
            start_time=0.0,
            litellm_call_id="unit-test-call",
            function_id="unit-test-function",
        ),
    )


def _unit_test_streaming_chunk(
    content: str | None,
    finish_reason: str | None = None,
    role: str | None = "assistant",
) -> ModelResponseStream:
    return ModelResponseStream(
        id="unit-test-stream",
        created=1,
        model="unit-test-model",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(content=content, role=role),
                finish_reason=finish_reason,
            )
        ],
    )


def test_completion_azure_stream_content_filter_no_delta():
    """
    Tests streaming from Azure when the chunks have no delta because they represent the filtered content
    """
    try:
        chunks = [
            {
                "id": "chatcmpl-9SQxdH5hODqkWyJopWlaVOOUnFwlj",
                "choices": [
                    {
                        "delta": {"content": "", "role": "assistant"},
                        "finish_reason": None,
                        "index": 0,
                    }
                ],
                "created": 1716563849,
                "model": "gpt-4o-2024-05-13",
                "object": "chat.completion.chunk",
                "system_fingerprint": "fp_5f4bad809a",
            },
            {
                "id": "chatcmpl-9SQxdH5hODqkWyJopWlaVOOUnFwlj",
                "choices": [
                    {"delta": {"content": "This"}, "finish_reason": None, "index": 0}
                ],
                "created": 1716563849,
                "model": "gpt-4o-2024-05-13",
                "object": "chat.completion.chunk",
                "system_fingerprint": "fp_5f4bad809a",
            },
            {
                "id": "chatcmpl-9SQxdH5hODqkWyJopWlaVOOUnFwlj",
                "choices": [
                    {"delta": {"content": " is"}, "finish_reason": None, "index": 0}
                ],
                "created": 1716563849,
                "model": "gpt-4o-2024-05-13",
                "object": "chat.completion.chunk",
                "system_fingerprint": "fp_5f4bad809a",
            },
            {
                "id": "chatcmpl-9SQxdH5hODqkWyJopWlaVOOUnFwlj",
                "choices": [
                    {"delta": {"content": " a"}, "finish_reason": None, "index": 0}
                ],
                "created": 1716563849,
                "model": "gpt-4o-2024-05-13",
                "object": "chat.completion.chunk",
                "system_fingerprint": "fp_5f4bad809a",
            },
            {
                "id": "chatcmpl-9SQxdH5hODqkWyJopWlaVOOUnFwlj",
                "choices": [
                    {"delta": {"content": " dummy"}, "finish_reason": None, "index": 0}
                ],
                "created": 1716563849,
                "model": "gpt-4o-2024-05-13",
                "object": "chat.completion.chunk",
                "system_fingerprint": "fp_5f4bad809a",
            },
            {
                "id": "chatcmpl-9SQxdH5hODqkWyJopWlaVOOUnFwlj",
                "choices": [
                    {
                        "delta": {"content": " response"},
                        "finish_reason": None,
                        "index": 0,
                    }
                ],
                "created": 1716563849,
                "model": "gpt-4o-2024-05-13",
                "object": "chat.completion.chunk",
                "system_fingerprint": "fp_5f4bad809a",
            },
            {
                "id": "",
                "choices": [
                    {
                        "finish_reason": None,
                        "index": 0,
                        "content_filter_offsets": {
                            "check_offset": 35159,
                            "start_offset": 35159,
                            "end_offset": 36150,
                        },
                        "content_filter_results": {
                            "hate": {"filtered": False, "severity": "safe"},
                            "self_harm": {"filtered": False, "severity": "safe"},
                            "sexual": {"filtered": False, "severity": "safe"},
                            "violence": {"filtered": False, "severity": "safe"},
                        },
                    }
                ],
                "created": 0,
                "model": "",
                "object": "",
            },
            {
                "id": "chatcmpl-9SQxdH5hODqkWyJopWlaVOOUnFwlj",
                "choices": [
                    {"delta": {"content": "."}, "finish_reason": None, "index": 0}
                ],
                "created": 1716563849,
                "model": "gpt-4o-2024-05-13",
                "object": "chat.completion.chunk",
                "system_fingerprint": "fp_5f4bad809a",
            },
            {
                "id": "chatcmpl-9SQxdH5hODqkWyJopWlaVOOUnFwlj",
                "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}],
                "created": 1716563849,
                "model": "gpt-4o-2024-05-13",
                "object": "chat.completion.chunk",
                "system_fingerprint": "fp_5f4bad809a",
            },
            {
                "id": "",
                "choices": [
                    {
                        "finish_reason": None,
                        "index": 0,
                        "content_filter_offsets": {
                            "check_offset": 36150,
                            "start_offset": 36060,
                            "end_offset": 37029,
                        },
                        "content_filter_results": {
                            "hate": {"filtered": False, "severity": "safe"},
                            "self_harm": {"filtered": False, "severity": "safe"},
                            "sexual": {"filtered": False, "severity": "safe"},
                            "violence": {"filtered": False, "severity": "safe"},
                        },
                    }
                ],
                "created": 0,
                "model": "",
                "object": "",
            },
        ]

        chunk_list = []
        for chunk in chunks:
            new_chunk = litellm.ModelResponseStream(id=chunk["id"])
            if "choices" in chunk and isinstance(chunk["choices"], list):
                new_choices = []
                for choice in chunk["choices"]:
                    if isinstance(choice, litellm.utils.StreamingChoices):
                        _new_choice = choice
                    elif isinstance(choice, dict):
                        _new_choice = litellm.utils.StreamingChoices(**choice)
                    new_choices.append(_new_choice)
                new_chunk.choices = new_choices
            chunk_list.append(new_chunk)

        completion_stream = ModelResponseListIterator(model_responses=chunk_list)

        litellm.set_verbose = True

        response = litellm.CustomStreamWrapper(
            completion_stream=completion_stream,
            model="gpt-4-0613",
            custom_llm_provider="cached_response",
            logging_obj=litellm.Logging(
                model="gpt-4-0613",
                messages=[{"role": "user", "content": "Hey"}],
                stream=True,
                call_type="completion",
                start_time=time.time(),
                litellm_call_id="12345",
                function_id="1245",
            ),
        )

        for idx, chunk in enumerate(response):
            complete_response = ""
            for idx, chunk in enumerate(response):
                # print
                delta = chunk.choices[0].delta
                content = delta.content if delta else None
                complete_response += content or ""
                if chunk.choices[0].finish_reason is not None:
                    break
            assert len(complete_response) > 0

    except Exception as e:
        pytest.fail(f"An exception occurred - {str(e)}")


@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize(
    "sync_mode",
    [True],
)  # ,
@pytest.mark.asyncio
@pytest.mark.flaky(retries=3, delay=1)
async def test_completion_gemini_stream_accumulated_json(sync_mode):
    try:
        from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

        litellm.set_verbose = True
        print("Streaming gemini response")
        function1 = [
            {
                "name": "get_current_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        },
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            }
        ]
        messages = [
            {
                "role": "user",
                "content": "What is the weather like in Boston, MA?. You must provide me with a tool call in your response.",
            }
        ]
        print("testing gemini streaming")
        complete_response = ""
        # Add any assertions here to check the response
        non_empty_chunks = 0
        chunks = []
        if sync_mode:
            client = HTTPHandler(concurrent_limit=1)
            with patch.object(
                client, "post", side_effect=gemini_mock_post_streaming
            ) as mock_client:
                response = completion(
                    model="gemini/gemini-2.5-flash-lite",
                    messages=messages,
                    stream=True,
                    functions=function1,
                    client=client,
                )

                for idx, chunk in enumerate(response):
                    print(chunk)
                    chunks.append(chunk)
                    # print(chunk.choices[0].delta)
                    chunk, finished = streaming_format_tests(idx, chunk)
                    print(f"finished: {finished}")
                    if finished:
                        break
                    non_empty_chunks += 1
                    complete_response += chunk

                mock_client.assert_called_once()
        else:
            client = AsyncHTTPHandler(concurrent_limit=1)
            with patch.object(
                client, "post", side_effect=gemini_mock_post_streaming
            ) as mock_client:
                response = await litellm.acompletion(
                    model="gemini/gemini-2.5-flash-lite",
                    messages=messages,
                    stream=True,
                    functions=function1,
                )

                idx = 0
                async for chunk in response:
                    print(chunk)
                    chunks.append(chunk)
                    # print(chunk.choices[0].delta)
                    chunk, finished = streaming_format_tests(idx, chunk)
                    if finished:
                        break
                    non_empty_chunks += 1
                    complete_response += chunk
                    idx += 1

        # if complete_response.strip() == "":
        #     raise Exception("Empty response received")
        print(f"completion_response: {complete_response}")

        assert (
            complete_response
            == "Twelve-year-old Finn was never one for adventure. He preferred the comfort of his room, his nose buried in a book, to the chaotic world outside."
        )
        # assert non_empty_chunks > 1
    except litellm.InternalServerError as e:
        pass
    except litellm.RateLimitError as e:
        pass
    except Exception as e:
        # if "429 Resource has been exhausted":
        #     return
        pytest.fail(f"Error occurred: {e}")


def test_unit_test_custom_stream_wrapper():
    """
    Test if last streaming chunk ends with '?', if the message repeats itself.
    """
    litellm.set_verbose = False
    chunk = {
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "created": 1694268190,
        "model": "gpt-3.5-turbo-0125",
        "system_fingerprint": "fp_44709d6fcb",
        "choices": [
            {"index": 0, "delta": {"content": "How are you?"}, "finish_reason": "stop"}
        ],
    }
    chunk = litellm.ModelResponseStream(**chunk)

    completion_stream = ModelResponseIterator(model_response=chunk)

    response = litellm.CustomStreamWrapper(
        completion_stream=completion_stream,
        model="gpt-3.5-turbo",
        custom_llm_provider="cached_response",
        logging_obj=litellm.Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hey"}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="12345",
            function_id="1245",
        ),
    )

    freq = 0
    for chunk in response:
        if chunk.choices[0].delta.content is not None:
            if "How are you?" in chunk.choices[0].delta.content:
                freq += 1
    assert freq == 1


@pytest.mark.parametrize(
    "loop_amount",
    [
        litellm.REPEATED_STREAMING_CHUNK_LIMIT + 1,
        litellm.REPEATED_STREAMING_CHUNK_LIMIT - 1,
    ],
)
@pytest.mark.parametrize(
    "chunk_value, expected_chunk_fail",
    [("How are you?", True), ("{", False), ("", False), (None, False)],
)
def test_unit_test_custom_stream_wrapper_repeating_chunk(
    loop_amount, chunk_value, expected_chunk_fail
):
    """
    Test if InternalServerError raised if model enters infinite loop

    Test if request passes if model loop is below accepted limit
    """
    litellm.set_verbose = False
    chunks = [
        litellm.ModelResponseStream(
            id="chatcmpl-123",
            created=1694268190,
            model="gpt-3.5-turbo-0125",
            system_fingerprint="fp_44709d6fcb",
            choices=[
                {
                    "index": 0,
                    "delta": {"content": chunk_value},
                    "finish_reason": "stop",
                }
            ],
        )
    ] * loop_amount
    completion_stream = ModelResponseListIterator(model_responses=chunks)

    response = litellm.CustomStreamWrapper(
        completion_stream=completion_stream,
        model="gpt-3.5-turbo",
        custom_llm_provider="cached_response",
        logging_obj=litellm.Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hey"}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="12345",
            function_id="1245",
        ),
    )

    print(f"expected_chunk_fail: {expected_chunk_fail}")

    if (loop_amount > litellm.REPEATED_STREAMING_CHUNK_LIMIT) and expected_chunk_fail:
        def _drain():
            for chunk in response:
                continue

        with pytest.raises(
            (litellm.InternalServerError, litellm.exceptions.MidStreamFallbackError)
        ):
            _drain()
    else:
        for chunk in response:
            continue


def test_unit_test_gemini_streaming_content_filter():
    chunks = [
        {
            "text": "##",
            "tool_use": None,
            "is_finished": False,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 37, "completion_tokens": 1, "total_tokens": 38},
            "index": 0,
        },
        {
            "text": "",
            "is_finished": False,
            "finish_reason": "",
            "usage": None,
            "index": 0,
            "tool_use": None,
        },
        {
            "text": " Downsides of Prompt Hacking in a Customer Portal\n\nWhile prompt engineering can be incredibly",
            "tool_use": None,
            "is_finished": False,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 37, "completion_tokens": 17, "total_tokens": 54},
            "index": 0,
        },
        {
            "text": "",
            "is_finished": False,
            "finish_reason": "",
            "usage": None,
            "index": 0,
            "tool_use": None,
        },
        {
            "text": "",
            "tool_use": None,
            "is_finished": False,
            "finish_reason": "content_filter",
            "usage": {"prompt_tokens": 37, "completion_tokens": 17, "total_tokens": 54},
            "index": 0,
        },
        {
            "text": "",
            "is_finished": False,
            "finish_reason": "",
            "usage": None,
            "index": 0,
            "tool_use": None,
        },
    ]

    completion_stream = ModelResponseListIterator(model_responses=chunks)

    response = litellm.CustomStreamWrapper(
        completion_stream=completion_stream,
        model="gemini/gemini-1.5-pro",
        custom_llm_provider="gemini",
        logging_obj=litellm.Logging(
            model="gemini/gemini-1.5-pro",
            messages=[{"role": "user", "content": "Hey"}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="12345",
            function_id="1245",
        ),
    )

    stream_finish_reason: Optional[str] = None
    idx = 0
    for chunk in response:
        print(f"chunk: {chunk}")
        if chunk.choices[0].finish_reason is not None:
            stream_finish_reason = chunk.choices[0].finish_reason
        idx += 1
    print(f"num chunks: {idx}")
    assert stream_finish_reason == "content_filter"


def test_unit_test_custom_stream_wrapper_openai():
    """
    Test if last streaming chunk ends with '?', if the message repeats itself.
    """
    litellm.set_verbose = False
    chunk = {
        "id": "chatcmpl-9mWtyDnikZZoB75DyfUzWUxiiE2Pi",
        "choices": [
            litellm.utils.StreamingChoices(
                delta=litellm.utils.Delta(
                    content=None, function_call=None, role=None, tool_calls=None
                ),
                finish_reason="content_filter",
                index=0,
                logprobs=None,
            )
        ],
        "created": 1721353246,
        "model": "gpt-3.5-turbo",
        "object": "chat.completion.chunk",
        "system_fingerprint": None,
        "usage": None,
    }
    chunk = litellm.ModelResponseStream(**chunk)

    completion_stream = ModelResponseIterator(model_response=chunk)

    response = litellm.CustomStreamWrapper(
        completion_stream=completion_stream,
        model="gpt-3.5-turbo",
        custom_llm_provider="azure",
        logging_obj=litellm.Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hey"}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="12345",
            function_id="1245",
        ),
    )

    stream_finish_reason: Optional[str] = None
    for chunk in response:
        assert chunk.choices[0].delta.content is None
        if chunk.choices[0].finish_reason is not None:
            stream_finish_reason = chunk.choices[0].finish_reason
    assert stream_finish_reason == "content_filter"


def test_aamazing_unit_test_custom_stream_wrapper_n():
    """
    Test if the translated output maps exactly to the received openai input

    Relevant issue: https://github.com/BerriAI/litellm/issues/3276
    """
    chunks = [
        {
            "id": "chatcmpl-9HzZIMCtVq7CbTmdwEZrktiTeoiYe",
            "object": "chat.completion.chunk",
            "created": 1714075272,
            "model": "gpt-4-0613",
            "system_fingerprint": None,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "It"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "It",
                                "logprob": -1.5952516,
                                "bytes": [73, 116],
                                "top_logprobs": [
                                    {
                                        "token": "Brown",
                                        "logprob": -0.7358765,
                                        "bytes": [66, 114, 111, 119, 110],
                                    }
                                ],
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-9HzZIMCtVq7CbTmdwEZrktiTeoiYe",
            "object": "chat.completion.chunk",
            "created": 1714075272,
            "model": "gpt-4-0613",
            "system_fingerprint": None,
            "choices": [
                {
                    "index": 1,
                    "delta": {"content": "Brown"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "Brown",
                                "logprob": -0.7358765,
                                "bytes": [66, 114, 111, 119, 110],
                                "top_logprobs": [
                                    {
                                        "token": "Brown",
                                        "logprob": -0.7358765,
                                        "bytes": [66, 114, 111, 119, 110],
                                    }
                                ],
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-9HzZIMCtVq7CbTmdwEZrktiTeoiYe",
            "object": "chat.completion.chunk",
            "created": 1714075272,
            "model": "gpt-4-0613",
            "system_fingerprint": None,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "'s"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "'s",
                                "logprob": -0.006786893,
                                "bytes": [39, 115],
                                "top_logprobs": [
                                    {
                                        "token": "'s",
                                        "logprob": -0.006786893,
                                        "bytes": [39, 115],
                                    }
                                ],
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-9HzZIMCtVq7CbTmdwEZrktiTeoiYe",
            "object": "chat.completion.chunk",
            "created": 1714075272,
            "model": "gpt-4-0613",
            "system_fingerprint": None,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": " impossible"},
                    "logprobs": {
                        "content": [
                            {
                                "token": " impossible",
                                "logprob": -0.06528423,
                                "bytes": [
                                    32,
                                    105,
                                    109,
                                    112,
                                    111,
                                    115,
                                    115,
                                    105,
                                    98,
                                    108,
                                    101,
                                ],
                                "top_logprobs": [
                                    {
                                        "token": " impossible",
                                        "logprob": -0.06528423,
                                        "bytes": [
                                            32,
                                            105,
                                            109,
                                            112,
                                            111,
                                            115,
                                            115,
                                            105,
                                            98,
                                            108,
                                            101,
                                        ],
                                    }
                                ],
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-9HzZIMCtVq7CbTmdwEZrktiTeoiYe",
            "object": "chat.completion.chunk",
            "created": 1714075272,
            "model": "gpt-4-0613",
            "system_fingerprint": None,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "—even"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "—even",
                                "logprob": -9999.0,
                                "bytes": [226, 128, 148, 101, 118, 101, 110],
                                "top_logprobs": [
                                    {
                                        "token": " to",
                                        "logprob": -0.12302828,
                                        "bytes": [32, 116, 111],
                                    }
                                ],
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-9HzZIMCtVq7CbTmdwEZrktiTeoiYe",
            "object": "chat.completion.chunk",
            "created": 1714075272,
            "model": "gpt-4-0613",
            "system_fingerprint": None,
            "choices": [
                {"index": 0, "delta": {}, "logprobs": None, "finish_reason": "length"}
            ],
        },
        {
            "id": "chatcmpl-9HzZIMCtVq7CbTmdwEZrktiTeoiYe",
            "object": "chat.completion.chunk",
            "created": 1714075272,
            "model": "gpt-4-0613",
            "system_fingerprint": None,
            "choices": [
                {"index": 1, "delta": {}, "logprobs": None, "finish_reason": "stop"}
            ],
        },
    ]

    litellm.set_verbose = True

    chunk_list = []
    for chunk in chunks:
        new_chunk = litellm.ModelResponseStream(id=chunk["id"])
        if "choices" in chunk and isinstance(chunk["choices"], list):
            print("INSIDE CHUNK CHOICES!")
            new_choices = []
            for choice in chunk["choices"]:
                if isinstance(choice, litellm.utils.StreamingChoices):
                    _new_choice = choice
                elif isinstance(choice, dict):
                    _new_choice = litellm.utils.StreamingChoices(**choice)
                new_choices.append(_new_choice)
            new_chunk.choices = new_choices
        chunk_list.append(new_chunk)

    completion_stream = ModelResponseListIterator(model_responses=chunk_list)

    response = litellm.CustomStreamWrapper(
        completion_stream=completion_stream,
        model="gpt-4-0613",
        custom_llm_provider="cached_response",
        logging_obj=litellm.Logging(
            model="gpt-4-0613",
            messages=[{"role": "user", "content": "Hey"}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="12345",
            function_id="1245",
        ),
    )
    opening_chunk_positions: Final = frozenset(
        next(position for position, upstream in enumerate(chunks) if upstream["choices"][0]["index"] == index)
        for index in {upstream["choices"][0]["index"] for upstream in chunks}
    )

    for idx, chunk in enumerate(response):
        chunk_dict = {}
        try:
            chunk_dict = chunk.model_dump(exclude_none=True)
        except Exception:
            chunk_dict = chunk.dict(exclude_none=True)

        chunk_dict.pop("created")
        chunks[idx].pop("created")
        if chunks[idx]["system_fingerprint"] is None:
            chunks[idx].pop("system_fingerprint", None)
        if idx in opening_chunk_positions:
            for choice in chunk_dict["choices"]:
                assert choice["delta"].pop("role") == "assistant"

        for choice in chunks[idx]["choices"]:
            # ignore finish reason None - since our pydantic object is set to exclude_none = true
            if "finish_reason" in choice and choice["finish_reason"] is None:
                choice.pop("finish_reason")
            if "logprobs" in choice and choice["logprobs"] is None:
                choice.pop("logprobs")

        assert (
            chunk_dict == chunks[idx]
        ), f"idx={idx} translated chunk = {chunk_dict} != openai chunk = {chunks[idx]}"


@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("transport", ["sdk", "http_handler"])
@pytest.mark.parametrize("separate_finish", [False, True])
@pytest.mark.parametrize(
    "delta_kind,finish_reason,expected",
    [
        ("tool", "stop", "tool_calls"),
        ("tool", "length", "length"),
        ("tool", "content_filter", "content_filter"),
        ("tool", "tool_calls", "tool_calls"),
        ("empty_tools", "stop", "stop"),
        ("text", "stop", "stop"),
        ("function", "stop", "stop"),
    ],
)
async def test_openai_compatible_tool_stream_finish_reason(
    async_stream: bool,
    transport: str,
    separate_finish: bool,
    delta_kind: str,
    finish_reason: str,
    expected: str,
    logging_obj: Logging,
) -> None:
    function: Final = {"name": "get_weather", "arguments": "{}"}
    delta: Final = {
        "tool": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": function}]},
        "empty_tools": {"content": "Hello", "tool_calls": []},
        "text": {"content": "Hello"},
        "function": {"function_call": function},
    }[delta_kind]
    choices: Final = (
        {"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": None if separate_finish else finish_reason},
        *(({"index": 0, "delta": {}, "finish_reason": finish_reason},) if separate_finish else ()),
    )
    body: Final = "".join(
        "data: " + json.dumps({
            "id": "chatcmpl-tool-stop", "object": "chat.completion.chunk", "created": 1,
            "model": "m", "choices": [choice],
        }) + "\n\n"
        for choice in choices
    ) + "data: [DONE]\n\n"
    raw_response: Final = httpx.Response(
        200, content=body, headers={"content-type": "text/event-stream"},
        request=httpx.Request("POST", "https://provider.example/v1/chat/completions"),
    )
    client: Final = AsyncOpenAI(api_key="unused") if async_stream else OpenAI(api_key="unused")
    stream: Final = (
        (
            AsyncStream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
            if isinstance(client, AsyncOpenAI)
            else Stream(cast_to=ChatCompletionChunk, response=raw_response, client=client)
        )
        if transport == "sdk"
        else OpenAIChatCompletionStreamingHandler(
            streaming_response=raw_response.aiter_lines() if async_stream else raw_response.iter_lines(),
            sync_stream=not async_stream,
        )
    )
    response: Final = CustomStreamWrapper(
        completion_stream=stream, model="m", logging_obj=logging_obj,
        custom_llm_provider="openai" if transport == "sdk" else "hosted_vllm",
    )
    try:
        received: Final = [chunk async for chunk in response] if async_stream else list(response)
        assert [chunk.choices[0].finish_reason for chunk in received if chunk.choices[0].finish_reason] == [expected]
        assembled: Final = litellm.stream_chunk_builder(received)
        assert assembled.choices[0].finish_reason == expected
        assert litellm.stream_chunk_builder(response.chunks).choices[0].finish_reason == expected
        if delta_kind == "tool":
            assert [tool.model_dump() for tool in assembled.choices[0].message.tool_calls] == [
                {"id": "call_1", "type": "function", "function": function}
            ]
    finally:
        if isinstance(client, AsyncOpenAI):
            await client.close()
        else:
            client.close()


_StreamTransport = Literal["sync", "async", "async_over_sync"]
_STREAM_TRANSPORTS: Final[tuple[_StreamTransport, ...]] = ("sync", "async", "async_over_sync")
_UPSTREAM_CHUNK_KINDS: Final = ("openai_sdk", "litellm")
_LATE_ARGUMENTS: Final = '{"city": "Paris"}'


def _upstream_chunk(
    kind: str, choices: Sequence[Mapping[str, object]], usage: Mapping[str, int] | None = None
) -> ChatCompletionChunk | ModelResponseStream:
    fields: Final[dict[str, object]] = {
        "id": "chatcmpl-late",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-6.2-sol",
        "choices": choices,
        **({"usage": usage} if usage else {}),
    }
    return ChatCompletionChunk.model_validate(fields) if kind == "openai_sdk" else ModelResponseStream(**fields)


def _upstream_choice(delta: Mapping[str, object], finish_reason: str | None = None, index: int = 0) -> Mapping[str, object]:
    return {"index": index, "delta": delta, "finish_reason": finish_reason}


async def _stream_upstream_chunks(
    logging_obj: Logging,
    kind: str,
    transport: _StreamTransport,
    chunks: Sequence[ChatCompletionChunk | ModelResponseStream],
    stream_options: ChatCompletionStreamOptionsParam | None = None,
) -> tuple[CustomStreamWrapper, list[ModelResponseStream]]:
    wrapper: Final = CustomStreamWrapper(
        completion_stream=_as_async(iter(chunks)) if transport == "async" else iter(chunks),
        model="gpt-6.2-sol",
        logging_obj=logging_obj,
        custom_llm_provider="openai" if kind == "openai_sdk" else "hosted_vllm",
        stream_options=stream_options,
    )
    return wrapper, await _collect(wrapper, sync_mode=transport == "sync")


def _chunk_finish_reasons(received: Sequence[ModelResponseStream]) -> list[str | None]:
    return [chunk.choices[0].finish_reason if chunk.choices else None for chunk in received]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
@pytest.mark.parametrize("kind", _UPSTREAM_CHUNK_KINDS)
async def test_tool_call_streamed_after_an_empty_finish_chunk_ends_with_one_tool_calls_finish(
    logging_obj: Logging, kind: str, transport: _StreamTransport
) -> None:
    wrapper, received = await _stream_upstream_chunks(
        logging_obj,
        kind,
        transport,
        (
            _upstream_chunk(kind, [_upstream_choice({"role": "assistant", "content": "Checking."})]),
            _upstream_chunk(kind, [_upstream_choice({}, "stop")]),
            _upstream_chunk(
                kind,
                [
                    _upstream_choice(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": ""},
                                }
                            ]
                        }
                    )
                ],
            ),
            _upstream_chunk(
                kind, [_upstream_choice({"tool_calls": [{"index": 0, "function": {"arguments": _LATE_ARGUMENTS}}]})]
            ),
        ),
    )

    assembled: Final = litellm.stream_chunk_builder(received)
    assert _chunk_finish_reasons(received) == [None] * (len(received) - 1) + ["tool_calls"], received
    assert assembled.choices[0].message.content == "Checking."
    assert [tool.model_dump() for tool in assembled.choices[0].message.tool_calls] == [
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": _LATE_ARGUMENTS}}
    ]
    assert litellm.stream_chunk_builder(wrapper.chunks).choices[0].finish_reason == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
@pytest.mark.parametrize("kind", _UPSTREAM_CHUNK_KINDS)
@pytest.mark.parametrize(
    "late_delta",
    [
        {"content": " Done."},
        {"reasoning_content": "Thinking more"},
        {"function_call": {"name": "get_weather", "arguments": _LATE_ARGUMENTS}},
    ],
    ids=["content", "reasoning_content", "function_call"],
)
async def test_output_streamed_after_an_empty_finish_chunk_reaches_the_caller_before_the_finish(
    logging_obj: Logging, kind: str, transport: _StreamTransport, late_delta: Mapping[str, object]
) -> None:
    _, received = await _stream_upstream_chunks(
        logging_obj,
        kind,
        transport,
        (
            _upstream_chunk(kind, [_upstream_choice({"role": "assistant", "content": "Checking."})]),
            _upstream_chunk(kind, [_upstream_choice({}, "stop")]),
            _upstream_chunk(kind, [_upstream_choice(late_delta)]),
        ),
    )

    assert [chunk.choices[0].delta.model_dump(exclude_none=True, exclude={"role"}) for chunk in received] == [
        {"content": "Checking."},
        late_delta,
        {},
    ]
    assert _chunk_finish_reasons(received) == [None, None, "stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
@pytest.mark.parametrize("kind", _UPSTREAM_CHUNK_KINDS)
async def test_finish_reason_sent_with_output_after_an_empty_finish_chunk_is_the_one_finish(
    logging_obj: Logging, kind: str, transport: _StreamTransport
) -> None:
    _, received = await _stream_upstream_chunks(
        logging_obj,
        kind,
        transport,
        (
            _upstream_chunk(kind, [_upstream_choice({"role": "assistant", "content": "Checking."})]),
            _upstream_chunk(kind, [_upstream_choice({}, "stop")]),
            _upstream_chunk(kind, [_upstream_choice({"content": " More"}, "length")]),
        ),
    )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in received) == "Checking. More"
    assert _chunk_finish_reasons(received) == [None] * (len(received) - 1) + ["length"], received


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
@pytest.mark.parametrize("kind", _UPSTREAM_CHUNK_KINDS)
async def test_content_sent_with_the_finish_keeps_its_place_ahead_of_later_content(
    logging_obj: Logging, kind: str, transport: _StreamTransport
) -> None:
    _, received = await _stream_upstream_chunks(
        logging_obj,
        kind,
        transport,
        (
            _upstream_chunk(kind, [_upstream_choice({"role": "assistant", "content": "Checking."})]),
            _upstream_chunk(kind, [_upstream_choice({"content": " Done."}, "stop")]),
            _upstream_chunk(kind, [_upstream_choice({"content": " More"})]),
        ),
    )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in received) == "Checking. Done. More"
    assert _chunk_finish_reasons(received) == [None] * (len(received) - 1) + ["stop"], received


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
@pytest.mark.parametrize("kind", _UPSTREAM_CHUNK_KINDS)
async def test_usage_chunk_after_an_empty_finish_chunk_still_follows_the_finish(
    logging_obj: Logging, kind: str, transport: _StreamTransport
) -> None:
    _, received = await _stream_upstream_chunks(
        logging_obj,
        kind,
        transport,
        (
            _upstream_chunk(kind, [_upstream_choice({"role": "assistant", "content": "Hi"})]),
            _upstream_chunk(kind, [_upstream_choice({}, "stop")]),
            _upstream_chunk(kind, [], usage={"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}),
        ),
        stream_options={"include_usage": True},
    )

    assert [
        (finish_reason, getattr(getattr(chunk, "usage", None), "total_tokens", None))
        for chunk, finish_reason in zip(received, _chunk_finish_reasons(received))
    ] == [(None, None), ("stop", None), (None, 11)]


_TOOL_CALL_START: Final = {
    "tool_calls": [
        {"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ""}}
    ]
}
_TOOL_CALL_ARGUMENTS: Final = {"tool_calls": [{"index": 0, "function": {"arguments": _LATE_ARGUMENTS}}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
@pytest.mark.parametrize("kind", _UPSTREAM_CHUNK_KINDS)
async def test_choice_that_finishes_while_another_choice_streams_keeps_its_place(
    logging_obj: Logging, kind: str, transport: _StreamTransport
) -> None:
    _, received = await _stream_upstream_chunks(
        logging_obj,
        kind,
        transport,
        (
            _upstream_chunk(kind, [_upstream_choice({"role": "assistant", "content": "A"})]),
            _upstream_chunk(kind, [_upstream_choice({"role": "assistant", "content": "B"}, index=1)]),
            _upstream_chunk(kind, [_upstream_choice({}, "stop")]),
            _upstream_chunk(kind, [_upstream_choice({"content": "C"}, index=1)]),
            _upstream_chunk(kind, [_upstream_choice({}, "stop", index=1)]),
        ),
    )

    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in received))
    events: Final = [
        (choice.index, choice.delta.content or choice.finish_reason)
        for choice in choices
        if choice.delta.content or choice.finish_reason
    ]
    assert events[:4] == [(0, "A"), (1, "B"), (0, "stop"), (1, "C")], received


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
@pytest.mark.parametrize("kind", _UPSTREAM_CHUNK_KINDS)
@pytest.mark.parametrize(
    "between",
    [
        ({},),
        ({"role": "assistant"},),
        ({}, {"role": "assistant"}),
    ],
    ids=["empty", "role_only", "empty_then_role_only"],
)
async def test_tool_call_after_an_early_finish_and_empty_chunks_still_precedes_the_finish(
    logging_obj: Logging, kind: str, transport: _StreamTransport, between: tuple[Mapping[str, object], ...]
) -> None:
    _, received = await _stream_upstream_chunks(
        logging_obj,
        kind,
        transport,
        (
            _upstream_chunk(kind, [_upstream_choice({"role": "assistant", "content": "Checking."})]),
            _upstream_chunk(kind, [_upstream_choice({}, "stop")]),
            *(_upstream_chunk(kind, [_upstream_choice(delta)]) for delta in between),
            _upstream_chunk(kind, [_upstream_choice(_TOOL_CALL_START)]),
            _upstream_chunk(kind, [_upstream_choice(_TOOL_CALL_ARGUMENTS)]),
        ),
    )

    assert _chunk_finish_reasons(received) == [None] * (len(received) - 1) + ["tool_calls"], received
    assert litellm.stream_chunk_builder(received).choices[0].message.tool_calls[0].function.arguments == (
        _LATE_ARGUMENTS
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
@pytest.mark.parametrize("kind", _UPSTREAM_CHUNK_KINDS)
async def test_cut_off_tool_call_after_an_early_finish_ends_with_the_last_finish_reason(
    logging_obj: Logging, kind: str, transport: _StreamTransport
) -> None:
    _, received = await _stream_upstream_chunks(
        logging_obj,
        kind,
        transport,
        (
            _upstream_chunk(kind, [_upstream_choice({"role": "assistant", "content": "Checking."})]),
            _upstream_chunk(kind, [_upstream_choice({}, "stop")]),
            _upstream_chunk(kind, [_upstream_choice(_TOOL_CALL_START)]),
            _upstream_chunk(kind, [_upstream_choice({}, "length")]),
        ),
    )

    assert _chunk_finish_reasons(received) == [None] * (len(received) - 1) + ["length"], received


def _sse_lines(choices: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    chunks: Final = (
        {"id": "chatcmpl-late", "object": "chat.completion.chunk", "created": 1, "model": "qwen3-coder", "choices": [c]}
        for c in choices
    )
    return (*(f"data: {json.dumps(chunk)}" for chunk in chunks), "data: [DONE]")


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["sync", "async"])
@pytest.mark.parametrize(
    ("early_finish", "late_delta", "final_finish"),
    [
        ("length", {"content": " late"}, "length"),
        ("content_filter", _TOOL_CALL_START, "content_filter"),
        ("stop", _TOOL_CALL_START, "tool_calls"),
    ],
    ids=["length_then_text", "content_filter_then_tool", "stop_then_tool"],
)
async def test_backend_finish_reason_survives_output_streamed_after_it_on_a_raw_sse_stream(
    logging_obj: Logging,
    transport: Literal["sync", "async"],
    early_finish: str,
    late_delta: Mapping[str, object],
    final_finish: str,
) -> None:
    lines: Final = _sse_lines(
        (
            _upstream_choice({"role": "assistant", "content": "Checking."}),
            {**_upstream_choice({}, early_finish), "stop_reason": "END"},
            _upstream_choice(late_delta),
        )
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=OpenAIChatCompletionStreamingHandler(
            streaming_response=_async_lines(lines) if transport == "async" else iter(lines),
            sync_stream=transport != "async",
        ),
        model="qwen3-coder",
        logging_obj=logging_obj,
        custom_llm_provider="hosted_vllm",
    )

    received: Final = await _collect(wrapper, sync_mode=transport == "sync")

    assert _chunk_finish_reasons(received) == [None] * (len(received) - 1) + [final_finish], received
    assert received[-1].choices[0].model_dump().get("stop_reason") == "END"


def _logprobs(token: str) -> Mapping[str, object]:
    return {"content": [{"token": token, "logprob": -0.1, "bytes": None, "top_logprobs": []}], "refusal": None}


def _choice_field_marks(chunk: ModelResponseStream, field: str) -> list[object]:
    value: Final = chunk.choices[0].model_dump().get(field) if chunk.choices else None
    if field == "logprobs":
        return [token["token"] for token in (value or {}).get("content") or ()]
    return list(value or ())


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
@pytest.mark.parametrize("kind", _UPSTREAM_CHUNK_KINDS)
@pytest.mark.parametrize(
    ("field", "values", "marks"),
    [
        (
            "logprobs",
            (_logprobs("Checking."), _logprobs("<|im_end|>"), _logprobs("<tool_call>")),
            ["Checking.", "<|im_end|>", "<tool_call>"],
        ),
        ("token_ids", ([11], [2], [33]), [11, 2, 33]),
    ],
    ids=["logprobs", "token_ids"],
)
async def test_logprobs_or_token_ids_on_an_early_finish_chunk_keep_their_place(
    logging_obj: Logging,
    kind: str,
    transport: _StreamTransport,
    field: str,
    values: tuple[object, object, object],
    marks: list[object],
) -> None:
    _, received = await _stream_upstream_chunks(
        logging_obj,
        kind,
        transport,
        (
            _upstream_chunk(kind, [{**_upstream_choice({"role": "assistant", "content": "Checking."}), field: values[0]}]),
            _upstream_chunk(kind, [{**_upstream_choice({}, "stop"), field: values[1]}]),
            _upstream_chunk(kind, [{**_upstream_choice(_TOOL_CALL_START), field: values[2]}]),
        ),
    )

    assert list(itertools.chain.from_iterable(_choice_field_marks(chunk, field) for chunk in received)) == marks


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
@pytest.mark.parametrize("kind", _UPSTREAM_CHUNK_KINDS)
@pytest.mark.parametrize(
    ("field", "payload"),
    [
        (
            "annotations",
            [
                {
                    "type": "url_citation",
                    "url_citation": {
                        "start_index": 0,
                        "end_index": 9,
                        "title": "Weather",
                        "url": "https://example.com/weather",
                    },
                }
            ],
        ),
        ("thinking_blocks", [{"type": "thinking", "thinking": "Look it up.", "signature": "sig"}]),
        ("reasoning_details", [{"type": "reasoning.text", "text": "Look it up."}]),
        ("provider_specific_fields", {"citations": ["https://example.com/weather"]}),
    ],
    ids=["annotations", "thinking_blocks", "reasoning_details", "provider_specific_fields"],
)
@pytest.mark.parametrize("final_finishes", [(), ("stop",)], ids=["stream_end", "final_stop"])
async def test_payload_on_an_early_finish_chunk_keeps_its_place_before_later_text(
    logging_obj: Logging,
    kind: str,
    transport: _StreamTransport,
    field: str,
    payload: object,
    final_finishes: tuple[str, ...],
) -> None:
    _, received = await _stream_upstream_chunks(
        logging_obj,
        kind,
        transport,
        (
            _upstream_chunk(kind, [_upstream_choice({"role": "assistant", "content": "Checking."})]),
            _upstream_chunk(kind, [_upstream_choice({field: payload}, "stop")]),
            _upstream_chunk(kind, [_upstream_choice({"content": " More"})]),
            *(_upstream_chunk(kind, [_upstream_choice({}, reason)]) for reason in final_finishes),
        ),
    )

    carriers: Final = [
        position for position, chunk in enumerate(received) if getattr(chunk.choices[0].delta, field, None) == payload
    ]
    later_text: Final = [
        position for position, chunk in enumerate(received) if chunk.choices[0].delta.content == " More"
    ]
    assert len(carriers) == 1 and len(later_text) == 1 and carriers[0] < later_text[0], received
    assert "".join(chunk.choices[0].delta.content or "" for chunk in received) == "Checking. More"
    assert _chunk_finish_reasons(received) == [None] * (len(received) - 1) + ["stop"], received


def _generic_chunk(
    text: str = "", tool_use: ChatCompletionToolCallChunk | None = None, finish_reason: str = ""
) -> GenericStreamingChunk:
    return GenericStreamingChunk(
        text=text,
        tool_use=tool_use,
        is_finished=bool(finish_reason),
        finish_reason=finish_reason,
        usage=None,
        index=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
@pytest.mark.parametrize(
    ("trailing_finishes", "final_finish"), [((), "tool_calls"), (("length",), "length")], ids=["stream_end", "cut_off"]
)
async def test_tool_call_streamed_by_a_custom_handler_after_an_empty_finish_ends_with_one_finish(
    logging_obj: Logging, transport: _StreamTransport, trailing_finishes: tuple[str, ...], final_finish: str
) -> None:
    chunks: Final = (
        _generic_chunk(text="Checking."),
        _generic_chunk(finish_reason="stop"),
        _generic_chunk(
            tool_use=ChatCompletionToolCallChunk(
                index=0,
                id="call_1",
                type="function",
                function=ChatCompletionToolCallFunctionChunk(name="get_weather", arguments=_LATE_ARGUMENTS),
            )
        ),
        *(_generic_chunk(finish_reason=reason) for reason in trailing_finishes),
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=_as_async(iter(chunks)) if transport == "async" else iter(chunks),
        model="my-model",
        logging_obj=logging_obj,
        custom_llm_provider="my-custom-llm",
    )
    received: Final = await _collect(wrapper, sync_mode=transport == "sync")

    assert _chunk_finish_reasons(received) == [None] * (len(received) - 1) + [final_finish], received
    assert litellm.stream_chunk_builder(received).choices[0].message.tool_calls[0].function.arguments == (
        _LATE_ARGUMENTS
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _STREAM_TRANSPORTS)
async def test_provider_fields_on_a_custom_handler_finish_keep_their_place_before_later_text(
    logging_obj: Logging, transport: _StreamTransport
) -> None:
    provider_fields: Final = {"citations": ["https://example.com/weather"]}
    chunks: Final = (
        _generic_chunk(text="Checking."),
        GenericStreamingChunk(
            text="",
            tool_use=None,
            is_finished=True,
            finish_reason="stop",
            usage=None,
            index=0,
            provider_specific_fields=provider_fields,
        ),
        _generic_chunk(text=" More"),
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=_as_async(iter(chunks)) if transport == "async" else iter(chunks),
        model="my-model",
        logging_obj=logging_obj,
        custom_llm_provider="my-custom-llm",
    )
    received: Final = await _collect(wrapper, sync_mode=transport == "sync")

    carriers: Final = [
        position
        for position, chunk in enumerate(received)
        if getattr(chunk.choices[0].delta, "provider_specific_fields", None) == provider_fields
    ]
    later_text: Final = [
        position for position, chunk in enumerate(received) if chunk.choices[0].delta.content == " More"
    ]
    assert len(carriers) == 1 and len(later_text) == 1 and carriers[0] < later_text[0], received
    assert _chunk_finish_reasons(received) == [None] * (len(received) - 1) + ["stop"], received


def test_unit_test_custom_stream_wrapper_function_call():
    """
    Test if model returns a tool call, the finish reason is correctly set to 'tool_calls'
    """
    from litellm.types.llms.openai import ChatCompletionDeltaChunk

    litellm.set_verbose = False
    delta: ChatCompletionDeltaChunk = {
        "content": None,
        "role": "assistant",
        "tool_calls": [
            {
                "function": {"arguments": '"}'},
                "type": "function",
                "index": 0,
            }
        ],
    }
    chunk = {
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "created": 1694268190,
        "model": "gpt-3.5-turbo-0125",
        "system_fingerprint": "fp_44709d6fcb",
        "choices": [{"index": 0, "delta": delta, "finish_reason": "stop"}],
    }
    chunk = litellm.ModelResponseStream(**chunk)

    completion_stream = ModelResponseIterator(model_response=chunk)

    response = litellm.CustomStreamWrapper(
        completion_stream=completion_stream,
        model="gpt-3.5-turbo",
        custom_llm_provider="cached_response",
        logging_obj=litellm.litellm_core_utils.litellm_logging.Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hey"}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="12345",
            function_id="1245",
        ),
    )

    finish_reason: Optional[str] = None
    for chunk in response:
        if chunk.choices[0].finish_reason is not None:
            finish_reason = chunk.choices[0].finish_reason
    assert finish_reason == "tool_calls"

    ## UNIT TEST RECREATING MODEL RESPONSE
    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Delta,
        Function,
        StreamingChoices,
        Usage,
    )

    initial_model_response = litellm.ModelResponse(
        id="chatcmpl-842826b6-75a1-4ed4-8a68-7655e60654b3",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    content="",
                    role="assistant",
                    function_call=None,
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            id="7ee88721-bfee-4584-8662-944a23d4c7a5",
                            function=Function(
                                arguments='{"questions": ["What are the main challenges facing civil engineers today?", "How has technology impacted the field of civil engineering?", "What are some of the most innovative projects in civil engineering in recent years?"]}',
                                name="generate_series_of_questions",
                            ),
                            type="function",
                            index=0,
                        )
                    ],
                ),
                logprobs=None,
            )
        ],
        created=1720755257,
        model="gemini-2.5-flash-lite",
        object="chat.completion.chunk",
        system_fingerprint=None,
        usage=Usage(prompt_tokens=67, completion_tokens=55, total_tokens=122),
        stream=True,
    )

    obj_dict = initial_model_response.dict()

    if "usage" in obj_dict:
        del obj_dict["usage"]

    new_model = response.model_response_creator(chunk=obj_dict)

    print("\n\n{}\n\n".format(new_model))

    assert len(new_model.choices[0].delta.tool_calls) > 0


def test_unit_test_perplexity_citations_chunk():
    """
    Test if model returns a tool call, the finish reason is correctly set to 'tool_calls'
    """
    from litellm.types.llms.openai import ChatCompletionDeltaChunk

    litellm.set_verbose = False
    delta: ChatCompletionDeltaChunk = {
        "content": "B",
        "role": "assistant",
    }
    chunk = {
        "id": "xxx",
        "model": "llama-3.1-sonar-small-128k-online",
        "created": 1725494279,
        "usage": {"prompt_tokens": 15, "completion_tokens": 1, "total_tokens": 16},
        "citations": [
            "https://x.com/bizzabo?lang=ur",
            "https://apps.apple.com/my/app/bizzabo/id408705047",
            "https://www.bizzabo.com/blog/maximize-event-data-strategies-for-success",
        ],
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": None,
                "message": {"role": "assistant", "content": "B"},
                "delta": delta,
            }
        ],
    }
    chunk = litellm.ModelResponseStream(**chunk)

    completion_stream = ModelResponseIterator(model_response=chunk)

    response = litellm.CustomStreamWrapper(
        completion_stream=completion_stream,
        model="gpt-3.5-turbo",
        custom_llm_provider="cached_response",
        logging_obj=litellm.litellm_core_utils.litellm_logging.Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hey"}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="12345",
            function_id="1245",
        ),
    )

    finish_reason: Optional[str] = None
    for response_chunk in response:
        if response_chunk.choices[0].delta.content is not None:
            print(
                f"response_chunk.choices[0].delta.content: {response_chunk.choices[0].delta.content}"
            )
            assert "citations" in response_chunk


def test_is_delta_empty():
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.types.utils import Delta

    custom_stream_wrapper = CustomStreamWrapper(
        completion_stream=None,
        model=None,
        logging_obj=MagicMock(),
        custom_llm_provider=None,
        stream_options=None,
    )

    assert custom_stream_wrapper.is_delta_empty(
        delta=Delta(
            content="",
            role="assistant",
            function_call=None,
            tool_calls=None,
            audio=None,
        )
    )


class TestStableStreamingResponseId:
    """
    All chunks of one streamed response must share the same top-level id
    (OpenAI streaming contract). Providers streaming via GenericStreamingChunk
    (e.g. GigaChat) do not propagate an upstream response id, so
    CustomStreamWrapper must pin the id from the first chunk it creates,
    mirroring the existing `created` pinning (issue #11437).

    Clients such as goose merge streamed deltas into one assistant message by
    chunk id; per-chunk ids split a single reply into many messages.
    """

    def test_generic_chunks_share_one_id(self):
        def _generic_chunks():
            return iter(
                [
                    {
                        "text": "Hello",
                        "tool_use": None,
                        "is_finished": False,
                        "finish_reason": "",
                        "usage": None,
                        "index": 0,
                    },
                    {
                        "text": " world",
                        "tool_use": None,
                        "is_finished": False,
                        "finish_reason": "",
                        "usage": None,
                        "index": 0,
                    },
                    {
                        "text": "",
                        "tool_use": None,
                        "is_finished": True,
                        "finish_reason": "stop",
                        "usage": {
                            "prompt_tokens": 1,
                            "completion_tokens": 2,
                            "total_tokens": 3,
                        },
                        "index": 0,
                    },
                ]
            )

        wrapper = CustomStreamWrapper(
            completion_stream=_generic_chunks(),
            model="gigachat/GigaChat-2-Max",
            logging_obj=MagicMock(),
            custom_llm_provider="gigachat",
        )
        ids = [chunk.id for chunk in wrapper if chunk.id]
        assert ids, "no chunks emitted"
        assert len(set(ids)) == 1, f"chunk ids differ across one stream: {ids}"

    def test_creator_pins_id_from_first_chunk(self):
        wrapper = CustomStreamWrapper(
            completion_stream=iter([]),
            model="gigachat/GigaChat-2-Max",
            logging_obj=MagicMock(),
            custom_llm_provider="gigachat",
        )
        first = wrapper.model_response_creator()
        assert wrapper.response_id == first.id
        assert wrapper.model_response_creator().id == first.id

    def test_provider_supplied_id_still_wins(self):
        wrapper = CustomStreamWrapper(
            completion_stream=iter([]),
            model="gigachat/GigaChat-2-Max",
            logging_obj=MagicMock(),
            custom_llm_provider="gigachat",
        )
        wrapper.response_id = "chatcmpl-from-provider"
        assert wrapper.model_response_creator().id == "chatcmpl-from-provider"


class TestContinuationDisqualifiers:
    """The mid-stream continuation eligibility hinges on classifying which deltas
    carry output a text-only prefill cannot represent."""

    @pytest.mark.parametrize(
        "field",
        [
            "tool_calls",
            "function_call",
            "reasoning_content",
            "reasoning_details",
            "thinking_blocks",
            "reasoning_items",
            "audio",
            "images",
            "annotations",
        ],
    )
    def test_disqualifying_fields_flagged(self, field):
        # reasoning_content included: it reaches the caller as visible reasoning a
        # text-only prefill cannot carry, so a reasoning fallback would re-derive it
        assert CustomStreamWrapper._delta_disqualifies_continuation({field: [{"x": 1}]}) is True

    @pytest.mark.parametrize("delta", [{"content": "hi"}, {}, {"role": "assistant"}])
    def test_plain_text_not_flagged(self, delta):
        assert CustomStreamWrapper._delta_disqualifies_continuation(delta) is False

    def test_non_mapping_delta_is_safe(self):
        assert CustomStreamWrapper._delta_disqualifies_continuation(object()) is False

    def test_accumulate_grows_text_and_leaves_flag_clear_for_plain_text(self):
        wrapper = object.__new__(CustomStreamWrapper)
        wrapper.response_uptil_now = ""
        wrapper._emitted_disqualifying_content = False

        wrapper._accumulate_streamed_delta({"content": "Hel"})
        wrapper._accumulate_streamed_delta({"content": "lo"})

        assert wrapper.response_uptil_now == "Hello"
        assert wrapper._emitted_disqualifying_content is False

    def test_accumulate_latches_flag_on_disqualifying_delta(self):
        wrapper = object.__new__(CustomStreamWrapper)
        wrapper.response_uptil_now = ""
        wrapper._emitted_disqualifying_content = False

        wrapper._accumulate_streamed_delta({"content": "Hi"})
        wrapper._accumulate_streamed_delta({"tool_calls": [{"index": 0}]})
        wrapper._accumulate_streamed_delta({"content": "there"})

        assert wrapper.response_uptil_now == "Hithere"
        assert wrapper._emitted_disqualifying_content is True


@pytest.mark.asyncio
async def test_async_stream_without_usage_counts_tokens_off_the_event_loop():
    from tests.unit.litellm_core_utils.event_loop_lag import (
        assert_loop_stayed_free,
        timed_with_loop_lags,
        uncounted_text,
        warm_tokenizer,
    )

    model = "gpt-5.6-luna"
    warm_tokenizer(model)
    messages = [{"role": "user", "content": uncounted_text()}]
    completion = uncounted_text()
    content_chunks = [_make_chunk(completion[start : start + 25_000]) for start in range(0, len(completion), 25_000)]
    stop_chunk = ModelResponseStream(
        id="test",
        created=1741037890,
        model=model,
        choices=[StreamingChoices(index=0, delta=Delta(content=""), finish_reason="stop")],
    )
    logging_obj = Logging(
        model=model,
        messages=messages,
        stream=True,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="12345",
        function_id="1245",
    )
    wrapper = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=content_chunks + [stop_chunk]),
        model=model,
        custom_llm_provider="openai",
        logging_obj=logging_obj,
        stream_options={"include_usage": True},
    )

    async def consume() -> list[ModelResponseStream]:
        return [chunk async for chunk in wrapper]

    chunks, took, lags = await timed_with_loop_lags(consume)

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == completion
    assert chunks[-1].usage.prompt_tokens > 100_000
    assert chunks[-1].usage.completion_tokens > 100_000
    assert_loop_stayed_free(took, lags)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_openai_stream_relays_the_served_service_tier_on_every_chunk_including_usage(
    logging_obj: Logging, sync_mode: bool
):
    from litellm.utils import ModelResponseListIterator

    def _chunk(content: str, finish_reason: str | None, usage: Usage | None, choices: bool = True):
        return ModelResponseStream(
            id="chatcmpl-tier",
            created=1742056047,
            model="gpt-4.1-mini",
            choices=[StreamingChoices(finish_reason=finish_reason, index=0, delta=Delta(content=content))]
            if choices
            else [],
            usage=usage,
            service_tier="default",
        )

    logging_obj.update_environment_variables(
        model="gpt-4.1-mini",
        optional_params={"stream_options": {"include_usage": True}},
        litellm_params={},
        custom_llm_provider="openai",
    )
    wrapper = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[
                _chunk("Hi", None, None),
                _chunk("", "stop", None),
                _chunk("", None, Usage(prompt_tokens=10, completion_tokens=1, total_tokens=11), choices=False),
            ]
        ),
        model="gpt-4.1-mini",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
        stream_options={"include_usage": True},
    )

    relayed = (
        [chunk.model_dump() for chunk in wrapper] if sync_mode else [chunk.model_dump() async for chunk in wrapper]
    )

    assert [chunk.get("service_tier") for chunk in relayed] == ["default"] * len(relayed), relayed
    assert relayed[-1]["usage"]["total_tokens"] == 11


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_stream_relays_the_served_service_tier_on_the_finish_chunk_it_adds(logging_obj: Logging, sync_mode: bool):
    from litellm.utils import ModelResponseListIterator

    def _chunk(content: str, finish_reason: str | None) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-tier",
            created=1742056047,
            model="gpt-4.1-mini",
            choices=[StreamingChoices(finish_reason=finish_reason, index=0, delta=Delta(content=content))],
            service_tier="priority",
        )

    logging_obj.update_environment_variables(
        model="gpt-4.1-mini", optional_params={}, litellm_params={}, custom_llm_provider="openai"
    )
    wrapper = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=[_chunk("Hi", None), _chunk("!", "stop")]),
        model="gpt-4.1-mini",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
    )

    relayed = (
        [chunk.model_dump() for chunk in wrapper] if sync_mode else [chunk.model_dump() async for chunk in wrapper]
    )

    assert [chunk["choices"][0]["finish_reason"] for chunk in relayed] == [None, None, "stop"], relayed
    assert [chunk.get("service_tier") for chunk in relayed] == ["priority"] * len(relayed), relayed


def _last_chunk_carries_finish_reason_wrapper(
    logging_obj: Logging, finish_reason: str, sync_stream: bool
) -> CustomStreamWrapper:
    """An OpenAI-compatible SSE body whose LAST chunk carries both a delta and the finish_reason, as vLLM emits
    when speculative decoding finishes a reply in one engine step."""
    from litellm.llms.openai.chat.gpt_transformation import (
        OpenAIChatCompletionStreamingHandler,
    )

    def line(delta: dict, finish: Optional[str] = None) -> str:
        chunk = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}],
        }
        return f"data: {json.dumps(chunk)}"

    if finish_reason == "tool_calls":
        lines = [
            line({"role": "assistant", "content": ""}),
            line({"tool_calls": [{"id": "call_1", "type": "function", "index": 0, "function": {"name": "bash", "arguments": ""}}]}),
            line({"tool_calls": [{"index": 0, "function": {"arguments": '{"command": "ls'}}]}),
            line({"tool_calls": [{"index": 0, "function": {"arguments": '"}'}}]}, "tool_calls"),
        ]
    else:
        lines = [
            line({"role": "assistant", "content": "Hello, this reply is"}),
            line({"content": " cut off"}, "length"),
        ]
    lines.append("data: [DONE]")

    if sync_stream:
        streaming_response = iter(lines)
    else:

        async def _stream():
            for item in lines:
                yield item

        streaming_response = _stream()
    return CustomStreamWrapper(
        completion_stream=OpenAIChatCompletionStreamingHandler(
            streaming_response=streaming_response, sync_stream=sync_stream
        ),
        model="m",
        logging_obj=logging_obj,
        custom_llm_provider="hosted_vllm",
    )


@pytest.mark.parametrize("finish_reason", ["tool_calls", "length"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_logged_response_keeps_finish_reason_from_last_content_chunk(
    finish_reason: str, sync_mode: bool, logging_obj: Logging
):
    """The client already got the right finish_reason here; the complete response built from ``chunks`` for
    callbacks and SpendLogs used to say "stop" instead (tool calls and truncated replies both mislogged)."""
    response = _last_chunk_carries_finish_reason_wrapper(
        logging_obj, finish_reason, sync_stream=sync_mode
    )
    if sync_mode:
        received = list(response)
    else:
        received = [chunk async for chunk in response]

    assert [c.choices[0].finish_reason for c in received if c.choices and c.choices[0].finish_reason] == [
        finish_reason
    ]
    logged = litellm.stream_chunk_builder(chunks=response.chunks)
    assert logged.choices[0].finish_reason == finish_reason
    if finish_reason == "tool_calls":
        tool_calls = logged.choices[0].message.tool_calls
        assert len(tool_calls) == 1
        assert tool_calls[0].function.arguments == '{"command": "ls"}'
    else:
        assert logged.choices[0].message.content == "Hello, this reply is cut off"


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_no_synthetic_finish_reason_logged_when_provider_sent_none(sync_mode: bool, logging_obj: Logging):
    """A stream that ends before the provider sent any finish_reason (e.g. an Anthropic stream cut after
    message_start) must not gain one in ``chunks``: the response builder relies on its absence to estimate usage
    instead of taking the provider's placeholder."""
    chunks = [
        ModelResponseStream(
            id="chatcmpl-1",
            created=1,
            model=None,
            object="chat.completion.chunk",
            choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content=text, role="assistant"))],
        )
        for text in ("partial", " reply")
    ]
    response = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=chunks),
        model="bedrock/m",
        custom_llm_provider="bedrock",
        logging_obj=logging_obj,
    )
    with pytest.raises(MidStreamFallbackError):
        await _collect(response, sync_mode)

    assert response.received_finish_reason is None
    assert all(not (c.choices and c.choices[0].finish_reason) for c in response.chunks)


def streaming_format_tests(idx, chunk) -> Tuple[str, bool]:
    extracted_chunk = ""
    finished = False
    print(f"chunk: {chunk}")
    if idx == 0:  # ensure role assistant is set
        validate_first_format(chunk=chunk)
        role = chunk["choices"][0]["delta"]["role"]
        assert role == "assistant"
    elif idx == 1:  # second chunk
        validate_second_format(chunk=chunk)
    if idx != 0:  # ensure no role
        if "role" in chunk["choices"][0]["delta"]:
            pass  # openai v1.0.0+ passes role = None
    if chunk["choices"][0][
        "finish_reason"
    ]:  # ensure finish reason is only in last chunk
        validate_last_format(chunk=chunk)
        finished = True
    if (
        "content" in chunk["choices"][0]["delta"]
        and chunk["choices"][0]["delta"]["content"] is not None
    ):
        extracted_chunk = chunk["choices"][0]["delta"]["content"]
    print(f"extracted chunk: {extracted_chunk}")
    return extracted_chunk, finished


def gemini_mock_post_streaming(url, **kwargs):
    # This generator simulates the streaming response with partial JSON content
    def stream_response():
        chunks = [
            "{",
            '"candidates": [{"content": {"parts": [{"text": "Twelve"}],"role": "model"},"finishReason": "STOP","index": 0}],"usageMetadata": {"promptTokenCount": 8,"candidatesTokenCount": 1,"totalTokenCount": 9',
            "}}\n\n",  # This is the continuation of the previous chunk
            'data: {"candidates": [{"content": {"parts": [{"text": "-year-old Finn was never one for adventure. He preferred the comfort of',
            ' his room, his nose buried in a book, to the chaotic world outside."}],"role": "model"},"finishReason": "STOP","index": 0,"safetyRatings": [{"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT","probability": "NEGLIGIBLE"},{"category": "HARM_CATEGORY_HATE_SPEECH","probability": "NEGLIGIBLE"},{"category": "HARM_CATEGORY_HARASSMENT","probability": "NEGLIGIBLE"},{"category": "HARM_CATEGORY_DANGEROUS_CONTENT","probability": "NEGLIGIBLE"}]}],"usageMetadata": {"promptTokenCount": 8,"candidatesTokenCount": 17,"totalTokenCount": 25}}\n\n',
            # Add more chunks as needed
        ]
        for chunk in chunks:
            yield chunk

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Content-Type": "text/event-stream"}
    mock_response.iter_text = MagicMock(return_value=stream_response())

    return mock_response


class ModelResponseIterator:
    def __init__(self, model_response):
        self.model_response = model_response
        self.is_done = False

    # Sync iterator
    def __iter__(self):
        return self

    def __next__(self):
        if self.is_done:
            raise StopIteration
        self.is_done = True
        return self.model_response

    # Async iterator
    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.is_done:
            raise StopAsyncIteration
        self.is_done = True
        return self.model_response


def validate_first_format(chunk):
    # write a test to make sure chunk follows the same format as first_openai_chunk_example
    assert isinstance(chunk, ModelResponseStream), "Chunk should be a dictionary."
    assert isinstance(chunk["id"], str), "'id' should be a string."
    assert isinstance(chunk["object"], str), "'object' should be a string."
    assert isinstance(chunk["created"], int), "'created' should be an integer."
    assert isinstance(chunk["model"], str), "'model' should be a string."
    assert isinstance(chunk["choices"], list), "'choices' should be a list."
    assert getattr(chunk, "usage", None) is None, "Chunk cannot contain usage"

    for choice in chunk["choices"]:
        assert isinstance(choice["index"], int), "'index' should be an integer."
        assert isinstance(
            choice["delta"]["role"], str
        ), f"'role' should be a string. Got {choice['delta']['role']}"
        assert "messages" not in choice
        # openai v1.0.0 returns content as None
        assert (choice["finish_reason"] is None) or isinstance(
            choice["finish_reason"], str
        ), "'finish_reason' should be None or a string."


def validate_second_format(chunk):
    assert isinstance(chunk, ModelResponseStream), "Chunk should be a dictionary."
    assert isinstance(chunk["id"], str), "'id' should be a string."
    assert isinstance(chunk["object"], str), "'object' should be a string."
    assert isinstance(chunk["created"], int), "'created' should be an integer."
    assert isinstance(chunk["model"], str), "'model' should be a string."
    assert isinstance(chunk["choices"], list), "'choices' should be a list."
    assert getattr(chunk, "usage", None) is None, "Chunk cannot contain usage"

    for choice in chunk["choices"]:
        assert isinstance(choice["index"], int), "'index' should be an integer."
        assert hasattr(choice["delta"], "role"), "'role' should be a string."
        # openai v1.0.0 returns content as None
        assert (choice["finish_reason"] is None) or isinstance(
            choice["finish_reason"], str
        ), "'finish_reason' should be None or a string."


def validate_last_format(chunk):
    """
    Ensure last chunk has no remaining content or tools
    """
    assert isinstance(chunk, ModelResponseStream), "Chunk should be a dictionary."
    assert isinstance(chunk["id"], str), "'id' should be a string."
    assert isinstance(chunk["object"], str), "'object' should be a string."
    assert isinstance(chunk["created"], int), "'created' should be an integer."
    assert isinstance(chunk["model"], str), "'model' should be a string."
    assert isinstance(chunk["choices"], list), "'choices' should be a list."
    assert getattr(chunk, "usage", None) is None, "Chunk cannot contain usage"

    for choice in chunk["choices"]:
        assert isinstance(choice["index"], int), "'index' should be an integer."
        assert choice["delta"]["content"] is None
        assert choice["delta"]["function_call"] is None
        assert choice["delta"]["role"] is None
        assert choice["delta"]["tool_calls"] is None
        assert isinstance(
            choice["finish_reason"], str
        ), "'finish_reason' should be a string."


class _RecordingProviderStream:
    def __init__(self) -> None:
        self.close_calls = 0

    def __iter__(self) -> "_RecordingProviderStream":
        return self

    def __next__(self) -> object:
        raise StopIteration

    def close(self) -> None:
        self.close_calls += 1


def _wrapper_over(stream: _RecordingProviderStream) -> CustomStreamWrapper:
    return CustomStreamWrapper(
        completion_stream=stream,
        model="gpt-5.6",
        logging_obj=MagicMock(),
        custom_llm_provider="openai",
    )


def test_close_releases_the_provider_stream_once_and_ends_iteration():
    stream: Final = _RecordingProviderStream()
    wrapper: Final = _wrapper_over(stream)
    wrapper.close()
    wrapper.close()
    assert stream.close_calls == 1
    with pytest.raises(StopIteration):
        next(wrapper)


def test_leaving_a_with_block_closes_the_provider_stream():
    stream: Final = _RecordingProviderStream()
    with _wrapper_over(stream):
        pass
    assert stream.close_calls == 1


@pytest.mark.asyncio
async def test_leaving_an_async_with_block_closes_the_provider_stream():
    stream: Final = _RecordingProviderStream()
    async with _wrapper_over(stream):
        pass
    assert stream.close_calls == 1


def _final_chunk_with_dict_usage(choices) -> ModelResponseStream:
    """A stream chunk whose ``usage`` is a plain dict.

    ``ModelResponseStream.__init__`` coerces a dict ``usage`` kwarg into
    ``litellm.Usage``, so the dict is attached after construction — the same
    shape a custom ``streaming_decoder`` (or any third-party iterator that
    bypasses litellm chunk construction) delivers to ``chunk_creator``.
    """
    chunk: Final = ModelResponseStream(
        id="chatcmpl-dict-usage-test",
        created=1754900000,
        model="gpt-4o",
        object="chat.completion.chunk",
        choices=choices,
    )
    chunk.usage = {  # mutable-ok: wire-shaped usage payload under test
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "total_tokens": 110,
        "prompt_tokens_details": {"cached_tokens": 80},  # mutable-ok: wire payload
        "completion_tokens_details": {"reasoning_tokens": 5},  # mutable-ok: wire payload
        "cache_creation_input_tokens": 42,
    }
    return chunk


def test_dispatch_provider_chunk_dict_usage_preserves_token_details(
    logging_obj: Logging,
):
    """The openai else-branch of ``_dispatch_provider_chunk`` handles three
    usage shapes: ``Usage`` (passed through), ``BaseModel``
    (``Usage(**model_dump())``), and plain ``dict``. The dict arm used to
    rebuild ``litellm.Usage`` from only prompt/completion/total tokens,
    silently dropping ``prompt_tokens_details`` (cached_tokens),
    ``completion_tokens_details`` (reasoning_tokens), and cache token counts
    that both sibling arms preserve.
    """
    wrapper: Final = CustomStreamWrapper(
        completion_stream=None,
        model="gpt-4o",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
        stream_options={"include_usage": True},  # mutable-ok: constructor payload
    )
    chunk: Final = _final_chunk_with_dict_usage(
        choices=[
            StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=None))
        ]  # mutable-ok: chunk payload
    )
    model_response: Final = wrapper.model_response_creator()
    wrapper._dispatch_provider_chunk(
        chunk=chunk,
        model_response=model_response,
        completion_obj={"content": ""},  # mutable-ok: dispatch scratch dict
    )

    usage: Final = model_response.usage
    assert isinstance(usage, Usage)
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 10
    assert usage.total_tokens == 110
    assert usage.prompt_tokens_details is not None, (
        "dict-usage arm dropped prompt_tokens_details (its Usage/BaseModel sibling arms preserve it)"
    )
    assert usage.prompt_tokens_details.cached_tokens == 80
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 5
    assert getattr(usage, "cache_creation_input_tokens", None) == 42


def test_chunk_creator_usage_only_chunk_with_dict_usage_keeps_details(
    logging_obj: Logging,
):
    """End-to-end through ``chunk_creator``: a usage-only final chunk (empty
    ``choices``, ``stream_options.include_usage`` set) takes the early-return
    path, so whatever the dict-usage arm wrote is exactly what the consumer
    receives — there is no later aggregation to repair it.
    """
    wrapper: Final = CustomStreamWrapper(
        completion_stream=None,
        model="gpt-4o",
        logging_obj=logging_obj,
        custom_llm_provider="openai",
        stream_options={"include_usage": True},  # mutable-ok: constructor payload
    )
    chunk: Final = _final_chunk_with_dict_usage(choices=[])  # mutable-ok: empty choices list
    result: Final = wrapper.chunk_creator(chunk=chunk)

    assert result is not None
    usage: Final = result.usage
    assert isinstance(usage, Usage)
    assert usage.prompt_tokens_details is not None, (
        "usage-only early return delivered a Usage stripped of prompt_tokens_details to the stream consumer"
    )
    assert usage.prompt_tokens_details.cached_tokens == 80
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 5


@pytest.mark.asyncio
async def test_a_socket_waits_for_its_token_limiters_logging_of_a_stream_it_consumed_but_not_for_slower_loggers(
    monkeypatch,
):
    from litellm.litellm_core_utils.socket_logging import collect_socket_logging

    limiter_may_log: Final = asyncio.Event()
    slow_logger_may_finish: Final = asyncio.Event()

    class _SlowLogger(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            await slow_logger_may_finish.wait()

    class _TokenLimiter(CustomLogger):
        async def reserve_token_limits_for_turn(self, user_api_key_dict, requested_model, turn, history):
            return None

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            await limiter_may_log.wait()

    monkeypatch.setattr(litellm, "callbacks", [_SlowLogger(), _TokenLimiter()])
    with collect_socket_logging() as socket_logging:
        stream: Final = await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="Hello there!",
            stream=True,
        )
        async for _ in stream:
            pass
        settled: Final = asyncio.create_task(socket_logging.finished())
        await asyncio.sleep(0.05)
        waited_for_the_limiter: Final = not settled.done()
        limiter_may_log.set()
        logged: Final = await asyncio.wait_for(settled, timeout=30)
    slow_logger_may_finish.set()

    assert (waited_for_the_limiter, logged) == (True, True)


def _stream_of(chunks: Sequence[object], sync_mode: bool) -> Iterator[object] | AsyncIterator[object]:
    return iter(chunks) if sync_mode else _as_async(iter(chunks))


def _streamed_text_and_finish_reasons(received: Sequence[ModelResponseStream]) -> tuple[str, list[str]]:
    return (
        "".join(chunk.choices[0].delta.content or "" for chunk in received if chunk.choices),
        [chunk.choices[0].finish_reason for chunk in received if chunk.choices and chunk.choices[0].finish_reason],
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_predibase_byte_stream_yields_token_text_then_the_reported_finish_reason(
    sync_mode: bool, logging_obj: Logging
) -> None:
    lines: Final = (
        b'data: {"token": {"id": 1, "text": "Hel"}}',
        b'data: {"token": {"id": 2, "text": "lo"}, "details": {"finish_reason": "length"}}',
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=_stream_of(lines, sync_mode),
        model="llama-3-1-8b-instruct",
        custom_llm_provider="predibase",
        logging_obj=logging_obj,
    )

    received: Final = await _collect(wrapper, sync_mode)

    assert _streamed_text_and_finish_reasons(received) == ("Hello", ["length"])


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_predibase_error_event_fails_the_stream_with_the_upstream_message(
    sync_mode: bool, logging_obj: Logging
) -> None:
    lines: Final = (
        b'data: {"token": {"id": 1, "text": "Hel"}}',
        b'data: {"error": "Request failed during generation: CUDA out of memory"}',
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=_stream_of(lines, sync_mode),
        model="llama-3-1-8b-instruct",
        custom_llm_provider="predibase",
        logging_obj=logging_obj,
    )

    with pytest.raises(MidStreamFallbackError) as raised:
        await _collect(wrapper, sync_mode)

    assert "CUDA out of memory" in str(raised.value)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_nlp_cloud_stream_drops_the_done_marker_and_finishes_with_stop(
    sync_mode: bool, logging_obj: Logging
) -> None:
    lines: Final = ('{"generated_text": "Hello"}', '{"generated_text": " world[DONE]"}')
    wrapper: Final = CustomStreamWrapper(
        completion_stream=_stream_of(lines, sync_mode),
        model="finetuned-llama-3-70b",
        custom_llm_provider="nlp_cloud",
        logging_obj=logging_obj,
    )

    received: Final = await _collect(wrapper, sync_mode)

    assert _streamed_text_and_finish_reasons(received) == ("Hello world", ["stop"])


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_aleph_alpha_stream_yields_the_completion_text_and_stops(sync_mode: bool, logging_obj: Logging) -> None:
    lines: Final = (b'{"completions": [{"completion": " Paris", "finish_reason": "maximum_tokens"}]}',)
    wrapper: Final = CustomStreamWrapper(
        completion_stream=_stream_of(lines, sync_mode),
        model="luminous-base",
        custom_llm_provider="aleph_alpha",
        logging_obj=logging_obj,
    )

    received: Final = await _collect(wrapper, sync_mode)

    assert _streamed_text_and_finish_reasons(received) == (" Paris", ["stop"])


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_generic_tool_use_streams_as_a_function_call_when_the_caller_passed_functions(
    sync_mode: bool, logging_obj: Logging
) -> None:
    logging_obj.update_environment_variables(
        model="bedrock/invoke-endpoint",
        user=None,
        optional_params={"functions": [{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}]},
        litellm_params={"litellm_call_id": "functions-stream"},
    )
    tool_use: Final = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        "index": 0,
    }
    chunks: Final = [
        {
            "text": "",
            "tool_use": tool_use,
            "is_finished": True,
            "finish_reason": "tool_calls",
            "usage": None,
            "index": 0,
        }
    ]
    wrapper: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(model_responses=chunks),
        model="bedrock/invoke-endpoint",
        custom_llm_provider="bedrock",
        logging_obj=logging_obj,
    )

    received: Final = await _collect(wrapper, sync_mode)

    deltas: Final = [chunk.choices[0].delta for chunk in received if chunk.choices]
    assert [
        (delta.function_call.name, delta.function_call.arguments) for delta in deltas if delta.function_call is not None
    ] == [("get_weather", '{"city": "Paris"}')]
    assert [delta.tool_calls for delta in deltas if delta.tool_calls] == []


@pytest.mark.asyncio
async def test_async_stream_success_log_survives_garbage_collection_while_its_callback_is_pending() -> None:
    model: Final = "gpt-4o"
    async with weakly_parked_logger() as logger:
        logging_obj: Final = Logging(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="acompletion",
            start_time=datetime.datetime(2026, 11, 16, 12, 0, 0),
            litellm_call_id="parked-chat-stream",
            function_id="parked-chat-stream",
            dynamic_async_success_callbacks=[logger],
        )
        logging_obj.update_environment_variables(
            model=model, user=None, optional_params={}, litellm_params={"litellm_call_id": "parked-chat-stream"}
        )
        wrapper: Final = CustomStreamWrapper(
            completion_stream=ModelResponseListIterator(
                model_responses=[
                    ModelResponseStream(id="chatcmpl-parked", created=1763294400, model=model, choices=choices)
                    for choices in (
                        [StreamingChoices(index=0, delta=Delta(role="assistant", content="Hello there"))],
                        [StreamingChoices(index=0, delta=Delta(content=""), finish_reason="stop")],
                    )
                ]
            ),
            model=model,
            custom_llm_provider="openai",
            logging_obj=logging_obj,
            stream_options=None,
        )

        received: Final = "".join([chunk.choices[0].delta.content or "" async for chunk in wrapper if chunk.choices])
        survived: Final = await logger.survives_collection()
        await drain_logging_tasks()

        assert (received, survived, logger.parks, logger.finished.is_set()) == ("Hello there", True, 1, True)


def _openai_chat_chunk(choices: Sequence[Mapping[str, object]]) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-reason",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o",
            "choices": choices,
        }
    )


def _openai_chat_stream(logging_obj: Logging, chunks: Sequence[ChatCompletionChunk]) -> tuple[ModelResponseStream, ...]:
    return tuple(
        CustomStreamWrapper(
            completion_stream=iter(chunks), model="gpt-4o", custom_llm_provider="openai", logging_obj=logging_obj
        )
    )


_UPSTREAM_REASON_FIELDS: Final = {"native_finish_reason": "end_turn"}


@pytest.mark.parametrize("final_content", ["!", ""], ids=["content-then-finish", "finish-only"])
@pytest.mark.parametrize("finish_fields", [_UPSTREAM_REASON_FIELDS, None], ids=["with-fields", "without-fields"])
def test_openai_stream_relays_the_finish_chunks_choice_fields_only_on_the_finish_chunk(
    logging_obj: Logging, final_content: str, finish_fields: Mapping[str, str] | None
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            _openai_chat_chunk([{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]),
            _openai_chat_chunk(
                [
                    {
                        "index": 0,
                        "delta": {"content": final_content},
                        "finish_reason": "stop",
                        **({"provider_specific_fields": dict(finish_fields)} if finish_fields else {}),
                    }
                ]
            ),
        ),
    )

    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    assert [getattr(choice, "provider_specific_fields", None) for choice in choices if choice.finish_reason] == [
        finish_fields
    ]
    assert [
        fields
        for choice in choices
        if not choice.finish_reason and (fields := getattr(choice, "provider_specific_fields", None))
    ] == []
    rebuilt: Final = litellm.stream_chunk_builder(list(emitted))
    assert rebuilt is not None
    assert getattr(rebuilt.choices[0], "provider_specific_fields", None) == finish_fields


def test_openai_chunk_finishing_two_choices_closes_the_stream_with_the_closing_choices_own_fields(
    logging_obj: Logging,
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            _openai_chat_chunk(
                [
                    {"index": index, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}
                    for index in (0, 1)
                ]
            ),
            _openai_chat_chunk(
                [
                    {
                        "index": 1,
                        "delta": {"content": ""},
                        "finish_reason": "stop",
                        "provider_specific_fields": {"native_finish_reason": "length_one"},
                    },
                    {
                        "index": 0,
                        "delta": {"content": ""},
                        "finish_reason": "stop",
                        "provider_specific_fields": {"native_finish_reason": "length_zero"},
                    },
                ]
            ),
        ),
    )

    finished: Final = [
        (choice.index, getattr(choice, "provider_specific_fields", None))
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
        if choice.finish_reason
    ]
    assert finished == [(1, {"native_finish_reason": "length_one"}), (0, {"native_finish_reason": "length_zero"})]


def test_openai_stream_keeps_the_choice_fields_of_chunks_that_finish_nothing_where_they_are(
    logging_obj: Logging,
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            _openai_chat_chunk(
                [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "Hi"},
                        "finish_reason": None,
                        "provider_specific_fields": {"segment": "greeting"},
                    }
                ]
            ),
            _openai_chat_chunk([{"index": 0, "delta": {"content": "!"}, "finish_reason": "stop"}]),
        ),
    )

    assert [
        (choice.delta.content, getattr(choice, "provider_specific_fields", None))
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
        if not choice.finish_reason
    ] == [("Hi", {"segment": "greeting"}), ("!", None)]


_TWO_CHOICE_REASONS: Final = MappingProxyType(
    {0: {"native_finish_reason": "eos_zero"}, 1: {"native_finish_reason": "eos_one"}}
)


def _finishing_choice(index: int) -> Mapping[str, object]:
    return {
        "index": index,
        "delta": {"content": f" from {index}"},
        "finish_reason": "stop",
        "provider_specific_fields": dict(_TWO_CHOICE_REASONS[index]),
    }


@pytest.mark.parametrize(
    "finishing_chunks",
    [
        pytest.param(((0,), (1,)), id="zero-then-one"),
        pytest.param(((1,), (0,)), id="one-then-zero"),
        pytest.param(((1, 0),), id="both-in-one-chunk"),
    ],
)
def test_openai_stream_with_two_choices_keeps_the_other_choices_reason_on_the_wire(
    logging_obj: Logging, finishing_chunks: tuple[tuple[int, ...], ...]
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk(
                    [{"index": index, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]
                )
                for index in (0, 1)
            ),
            *(_openai_chat_chunk([_finishing_choice(index) for index in indices]) for indices in finishing_chunks),
        ),
    )

    assert {
        (choice.index, choice.get("provider_specific_fields", {}).get("native_finish_reason"))
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
        if choice.get("provider_specific_fields")
    } == {(0, "eos_zero"), (1, "eos_one")}


@pytest.mark.parametrize(
    "finishing_chunks",
    [
        pytest.param(((0,), (1,)), id="zero-then-one"),
        pytest.param(((1,), (0,)), id="one-then-zero"),
        pytest.param(((0, 1),), id="same-chunk-zero-first"),
        pytest.param(((1, 0),), id="same-chunk-one-first"),
    ],
)
def test_openai_stream_with_two_choices_finishes_each_choice_once_with_its_own_reason(
    logging_obj: Logging, finishing_chunks: tuple[tuple[int, ...], ...]
) -> None:
    upstream_reasons: Final = {0: "stop", 1: "length"}
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk(
                    [{"index": index, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]
                )
                for index in (0, 1)
            ),
            *(
                _openai_chat_chunk(
                    [{"index": index, "delta": {}, "finish_reason": upstream_reasons[index]} for index in indices]
                )
                for indices in finishing_chunks
            ),
        ),
    )

    assert sorted(
        (choice.index, choice.finish_reason)
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
        if choice.finish_reason
    ) == [(0, "stop"), (1, "length")], emitted


@pytest.mark.parametrize(
    ("silent_first_choice", "sibling_delta", "choice_zero_finishes_first"),
    [
        pytest.param(0, {}, False, id="beside-unfinished-choice-0"),
        pytest.param(0, {"content": "!"}, False, id="beside-unfinished-choice-0-with-text"),
        pytest.param(1, {}, False, id="beside-another-later-choice"),
        pytest.param(1, {}, True, id="beside-another-later-choice-after-choice-0-finished"),
    ],
)
def test_openai_stream_finishes_a_later_choice_packed_behind_a_choice_with_nothing_to_say(
    logging_obj: Logging, silent_first_choice: int, sibling_delta: dict[str, str], choice_zero_finishes_first: bool
) -> None:
    choice_zero_finish: Final = _openai_chat_chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}])
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk(
                    [{"index": index, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]
                )
                for index in (0, 1, 2)
            ),
            *([choice_zero_finish] if choice_zero_finishes_first else []),
            _openai_chat_chunk(
                [
                    {"index": silent_first_choice, "delta": {}, "finish_reason": None},
                    {"index": 2, "delta": sibling_delta, "finish_reason": "length"},
                ]
            ),
            *([] if choice_zero_finishes_first else [choice_zero_finish]),
            _openai_chat_chunk([{"index": 1, "delta": {}, "finish_reason": "stop"}]),
        ),
    )

    assert sorted(
        (choice.index, choice.finish_reason)
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
        if choice.finish_reason
    ) == [(0, "stop"), (1, "stop"), (2, "length")], emitted
    assert "".join(
        choice.delta.content or ""
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
        if choice.index == 2
    ) == "Hi" + sibling_delta.get("content", ""), emitted


@pytest.mark.parametrize(
    ("choice_zero_final_content", "packed_chunk_usage"),
    [
        pytest.param("!", None, id="while-choice-0-waits-for-its-closing-chunk"),
        pytest.param("", {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}, id="on-a-usage-chunk"),
    ],
)
def test_openai_stream_finishes_a_later_choice_packed_behind_a_silent_choice_once_choice_0_has_finished(
    logging_obj: Logging, choice_zero_final_content: str, packed_chunk_usage: dict[str, int] | None
) -> None:
    packed_choices: Final = [
        {"index": 1, "delta": {}, "finish_reason": None},
        {"index": 2, "delta": {"content": "?"}, "finish_reason": "length"},
    ]
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk(
                    [{"index": index, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]
                )
                for index in (0, 1, 2)
            ),
            _openai_chat_chunk(
                [{"index": 0, "delta": {"content": choice_zero_final_content}, "finish_reason": "stop"}]
            ),
            ChatCompletionChunk.model_validate(
                {**_openai_chat_chunk(packed_choices).model_dump(), "usage": packed_chunk_usage}
            ),
            _openai_chat_chunk([{"index": 1, "delta": {}, "finish_reason": "stop"}]),
        ),
    )

    assert sorted(
        (choice.index, choice.finish_reason)
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
        if choice.finish_reason
    ) == [(0, "stop"), (1, "stop"), (2, "length")], emitted
    assert "".join(
        choice.delta.content or ""
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
        if choice.index == 2
    ) == "Hi?", emitted


@pytest.mark.parametrize(
    "first_listed_choice",
    [
        pytest.param({"index": 0, "delta": {}, "finish_reason": None}, id="behind-a-silent-choice-0"),
        pytest.param({"index": 0, "delta": {"content": ""}, "finish_reason": None}, id="behind-an-empty-choice-0"),
        pytest.param({"index": 0, "delta": {}, "finish_reason": "stop"}, id="behind-choice-0-finishing"),
        pytest.param({"index": 1, "delta": {}, "finish_reason": None}, id="behind-a-silent-later-choice"),
        pytest.param({"index": 1, "delta": {}, "finish_reason": "stop"}, id="behind-a-later-choice-finishing"),
    ],
)
def test_openai_stream_keeps_the_text_of_a_later_choice_packed_behind_a_choice_without_text(
    logging_obj: Logging, first_listed_choice: Mapping[str, object]
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk(
                    [{"index": index, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]
                )
                for index in (0, 1, 2)
            ),
            _openai_chat_chunk(
                [first_listed_choice, {"index": 2, "delta": {"content": " there"}, "finish_reason": None}]
            ),
            *(
                _openai_chat_chunk([{"index": index, "delta": {}, "finish_reason": "stop"}])
                for index in (0, 1, 2)
                if (index, "stop") != (first_listed_choice["index"], first_listed_choice["finish_reason"])
            ),
        ),
    )

    emitted_choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    assert {
        index: "".join(choice.delta.content or "" for choice in emitted_choices if choice.index == index)
        for index in (0, 1, 2)
    } == {0: "Hi", 1: "Hi", 2: "Hi there"}, emitted
    assert sorted((choice.index, choice.finish_reason) for choice in emitted_choices if choice.finish_reason) == [
        (0, "stop"),
        (1, "stop"),
        (2, "stop"),
    ], emitted


@pytest.mark.parametrize(
    "first_listed_choice",
    [
        pytest.param({"index": 0, "delta": {}, "finish_reason": None}, id="behind-a-silent-choice-0"),
        pytest.param({"index": 0, "delta": {}, "finish_reason": "stop"}, id="behind-choice-0-finishing"),
    ],
)
def test_openai_stream_finishes_a_later_choice_in_the_chunk_that_packs_its_last_text_behind_a_choice_without_text(
    logging_obj: Logging, first_listed_choice: Mapping[str, object]
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk(
                    [{"index": index, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]
                )
                for index in (0, 1)
            ),
            _openai_chat_chunk(
                [first_listed_choice, {"index": 1, "delta": {"content": " there"}, "finish_reason": "length"}]
            ),
            *(
                (_openai_chat_chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}]),)
                if first_listed_choice["finish_reason"] is None
                else ()
            ),
        ),
    )

    assert [
        [(choice.index, choice.delta.content, choice.finish_reason) for choice in chunk.choices] for chunk in emitted
    ] == [
        [(0, "Hi", None)],
        [(1, "Hi", None)],
        *(
            [[(1, " there", "length")], [(0, None, "stop")]]
            if first_listed_choice["finish_reason"] is None
            else [[(0, None, "stop"), (1, " there", "length")]]
        ),
    ], emitted


def test_openai_stream_keeps_the_text_of_a_finishing_later_choice_packed_behind_a_choice_with_only_token_ids(
    logging_obj: Logging,
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk(
                    [{"index": index, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]
                )
                for index in (0, 1)
            ),
            _openai_chat_chunk(
                [
                    {"index": 0, "delta": {}, "finish_reason": None, "token_ids": [1, 2]},
                    {"index": 1, "delta": {"content": " there"}, "finish_reason": "length"},
                ]
            ),
            _openai_chat_chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
        ),
    )

    emitted_choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    assert "".join(choice.delta.content or "" for choice in emitted_choices if choice.index == 1) == "Hi there", emitted
    assert sorted((choice.index, choice.finish_reason) for choice in emitted_choices if choice.finish_reason) == [
        (0, "stop"),
        (1, "length"),
    ], emitted


@pytest.mark.parametrize("last_text", ["t2b", ""])
def test_openai_stream_keeps_a_packed_finish_when_releasing_another_choices_token_ids(
    logging_obj: Logging, last_text: str
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk([{"index": index, "delta": {"content": f"t{index}"}, "finish_reason": None}])
                for index in (0, 1, 2)
            ),
            _openai_chat_chunk(
                [
                    {"index": 0, "delta": {}, "finish_reason": "stop"},
                    {"index": 2, "delta": {"content": "t2a "}, "finish_reason": None},
                ]
            ),
            _openai_chat_chunk([{"index": 1, "delta": {}, "finish_reason": None, "token_ids": [12, 13]}]),
            _openai_chat_chunk(
                [
                    {"index": 1, "delta": {}, "finish_reason": None},
                    {
                        "index": 2,
                        "delta": {"content": last_text},
                        "finish_reason": "length",
                        "token_ids": [99],
                        "logprobs": {"content": [{"token": "z", "logprob": -0.5, "bytes": None, "top_logprobs": []}]},
                    },
                ]
            ),
            _openai_chat_chunk([{"index": 1, "delta": {"content": "x"}, "finish_reason": None}]),
            _openai_chat_chunk([{"index": 1, "delta": {}, "finish_reason": "stop"}]),
        ),
    )

    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    assert {
        index: "".join(choice.delta.content or "" for choice in choices if choice.index == index) for index in (0, 1, 2)
    } == {0: "t0", 1: "t1x", 2: f"t2t2a {last_text}"}, emitted
    assert sorted((choice.index, choice.finish_reason) for choice in choices if choice.finish_reason) == [
        (0, "stop"),
        (1, "stop"),
        (2, "length"),
    ], emitted
    assert [(choice.index, ids) for choice in choices if (ids := choice.model_dump().get("token_ids"))] == [
        (1, [12, 13]),
        (2, [99]),
    ], emitted
    assert [
        (choice.index, [entry["token"] for entry in logprobs["content"]])
        for choice in choices
        if (logprobs := choice.model_dump().get("logprobs"))
    ] == [(2, ["z"])], emitted


def test_openai_stream_keeps_a_later_choices_packed_finish_and_token_ids_behind_a_choice_with_only_token_ids(
    logging_obj: Logging,
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk([{"index": index, "delta": {"content": f"t{index}"}, "finish_reason": None}])
                for index in (0, 1)
            ),
            _openai_chat_chunk(
                [
                    {"index": 0, "delta": {}, "finish_reason": None, "token_ids": [12, 13]},
                    {
                        "index": 1,
                        "delta": {},
                        "finish_reason": "length",
                        "token_ids": [99],
                        "logprobs": {"content": [{"token": "z", "logprob": -0.5, "bytes": None, "top_logprobs": []}]},
                    },
                ]
            ),
            _openai_chat_chunk([{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]),
        ),
    )

    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    assert sorted((choice.index, choice.finish_reason) for choice in choices if choice.finish_reason) == [
        (0, "stop"),
        (1, "length"),
    ], emitted
    assert [(choice.index, ids) for choice in choices if (ids := choice.model_dump().get("token_ids"))] == [
        (0, [12, 13]),
        (1, [99]),
    ], emitted
    assert [
        (choice.index, [entry["token"] for entry in logprobs["content"]])
        for choice in choices
        if (logprobs := choice.model_dump().get("logprobs"))
    ] == [(1, ["z"])], emitted


def _packed_logprobs(token: str) -> Mapping[str, object]:
    return {"content": [{"token": token, "logprob": -0.5, "bytes": None, "top_logprobs": []}]}


@pytest.mark.parametrize(
    "later_chunks, text, finishes, token_ids, logprobs",
    [
        (
            [
                [
                    {"index": 1, "delta": {}, "finish_reason": None, "token_ids": [21]},
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                        "token_ids": [11],
                        "logprobs": _packed_logprobs("a"),
                    },
                ],
                [{"index": 1, "delta": {"content": "x"}, "finish_reason": "stop"}],
            ],
            {0: "t0", 1: "t1x"},
            [(0, "stop"), (1, "stop")],
            [(0, [11]), (1, [21])],
            [(0, ["a"])],
        ),
        (
            [
                [
                    {"index": 0, "delta": {}, "finish_reason": "stop", "token_ids": [11]},
                    {
                        "index": 1,
                        "delta": {},
                        "finish_reason": None,
                        "token_ids": [21],
                        "logprobs": _packed_logprobs("q"),
                    },
                ],
                [{"index": 1, "delta": {"content": "x"}, "finish_reason": "stop", "token_ids": [22]}],
            ],
            {0: "t0", 1: "t1x"},
            [(0, "stop"), (1, "stop")],
            [(0, [11]), (1, [21]), (1, [22])],
            [(1, ["q"])],
        ),
        (
            [
                [
                    {"index": 0, "delta": {}, "finish_reason": None, "token_ids": [12]},
                    {"index": 1, "delta": {}, "finish_reason": None, "token_ids": [7]},
                ],
                [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}],
                [{"index": 1, "delta": {"content": "y"}, "finish_reason": "stop"}],
            ],
            {0: "t0x", 1: "t1y"},
            [(0, "stop"), (1, "stop")],
            [(0, [12]), (1, [7])],
            [],
        ),
        (
            [
                [
                    {"index": 0, "delta": {}, "finish_reason": None, "token_ids": [12]},
                    {"index": 1, "delta": {}, "finish_reason": "length", "token_ids": None},
                ],
                [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}],
            ],
            {0: "t0x", 1: "t1"},
            [(0, "stop"), (1, "length")],
            [(0, [12])],
            [],
        ),
    ],
    ids=[
        "choice-0-finishing-behind-another-choice",
        "unfinished-choice-beside-choice-0s-finish",
        "two-choices-with-only-token-ids",
        "finishing-choice-with-null-token-ids",
    ],
)
def test_openai_stream_relays_every_packed_choices_own_token_ids_and_logprobs(
    logging_obj: Logging,
    later_chunks: Sequence[Sequence[Mapping[str, object]]],
    text: Mapping[int, str],
    finishes: Sequence[tuple[int, str]],
    token_ids: Sequence[tuple[int, list[int] | None]],
    logprobs: Sequence[tuple[int, list[str]]],
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk([{"index": index, "delta": {"content": f"t{index}"}, "finish_reason": None}])
                for index in (0, 1)
            ),
            *map(_openai_chat_chunk, later_chunks),
        ),
    )

    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    assert {
        index: "".join(choice.delta.content or "" for choice in choices if choice.index == index) for index in (0, 1)
    } == text, emitted
    assert (
        sorted((choice.index, choice.finish_reason) for choice in choices if choice.finish_reason) == finishes
    ), emitted
    assert sorted(
        ((choice.index, choice.model_dump()["token_ids"]) for choice in choices if "token_ids" in choice.model_dump()),
        key=lambda pair: pair[0],
    ) == token_ids, emitted
    assert [
        (choice.index, [entry["token"] for entry in dumped_logprobs["content"]])
        for choice in choices
        if (dumped_logprobs := choice.model_dump().get("logprobs"))
    ] == logprobs, emitted


def test_openai_stream_treats_the_text_free_logprobs_of_every_packed_choice_alike(logging_obj: Logging) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk([{"index": index, "delta": {"content": f"t{index}"}, "finish_reason": None}])
                for index in (0, 1)
            ),
            _openai_chat_chunk(
                [
                    {"index": 1, "delta": {}, "finish_reason": None, "logprobs": _packed_logprobs("r1")},
                    {"index": 0, "delta": {}, "finish_reason": None, "logprobs": _packed_logprobs("r0")},
                ]
            ),
            *(_openai_chat_chunk([{"index": index, "delta": {}, "finish_reason": "stop"}]) for index in (0, 1)),
        ),
    )

    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    entry_counts: Final = {
        index: sum(
            len((choice.model_dump().get("logprobs") or {}).get("content", []))
            for choice in choices
            if choice.index == index
        )
        for index in (0, 1)
    }
    assert entry_counts[0] == entry_counts[1], emitted


def test_openai_stream_relays_token_ids_held_behind_choice_0s_finish_when_their_choice_comes_packed_second(
    logging_obj: Logging,
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk(
                    [
                        {
                            "index": index,
                            "delta": {"content": f"t{index}"},
                            "finish_reason": None,
                            "token_ids": [100 + index],
                        }
                    ]
                )
                for index in (0, 1, 2)
            ),
            _openai_chat_chunk([{"index": 0, "delta": {"content": "f0"}, "finish_reason": "stop", "token_ids": [103]}]),
            _openai_chat_chunk([{"index": 1, "delta": {}, "finish_reason": None, "token_ids": [105, 106]}]),
            _openai_chat_chunk(
                [
                    {"index": 2, "delta": {}, "finish_reason": None, "token_ids": [110]},
                    {"index": 1, "delta": {}, "finish_reason": "stop", "token_ids": [107]},
                ]
            ),
            _openai_chat_chunk([{"index": 2, "delta": {}, "finish_reason": "length"}]),
        ),
    )

    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    assert list(
        chain.from_iterable(choice.model_dump().get("token_ids") or [] for choice in choices if choice.index == 1)
    ) == [101, 105, 106, 107], emitted


def test_openai_stream_sends_no_empty_choice_for_packed_token_ids_under_post_call_rules(
    logging_obj: Logging, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "post_call_rules", [_rejects_a_two])
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk([{"index": index, "delta": {"content": f"t{index}"}, "finish_reason": None}])
                for index in (0, 1)
            ),
            _openai_chat_chunk(
                [
                    {"index": 0, "delta": {}, "finish_reason": None, "token_ids": [12]},
                    {"index": 1, "delta": {}, "finish_reason": None, "token_ids": [21]},
                ]
            ),
            *(
                _openai_chat_chunk([{"index": index, "delta": {"content": "x"}, "finish_reason": "stop"}])
                for index in (0, 1)
            ),
        ),
    )

    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    assert [
        choice.index
        for choice in choices
        if not choice.delta.content and choice.delta.role is None and choice.finish_reason is None
    ] == [], emitted


@pytest.mark.parametrize(
    ("upstream_chunks", "choices_with_text"),
    [
        pytest.param(
            (
                [{"index": 0, "delta": {"role": "assistant", "content": "t0"}, "finish_reason": None}],
                [
                    {"index": 0, "delta": {}, "finish_reason": None, "token_ids": [11]},
                    {"index": 1, "delta": {"role": "assistant"}, "finish_reason": None, "token_ids": [20]},
                ],
                [{"index": 1, "delta": {"content": "b"}, "finish_reason": None, "token_ids": [21]}],
                [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop", "token_ids": [12]}],
                [{"index": 1, "delta": {}, "finish_reason": "stop", "token_ids": [22]}],
            ),
            (0, 1),
            id="later_choice_packed_second",
        ),
        pytest.param(
            (
                [
                    {"index": 1, "delta": {}, "finish_reason": "stop", "token_ids": [1002]},
                    {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None, "token_ids": [1000]},
                ],
                [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None, "token_ids": [1001]}],
                [{"index": 0, "delta": {}, "finish_reason": "stop", "token_ids": [1003]}],
            ),
            (0,),
            id="choice_0_packed_behind_a_later_finish",
        ),
    ],
)
def test_openai_stream_gives_a_packed_choice_its_role_once(
    logging_obj: Logging, upstream_chunks: tuple[list[dict[str, object]], ...], choices_with_text: tuple[int, ...]
) -> None:
    emitted: Final = _openai_chat_stream(logging_obj, tuple(_openai_chat_chunk(chunk) for chunk in upstream_chunks))

    choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    role_carriers: Final = [choice.index for choice in choices if choice.delta.role == "assistant"]
    assert len(role_carriers) == len(set(role_carriers)), emitted
    assert set(choices_with_text) <= set(role_carriers), emitted


def test_openai_stream_finishes_choice_0_in_the_chunk_that_packs_its_token_ids_before_a_finishing_later_choice(
    logging_obj: Logging,
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk(
                    [{"index": index, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]
                )
                for index in (0, 1)
            ),
            _openai_chat_chunk(
                [
                    {"index": 0, "delta": {}, "finish_reason": "stop", "token_ids": [1, 2]},
                    {"index": 1, "delta": {"content": " there"}, "finish_reason": "length"},
                ]
            ),
        ),
    )

    assert [
        (choice.index, choice.delta.content, choice.finish_reason) for choice in emitted[-1].choices
    ] == [(0, None, "stop"), (1, " there", "length")], emitted


def test_openai_stream_keeps_the_last_text_of_choice_0_packed_behind_a_choice_without_text(
    logging_obj: Logging,
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk(
                    [{"index": index, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]
                )
                for index in (0, 1)
            ),
            _openai_chat_chunk(
                [
                    {"index": 1, "delta": {}, "finish_reason": "length"},
                    {"index": 0, "delta": {"content": " there"}, "finish_reason": "stop"},
                ]
            ),
        ),
    )

    emitted_choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    assert {
        index: "".join(choice.delta.content or "" for choice in emitted_choices if choice.index == index)
        for index in (0, 1)
    } == {0: "Hi there", 1: "Hi"}, emitted
    assert sorted((choice.index, choice.finish_reason) for choice in emitted_choices if choice.finish_reason) == [
        (0, "stop"),
        (1, "length"),
    ], emitted


def test_openai_stream_keeps_the_tool_call_of_a_later_choice_packed_behind_a_choice_without_text(
    logging_obj: Logging,
) -> None:
    emitted: Final = _openai_chat_stream(
        logging_obj,
        (
            *(
                _openai_chat_chunk(
                    [{"index": index, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]
                )
                for index in (0, 1)
            ),
            _openai_chat_chunk(
                [
                    {"index": 0, "delta": {}, "finish_reason": None},
                    {
                        "index": 1,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city"'},
                                }
                            ]
                        },
                        "finish_reason": None,
                    },
                ]
            ),
            _openai_chat_chunk(
                [
                    {"index": 0, "delta": {"content": "Hi"}, "finish_reason": None},
                    {
                        "index": 1,
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ': "Paris"}'}}]},
                        "finish_reason": None,
                    },
                ]
            ),
            _openai_chat_chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
            _openai_chat_chunk([{"index": 1, "delta": {}, "finish_reason": "tool_calls"}]),
        ),
    )

    later_choice_deltas: Final = tuple(
        choice.delta for choice in chain.from_iterable(chunk.choices for chunk in emitted) if choice.index == 1
    )
    later_choice_tool_calls: Final = tuple(chain.from_iterable(delta.tool_calls or () for delta in later_choice_deltas))
    assert [tool_call.function.name for tool_call in later_choice_tool_calls if tool_call.function.name] == [
        "get_weather"
    ], emitted
    assert (
        "".join(tool_call.function.arguments or "" for tool_call in later_choice_tool_calls) == '{"city": "Paris"}'
    ), emitted


def test_openai_stream_keeps_the_first_choices_own_reason_when_it_finishes_behind_another_choice(
    logging_obj: Logging,
) -> None:
    emitted: Final = tuple(
        CustomStreamWrapper(
            completion_stream=iter(
                (
                    *(
                        _openai_chat_chunk(
                            [{"index": index, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]
                        )
                        for index in (0, 1)
                    ),
                    _openai_chat_chunk(
                        [
                            {"index": 1, "delta": {}, "finish_reason": None},
                            {"index": 0, "delta": {}, "finish_reason": "length"},
                        ]
                    ),
                    _openai_chat_chunk([{"index": 1, "delta": {}, "finish_reason": "length"}]),
                    GenericStreamingChunk(
                        text="", is_finished=True, finish_reason="stop", usage=None, index=0, tool_use=None
                    ),
                )
            ),
            model="gpt-4o",
            custom_llm_provider="openai",
            logging_obj=logging_obj,
        )
    )

    assert sorted(
        (choice.index, choice.finish_reason)
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
        if choice.finish_reason
    ) == [(0, "length"), (1, "length")], emitted


def _completion_chunk(
    text: str, finish_reason: str | None, choice_extras: Mapping[str, object] = MappingProxyType({})
) -> Completion:
    return Completion.construct(
        id="cmpl-reason",
        created=1,
        model="m",
        object="text_completion",
        choices=[{"index": 0, "text": text, "finish_reason": finish_reason, "logprobs": None, **choice_extras}],
    )


def test_text_completion_n_choices_each_open_with_one_assistant_role(logging_obj: Logging) -> None:
    emitted: Final = tuple(
        CustomStreamWrapper(
            completion_stream=iter(
                tuple(
                    Completion.construct(
                        id="cmpl-n2",
                        created=1,
                        model="m",
                        object="text_completion",
                        choices=[{"index": index, "text": text, "finish_reason": None, "logprobs": None}],
                    )
                    for index, text in ((1, "Hi"), (0, "Hello"), (1, " there"), (0, " there"))
                )
            ),
            model="m",
            custom_llm_provider="text-completion-openai",
            logging_obj=logging_obj,
        )
    )

    emitted_choices: Final = tuple(chain.from_iterable(chunk.choices for chunk in emitted))
    assert sorted(choice.index for choice in emitted_choices if choice.delta.role == "assistant") == [0, 1]
    assert {
        index: next(choice.delta.role for choice in emitted_choices if choice.index == index) for index in (0, 1)
    } == {0: "assistant", 1: "assistant"}


@pytest.mark.parametrize("final_text", [", 6", ""], ids=["text-then-finish", "finish-only"])
def test_text_completion_stream_carries_the_finish_chunks_choice_fields_only_on_the_closing_chunk(
    logging_obj: Logging, final_text: str
) -> None:
    emitted: Final = tuple(
        CustomStreamWrapper(
            completion_stream=iter(
                (
                    _completion_chunk(", 5", None),
                    _completion_chunk(
                        final_text,
                        "stop",
                        {"stop_reason": ", 7", "provider_specific_fields": dict(_UPSTREAM_REASON_FIELDS)},
                    ),
                )
            ),
            model="m",
            custom_llm_provider="text-completion-openai",
            logging_obj=logging_obj,
        )
    )

    assert [
        (choice.finish_reason, getattr(choice, "provider_specific_fields", None))
        for choice in chain.from_iterable(chunk.choices for chunk in emitted)
    ] == [(None, None), *([(None, None)] if final_text else []), ("stop", _UPSTREAM_REASON_FIELDS)]


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class _PricingThreadRecordingLogging(Logging):
    pricing_on_event_loop: tuple[bool, ...] = ()

    def response_cost_calculator(
        self,
        result: object,
        cache_hit: bool | None = None,
        litellm_model_name: str | None = None,
        router_model_id: str | None = None,
        ignore_stamped_cost: bool = False,
    ) -> float | None:
        self.pricing_on_event_loop = (*self.pricing_on_event_loop, _on_event_loop())
        return super().response_cost_calculator(
            result=result,
            cache_hit=cache_hit,
            litellm_model_name=litellm_model_name,
            router_model_id=router_model_id,
            ignore_stamped_cost=ignore_stamped_cost,
        )


@pytest.mark.asyncio
async def test_async_stream_end_prices_a_provider_billed_stream_off_the_event_loop() -> None:
    model: Final = "grok-unpriced-stream-model"
    logging_obj: Final = _PricingThreadRecordingLogging(
        model=model,
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="acompletion",
        start_time=time.time(),
        litellm_call_id="unpriced-stream-end",
        function_id="unpriced-stream-end",
    )
    logging_obj.update_environment_variables(
        model=model, optional_params={}, litellm_params={}, custom_llm_provider="xai"
    )
    stream: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[
                ModelResponseStream(
                    id="chatcmpl-unpriced", model=model, choices=[StreamingChoices(delta=Delta(content="hi"))]
                ),
                ModelResponseStream(
                    id="chatcmpl-unpriced",
                    model=model,
                    choices=[StreamingChoices(finish_reason="stop", delta=Delta())],
                    usage=Usage(prompt_tokens=7, completion_tokens=4, total_tokens=11),
                ),
            ]
        ),
        model=model,
        custom_llm_provider="xai",
        logging_obj=logging_obj,
        stream_options={"include_usage": True},
    )
    stream.defer_response_cost_to_stream_end()

    pricing_by_delivered_chunk: Final = [logging_obj.pricing_on_event_loop async for _ in stream]

    assert pricing_by_delivered_chunk[-1], "the stream end never priced the response"
    assert not any(pricing_by_delivered_chunk[-1])
    assert stream._hidden_params["response_cost"] is None


@dataclass(frozen=True, slots=True)
class _ClientDisconnect:
    loop: asyncio.AbstractEventLoop
    scope: anyio.CancelScope
    delivered: threading.Event

    def from_worker_thread(self) -> None:
        self.loop.call_soon_threadsafe(self._cancel)
        self.delivered.wait(timeout=5)

    def _cancel(self) -> None:
        self.scope.cancel()
        self.delivered.set()


class _DisconnectsWhileTheStreamEndIsBuiltLogging(Logging):
    def __init__(self, disconnect: _ClientDisconnect, recorder: CustomLogger, model: str) -> None:
        super().__init__(
            model=model,
            messages=[{"role": "user", "content": "Hey"}],
            stream=True,
            call_type="acompletion",
            start_time=time.time(),
            litellm_call_id="disconnect-at-stream-end",
            function_id="disconnect-at-stream-end",
            dynamic_async_success_callbacks=[recorder],
        )
        self.client_disconnect: Final = disconnect

    def response_cost_calculator(
        self,
        result: object,
        cache_hit: bool | None = None,
        litellm_model_name: str | None = None,
        router_model_id: str | None = None,
        ignore_stamped_cost: bool = False,
    ) -> float | None:
        if not self.client_disconnect.delivered.is_set():
            self.client_disconnect.from_worker_thread()
        return None


@pytest.mark.asyncio
async def test_async_stream_end_logs_a_provider_billed_stream_when_the_client_disconnects_while_it_is_built() -> None:
    model: Final = "grok-unpriced-stream-model"
    client_scope: Final = anyio.CancelScope()
    recorder: Final = _LoggedResponseRecorder()
    logging_obj: Final = _DisconnectsWhileTheStreamEndIsBuiltLogging(
        _ClientDisconnect(loop=asyncio.get_running_loop(), scope=client_scope, delivered=threading.Event()),
        recorder,
        model,
    )
    logging_obj.update_environment_variables(
        model=model, optional_params={}, litellm_params={}, custom_llm_provider="xai"
    )
    stream: Final = CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[
                ModelResponseStream(
                    id="chatcmpl-disconnect", model=model, choices=[StreamingChoices(delta=Delta(content="hi"))]
                ),
                ModelResponseStream(
                    id="chatcmpl-disconnect",
                    model=model,
                    choices=[StreamingChoices(finish_reason="stop", delta=Delta())],
                    usage=Usage(prompt_tokens=7, completion_tokens=4, total_tokens=11),
                ),
            ]
        ),
        model=model,
        custom_llm_provider="xai",
        logging_obj=logging_obj,
    )
    stream.defer_response_cost_to_stream_end()

    with client_scope:
        async for _ in stream:
            pass
    await drain_logging_tasks()

    assert client_scope.cancel_called
    assert len(recorder.responses) == 1


_FAILED_RESPONSES_API_BASE: Final = "https://bridged-failed-response.test/v1"


class _FailureBillingRecorder(CustomLogger):
    billed: tuple[tuple[int, int, float], ...] = ()

    async def async_log_failure_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        payload: Final = TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"])
        self.billed = (*self.billed, (payload["prompt_tokens"], payload["completion_tokens"], payload["response_cost"]))


def _responses_stream_that_fails(usage: Mapping[str, object]) -> httpx.Response:
    response: Final = {"id": "resp_failed", "object": "response", "created_at": 1, "model": "gpt-5.6", "output": []}
    failed: Final = {
        **response,
        "status": "failed",
        "usage": dict(usage),
        "error": {"code": "server_error", "message": "The model failed to finish the response."},
    }
    events: Final = (
        {"type": "response.created", "sequence_number": 0, "response": {**response, "status": "in_progress"}},
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "hello there",
        },
        {"type": "response.failed", "sequence_number": 2, "response": failed},
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(f"data: {json.dumps(event)}\n\n" for event in events).encode(),
    )


async def _bill_a_bridged_chat_stream_that_fails(
    usage: Mapping[str, object],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    earlier_rounds: BilledRoundsSpend | None = None,
) -> tuple[_FailureBillingRecorder, tuple[int, int, float]]:
    from litellm.proxy.utils import _failure_fields_to_lift

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post(f"{_FAILED_RESPONSES_API_BASE}/responses").mock(return_value=_responses_stream_that_fails(usage))
    recorder: Final = _FailureBillingRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    stream: Final = await litellm.acompletion(
        model="openai/responses/gpt-5.6",
        api_base=_FAILED_RESPONSES_API_BASE,
        api_key="sk-test",
        stream=True,
        stream_options={"include_usage": True},
        messages=[{"role": "user", "content": "Reply with exactly these two words: hello there"}],
    )
    assert isinstance(stream, CustomStreamWrapper)
    if earlier_rounds is not None:
        stream.bill_failure_after_earlier_rounds(earlier_rounds)
    with pytest.raises(MidStreamFallbackError):
        async for _ in stream:
            pass
    await drain_logging_tasks()
    row: Final = _failure_fields_to_lift({"litellm_logging_obj": stream.logging_obj})
    row_usage: Final = row["combined_usage_object"]
    assert isinstance(row_usage, Usage)
    return recorder, (row_usage.prompt_tokens, row_usage.completion_tokens, cast(float, row["response_cost"]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "usage",
    [
        pytest.param({"input_tokens": 15, "output_tokens": None, "total_tokens": None}, id="output_count_missing"),
        pytest.param({"input_tokens": 15, "output_tokens": 2, "total_tokens": 17}, id="counted"),
    ],
)
async def test_a_chat_stream_bridged_to_a_failed_response_bills_its_failure_row_what_its_callback_logged(
    usage: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder, row = await _bill_a_bridged_chat_stream_that_fails(usage, respx_mock, monkeypatch)

    assert recorder.billed == (pytest.approx(row),)
    assert row[0] == usage["input_tokens"]


def test_a_stream_that_breaks_bills_its_own_chunks_over_usage_recorded_before_it_started() -> None:
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="partial-usage-after-an-earlier-attempt",
        function_id="partial-usage-after-an-earlier-attempt",
    )
    logging_obj.model_call_details["custom_llm_provider"] = "openai"
    logging_obj.model_call_details["combined_usage_object"] = Usage(prompt_tokens=7, completion_tokens=7, total_tokens=14)
    wrapper: Final = CustomStreamWrapper(
        completion_stream=None, model="gpt-4o-mini", logging_obj=logging_obj, custom_llm_provider="openai"
    )
    wrapper.chunks = [
        ModelResponseStream(
            id="chatcmpl-partial-after-earlier-attempt",
            created=1742056047,
            model="gpt-4o-mini",
            object="chat.completion.chunk",
            choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="The Roman", role="assistant"))],
            usage=Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31),
        )
    ]

    wrapper._record_partial_usage_for_failure()

    billed: Final = logging_obj.model_call_details["combined_usage_object"]
    assert isinstance(billed, Usage)
    assert (billed.prompt_tokens, billed.completion_tokens) == (30, 1)


@pytest.mark.asyncio
async def test_a_bridged_chat_follow_up_round_that_fails_drops_the_fixed_margin_its_earlier_rounds_paid(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed_margin: Final = 0.001
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": fixed_margin}})
    earlier: Final = BilledRoundsSpend(
        Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
        0.01,
        CostBreakdown(total_cost=0.01, margin_fixed_amount=fixed_margin),
    )

    recorder, row = await _bill_a_bridged_chat_stream_that_fails(
        {"input_tokens": 15, "output_tokens": 2, "total_tokens": 17}, respx_mock, monkeypatch, earlier
    )

    (logged_prompt, logged_completion, logged_cost), = recorder.billed
    assert row == pytest.approx((logged_prompt, logged_completion, logged_cost - fixed_margin))


_STREAM_STARTED_AT: Final = datetime.datetime(2026, 1, 1, 12, 0, 0)
_KEEPALIVE_ARRIVAL_TIMES: Final = (
    _STREAM_STARTED_AT + datetime.timedelta(seconds=1),
    _STREAM_STARTED_AT + datetime.timedelta(seconds=2),
)
_FIRST_TOKEN_ARRIVED_AT: Final = _STREAM_STARTED_AT + datetime.timedelta(seconds=30)
_STREAM_ENDED_AT: Final = _STREAM_STARTED_AT + datetime.timedelta(seconds=31)


class _ControlledClock:
    def __init__(self) -> None:
        self.current = _STREAM_STARTED_AT
        self.timedelta = datetime.timedelta
        self.timezone = datetime.timezone
        self.datetime = self

    def now(self, tz: datetime.tzinfo | None = None) -> datetime.datetime:
        return self.current


def _timed_first_token_stream(
    clock: _ControlledClock, opening_deltas: Sequence[dict[str, object]], first_token: dict[str, object]
) -> Iterator[ModelResponseStream]:
    for arrived_at, delta in zip(_KEEPALIVE_ARRIVAL_TIMES, opening_deltas, strict=True):
        clock.current = arrived_at
        yield _stream_chunk(dict(delta))
    clock.current = _FIRST_TOKEN_ARRIVED_AT
    yield _stream_chunk(first_token)
    clock.current = _STREAM_ENDED_AT
    yield _stream_chunk({}, finish_reason="stop")


def _first_token_time_recorded_for_stream(
    monkeypatch: pytest.MonkeyPatch,
    opening_deltas: Sequence[dict[str, object]],
    first_token: dict[str, object],
    sync_mode: bool,
    merge_reasoning: bool,
) -> datetime.datetime | None:
    import litellm.litellm_core_utils.streaming_handler as streaming_handler

    clock: Final = _ControlledClock()
    monkeypatch.setattr(streaming_handler, "datetime", clock)
    monkeypatch.setattr(litellm, "disable_streaming_logging", True)
    logging_obj: Final = Logging(
        model="claude-opus-5-6",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="completion",
        start_time=_STREAM_STARTED_AT,
        litellm_call_id="12345",
        function_id="1245",
    )
    chunks: Final = _timed_first_token_stream(clock, opening_deltas, first_token)

    async def upstream() -> AsyncIterator[ModelResponseStream]:
        for chunk in chunks:
            yield chunk

    wrapper: Final = CustomStreamWrapper(
        completion_stream=chunks if sync_mode else upstream(),
        model="claude-opus-5-6",
        custom_llm_provider="anthropic",
        logging_obj=logging_obj,
    )
    wrapper.merge_reasoning_content_in_choices = merge_reasoning
    if sync_mode:
        for _ in wrapper:
            pass
    else:

        async def drain() -> None:
            async for _ in wrapper:
                pass

        asyncio.run(drain())
    return logging_obj.completion_start_time


_EMPTY_REASONING_KEEPALIVE: Final[dict[str, object]] = {"reasoning_content": "", "content": ""}


@pytest.mark.parametrize(
    "first_token",
    [
        pytest.param({"reasoning_content": "Summary."}, id="reasoning text"),
        pytest.param({"content": "42"}, id="answer text"),
        pytest.param(
            {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "f", "arguments": ""}}]},
            id="tool call",
        ),
    ],
)
@pytest.mark.parametrize("merge_reasoning", [False, True], ids=["reasoning kept apart", "reasoning merged into content"])
@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
def test_time_to_first_token_is_recorded_at_the_first_token_and_not_at_an_empty_reasoning_keepalive(
    monkeypatch: pytest.MonkeyPatch, first_token: dict[str, object], merge_reasoning: bool, sync_mode: bool
) -> None:
    assert (
        _first_token_time_recorded_for_stream(
            monkeypatch,
            [_EMPTY_REASONING_KEEPALIVE, _EMPTY_REASONING_KEEPALIVE],
            first_token,
            sync_mode=sync_mode,
            merge_reasoning=merge_reasoning,
        )
        == _FIRST_TOKEN_ARRIVED_AT
    )


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
def test_time_to_first_token_is_still_recorded_at_the_role_chunk_that_opens_a_stream(
    monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    assert (
        _first_token_time_recorded_for_stream(
            monkeypatch,
            [{"role": "assistant", "content": ""}, {"content": "4"}],
            {"content": "2"},
            sync_mode=sync_mode,
            merge_reasoning=False,
        )
        == _KEEPALIVE_ARRIVAL_TIMES[0]
    )


_LATER_STREAM_FIRST_TOKEN_ARRIVED_AT: Final = _STREAM_ENDED_AT + datetime.timedelta(seconds=4)


def _first_token_time_after_a_later_stream_of_the_same_request(
    monkeypatch: pytest.MonkeyPatch, sync_mode: bool, first_stream_missed_its_deadline: bool
) -> datetime.datetime | None:
    import litellm.litellm_core_utils.streaming_handler as streaming_handler

    clock: Final = _ControlledClock()
    monkeypatch.setattr(streaming_handler, "datetime", clock)
    monkeypatch.setattr(litellm, "disable_streaming_logging", True)
    logging_obj: Final = Logging(
        model="claude-opus-5-6",
        messages=[{"role": "user", "content": "Hey"}],
        stream=True,
        call_type="completion",
        start_time=_STREAM_STARTED_AT,
        litellm_call_id="12345",
        function_id="1245",
    )

    def later_stream() -> Iterator[ModelResponseStream]:
        clock.current = _LATER_STREAM_FIRST_TOKEN_ARRIVED_AT
        yield _stream_chunk({"content": "It is raining in Paris"})
        yield _stream_chunk({}, finish_reason="stop")

    first_stream: Final = _timed_first_token_stream(
        clock, [_EMPTY_REASONING_KEEPALIVE, _EMPTY_REASONING_KEEPALIVE], {"content": "Let me check"}
    )
    for chunks in (first_stream, later_stream()):
        if chunks is not first_stream and first_stream_missed_its_deadline:
            logging_obj.clear_completion_start_time()

        async def upstream(chunks: Iterator[ModelResponseStream] = chunks) -> AsyncIterator[ModelResponseStream]:
            for chunk in chunks:
                yield chunk

        wrapper = CustomStreamWrapper(
            completion_stream=chunks if sync_mode else upstream(),
            model="claude-opus-5-6",
            custom_llm_provider="anthropic",
            logging_obj=logging_obj,
        )
        if sync_mode:
            for _ in wrapper:
                pass
        else:

            async def drain(wrapper: CustomStreamWrapper = wrapper) -> None:
                async for _ in wrapper:
                    pass

            asyncio.run(drain())
    return logging_obj.completion_start_time


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
def test_time_to_first_token_stays_at_the_first_stream_when_a_later_stream_of_the_same_request_follows(
    monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    assert (
        _first_token_time_after_a_later_stream_of_the_same_request(
            monkeypatch, sync_mode=sync_mode, first_stream_missed_its_deadline=False
        )
        == _FIRST_TOKEN_ARRIVED_AT
    )


@pytest.mark.parametrize("sync_mode", [True, False], ids=["sync", "async"])
def test_time_to_first_token_moves_to_the_later_stream_once_the_first_stream_time_was_cleared(
    monkeypatch: pytest.MonkeyPatch, sync_mode: bool
) -> None:
    assert (
        _first_token_time_after_a_later_stream_of_the_same_request(
            monkeypatch, sync_mode=sync_mode, first_stream_missed_its_deadline=True
        )
        == _LATER_STREAM_FIRST_TOKEN_ARRIVED_AT
    )
