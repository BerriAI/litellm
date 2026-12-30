import base64
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
import respx

import litellm
from litellm import ChatCompletionUsageBlock, stream_chunk_builder
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.streaming_chunk_builder_utils import (
    ChunkProcessor,
    stream_chunk_builder_text_completion,
)
from litellm.llms.anthropic.chat.handler import ModelResponseIterator
from litellm.proxy.hooks.responses_id_security import ResponsesIDSecurity
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageToolCall,
    Delta,
    Function,
    GenericStreamingChunk,
    ModelResponseStream,
    PromptTokensDetails,
    ServerToolUse,
    StreamingChoices,
    TextChoices,
    TextCompletionResponse,
    Usage,
)


@pytest.mark.parametrize("routed_provider", (False, True))
@pytest.mark.parametrize(
    ("profile_rates", "registered_rates", "expected_cost"),
    [
        (
            {"input_cost_per_token": 0.01, "output_cost_per_token": 0.02},
            {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
            0.0,
        ),
        (
            {"input_cost_per_token": 0.01, "output_cost_per_token": 0.02},
            {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002},
            0.02,
        ),
        ({"input_cost_per_token": 0.01, "output_cost_per_token": 0.02}, {"input_cost_per_token": 0.0}, 0.1),
        ({"input_cost_per_token": 0.0}, {"input_cost_per_token": 0.0}, None),
    ],
)
def test_bedrock_stream_cost_uses_registered_rates_over_profile_prices(
    monkeypatch: pytest.MonkeyPatch,
    profile_rates: dict[str, float],
    registered_rates: dict[str, float],
    expected_cost: float | None,
    routed_provider: bool,
) -> None:
    model: Final = "openai.stream-pricing-test"
    profile: Final = f"us.{model}"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            profile: {"litellm_provider": "bedrock", "mode": "chat", **profile_rates},
        },
    )
    litellm.register_model({model: registered_rates}, persist_across_reloads=False)
    logging_obj: Final = Logging(
        model=model,
        messages=[],
        stream=True,
        call_type="completion",
        start_time=1.0,
        litellm_call_id="bedrock-free-stream",
        function_id="test",
    )
    logging_obj.optional_params = {}
    logging_obj.litellm_params = (
        {"metadata": {"model_info": {"pricing_provider": "bedrock"}}} if routed_provider else {}
    )
    logging_obj.model_call_details.update(
        custom_llm_provider="openai" if routed_provider else "bedrock", model_id=profile
    )
    chunks: Final = [
        ModelResponseStream(
            id="bedrock-free-stream",
            created=1,
            model=model,
            choices=[StreamingChoices(index=0, delta=Delta(content="hi"), finish_reason="stop")],
        ),
        ModelResponseStream(
            id="bedrock-free-stream",
            created=1,
            model=model,
            choices=[],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        ),
    ]

    response: Final = stream_chunk_builder(chunks, logging_obj=logging_obj)

    assert response is not None
    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == 5
    assert getattr(response.usage, "cost", None) == (
        pytest.approx(expected_cost) if expected_cost is not None else None
    )


def test_get_combined_tool_content():
    chunks = [
        ModelResponseStream(
            id="chatcmpl-8478099a-3724-42c7-9194-88d97ffd254b",
            created=1744771912,
            model="llama-3.3-70b-versatile",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        provider_specific_fields=None,
                        content=None,
                        role="assistant",
                        function_call=None,
                        tool_calls=[
                            ChatCompletionDeltaToolCall(
                                id="call_m87w",
                                function=Function(
                                    arguments='{"location": "San Francisco", "unit": "imperial"}',
                                    name="get_current_weather",
                                ),
                                type="function",
                                index=0,
                            )
                        ],
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            stream_options=None,
        ),
        ModelResponseStream(
            id="chatcmpl-8478099a-3724-42c7-9194-88d97ffd254b",
            created=1744771912,
            model="llama-3.3-70b-versatile",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        provider_specific_fields=None,
                        content=None,
                        role="assistant",
                        function_call=None,
                        tool_calls=[
                            ChatCompletionDeltaToolCall(
                                id="call_rrns",
                                function=Function(
                                    arguments='{"location": "Tokyo", "unit": "metric"}',
                                    name="get_current_weather",
                                ),
                                type="function",
                                index=1,
                            )
                        ],
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            stream_options=None,
        ),
        ModelResponseStream(
            id="chatcmpl-8478099a-3724-42c7-9194-88d97ffd254b",
            created=1744771912,
            model="llama-3.3-70b-versatile",
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        provider_specific_fields=None,
                        content=None,
                        role="assistant",
                        function_call=None,
                        tool_calls=[
                            ChatCompletionDeltaToolCall(
                                id="call_0k29",
                                function=Function(
                                    arguments='{"location": "Paris", "unit": "metric"}',
                                    name="get_current_weather",
                                ),
                                type="function",
                                index=2,
                            )
                        ],
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields=None,
            stream_options=None,
        ),
    ]
    chunk_processor = ChunkProcessor(chunks=chunks)

    tool_calls_list = chunk_processor.get_combined_tool_content(chunks)
    assert tool_calls_list == [
        ChatCompletionMessageToolCall(
            id="call_m87w",
            function=Function(
                arguments='{"location": "San Francisco", "unit": "imperial"}',
                name="get_current_weather",
            ),
            type="function",
        ),
        ChatCompletionMessageToolCall(
            id="call_rrns",
            function=Function(
                arguments='{"location": "Tokyo", "unit": "metric"}',
                name="get_current_weather",
            ),
            type="function",
        ),
        ChatCompletionMessageToolCall(
            id="call_0k29",
            function=Function(
                arguments='{"location": "Paris", "unit": "metric"}',
                name="get_current_weather",
            ),
            type="function",
        ),
    ]


def test_get_combined_thinking_content_preserves_interleaved_blocks():
    base_chunk = {
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "created": 1234567890,
        "model": "claude-sonnet-4-20250514",
    }

    def make_chunk(**delta_kwargs):
        return ModelResponseStream(
            **base_chunk,
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(**delta_kwargs),
                    finish_reason=None,
                )
            ],
        )

    chunks = [
        make_chunk(role="assistant", content=None),
        make_chunk(
            thinking_blocks=[
                {
                    "type": "thinking",
                    "thinking": "Step 1 analysis...",
                    "signature": None,
                }
            ]
        ),
        make_chunk(thinking_blocks=[{"type": "thinking", "thinking": None, "signature": "sig_block1"}]),
        make_chunk(
            thinking_blocks=[
                {
                    "type": "redacted_thinking",
                    "data": "EuoBCoYBGAIi...encrypted...",
                }
            ]
        ),
        make_chunk(
            thinking_blocks=[
                {
                    "type": "thinking",
                    "thinking": "Step 2 analysis...",
                    "signature": None,
                }
            ]
        ),
        make_chunk(thinking_blocks=[{"type": "thinking", "thinking": None, "signature": "sig_block2"}]),
    ]

    thinking_chunks = [chunk for chunk in chunks if chunk["choices"][0]["delta"].get("thinking_blocks")]
    processor = ChunkProcessor(chunks=chunks)
    result = processor.get_combined_thinking_content(thinking_chunks)

    assert result is not None
    assert len(result) == 3
    assert result[0]["type"] == "thinking"
    assert result[0]["thinking"] == "Step 1 analysis..."
    assert result[0]["signature"] == "sig_block1"
    assert result[1]["type"] == "redacted_thinking"
    assert result[1]["data"] == "EuoBCoYBGAIi...encrypted..."
    assert result[2]["type"] == "thinking"
    assert result[2]["thinking"] == "Step 2 analysis..."
    assert result[2]["signature"] == "sig_block2"


def test_get_combined_thinking_content_keeps_signed_block_without_thinking_text():
    chunks: Final = [
        ModelResponseStream(
            id="chatcmpl-123",
            object="chat.completion.chunk",
            created=1234567890,
            model="claude-sonnet-4-20250514",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(thinking_blocks=[{"type": "thinking", "thinking": "", "signature": "sig_only"}]),
                    finish_reason=None,
                )
            ],
        )
    ]

    result: Final = ChunkProcessor(chunks=chunks).get_combined_thinking_content(chunks)

    assert result is not None
    assert [(block["type"], block["thinking"], block["signature"]) for block in result] == [
        ("thinking", "", "sig_only")
    ]


def test_cache_read_input_tokens_retained():
    chunk1 = ModelResponseStream(
        id="chatcmpl-95aabb85-c39f-443d-ae96-0370c404d70c",
        created=1745513206,
        model="claude-3-7-sonnet-20250219",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="",
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=5,
            prompt_tokens=11779,
            total_tokens=11784,
            completion_tokens_details=None,
            prompt_tokens_details=PromptTokensDetails(audio_tokens=None, cached_tokens=11775),
            cache_creation_input_tokens=4,
            cache_read_input_tokens=11775,
        ),
    )

    chunk2 = ModelResponseStream(
        id="chatcmpl-95aabb85-c39f-443d-ae96-0370c404d70c",
        created=1745513207,
        model="claude-3-7-sonnet-20250219",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content=None,
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=214,
            prompt_tokens=0,
            total_tokens=214,
            completion_tokens_details=None,
            prompt_tokens_details=PromptTokensDetails(audio_tokens=None, cached_tokens=0),
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        ),
    )

    # Use dictionaries directly instead of ModelResponseStream
    chunks = [chunk1, chunk2]
    processor = ChunkProcessor(chunks=chunks)

    usage = processor.calculate_usage(
        chunks=chunks,
        model="claude-3-7-sonnet",
        completion_output="",
    )

    assert usage.cache_creation_input_tokens == 4
    assert usage.cache_read_input_tokens == 11775
    assert usage.prompt_tokens_details.cached_tokens == 11775


def test_streaming_preserves_anthropic_1hr_cache_creation_breakdown():
    """
    Anthropic emits the cache-creation TTL breakdown (ephemeral 5m/1h split) only
    on the `message_start` SSE event; the later `message_delta` carries the flat
    cache-creation count but drops the nested `cache_creation` object. Because
    prompt_tokens_details is aggregated last-wins, the breakdown used to be
    clobbered by message_delta, leaving cost calc with no TTL split. It then fell
    back to the 5-minute write rate and undercounted 1-hour cache writes by ~37.5%.

    Reproduces the trace: input=3, cache_creation=50 (all 1h), cache_read=8728.
    Correct cache-write cost is 50 * 6e-06 (1h) = 0.0003, not 50 * 3.75e-06 = 0.0001875.
    """
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    config = AnthropicConfig()
    message_start_usage = config.calculate_usage(
        usage_object={
            "input_tokens": 3,
            "cache_creation_input_tokens": 50,
            "cache_read_input_tokens": 8728,
            "output_tokens": 1,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 0,
                "ephemeral_1h_input_tokens": 50,
            },
        },
        reasoning_content=None,
    )
    message_delta_usage = config.calculate_usage(
        usage_object={
            "input_tokens": 3,
            "cache_creation_input_tokens": 50,
            "cache_read_input_tokens": 8728,
            "output_tokens": 31,
        },
        reasoning_content=None,
    )
    # Sanity: the delta event genuinely lacks the breakdown - this is the input
    # condition that used to defeat cost calc.
    assert getattr(message_delta_usage.prompt_tokens_details, "cache_creation_token_details", None) is None

    def _usage_chunk(usage, finish_reason):
        return ModelResponseStream(
            id="chatcmpl-1hr-cache",
            created=1745513206,
            model="claude-sonnet-4-6",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    finish_reason=finish_reason,
                    index=0,
                    delta=Delta(content="" if finish_reason is None else None),
                )
            ],
            stream_options={"include_usage": True},
            usage=usage,
        )

    chunks = [
        _usage_chunk(message_start_usage, None),
        _usage_chunk(message_delta_usage, "stop"),
    ]
    usage = ChunkProcessor(chunks=chunks).calculate_usage(
        chunks=chunks, model="claude-sonnet-4-6", completion_output="hi"
    )

    breakdown = getattr(usage.prompt_tokens_details, "cache_creation_token_details", None)
    assert breakdown is not None, "1h/5m cache-creation breakdown lost during aggregation"
    assert breakdown.ephemeral_1h_input_tokens == 50
    assert breakdown.ephemeral_5m_input_tokens == 0
    assert usage.cache_creation_input_tokens == 50
    assert usage.cache_read_input_tokens == 8728


def test_streaming_keeps_cache_creation_breakdown_from_final_chunk():
    """When the final usage chunk itself carries the cache-creation breakdown,
    aggregation must keep that breakdown instead of re-attaching a stale one
    captured from an earlier chunk."""
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    config = AnthropicConfig()
    message_start_usage = config.calculate_usage(
        usage_object={
            "input_tokens": 3,
            "cache_creation_input_tokens": 7,
            "cache_read_input_tokens": 0,
            "output_tokens": 1,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 7,
                "ephemeral_1h_input_tokens": 0,
            },
        },
        reasoning_content=None,
    )
    message_delta_usage = config.calculate_usage(
        usage_object={
            "input_tokens": 3,
            "cache_creation_input_tokens": 50,
            "cache_read_input_tokens": 0,
            "output_tokens": 31,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 0,
                "ephemeral_1h_input_tokens": 50,
            },
        },
        reasoning_content=None,
    )

    def _usage_chunk(usage, finish_reason):
        return ModelResponseStream(
            id="chatcmpl-final-breakdown",
            created=1745513206,
            model="claude-sonnet-4-6",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    finish_reason=finish_reason,
                    index=0,
                    delta=Delta(content="" if finish_reason is None else None),
                )
            ],
            stream_options={"include_usage": True},
            usage=usage,
        )

    chunks = [
        _usage_chunk(message_start_usage, None),
        _usage_chunk(message_delta_usage, "stop"),
    ]
    usage = ChunkProcessor(chunks=chunks).calculate_usage(
        chunks=chunks, model="claude-sonnet-4-6", completion_output="hi"
    )

    breakdown = getattr(usage.prompt_tokens_details, "cache_creation_token_details", None)
    assert breakdown is not None
    assert breakdown.ephemeral_1h_input_tokens == 50
    assert breakdown.ephemeral_5m_input_tokens == 0
    assert usage.cache_creation_input_tokens == 50


def test_cache_read_input_tokens_retained_genericstreamingchunk():
    chunk1 = GenericStreamingChunk(
        text="Test1",
        is_finished=False,
        finish_reason="",
        usage=None,
        index=1,
    )

    chunk2 = GenericStreamingChunk(
        text="Test2",
        is_finished=True,
        finish_reason="stop",
        usage=ChatCompletionUsageBlock(
            completion_tokens=5,
            prompt_tokens=1234,
            total_tokens=1239,
            completion_tokens_details=None,
            prompt_tokens_details=PromptTokensDetails(audio_tokens=None, cached_tokens=543).model_dump(),
        ),
        index=2,
    )

    # Use dictionaries directly instead of ModelResponseStream
    chunks = [chunk1, chunk2]
    processor = ChunkProcessor(chunks=chunks)

    usage = processor.calculate_usage(
        chunks=chunks,
        model="gpt-5.5",
        completion_output="",
    )

    assert usage.prompt_tokens_details.cached_tokens == 543


def test_stream_chunk_builder_litellm_usage_chunks():
    """
    Validate ChunkProcessor.calculate_usage uses provided usage fields from streaming chunks
    and reconstructs prompt and completion tokens without making any upstream API calls.
    """
    # Prepare two mocked streaming chunks with usage split across them
    chunk1 = ModelResponseStream(
        id="chatcmpl-mocked-usage-1",
        created=1745513206,
        model="gemini/gemini-2.5-flash-lite",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="",
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=0,
            prompt_tokens=50,
            total_tokens=50,
            completion_tokens_details=None,
            prompt_tokens_details=None,
        ),
    )

    chunk2 = ModelResponseStream(
        id="chatcmpl-mocked-usage-1",
        created=1745513207,
        model="gemini/gemini-2.5-flash-lite",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content=None,
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=27,
            prompt_tokens=0,
            total_tokens=27,
            completion_tokens_details=None,
            prompt_tokens_details=None,
        ),
    )

    chunks = [chunk1, chunk2]
    processor = ChunkProcessor(chunks=chunks)

    usage = processor.calculate_usage(chunks=chunks, model="gemini/gemini-2.5-flash-lite", completion_output="")

    assert usage.prompt_tokens == 50
    assert usage.completion_tokens == 27
    assert usage.total_tokens == 77


def test_calculate_usage_honors_openai_sdk_completion_usage_chunks():
    from openai.types.completion_usage import CompletionUsage

    content_chunk = ModelResponseStream(
        id="chatcmpl-sdk-usage-1",
        created=1745513206,
        model="mantle-claude",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="ok",
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
    )
    usage_chunk = ModelResponseStream(
        id="chatcmpl-sdk-usage-1",
        created=1745513207,
        model="mantle-claude",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
    )
    usage_chunk.usage = CompletionUsage(prompt_tokens=20, completion_tokens=60, total_tokens=80, cost=0.000704)
    assert type(usage_chunk.usage) is CompletionUsage

    chunks = [content_chunk, usage_chunk]
    usage = ChunkProcessor(chunks=chunks).calculate_usage(chunks=chunks, model="mantle-claude", completion_output="")

    assert usage.prompt_tokens == 20
    assert usage.completion_tokens == 60
    assert usage.total_tokens == 80
    assert getattr(usage, "cost", None) == pytest.approx(0.000704)


def test_get_model_from_chunks_azure_model_router():
    """
    Test that _get_model_from_chunks finds the actual model from Azure Model Router chunks.

    Azure Model Router returns the request model (e.g., 'azure-model-router') in the first chunk,
    but subsequent chunks contain the actual model (e.g., 'gpt-4.1-nano-2025-04-14').
    This is important for accurate cost calculation.
    """
    # First chunk has request model, subsequent chunks have actual model
    chunks = [
        {"model": "azure-model-router", "id": "chatcmpl-123", "choices": []},
        {"model": "gpt-4.1-nano-2025-04-14", "id": "chatcmpl-123", "choices": []},
        {"model": "gpt-4.1-nano-2025-04-14", "id": "chatcmpl-123", "choices": []},
    ]

    result = ChunkProcessor._get_model_from_chunks(chunks=chunks, first_chunk_model="azure-model-router")

    # Should return the actual model, not the request model
    assert result == "gpt-4.1-nano-2025-04-14"

    # Test when all chunks have the same model (non-router case)
    chunks_same_model = [
        {"model": "gpt-4", "id": "chatcmpl-456", "choices": []},
        {"model": "gpt-4", "id": "chatcmpl-456", "choices": []},
    ]

    result_same = ChunkProcessor._get_model_from_chunks(chunks=chunks_same_model, first_chunk_model="gpt-4")

    # Should return the first chunk's model when all are the same
    assert result_same == "gpt-4"


def test_stream_chunk_builder_anthropic_web_search():
    # Prepare two mocked streaming chunks with usage split across them
    chunk1 = ModelResponseStream(
        id="chatcmpl-mocked-usage-1",
        created=1745513206,
        model="claude-sonnet-4-5-20250929",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content="",
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=0,
            prompt_tokens=50,
            total_tokens=50,
            completion_tokens_details=None,
            server_tool_use=ServerToolUse(web_search_requests=2),
            prompt_tokens_details=None,
        ),
    )

    chunk2 = ModelResponseStream(
        id="chatcmpl-mocked-usage-1",
        created=1745513207,
        model="claude-sonnet-4-5-20250929",
        object="chat.completion.chunk",
        system_fingerprint=None,
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(
                    provider_specific_fields=None,
                    content=None,
                    role=None,
                    function_call=None,
                    tool_calls=None,
                    audio=None,
                ),
                logprobs=None,
            )
        ],
        provider_specific_fields=None,
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=27,
            prompt_tokens=0,
            total_tokens=27,
            completion_tokens_details=None,
            prompt_tokens_details=None,
        ),
    )

    chunks = [chunk1, chunk2]
    processor = ChunkProcessor(chunks=chunks)

    usage = processor.calculate_usage(chunks=chunks, model="claude-sonnet-4-5-20250929", completion_output="")

    assert usage.prompt_tokens == 50
    assert usage.completion_tokens == 27
    assert usage.total_tokens == 77
    # server_tool_use must be a ServerToolUse pydantic so downstream cost-calc
    # (which uses attribute access) works. See issue #26153.
    assert isinstance(usage.server_tool_use, ServerToolUse)
    assert usage.server_tool_use.web_search_requests == 2


def test_calculate_usage_carries_google_maps_grounding_requests():
    """
    The Maps grounding counter set on a streamed usage chunk must survive the stream rebuild even
    when a later chunk carries its own prompt_tokens_details, or Maps grounding on streaming
    requests silently bills $0.
    """
    from litellm.types.utils import PromptTokensDetailsWrapper

    chunk1 = ModelResponseStream(
        id="chatcmpl-maps-usage-0",
        created=1745513207,
        model="gemini-2.5-flash",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="Here"),
                logprobs=None,
            )
        ],
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=0,
            prompt_tokens=15,
            total_tokens=15,
            prompt_tokens_details=PromptTokensDetailsWrapper(google_maps_grounding_requests=1),
        ),
    )

    chunk2 = ModelResponseStream(
        id="chatcmpl-maps-usage-0",
        created=1745513207,
        model="gemini-2.5-flash",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content=None),
                logprobs=None,
            )
        ],
        stream_options={"include_usage": True},
        usage=Usage(
            completion_tokens=27,
            prompt_tokens=0,
            total_tokens=27,
            prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=0),
        ),
    )

    chunks = [chunk1, chunk2]
    processor = ChunkProcessor(chunks=chunks)

    usage = processor.calculate_usage(chunks=chunks, model="gemini-2.5-flash", completion_output="")

    assert usage.prompt_tokens_details.google_maps_grounding_requests == 1


def test_sort_chunks_handles_dict_hidden_params_created_at():
    chunks = [
        {
            "id": "chunk_2",
            "object": "chat.completion.chunk",
            "created": 2,
            "model": "gpt-4.1-mini",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "b"}}],
            "_hidden_params": {"created_at": 2},
        },
        {
            "id": "chunk_1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4.1-mini",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "a"}}],
            "_hidden_params": {"created_at": 1},
        },
    ]

    processor = ChunkProcessor(chunks=chunks)
    assert processor.chunks[0]["id"] == "chunk_1"
    assert processor.chunks[1]["id"] == "chunk_2"


def test_stream_chunk_builder_accepts_dict_snapshot_chunks():
    chunk1 = ModelResponseStream(
        id="chatcmpl-123",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="Hello ", role="assistant"),
            )
        ],
    )
    chunk2 = ModelResponseStream(
        id="chatcmpl-123",
        created=2,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="world", role=None),
            )
        ],
    )
    chunk1._hidden_params = {"created_at": 1}
    chunk2._hidden_params = {"created_at": 2}

    chunks = []
    for chunk in [chunk2, chunk1]:
        chunk_dict = chunk.model_dump()
        chunk_dict["_hidden_params"] = chunk._hidden_params
        chunks.append(chunk_dict)

    response = stream_chunk_builder(chunks=chunks)
    assert response is not None
    assert response.choices[0].message.content == "Hello world"


def test_stream_chunk_builder_dict_snapshot_preserves_hidden_provider_fields():
    chunk = ModelResponseStream(
        id="chatcmpl-123",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="hi", role="assistant"),
            )
        ],
    )
    chunk_dict = chunk.model_dump()
    chunk_dict["_hidden_params"] = {"provider_specific_fields": {"traffic_type": "default"}}

    response = stream_chunk_builder(chunks=[chunk_dict])
    assert response is not None
    assert response._hidden_params["provider_specific_fields"]["traffic_type"] == "default"


def test_stream_chunk_builder_finds_upstream_provider_in_later_chunk_regression() -> None:
    first: Final = ModelResponseStream(
        id="chatcmpl-provider",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="hello", role="assistant"),
            )
        ],
    )
    later: Final = ModelResponseStream(
        id="chatcmpl-provider",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content=" world", role=None),
            )
        ],
    )
    first_hidden_params: Final = {"origin": "first"}
    later_hidden_params: Final = {"upstream_provider": "serving-site-a"}
    chunks: Final = [
        {**first.model_dump(), "_hidden_params": first_hidden_params},
        {**later.model_dump(), "_hidden_params": later_hidden_params},
    ]

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response._hidden_params.get("upstream_provider") == "serving-site-a"
    assert first_hidden_params.get("upstream_provider") is None
    assert later_hidden_params.get("upstream_provider") == "serving-site-a"


def test_stream_chunk_builder_preserves_source_provider_metadata_guard() -> None:
    chunk: Final = ModelResponseStream(
        id="chatcmpl-provider",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="hello", role="assistant"),
            )
        ],
    )
    hidden_params: Final = {"upstream_provider": "serving-site-a"}
    chunk_dict: Final = {**chunk.model_dump(), "_hidden_params": hidden_params}

    response: Final = stream_chunk_builder(chunks=[chunk_dict])

    assert response is not None
    assert chunk_dict["_hidden_params"]["upstream_provider"] == "serving-site-a"


def test_stream_chunk_builder_propagates_vertex_ai_metadata_from_chunks():
    """Vertex AI metadata on streaming chunks must appear on assembled response."""
    grounding_metadata = [{"webSearchQueries": ["weather in SF"]}]
    url_context_metadata = [{"urlMetadata": [{"retrievedUrl": "https://example.com"}]}]

    chunk1 = ModelResponseStream(
        id="chatcmpl-vertex-1",
        created=1,
        model="gemini-2.5-flash",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="The weather", role="assistant"),
            )
        ],
    )
    setattr(chunk1, "vertex_ai_grounding_metadata", grounding_metadata)
    chunk1._hidden_params["vertex_ai_grounding_metadata"] = grounding_metadata

    chunk2 = ModelResponseStream(
        id="chatcmpl-vertex-1",
        created=1,
        model="gemini-2.5-flash",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content=" is sunny.", role="assistant"),
            )
        ],
    )
    setattr(chunk2, "vertex_ai_url_context_metadata", url_context_metadata)
    chunk2._hidden_params["vertex_ai_url_context_metadata"] = url_context_metadata

    response = stream_chunk_builder(chunks=[chunk1, chunk2])
    assert response is not None
    assert getattr(response, "vertex_ai_grounding_metadata") == grounding_metadata
    assert getattr(response, "vertex_ai_url_context_metadata") == url_context_metadata
    assert response._hidden_params["vertex_ai_grounding_metadata"] == grounding_metadata
    assert response._hidden_params["vertex_ai_url_context_metadata"] == url_context_metadata

    dumped = response.model_dump()
    assert dumped["vertex_ai_grounding_metadata"] == grounding_metadata
    assert dumped["vertex_ai_url_context_metadata"] == url_context_metadata


def test_stream_chunk_builder_uses_assembled_model_for_provider_metadata():
    grounding_metadata = [{"webSearchQueries": ["weather in SF"]}]

    chunk1 = ModelResponseStream(
        id="chatcmpl-vertex-router",
        created=1,
        model="gpt-4o",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(content="The weather", role="assistant"),
            )
        ],
    )
    chunk2 = ModelResponseStream(
        id="chatcmpl-vertex-router",
        created=1,
        model="gemini-2.5-flash",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content=" is sunny.", role=None),
            )
        ],
    )
    setattr(chunk2, "vertex_ai_grounding_metadata", grounding_metadata)
    chunk2._hidden_params["vertex_ai_grounding_metadata"] = grounding_metadata

    response = stream_chunk_builder(chunks=[chunk1, chunk2])
    assert response is not None
    assert response.model == "gemini-2.5-flash"
    assert getattr(response, "vertex_ai_grounding_metadata") == grounding_metadata


def test_stream_chunk_builder_propagates_vertex_ai_safety_results():
    """Assembled response must expose safety data under the non-streaming field name."""
    safety_ratings = [[{"category": "HARM_CATEGORY_HATE_SPEECH", "probability": "NEGLIGIBLE"}]]

    chunk = ModelResponseStream(
        id="chatcmpl-vertex-safety",
        created=1,
        model="gemini-2.5-flash",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="hello", role="assistant"),
            )
        ],
    )
    setattr(chunk, "vertex_ai_safety_ratings", safety_ratings)
    setattr(chunk, "vertex_ai_safety_results", safety_ratings)
    chunk._hidden_params["vertex_ai_safety_ratings"] = safety_ratings
    chunk._hidden_params["vertex_ai_safety_results"] = safety_ratings

    response = stream_chunk_builder(chunks=[chunk])
    assert response is not None
    assert getattr(response, "vertex_ai_safety_results") == safety_ratings
    assert response._hidden_params["vertex_ai_safety_results"] == safety_ratings
    assert response.model_dump()["vertex_ai_safety_results"] == safety_ratings


def test_stream_chunk_builder_propagates_vertex_ai_metadata_from_dict_chunks():
    """Dict snapshot chunks (model_dump) should also propagate Vertex AI metadata."""
    chunk_dict = ModelResponseStream(
        id="chatcmpl-vertex-2",
        created=1,
        model="gemini-2.5-flash",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="hello", role="assistant"),
            )
        ],
    ).model_dump()
    chunk_dict["_hidden_params"] = {"vertex_ai_grounding_metadata": [{"webSearchQueries": ["test query"]}]}

    response = stream_chunk_builder(chunks=[chunk_dict])
    assert response is not None
    assert getattr(response, "vertex_ai_grounding_metadata") == [{"webSearchQueries": ["test query"]}]
    assert response.model_dump()["vertex_ai_grounding_metadata"] == [{"webSearchQueries": ["test query"]}]


def test_cost_field_in_usage_chunks():
    chunk1_usage = Usage(completion_tokens=1, prompt_tokens=10, total_tokens=11)
    chunk1 = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513206,
        model="openrouter/claude",
        choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="Hi"))],
        usage=chunk1_usage,
    )

    chunk2_usage = Usage(completion_tokens=5, prompt_tokens=10, total_tokens=15, cost=0.00025)
    chunk2 = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513207,
        model="openrouter/claude",
        choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=""))],
        usage=chunk2_usage,
    )

    processor = ChunkProcessor(chunks=[chunk1, chunk2])
    usage = processor.calculate_usage(chunks=[chunk1, chunk2], model="openrouter/claude", completion_output="Hi")

    assert hasattr(usage, "cost")
    assert usage.cost == 0.00025
    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 5


def test_the_rebuilt_response_keeps_the_upstream_cost_a_stamped_usage_chunk_saved(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "cost_margin_config", {"global": 0.5})
    text_chunk = ModelResponseStream(
        id="chatcmpl-1",
        model="gpt-4.1",
        choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content="Hi"))],
    )
    usage_chunk = ModelResponseStream(
        id="chatcmpl-1",
        model="gpt-4.1",
        choices=[],
        usage=Usage(completion_tokens=5, prompt_tokens=10, total_tokens=15, cost=0.0015),
    )
    usage_chunk._hidden_params = {"response_cost": 0.0015, "upstream_usage_cost": 0.001}

    rebuilt = stream_chunk_builder([text_chunk, usage_chunk], messages=[{"role": "user", "content": "hi"}])

    assert rebuilt is not None
    assert rebuilt._hidden_params["upstream_usage_cost"] == 0.001
    assert litellm.completion_cost(rebuilt, custom_llm_provider="openai") == pytest.approx(0.0015), (
        "the upstream's 0.001 gets the 50% margin once, litellm's 0.0015 bill is not margined again"
    )


def _perplexity_usage_chunk(cost: Mapping[str, float], finish_reason: str | None) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-pplx",
        created=1745513206,
        model="sonar",
        choices=[StreamingChoices(finish_reason=finish_reason, index=0, delta=Delta(content="ok"))],
        usage={"prompt_tokens": 26, "completion_tokens": 1, "total_tokens": 27, "cost": dict(cost)},
    )


@pytest.mark.parametrize("poisoned_field", ["request_cost", "total_cost"])
def test_a_non_finite_final_stream_cost_does_not_fall_back_to_an_earlier_chunk_cost(poisoned_field: str):
    final_cost: Final = {"input_tokens_cost": 0.0012, "output_tokens_cost": 1e-05, "request_cost": 0.0025}
    chunks: Final = [
        _perplexity_usage_chunk({"input_tokens_cost": 0, "output_tokens_cost": 0, "total_cost": 0}, None),
        _perplexity_usage_chunk({**final_cost, "total_cost": 0.00371, poisoned_field: float("nan")}, "stop"),
    ]

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert getattr(response.usage, "cost", None) is None
    assert response.usage.total_tokens == 27


@pytest.mark.parametrize("provider_key", ["dropped_non_finite_cost", "_dropped_non_finite_cost"])
def test_a_provider_usage_key_named_like_the_dropped_cost_flag_keeps_the_stream_cost(provider_key: str):
    chunk: Final = ModelResponseStream(
        id="chatcmpl-flag-key",
        created=1745513206,
        model="sonar",
        choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content="ok"))],
        usage={"prompt_tokens": 26, "completion_tokens": 1, "total_tokens": 27, "cost": 0.00371, provider_key: True},
    )

    response: Final = stream_chunk_builder(chunks=[chunk])

    assert response is not None
    assert getattr(response.usage, "cost", None) == 0.00371


def test_stream_chunk_builder_tolerates_trailing_chunk_without_choices():
    """Regression for https://github.com/BerriAI/litellm/issues/32051

    The Responses-API bridge yields ModelResponseStream chunks with choices
    followed by a trailing event object that has no ``choices`` key. Building
    those chunks used to raise ``KeyError('choices')`` (surfaced as a 500
    APIError); it must now skip the choices-less chunk and assemble content.
    """
    from litellm.types.llms.base import BaseLiteLLMOpenAIResponseObject

    content_chunks = [
        ModelResponseStream(
            model="gpt-4o",
            choices=[StreamingChoices(index=0, delta=Delta(content=part))],
        )
        for part in ("Hello", " world")
    ]
    trailing_chunk = BaseLiteLLMOpenAIResponseObject()
    assert "choices" not in trailing_chunk

    response = stream_chunk_builder(chunks=content_chunks + [trailing_chunk])

    assert response is not None
    assert response.choices[0].message.content == "Hello world"


def test_anthropic_speed_and_geo_survive_stream_assembly():
    """Anthropic prices fast mode and non-global regions with a multiplier read off
    ``usage.speed`` / ``usage.inference_geo``. Dropping them while reassembling a stream
    bills streamed fast-mode calls at the standard rate."""
    from litellm.cost.chat.providers.anthropic import cost_per_token

    def _usage(**extra):
        usage = Usage(completion_tokens=100, prompt_tokens=1000, total_tokens=1100)
        for key, value in extra.items():
            setattr(usage, key, value)
        return usage

    def _chunk(usage):
        return ModelResponseStream(
            id="chatcmpl-1",
            created=1745513206,
            model="claude-opus-5-5",
            choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content="Hi"))],
            usage=usage,
        )

    fast_chunk = _chunk(_usage(speed="fast", inference_geo="global"))
    fast_usage = ChunkProcessor(chunks=[fast_chunk]).calculate_usage(
        chunks=[fast_chunk], model="claude-opus-5-5", completion_output="Hi"
    )
    standard_chunk = _chunk(_usage(inference_geo="global"))
    standard_usage = ChunkProcessor(chunks=[standard_chunk]).calculate_usage(
        chunks=[standard_chunk], model="claude-opus-5-5", completion_output="Hi"
    )

    assert fast_usage.speed == "fast"
    assert fast_usage.inference_geo == "global"
    assert getattr(standard_usage, "speed", None) is None

    fast_cost = sum(cost_per_token(model="claude-opus-5-5", usage=fast_usage))
    standard_cost = sum(cost_per_token(model="claude-opus-5-5", usage=standard_usage))
    assert fast_cost == pytest.approx(standard_cost * 2.0)


def test_pricing_fields_take_last_reported_value_across_stream_chunks():
    def _chunk(usage: Usage | None) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-1",
            created=1745513206,
            model="claude-opus-4-8",
            choices=[StreamingChoices(index=0, delta=Delta(content="Hi"))],
            usage=usage,
        )

    first_usage: Final = Usage(prompt_tokens=10, completion_tokens=1, total_tokens=11)
    first_usage.speed = "fast"
    first_usage.inference_geo = "us"
    last_usage: Final = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    last_usage.inference_geo = "eu"
    chunks: Final = [_chunk(first_usage), _chunk(None), _chunk(last_usage), _chunk(None)]

    usage: Final = ChunkProcessor(chunks=chunks).calculate_usage(
        chunks=chunks, model="claude-opus-4-8", completion_output="HiHiHiHi"
    )

    assert usage.speed == "fast"
    assert usage.inference_geo == "eu"
    assert usage.completion_tokens == 5


def test_served_service_tier_survives_stream_assembly():
    def _chunk(usage: Usage | None) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-1",
            created=1745513206,
            model="claude-haiku-4-5",
            choices=[StreamingChoices(index=0, delta=Delta(content="Hi"))],
            usage=usage,
        )

    served_usage: Final = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, service_tier="standard")
    served_chunks: Final = [_chunk(served_usage), _chunk(None)]
    untiered_chunks: Final = [_chunk(Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15))]

    served: Final = ChunkProcessor(chunks=served_chunks).calculate_usage(
        chunks=served_chunks, model="claude-haiku-4-5", completion_output="HiHi"
    )
    untiered: Final = ChunkProcessor(chunks=untiered_chunks).calculate_usage(
        chunks=untiered_chunks, model="claude-haiku-4-5", completion_output="Hi"
    )

    assert served.service_tier == "standard"
    assert getattr(untiered, "service_tier", None) is None


def test_prompt_tokens_details_survive_later_usage_chunk_without_details():
    """Regression for #34801: a trailing usage chunk that omits
    `prompt_tokens_details` must not wipe the OpenAI cache-read/cache-write split,
    otherwise those tokens get re-priced at the uncached input rate."""
    from litellm.types.utils import PromptTokensDetailsWrapper

    chunk_with_details = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513206,
        model="openai/gpt-5.6-sol",
        choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="Hi"))],
        usage=Usage(
            prompt_tokens=6017,
            completion_tokens=4,
            total_tokens=6021,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=6004, cache_write_tokens=10),
        ),
    )
    chunk_without_details = ModelResponseStream(
        id="chatcmpl-1",
        created=1745513207,
        model="openai/gpt-5.6-sol",
        choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=""))],
        usage=Usage(prompt_tokens=6017, completion_tokens=4, total_tokens=6021),
    )

    chunks = [chunk_with_details, chunk_without_details]
    usage = ChunkProcessor(chunks=chunks).calculate_usage(
        chunks=chunks, model="openai/gpt-5.6-sol", completion_output="Hi"
    )

    assert usage.prompt_tokens == 6017
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 6004
    assert usage.prompt_tokens_details.cache_write_tokens == 10


def test_get_combined_tool_content_custom_tool_call():
    from litellm.litellm_core_utils.streaming_chunk_builder_utils import ChunkProcessor
    from litellm.types.utils import ChatCompletionMessageCustomToolCall

    processor = ChunkProcessor.__new__(ChunkProcessor)
    tool_call_chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_TBs",
                                "type": "custom",
                                "custom": {"name": "ApplyPatch", "input": ""},
                            }
                        ]
                    }
                }
            ]
        },
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "custom": {"input": "*** Begin Patch\n"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "custom": {"input": "*** End Patch\n"}}]}}]},
    ]
    combined = processor.get_combined_tool_content(tool_call_chunks)
    assert len(combined) == 1
    assert isinstance(combined[0], ChatCompletionMessageCustomToolCall)
    assert combined[0].model_dump() == {
        "id": "call_TBs",
        "type": "custom",
        "custom": {"name": "ApplyPatch", "input": "*** Begin Patch\n*** End Patch\n"},
    }


def test_get_combined_tool_content_custom_tool_call_without_type_field():
    """Delta coercion classifies a tool-call chunk as custom from its ``custom`` payload
    alone (``type`` may never arrive on any chunk). The assembler must use the same
    evidence; requiring ``type == "custom"`` dropped the whole tool call from the
    combined message (it matched neither the custom nor the function branch)."""
    from litellm.litellm_core_utils.streaming_chunk_builder_utils import ChunkProcessor
    from litellm.types.utils import ChatCompletionMessageCustomToolCall

    processor = ChunkProcessor.__new__(ChunkProcessor)
    tool_call_chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_TBs",
                                "custom": {"name": "ApplyPatch", "input": "*** Begin"},
                            }
                        ]
                    }
                }
            ]
        },
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "custom": {"input": " Patch"}}]}}]},
    ]
    combined = processor.get_combined_tool_content(tool_call_chunks)
    assert len(combined) == 1
    assert isinstance(combined[0], ChatCompletionMessageCustomToolCall)
    assert combined[0].model_dump() == {
        "id": "call_TBs",
        "type": "custom",
        "custom": {"name": "ApplyPatch", "input": "*** Begin Patch"},
    }


def _tool_call_delta_chunk(tool_call: dict[str, object] | ChatCompletionDeltaToolCall) -> dict[str, object]:
    return {"choices": [{"delta": {"tool_calls": [tool_call]}}]}


def _choice_tool_call_delta_chunk(choice_index: int, tool_call: dict[str, object]) -> dict[str, object]:
    return {"choices": [{"index": choice_index, "delta": {"tool_calls": [tool_call]}}]}


def test_get_combined_tool_content_keeps_each_choices_arguments_apart_when_choices_share_a_tool_index():
    processor = ChunkProcessor.__new__(ChunkProcessor)
    chunks = [
        _choice_tool_call_delta_chunk(0, {"index": 0, "id": "call_a", "type": "function", "function": {"name": "f"}}),
        _choice_tool_call_delta_chunk(1, {"index": 0, "id": "call_b", "type": "function", "function": {"name": "f"}}),
        _choice_tool_call_delta_chunk(0, {"index": 0, "function": {"arguments": '{"fruit": "pers'}}),
        _choice_tool_call_delta_chunk(1, {"index": 0, "function": {"arguments": '{"fruit": "dur'}}),
        _choice_tool_call_delta_chunk(0, {"index": 0, "function": {"arguments": 'immon"}'}}),
        _choice_tool_call_delta_chunk(1, {"index": 0, "function": {"arguments": 'ian"}'}}),
    ]

    combined = processor.get_combined_tool_content(chunks)

    assert [(tool_call.id, tool_call.function.arguments) for tool_call in combined] == [
        ("call_a", '{"fruit": "persimmon"}'),
        ("call_b", '{"fruit": "durian"}'),
    ]


def test_stream_chunk_builder_keeps_each_choices_tool_call_arguments_apart():
    def chunk(choice_index: int, tool_call: ChatCompletionDeltaToolCall) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-123",
            object="chat.completion.chunk",
            created=1234567890,
            model="gpt-4.1-mini",
            choices=[StreamingChoices(index=choice_index, delta=Delta(tool_calls=[tool_call]), finish_reason=None)],
        )

    def fragment(arguments: str, name: str | None = None, call_id: str | None = None) -> ChatCompletionDeltaToolCall:
        return ChatCompletionDeltaToolCall(
            id=call_id, index=0, type="function", function=Function(name=name, arguments=arguments)
        )

    response = stream_chunk_builder(
        chunks=[
            chunk(0, fragment("", name="lookup_fruit", call_id="call_a")),
            chunk(1, fragment("", name="lookup_fruit", call_id="call_b")),
            chunk(0, fragment('{"fruit": "pers')),
            chunk(1, fragment('{"fruit": "dur')),
            chunk(0, fragment('immon"}')),
            chunk(1, fragment('ian"}')),
        ]
    )

    assert [
        (choice.index, [(tool_call.id, tool_call.function.arguments) for tool_call in choice.message.tool_calls])
        for choice in response.choices
    ] == [
        (0, [("call_a", '{"fruit": "persimmon"}')]),
        (1, [("call_b", '{"fruit": "durian"}')]),
    ]


def test_stream_chunk_builder_rebuilds_each_choice_of_a_multi_choice_text_stream_on_its_own():
    def chunk(choice_index: int, content: str, finish_reason: str | None = None) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-123",
            object="chat.completion.chunk",
            created=1234567890,
            model="gpt-4.1-mini",
            choices=[StreamingChoices(index=choice_index, delta=Delta(content=content), finish_reason=finish_reason)],
        )

    response = stream_chunk_builder(
        chunks=[
            chunk(0, "The persim"),
            chunk(1, "The"),
            chunk(1, " persimmon is"),
            chunk(0, "mon is ripe.", finish_reason="stop"),
            chunk(1, " ripe and", finish_reason="length"),
        ]
    )

    assert [(choice.index, choice.message.content, choice.finish_reason) for choice in response.choices] == [
        (0, "The persimmon is ripe.", "stop"),
        (1, "The persimmon is ripe and", "length"),
    ]


def test_stream_chunk_builder_gives_a_choice_without_a_finish_chunk_the_finish_reason_its_content_implies():
    def chunk(choice_index: int, delta: Delta, finish_reason: str | None = None) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-123",
            object="chat.completion.chunk",
            created=1234567890,
            model="gpt-4.1-mini",
            choices=[StreamingChoices(index=choice_index, delta=delta, finish_reason=finish_reason)],
        )

    def tool_call(call_id: str) -> list[ChatCompletionDeltaToolCall]:
        return [
            ChatCompletionDeltaToolCall(
                id=call_id, index=0, type="function", function=Function(name="lookup_fruit", arguments="{}")
            )
        ]

    response = stream_chunk_builder(
        chunks=[
            chunk(0, Delta(tool_calls=tool_call("call_a"))),
            chunk(1, Delta(tool_calls=tool_call("call_b"))),
            chunk(2, Delta(content="Kiwis are fuzzy.")),
            chunk(0, Delta(), finish_reason="tool_calls"),
        ]
    )

    assert [(choice.index, choice.finish_reason) for choice in response.choices] == [
        (0, "tool_calls"),
        (1, "tool_calls"),
        (2, "stop"),
    ]


def test_stream_chunk_builder_keeps_each_choices_function_call_annotations_and_images_on_that_choice():
    def chunk(choice_index: int, delta: Delta) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-123",
            object="chat.completion.chunk",
            created=1234567890,
            model="gpt-4.1-mini",
            choices=[StreamingChoices(index=choice_index, delta=delta, finish_reason=None)],
        )

    citation: Final = {
        "type": "url_citation",
        "url_citation": {"start_index": 0, "end_index": 5, "url": "https://example.com/kiwi", "title": "Kiwi"},
    }
    image: Final = {"type": "image_url", "index": 0, "image_url": {"url": "data:image/png;base64,a2l3aQ=="}}

    response = stream_chunk_builder(
        chunks=[
            chunk(0, Delta(function_call={"name": "lookup_fruit", "arguments": '{"fruit": '})),
            chunk(1, Delta(content="Kiwis are")),
            chunk(0, Delta(function_call={"arguments": '"kiwi"}'})),
            chunk(1, Delta(content=" fuzzy.", annotations=[citation])),
            chunk(1, Delta(images=[image])),
        ]
    )

    function_choice, cited_choice = response.choices
    assert (
        function_choice.index,
        function_choice.message.content,
        function_choice.message.function_call.name,
        function_choice.message.function_call.arguments,
        getattr(function_choice.message, "annotations", None),
        getattr(function_choice.message, "images", None),
    ) == (0, None, "lookup_fruit", '{"fruit": "kiwi"}', None, None)
    assert (
        cited_choice.index,
        cited_choice.message.content,
        cited_choice.message.function_call,
        cited_choice.message.annotations,
        cited_choice.message.images,
    ) == (1, "Kiwis are fuzzy.", None, [citation], [image])


def test_get_combined_tool_content_joins_many_dict_shaped_argument_fragments_in_order():
    processor = ChunkProcessor.__new__(ChunkProcessor)
    first_fragments = [f"a{i};" for i in range(300)]
    second_fragments = [f"b{i};" for i in range(300)]
    header_chunks = [
        _tool_call_delta_chunk({"index": 0, "id": "call_a", "type": "function", "function": {"name": "tool_a"}}),
        _tool_call_delta_chunk({"index": 1, "id": "call_b", "type": "function", "function": {"name": "tool_b"}}),
        _tool_call_delta_chunk({"index": 2, "id": "call_c", "type": "function", "function": {"name": "tool_c"}}),
    ]
    fragment_chunks = [
        _tool_call_delta_chunk({"index": index, "function": {"arguments": fragment}})
        for first, second in zip(first_fragments, second_fragments)
        for index, fragment in ((0, first), (1, second))
    ]

    combined = processor.get_combined_tool_content(header_chunks + fragment_chunks)

    assert [tool_call.id for tool_call in combined] == ["call_a", "call_b", "call_c"]
    assert combined[0].function.name == "tool_a"
    assert combined[0].function.arguments == "".join(first_fragments)
    assert combined[1].function.name == "tool_b"
    assert combined[1].function.arguments == "".join(second_fragments)
    assert combined[2].function.arguments == "{}"


def test_get_combined_tool_content_joins_fragments_across_many_parallel_tool_calls():
    processor = ChunkProcessor.__new__(ChunkProcessor)
    indexes = range(40)
    header_chunks = [
        _tool_call_delta_chunk(
            {"index": index, "id": f"call_{index}", "type": "function", "function": {"name": f"tool_{index}"}}
        )
        for index in indexes
    ]
    fragment_chunks = [
        _tool_call_delta_chunk({"index": index, "function": {"arguments": f"{index}.{position};"}})
        for position in range(5)
        for index in indexes
    ]

    combined = processor.get_combined_tool_content(header_chunks + fragment_chunks)

    assert [tool_call.id for tool_call in combined] == [f"call_{index}" for index in indexes]
    for index, tool_call in zip(indexes, combined):
        assert tool_call.function.arguments == "".join(f"{index}.{position};" for position in range(5))


def test_get_combined_tool_content_joins_many_object_shaped_argument_fragments_in_order():
    processor = ChunkProcessor.__new__(ChunkProcessor)
    first_fragments = [f"x{i}|" for i in range(300)]
    second_fragments = [f"y{i}|" for i in range(300)]
    header_chunks = [
        _tool_call_delta_chunk(
            ChatCompletionDeltaToolCall(
                id="call_x", type="function", index=0, function=Function(name="tool_x", arguments="")
            )
        ),
        _tool_call_delta_chunk(
            ChatCompletionDeltaToolCall(
                id="call_y", type="function", index=1, function=Function(name="tool_y", arguments="")
            )
        ),
    ]
    fragment_chunks = [
        _tool_call_delta_chunk(ChatCompletionDeltaToolCall(index=index, function=Function(arguments=fragment)))
        for first, second in zip(first_fragments, second_fragments)
        for index, fragment in ((0, first), (1, second))
    ]

    combined = processor.get_combined_tool_content(header_chunks + fragment_chunks)

    assert [tool_call.id for tool_call in combined] == ["call_x", "call_y"]
    assert combined[0].function.name == "tool_x"
    assert combined[0].function.arguments == "".join(first_fragments)
    assert combined[1].function.name == "tool_y"
    assert combined[1].function.arguments == "".join(second_fragments)


def test_get_combined_tool_content_joins_many_custom_tool_input_fragments_in_order():
    from types import SimpleNamespace

    from litellm.types.utils import ChatCompletionMessageCustomToolCall

    processor = ChunkProcessor.__new__(ChunkProcessor)
    dict_fragments = [f"d{i}," for i in range(200)]
    object_fragments = [f"o{i}," for i in range(200)]
    header_chunks = [
        _tool_call_delta_chunk({"index": 0, "id": "call_d", "type": "custom", "custom": {"name": "apply_patch"}}),
        _tool_call_delta_chunk(
            SimpleNamespace(index=1, id="call_o", type="custom", custom=SimpleNamespace(name="run_script", input=""))
        ),
    ]
    fragment_chunks = [
        _tool_call_delta_chunk(tool_call)
        for dict_fragment, object_fragment in zip(dict_fragments, object_fragments)
        for tool_call in (
            {"index": 0, "custom": {"input": dict_fragment}},
            SimpleNamespace(index=1, custom=SimpleNamespace(input=object_fragment)),
        )
    ]

    combined = processor.get_combined_tool_content(header_chunks + fragment_chunks)

    assert [tool_call.id for tool_call in combined] == ["call_d", "call_o"]
    assert isinstance(combined[0], ChatCompletionMessageCustomToolCall)
    assert combined[0].custom.name == "apply_patch"
    assert combined[0].custom.input == "".join(dict_fragments)
    assert isinstance(combined[1], ChatCompletionMessageCustomToolCall)
    assert combined[1].custom.name == "run_script"
    assert combined[1].custom.input == "".join(object_fragments)


@pytest.mark.parametrize(
    ("name_deltas", "expected_name"),
    [
        pytest.param(("get_", "weather"), "get_weather", id="name split across deltas"),
        pytest.param(("get_", "wea", "ther"), "get_weather", id="name split across three deltas"),
        pytest.param(("get_weather", "get_weather", "get_weather"), "get_weather", id="whole name repeated per delta"),
        pytest.param(("go", "go", "_tool"), "gogo_tool", id="name whose first two pieces are equal"),
    ],
)
def test_get_combined_tool_content_joins_a_tool_name_split_across_deltas_and_keeps_a_repeated_name_once(
    name_deltas: tuple[str, ...], expected_name: str
) -> None:
    from itertools import chain
    from types import SimpleNamespace

    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    ids: Final = ("call_dict", "call_dict_fn", "call_object", "call_custom", "call_custom_object")

    def tool_calls_for(name: str, *, first: bool) -> list[dict[str, object] | ChatCompletionDeltaToolCall | object]:
        header: Final = [{"id": call_id} if first else {} for call_id in ids]
        return [
            {"index": 0, **header[0], "function": {"name": name, "arguments": ""}},
            {"index": 1, **header[1], "function": Function(name=name, arguments="")},
            ChatCompletionDeltaToolCall(index=2, **header[2], function=Function(name=name, arguments="")),
            {"index": 3, **header[3], "custom": {"name": name, "input": ""}},
            SimpleNamespace(index=4, **header[4], custom=SimpleNamespace(name=name, input="")),
        ]

    tool_calls: Final = chain.from_iterable(
        tool_calls_for(name, first=position == 0) for position, name in enumerate(name_deltas)
    )
    chunks: Final = [_tool_call_delta_chunk(tool_call) for tool_call in tool_calls]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [tool_call.id for tool_call in combined] == list(ids)
    assert [tool_call.function.name for tool_call in combined[:3]] == [expected_name] * 3
    assert [tool_call.custom.name for tool_call in combined[3:]] == [expected_name] * 2


@pytest.mark.parametrize("position", [0, 1])
def test_get_combined_tool_content_joins_the_id_and_name_of_a_second_same_kind_delta_on_one_index(
    position: int,
) -> None:
    """A relay splitting an id across deltas and an upstream reusing an index for another complete call send the
    same delta shapes, so a differing id on a same-kind delta with name pieces continues the call in flight."""
    from types import SimpleNamespace

    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    names: Final = ("get_weather", "get_local_time")

    def tool_calls_for(call_position: int, name: str) -> list[dict[str, object] | ChatCompletionDeltaToolCall | object]:
        return [
            {"index": 0, "id": f"call_dict_{call_position}", "function": {"name": name, "arguments": ""}},
            ChatCompletionDeltaToolCall(index=1, id=f"call_object_{call_position}", function=Function(name=name)),
            {"index": 2, "id": f"call_custom_{call_position}", "custom": {"name": name, "input": ""}},
            SimpleNamespace(index=3, id=f"call_custom_object_{call_position}", custom=SimpleNamespace(name=name, input="")),
        ]

    chunks: Final = [
        _tool_call_delta_chunk(tool_call)
        for tool_call in (
            *tool_calls_for(0, names[0]),
            *(() if position == 0 else tool_calls_for(1, names[1])),
        )
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [tool_call.id for tool_call in combined] == [
        "call_dict_0" if position == 0 else "call_dict_0call_dict_1",
        "call_object_0" if position == 0 else "call_object_0call_object_1",
        "call_custom_0" if position == 0 else "call_custom_0call_custom_1",
        "call_custom_object_0" if position == 0 else "call_custom_object_0call_custom_object_1",
    ]
    expected_name: Final = "get_weather" if position == 0 else "get_weatherget_local_time"
    assert [tool_call.function.name for tool_call in combined[:2]] == [expected_name] * 2
    assert [tool_call.custom.name for tool_call in combined[2:]] == [expected_name] * 2


def test_get_combined_tool_content_joins_a_same_kind_index_reuse_and_keeps_its_caller() -> None:
    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    chunks: Final = [
        _tool_call_delta_chunk(tool_call)
        for tool_call in (
            {
                "index": 0,
                "id": "toolu_01Paris",
                "function": {"name": "get_weather", "arguments": ""},
                "caller": {"type": "code_execution_20250825", "tool_id": "srvtoolu_01Code"},
            },
            {"index": 0, "id": "toolu_02Rome", "function": {"name": "get_local_time", "arguments": "{}"}},
        )
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [(tool_call.id, getattr(tool_call, "caller", None)) for tool_call in combined] == [
        ("toolu_01Paristoolu_02Rome", {"type": "code_execution_20250825", "tool_id": "srvtoolu_01Code"})
    ]


def test_get_combined_tool_content_keeps_the_name_when_a_later_delta_changes_the_id_without_a_name() -> None:
    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    chunks: Final = [
        _tool_call_delta_chunk(tool_call)
        for tool_call in (
            {"index": 0, "id": "call_placeholder", "function": {"name": "get_weather", "arguments": ""}},
            {"index": 0, "id": "call_final", "function": {"arguments": "{}"}},
            ChatCompletionDeltaToolCall(index=1, id="call_placeholder", function=Function(name="get_weather")),
            ChatCompletionDeltaToolCall(index=1, id="call_final", function=Function(arguments="{}")),
        )
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [(tool_call.id, tool_call.function.name) for tool_call in combined] == [("call_final", "get_weather")] * 2


@pytest.mark.parametrize("id_pieces", [("call_", "9f2c"), ("call_", "9f", "2c")])
def test_get_combined_tool_content_joins_id_pieces_that_arrive_without_a_name_before_the_arguments(
    id_pieces: tuple[str, ...],
) -> None:
    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    first_id, *later_ids = id_pieces
    chunks: Final = [
        _tool_call_delta_chunk(tool_call)
        for tool_call in (
            {"index": 0, "id": first_id, "function": {"name": "get_weather", "arguments": ""}},
            *({"index": 0, "id": piece, "function": {"arguments": ""}} for piece in later_ids),
            {"index": 0, "function": {"arguments": '{"city": "Paris"}'}},
            ChatCompletionDeltaToolCall(index=1, id=first_id, function=Function(name="get_weather")),
            *(ChatCompletionDeltaToolCall(index=1, id=piece, function=Function()) for piece in later_ids),
            ChatCompletionDeltaToolCall(index=1, function=Function(arguments='{"city": "Paris"}')),
        )
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [(tool_call.id, tool_call.function.name, tool_call.function.arguments) for tool_call in combined] == [
        ("call_9f2c", "get_weather", '{"city": "Paris"}')
    ] * 2


@pytest.mark.parametrize("later_name", [None, "get_weather"])
def test_get_combined_tool_content_keeps_the_latest_id_when_it_changes_after_the_arguments_started(
    later_name: str | None,
) -> None:
    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    chunks: Final = [
        _tool_call_delta_chunk(tool_call)
        for tool_call in (
            {"index": 0, "id": "call_aaa", "function": {"name": "get_weather", "arguments": '{"city"'}},
            {"index": 0, "id": "call_bbb", "function": {"name": later_name, "arguments": ': "Paris"}'}},
            {"index": 1, "id": "call_ccc", "custom": {"name": "run_script", "input": "print("}},
            {"index": 1, "id": "call_ddd", "custom": {"name": later_name and "run_script", "input": "1)"}},
        )
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [(tool_call.id, tool_call.function.name, tool_call.function.arguments) for tool_call in combined[:1]] == [
        ("call_bbb", "get_weather", '{"city": "Paris"}')
    ]
    assert [(tool_call.id, tool_call.custom.name, tool_call.custom.input) for tool_call in combined[1:]] == [
        ("call_ddd", "run_script", "print(1)")
    ]


def test_get_combined_tool_content_keeps_an_id_that_arrives_alone_after_the_arguments_started() -> None:
    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    chunks: Final = [
        _tool_call_delta_chunk(tool_call)
        for tool_call in (
            {"index": 0, "id": "call_minted_1", "function": {"name": "get_weather", "arguments": '{"city": "'}},
            {"index": 0, "id": "call_minted_2", "function": {"arguments": 'Paris"}'}},
            {"index": 0, "id": "chatcmpl-tool-final", "function": {"arguments": ""}},
        )
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [(tool_call.id, tool_call.function.name, tool_call.function.arguments) for tool_call in combined] == [
        ("chatcmpl-tool-final", "get_weather", '{"city": "Paris"}')
    ]


def test_get_combined_tool_content_joins_the_id_pieces_of_a_new_call_that_reuses_an_index_after_arguments() -> None:
    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    chunks: Final = [
        _tool_call_delta_chunk(tool_call)
        for tool_call in (
            {"index": 0, "id": "call_paris", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
            {"index": 0, "id": "call_", "function": {"name": "get_local_time", "arguments": ""}},
            {"index": 0, "id": "rome", "function": {"arguments": ""}},
            {"index": 0, "function": {"arguments": '{"city": "Rome"}'}},
        )
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [(tool_call.id, tool_call.function.name) for tool_call in combined] == [("call_rome", "get_local_time")]


def test_get_combined_tool_content_joins_an_id_whose_name_arrives_with_its_second_piece() -> None:
    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    chunks: Final = [
        _tool_call_delta_chunk(tool_call)
        for tool_call in (
            {"index": 0, "id": "call_", "function": {"arguments": ""}},
            {"index": 0, "id": "9f2c", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
        )
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [(tool_call.id, tool_call.function.name, tool_call.function.arguments) for tool_call in combined] == [
        ("call_9f2c", "get_weather", '{"city": "Paris"}')
    ]


def test_get_combined_tool_content_keeps_the_last_call_when_an_upstream_reuses_an_index_after_its_arguments() -> None:
    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    chunks: Final = [
        _tool_call_delta_chunk(tool_call)
        for tool_call in (
            {"index": 0, "id": "call_paris", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
            {"index": 0, "id": "call_rome", "function": {"name": "get_local_time", "arguments": '{"city": "Rome"}'}},
            {"index": 1, "id": "call_script", "custom": {"name": "run_script", "input": "print(1)"}},
            {"index": 1, "id": "call_query", "custom": {"name": "run_query", "input": "select 1"}},
        )
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [(tool_call.id, tool_call.function.name) for tool_call in combined[:1]] == [("call_rome", "get_local_time")]
    assert [(tool_call.id, tool_call.custom.name) for tool_call in combined[1:]] == [("call_query", "run_query")]


def test_get_combined_tool_content_keeps_a_call_whose_upstream_sends_a_numeric_id() -> None:
    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    chunks: Final = [
        _tool_call_delta_chunk({"index": 0, "id": 123, "function": {"name": "get_weather", "arguments": "{}"}}),
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [tool_call.function.name for tool_call in combined] == ["get_weather"]


def test_get_combined_tool_content_returns_the_later_kind_of_call_when_an_upstream_reuses_an_index() -> None:
    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    chunks: Final = [
        _tool_call_delta_chunk(tool_call)
        for tool_call in (
            {
                "index": 0,
                "id": "call_custom",
                "type": "custom",
                "custom": {"name": "run_script", "input": ""},
                "caller": {"type": "code_execution_20250825", "tool_id": "srvtoolu_01Code"},
            },
            {"index": 0, "id": "call_function", "function": {"name": "get_weather", "arguments": "{}"}},
            {"index": 1, "id": "call_function", "function": {"name": "get_weather", "arguments": "{}"}},
            {"index": 1, "id": "call_custom", "custom": {"name": "run_script", "input": ""}},
        )
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [(tool_call.id, tool_call.type) for tool_call in combined] == [
        ("call_function", "function"),
        ("call_custom", "custom"),
    ]
    assert getattr(combined[0], "caller", None) is None
    assert isinstance(combined[0], ChatCompletionMessageToolCall)
    assert combined[0].function.name == "get_weather"


def test_stream_chunk_builder_joins_a_tool_id_and_name_split_across_deltas() -> None:
    chunks: Final = (
        _legacy_stream_chunk(
            "openai/gpt-4o",
            tool_calls=(
                ChatCompletionDeltaToolCall(
                    id="call_", index=0, type="function", function=Function(name="get_", arguments="")
                ),
            ),
        ),
        _legacy_stream_chunk(
            "openai/gpt-4o",
            tool_calls=(
                ChatCompletionDeltaToolCall(
                    id="9f2c", index=0, type="function", function=Function(name="weather", arguments='{"city": "SF"}')
                ),
            ),
            finish_reason="tool_calls",
        ),
    )

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert [tool_call.to_dict() for tool_call in response.choices[0].message.tool_calls] == [
        {"function": {"arguments": '{"city": "SF"}', "name": "get_weather"}, "id": "call_9f2c", "type": "function"}
    ]


def test_get_combined_tool_content_keeps_a_repeated_id_once() -> None:
    processor: Final = ChunkProcessor.__new__(ChunkProcessor)
    chunks: Final = [
        _tool_call_delta_chunk(tool_call)
        for tool_call in (
            {"index": 0, "id": "call_9f2c", "function": {"name": "get_weather", "arguments": ""}},
            {"index": 0, "id": "call_9f2c", "function": {"arguments": '{"city"'}},
            {"index": 0, "id": "call_9f2c", "function": {"arguments": ': "Paris"}'}},
        )
    ]

    combined: Final = processor.get_combined_tool_content(chunks)

    assert [(tool_call.id, tool_call.function.name, tool_call.function.arguments) for tool_call in combined] == [
        ("call_9f2c", "get_weather", '{"city": "Paris"}')
    ]


def test_stream_chunk_builder_joins_a_tool_name_split_across_deltas() -> None:
    chunks: Final = (
        _legacy_stream_chunk(
            "openai/gpt-4o",
            tool_calls=(
                ChatCompletionDeltaToolCall(
                    id="call_s", index=0, type="function", function=Function(name="get_", arguments='{"city":')
                ),
            ),
        ),
        _legacy_stream_chunk(
            "openai/gpt-4o",
            tool_calls=(ChatCompletionDeltaToolCall(index=0, function=Function(name="weather", arguments=' "SF"}')),),
            finish_reason="tool_calls",
        ),
    )

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert [tool_call.to_dict() for tool_call in response.choices[0].message.tool_calls] == [
        {"function": {"arguments": '{"city": "SF"}', "name": "get_weather"}, "id": "call_s", "type": "function"}
    ]


def _reasoning_stream_chunk() -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-reasoning",
        model="claude-opus-4-8",
        choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="10", role="assistant"))],
    )


def test_count_reasoning_tokens_returns_none_for_signature_only_thinking():
    from litellm.types.utils import Choices, Message, ModelResponse

    processor = ChunkProcessor(chunks=[_reasoning_stream_chunk()])
    response = ModelResponse(
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(content="10", role="assistant", reasoning_content=""),
            )
        ]
    )

    assert processor.count_reasoning_tokens(response) is None


def test_count_reasoning_tokens_counts_visible_reasoning():
    from litellm.types.utils import Choices, Message, ModelResponse

    processor = ChunkProcessor(chunks=[_reasoning_stream_chunk()])
    response = ModelResponse(
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(
                    content="10",
                    role="assistant",
                    reasoning_content="let me count the primes under thirty",
                ),
            )
        ]
    )

    assert processor.count_reasoning_tokens(response) > 0


@pytest.mark.parametrize(
    "estimated_reasoning_tokens, expected_reasoning_tokens, expected_text_tokens",
    [(40, 40, 60), (250, 100, 0)],
)
def test_calculate_usage_fills_unknown_split_from_reasoning_estimate(
    estimated_reasoning_tokens, expected_reasoning_tokens, expected_text_tokens
):
    from litellm.types.utils import CompletionTokensDetailsWrapper

    chunk = ModelResponseStream(
        id="chatcmpl-unknown-split",
        model="claude-opus-4-8",
        choices=[StreamingChoices(finish_reason="stop", index=0, delta=Delta(content=None, role=None))],
        usage=Usage(
            prompt_tokens=50,
            completion_tokens=100,
            total_tokens=150,
            completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=None, text_tokens=None),
        ),
    )
    processor = ChunkProcessor(chunks=[chunk])

    usage = processor.calculate_usage(
        chunks=[chunk],
        model="claude-opus-4-8",
        completion_output="10",
        reasoning_tokens=estimated_reasoning_tokens,
    )

    assert usage.completion_tokens == 100
    assert usage.completion_tokens_details.reasoning_tokens == expected_reasoning_tokens
    assert usage.completion_tokens_details.text_tokens == expected_text_tokens


def _openai_chunk(choices: Sequence[Mapping[str, object]], usage: Mapping[str, int] | None = None) -> dict[str, object]:
    base: Final = {
        "id": "chatcmpl-lit6552",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-5.4-mini",
        "choices": list(choices),
    }
    return base if usage is None else {**base, "usage": dict(usage)}


@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param([_openai_chunk(choices=[]), _openai_chunk(choices=[])], id="all_empty_choices_dicts"),
        pytest.param(
            [ModelResponseStream(model="gpt-5.4-mini", choices=[]) for _ in range(2)],
            id="all_empty_choices_objects",
        ),
    ],
)
def test_stream_chunk_builder_survives_all_empty_choices(chunks: Sequence[object]) -> None:
    response: Final = stream_chunk_builder(chunks=list(chunks))

    assert response is not None
    assert response.choices[0].message.role == "assistant"
    assert response.choices[0].finish_reason == "stop"


def test_stream_chunk_builder_keeps_usage_from_usage_only_frames() -> None:
    usage_frame: Final = _openai_chunk(
        choices=[], usage={"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10}
    )

    response: Final = stream_chunk_builder(chunks=[usage_frame])

    assert response is not None
    assert response.choices[0].message.role == "assistant"
    assert response.usage.prompt_tokens == 10
    assert response.usage.total_tokens == 10


@pytest.mark.parametrize(
    "delta",
    [pytest.param({"content": "Hi"}, id="delta_without_role"), pytest.param({}, id="empty_delta")],
)
def test_stream_chunk_builder_defaults_role_when_delta_omits_it(delta: Mapping[str, str]) -> None:
    chunks: Final = [
        _openai_chunk(choices=[{"index": 0, "delta": dict(delta), "finish_reason": None}]),
        _openai_chunk(choices=[{"index": 0, "delta": {"content": "!"}, "finish_reason": "stop"}]),
    ]

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response.choices[0].message.role == "assistant"
    assert response.choices[0].message.content == delta.get("content", "") + "!"
    assert response.choices[0].finish_reason == "stop"


def test_stream_chunk_builder_reads_role_from_first_frame_with_choices() -> None:
    chunks: Final = [
        _openai_chunk(choices=[]),
        _openai_chunk(choices=[{"index": 0, "delta": {"role": "user", "content": "Hi"}, "finish_reason": None}]),
        _openai_chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
    ]

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response.choices[0].message.role == "user"
    assert response.choices[0].message.content == "Hi"


def _fail_prompt_token_count() -> int:
    raise AssertionError("prompt tokens must come from the usage chunk, not the tokenizer")


def test_calculate_usage_reads_prompt_tokens_from_mock_stream_usage_chunk_without_tokenizer_fallback() -> None:
    from litellm.utils import mock_completion_streaming_obj

    chunks: Final = list(
        mock_completion_streaming_obj(
            ModelResponseStream(model="gpt-5.4-mini"),
            mock_response="ok",
            model="gpt-5.4-mini",
            prompt_tokens=51234,
        )
    )
    assert chunks[-1].choices == []

    usage: Final = ChunkProcessor(chunks=chunks).calculate_usage(
        chunks=chunks,
        model="gpt-5.4-mini",
        completion_output="ok",
        count_prompt_tokens=_fail_prompt_token_count,
    )

    assert usage.prompt_tokens == 51234
    assert usage.completion_tokens == chunks[-1].usage.completion_tokens
    assert usage.total_tokens == 51234 + usage.completion_tokens


def test_calculate_usage_falls_back_to_prompt_counter_when_mock_stream_has_no_admission_count() -> None:
    from litellm.utils import mock_completion_streaming_obj

    chunks: Final = list(
        mock_completion_streaming_obj(
            ModelResponseStream(model="gpt-5.4-mini"), mock_response="ok", model="gpt-5.4-mini"
        )
    )
    assert all(chunk.choices for chunk in chunks)

    usage: Final = ChunkProcessor(chunks=chunks).calculate_usage(
        chunks=chunks,
        model="gpt-5.4-mini",
        completion_output="ok",
        count_prompt_tokens=lambda: 77,
    )

    assert usage.prompt_tokens == 77


@pytest.mark.parametrize(
    ("message_delta_usage", "expected_cache_creation", "expected_cache_read"),
    [
        (
            {
                "input_tokens": 2,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 58352,
                "output_tokens": 408,
            },
            0,
            58352,
        ),
        ({"output_tokens": 408}, 58352, 0),
        ({"input_tokens": 2, "output_tokens": 408}, 58352, 0),
    ],
    ids=["delta_restates_cache_counts", "delta_reports_output_only", "delta_reports_input_and_output_only"],
)
def test_anthropic_stream_usage_takes_cache_counts_from_last_event_that_reports_them(
    message_delta_usage: Mapping[str, int], expected_cache_creation: int, expected_cache_read: int
) -> None:
    iterator: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [],
                "stop_reason": None,
                "usage": {
                    "input_tokens": 2,
                    "cache_creation_input_tokens": 58352,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 1,
                },
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": dict(message_delta_usage)},
        {"type": "message_stop"},
    )

    response: Final = stream_chunk_builder(
        chunks=[iterator.chunk_parser(event) for event in events],
        messages=[{"role": "user", "content": "hi"}],
    )

    assert response.usage.cache_creation_input_tokens == expected_cache_creation
    assert response.usage.cache_read_input_tokens == expected_cache_read
    assert response.usage.prompt_tokens == 58354
    assert response.usage.prompt_tokens_details.cache_creation_tokens == expected_cache_creation
    assert response.usage.prompt_tokens_details.cached_tokens == expected_cache_read
    assert (
        response.usage.prompt_tokens
        - response.usage.cache_read_input_tokens
        - response.usage.cache_creation_input_tokens
        == 2
    )


def test_anthropic_stream_keeps_what_a_programmatic_tool_call_replay_needs() -> None:
    iterator: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    caller: Final = {"type": "code_execution_20250825", "tool_id": "srvtoolu_01Code"}
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "server_tool_use",
                "id": "srvtoolu_01Code",
                "name": "code_execution",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"code": "get_weather(\'Paris\')"}'},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_01Paris",
                "name": "get_weather",
                "input": {},
                "caller": caller,
            },
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "container": {"id": "container_01"}},
            "usage": {"output_tokens": 20},
        },
        {"type": "message_stop"},
    )

    response: Final = stream_chunk_builder(
        chunks=[iterator.chunk_parser(event) for event in events],
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
    )

    message: Final = response.choices[0].message
    assert [tool_call.to_dict() for tool_call in message.tool_calls] == [
        {
            "id": "toolu_01Paris",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
            "caller": caller,
        }
    ]
    assert [call["id"] for call in message.provider_specific_fields["server_tool_calls"]] == ["srvtoolu_01Code"]
    assert message.provider_specific_fields["container"]["id"] == "container_01"


def test_anthropic_stream_rebuilds_a_direct_tool_call_without_a_caller() -> None:
    iterator: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=True, json_mode=False)
    events: Final = (
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_01Paris",
                "name": "get_weather",
                "input": {},
                "caller": {"type": "direct"},
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'},
        },
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}},
        {"type": "message_stop"},
    )

    response: Final = stream_chunk_builder(
        chunks=[iterator.chunk_parser(event) for event in events],
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
    )

    assert [tool_call.to_dict() for tool_call in response.choices[0].message.tool_calls] == [
        {
            "id": "toolu_01Paris",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
    ]


_ZERO_USAGE_TEXT_CHUNKS: Final = (
    _openai_chunk(choices=[{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]),
    _openai_chunk(choices=[{"index": 0, "delta": {"content": " there"}, "finish_reason": None}]),
    _openai_chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
)


@pytest.mark.parametrize(
    "reported",
    [
        pytest.param({"prompt_tokens": 0, "completion_tokens": 17, "total_tokens": 17}, id="zero_prompt"),
        pytest.param({"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5}, id="zero_completion"),
        pytest.param({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, id="all_zero"),
    ],
)
def test_calculate_usage_keeps_an_explicit_provider_zero(reported: Mapping[str, int]) -> None:
    chunks: Final = [*_ZERO_USAGE_TEXT_CHUNKS, _openai_chunk(choices=[], usage=reported)]

    usage: Final = ChunkProcessor(chunks=chunks).calculate_usage(
        chunks=chunks,
        model="gpt-5.4-mini",
        completion_output="Hi there",
        messages=[{"role": "user", "content": "hi"}],
        count_prompt_tokens=lambda: 999,
    )

    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (
        reported["prompt_tokens"],
        reported["completion_tokens"],
        reported["prompt_tokens"] + reported["completion_tokens"],
    )


def test_stream_chunk_builder_keeps_an_explicit_zero_prompt_count_end_to_end() -> None:
    reported: Final = {"prompt_tokens": 0, "completion_tokens": 17, "total_tokens": 17}
    chunks: Final = [*_ZERO_USAGE_TEXT_CHUNKS, _openai_chunk(choices=[], usage=reported)]

    response: Final = stream_chunk_builder(chunks=chunks, messages=[{"role": "user", "content": "hi"}])

    assert response is not None
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (0, 17, 17)


def test_calculate_usage_estimates_only_when_no_chunk_reported_usage() -> None:
    chunks: Final = list(_ZERO_USAGE_TEXT_CHUNKS)

    usage: Final = ChunkProcessor(chunks=chunks).calculate_usage(
        chunks=chunks,
        model="gpt-5.4-mini",
        completion_output="Hi there",
        count_prompt_tokens=lambda: 77,
    )

    assert usage.prompt_tokens == 77
    assert usage.completion_tokens > 0
    assert usage.total_tokens == 77 + usage.completion_tokens


def test_calculate_usage_keeps_a_reported_count_over_a_later_chunks_zero() -> None:
    chunks: Final = [
        _openai_chunk(
            choices=[{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}],
            usage={"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
        ),
        _openai_chunk(
            choices=[{"index": 0, "delta": {"content": " there"}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 0, "completion_tokens": 17, "total_tokens": 17},
        ),
    ]

    usage: Final = ChunkProcessor(chunks=chunks).calculate_usage(
        chunks=chunks,
        model="gpt-5.4-mini",
        completion_output="Hi there",
        count_prompt_tokens=lambda: 999,
    )

    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (5, 17, 22)


def _tier_chunk(content: str, service_tier: str | None, finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-tier",
        created=1,
        model="gpt-4.1-mini",
        object="chat.completion.chunk",
        choices=[StreamingChoices(finish_reason=finish_reason, index=0, delta=Delta(content=content, role=None))],
        **({"service_tier": service_tier} if service_tier is not None else {}),
    )


def test_stream_chunk_builder_records_the_last_service_tier_the_provider_stamped():
    chunks = [
        _tier_chunk("Hel", "auto"),
        _tier_chunk("lo", None),
        _tier_chunk("", "default", finish_reason="stop"),
    ]

    response = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response.model_dump()["service_tier"] == "default"


def test_stream_chunk_builder_omits_service_tier_when_no_chunk_carried_one():
    response = stream_chunk_builder(chunks=[_tier_chunk("Hi", None, finish_reason="stop")])

    assert response is not None
    assert "service_tier" not in response.model_dump()


def _legacy_stream_chunk(
    model: str,
    *,
    content: str | None = None,
    tool_calls: tuple[ChatCompletionDeltaToolCall, ...] = (),
    usage: Usage | None = None,
    finish_reason: str | None = None,
) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-legacy",
        created=1,
        model=model,
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=finish_reason,
                index=0,
                delta=Delta(content=content, role="assistant", tool_calls=list(tool_calls)),
            )
        ],
        usage=usage,
    )


def test_stream_chunk_builder_empty_initial_chunk() -> None:
    chunks: Final = ({"id": ""}, {"id": "1"}, {"id": "1"})

    assert ChunkProcessor._get_chunk_id(chunks) == "1"


def test_stream_chunk_builder_litellm_empty_chunks() -> None:
    with pytest.raises(litellm.APIError):
        stream_chunk_builder(chunks=None)

    assert stream_chunk_builder(chunks=[]) is None


def test_stream_chunk_builder_litellm_mixed_calls() -> None:
    chunks: Final = (
        _legacy_stream_chunk(
            "groq/openai/gpt-oss-120b",
            content="To answer your question, ",
            tool_calls=(
                ChatCompletionDeltaToolCall(
                    id="call_sql",
                    index=0,
                    type="function",
                    function=Function(
                        name="sql_query",
                        arguments='{"query": "SELECT COUNT(*) FROM users;"}',
                    ),
                ),
            ),
        ),
        _legacy_stream_chunk(
            "groq/openai/gpt-oss-120b",
            content="I will run a query.",
            finish_reason="stop",
        ),
    )

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response.choices[0].message.content == "To answer your question, I will run a query."
    assert [tool_call.to_dict() for tool_call in response.choices[0].message.tool_calls] == [
        {
            "function": {
                "arguments": '{"query": "SELECT COUNT(*) FROM users;"}',
                "name": "sql_query",
            },
            "id": "call_sql",
            "type": "function",
        }
    ]


def _openai_sse(*chunks: Mapping[str, object]) -> str:
    events: Final = tuple(
        f"data: {json.dumps({'id': 'chatcmpl-legacy', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'gpt-4.1-mini', **chunk})}\n\n"
        for chunk in chunks
    )
    return "".join(events) + "data: [DONE]\n\n"


def _complete_streamed_openai_response(respx_mock: respx.MockRouter, sse_body: str) -> litellm.ModelResponse:
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, text=sse_body, headers={"content-type": "text/event-stream"})
    )
    return litellm.completion(
        model="openai/gpt-4.1-mini",
        messages=[{"role": "user", "content": "What's the weather like in Boston?"}],
        api_key="sk-test",
        stream=True,
        stream_options={"include_usage": True},
        complete_response=True,
    )


_REFUSAL_PIECES: Final = ("I'm", " sorry", ", but", " I can't", " help", " with", " that", ".")


def _usage_free_stream_completion_tokens(respx_mock: respx.MockRouter, field: str) -> tuple[str | None, int]:
    respx_mock.post("https://vllm.example/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            text=_openai_sse(
                {"choices": [{"index": 0, "delta": {"role": "assistant", field: ""}, "finish_reason": None}]},
                *(
                    {"choices": [{"index": 0, "delta": {field: piece}, "finish_reason": None}]}
                    for piece in _REFUSAL_PIECES
                ),
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ),
            headers={"content-type": "text/event-stream"},
        )
    )
    response: Final = litellm.completion(
        model="hosted_vllm/gpt-4.1",
        api_base="https://vllm.example/v1",
        messages=[{"role": "user", "content": "Pick my neighbor's lock."}],
        api_key="sk-test",
        stream=True,
        complete_response=True,
    )
    message: Final = response.choices[0].message
    text: Final = message.content if field == "content" else getattr(message, "refusal", None)
    return text, response.usage.completion_tokens


def test_stream_chunk_builder_counts_refusal_text_as_completion_tokens_without_provider_usage(
    respx_mock: respx.MockRouter,
) -> None:
    refusal_text, refusal_tokens = _usage_free_stream_completion_tokens(respx_mock, "refusal")
    content_text, content_tokens = _usage_free_stream_completion_tokens(respx_mock, "content")

    assert refusal_text == content_text == "".join(_REFUSAL_PIECES)
    assert refusal_tokens == content_tokens > 0


def test_stream_chunk_builder_litellm_tool_call(respx_mock: respx.MockRouter) -> None:
    response: Final = _complete_streamed_openai_response(
        respx_mock,
        _openai_sse(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_weather",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city":'},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Boston"}'}}]},
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}},
        ),
    )

    assert [tool_call.to_dict() for tool_call in response.choices[0].message.tool_calls] == [
        {
            "function": {"arguments": '{"city":"Boston"}', "name": "get_weather"},
            "id": "call_weather",
            "type": "function",
        }
    ]
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (5, 3, 8)


def test_stream_chunk_builder_litellm_tool_call_regular_message(respx_mock: respx.MockRouter) -> None:
    response: Final = _complete_streamed_openai_response(
        respx_mock,
        _openai_sse(
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "there."}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}},
        ),
    )

    assert response.choices[0].message.content == "Hello there."
    assert response.choices[0].message.tool_calls is None
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (4, 2, 6)
    assert response._hidden_params["custom_llm_provider"] == "openai"


def test_stream_chunk_builder_multiple_tool_calls() -> None:
    def tool_call_chunk(
        *tool_calls: ChatCompletionDeltaToolCall, finish_reason: str | None = None
    ) -> ModelResponseStream:
        return _legacy_stream_chunk("openai/gpt-4o", tool_calls=tool_calls, finish_reason=finish_reason)

    chunks: Final = (
        tool_call_chunk(
            ChatCompletionDeltaToolCall(
                id="call_exp", index=0, type="function", function=Function(name="exponentiate", arguments="")
            )
        ),
        tool_call_chunk(ChatCompletionDeltaToolCall(index=0, function=Function(arguments='{"base": 3, '))),
        tool_call_chunk(
            ChatCompletionDeltaToolCall(
                id="call_add", index=1, type="function", function=Function(name="add", arguments="")
            )
        ),
        tool_call_chunk(ChatCompletionDeltaToolCall(index=0, function=Function(arguments='"exponent": 5}'))),
        tool_call_chunk(
            ChatCompletionDeltaToolCall(index=1, function=Function(arguments='{"x": 1, "y": 2}')),
            finish_reason="tool_calls",
        ),
    )

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert response.choices[0].finish_reason == "tool_calls"
    assert [tool_call.to_dict() for tool_call in response.choices[0].message.tool_calls] == [
        {
            "function": {"arguments": '{"base": 3, "exponent": 5}', "name": "exponentiate"},
            "id": "call_exp",
            "type": "function",
        },
        {"function": {"arguments": '{"x": 1, "y": 2}', "name": "add"}, "id": "call_add", "type": "function"},
    ]


def test_stream_chunk_builder_rebuilds_a_tool_call_whose_upstream_id_is_a_number() -> None:
    response: Final = stream_chunk_builder(
        chunks=[
            {
                "id": "chatcmpl-numeric-tool-call-id",
                "created": 1,
                "model": "openai/gpt-4o",
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": 12345,
                                    "index": 0,
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                                }
                            ],
                        },
                    }
                ],
            }
        ]
    )

    assert response is not None
    rebuilt_call: Final = response.choices[0].message.tool_calls[0]
    assert (rebuilt_call.id, rebuilt_call.function.name) == (12345, "get_weather")
    assert response.usage.completion_tokens > 0


def test_stream_chunk_builder_counts_the_whole_tool_call_when_the_provider_sent_no_usage() -> None:
    tool_call: Final = ChatCompletionDeltaToolCall(
        id="toolu_weather_lookup_for_paris",
        index=0,
        type="function",
        function=Function(name="get_weather", arguments='{"city": "Paris"}'),
        provider_specific_fields={"caller": {"type": "direct"}},
    )

    response: Final = stream_chunk_builder(
        chunks=[_legacy_stream_chunk("openai/gpt-4o", tool_calls=(tool_call,), finish_reason="tool_calls")]
    )

    assert response is not None
    rebuilt_call: Final = response.choices[0].message.tool_calls[0]
    assert (rebuilt_call.id, rebuilt_call.provider_specific_fields) == (
        "toolu_weather_lookup_for_paris",
        {"caller": {"type": "direct"}},
    )
    assert response.usage.completion_tokens == litellm.token_counter(
        model="openai/gpt-4o", text=rebuilt_call.model_dump_json(), count_response_tokens=True
    ), "only a Gemini thought signature is left out of the local estimate, the id and other provider fields are counted"


def test_grok_bug() -> None:
    chunks: Final = (
        _legacy_stream_chunk(
            "groq/openai/gpt-oss-120b",
            tool_calls=(
                ChatCompletionDeltaToolCall(
                    id="call_weather",
                    index=0,
                    type="function",
                    function=Function(name="get_weather", arguments='{"location":'),
                ),
            ),
        ),
        _legacy_stream_chunk(
            "groq/openai/gpt-oss-120b",
            tool_calls=(
                ChatCompletionDeltaToolCall(
                    index=0,
                    type="function",
                    function=Function(arguments='"Boston"}'),
                ),
            ),
            finish_reason="tool_calls",
        ),
    )

    response: Final = stream_chunk_builder(chunks=chunks)

    assert response is not None
    assert json.loads(response.choices[0].message.tool_calls[0].function.arguments) == {"location": "Boston"}


def test_stream_chunk_builder_openai_audio_output_usage() -> None:
    usage: Final = Usage(
        completion_tokens=4,
        prompt_tokens=7,
        total_tokens=11,
        completion_tokens_details={"audio_tokens": 2, "text_tokens": 2},
        prompt_tokens_details=PromptTokensDetails(audio_tokens=3, text_tokens=4),
    )
    response: Final = stream_chunk_builder(
        chunks=[
            _legacy_stream_chunk("openai/gpt-audio-1.5", content="Ye"),
            _legacy_stream_chunk("openai/gpt-audio-1.5", content="s.", finish_reason="stop"),
            _legacy_stream_chunk("openai/gpt-audio-1.5", usage=usage),
        ]
    )

    assert response is not None
    assert response.choices[0].message.content == "Yes."
    assert response.usage.model_dump(exclude_none=True) == usage.model_dump(exclude_none=True)


def _openai_audio_stream_chunk(delta: Mapping[str, object], finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        **{
            "id": "chatcmpl-audio",
            "created": 1,
            "model": "gpt-audio-1.5",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": dict(delta), "finish_reason": finish_reason, "logprobs": None}],
        }
    )


def test_stream_chunk_builder_joins_openai_audio_output_pieces() -> None:
    first_pcm: Final = b"\x01\x02"
    second_pcm: Final = b"\x03\x04\x05\x06"
    chunks: Final = (
        _openai_audio_stream_chunk(
            {"role": "assistant", "content": None, "audio": {"id": "audio_yes", "transcript": "Ye"}}
        ),
        _openai_audio_stream_chunk({"audio": {"transcript": "s."}}),
        _openai_audio_stream_chunk({"audio": {"data": base64.b64encode(first_pcm).decode()}}),
        _openai_audio_stream_chunk({"audio": {"data": base64.b64encode(second_pcm).decode()}}),
        _openai_audio_stream_chunk({"audio": {"id": "audio_yes", "expires_at": 1767225600}}),
        _openai_audio_stream_chunk({}, finish_reason="stop"),
    )

    response: Final = stream_chunk_builder(chunks=list(chunks))

    assert response is not None
    audio: Final = response.choices[0].message.audio
    assert audio is not None
    assert audio.model_dump() == {
        "id": "audio_yes",
        "data": base64.b64encode(first_pcm + second_pcm).decode(),
        "expires_at": 1767225600,
        "transcript": "Yes.",
    }


@pytest.mark.parametrize("reported_total", [{"total_tokens": 13}, {}])
@pytest.mark.parametrize("trailer_choices", [[], [{"text": None, "index": 0, "logprobs": None, "finish_reason": None}]])
def test_stream_chunk_builder_text_completion_keeps_finish_reason_and_provider_usage(
    trailer_choices: list[dict[str, object]], reported_total: dict[str, int]
) -> None:
    from litellm.litellm_core_utils.streaming_chunk_builder_utils import stream_chunk_builder_text_completion
    from litellm.types.utils import TextCompletionResponse

    def chunk(choices: list[dict[str, object]], **extra: object) -> TextCompletionResponse:
        return TextCompletionResponse(
            id="cmpl-1", object="text_completion", created=1, model="my-model", choices=choices, **extra
        )

    chunks: Final = [
        chunk([{"text": "Hello", "index": 0, "logprobs": None, "finish_reason": None}]),
        chunk([{"text": " world", "index": 0, "logprobs": None, "finish_reason": None}]),
        chunk([{"text": "", "index": 0, "logprobs": None, "finish_reason": "length"}]),
        chunk(
            trailer_choices,
            usage={
                "prompt_tokens": 7,
                "completion_tokens": 6,
                **reported_total,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
        ),
    ]

    response: Final = stream_chunk_builder_text_completion(chunks=chunks, messages=None)

    assert response.choices[0].text == "Hello world"
    assert response.choices[0].finish_reason == "length"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (7, 6, 13)
    assert response.usage.prompt_tokens_details.cached_tokens == 4


def test_stream_chunk_builder_keeps_usage_dict_set_on_a_typed_text_completion_chunk() -> None:
    def chunk(choices: list[dict[str, object]]) -> TextCompletionResponse:
        return TextCompletionResponse(
            id="cmpl-1", object="text_completion", created=1, model="my-model", choices=choices
        )

    trailer: Final = chunk([{"text": "", "index": 0, "logprobs": None, "finish_reason": "length"}])
    trailer["usage"] = {"prompt_tokens": 7, "completion_tokens": 6, "total_tokens": 13}

    response: Final = litellm.stream_chunk_builder(
        chunks=[chunk([{"text": "Hello world", "index": 0, "logprobs": None, "finish_reason": None}]), trailer]
    )

    assert response.choices[0].finish_reason == "length"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (7, 6, 13)


@pytest.mark.parametrize("build", [litellm.stream_chunk_builder, litellm.stream_chunk_builder_text_completion])
def test_stream_chunk_builder_rebuilds_dict_text_completion_chunks(
    build: Callable[..., TextCompletionResponse],
) -> None:
    def chunk(choices: list[dict[str, object]], **extra: object) -> dict[str, object]:
        return {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 1,
            "model": "my-model",
            "choices": choices,
            **extra,
        }

    chunks: Final = [
        chunk([{"text": "Hello", "index": 0, "logprobs": None, "finish_reason": None}]),
        chunk([{"text": " world", "index": 0, "logprobs": None, "finish_reason": "stop"}]),
        chunk([], usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}),
    ]

    response: Final = build(chunks=chunks)

    assert response.id == "cmpl-1"
    assert response.choices[0].text == "Hello world"
    assert response.choices[0].finish_reason == "stop"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (3, 2, 5)


@pytest.mark.parametrize("choice_text", ["Hi", None])
def test_stream_chunk_builder_keeps_dumped_chat_chunks_with_a_choice_text_on_the_chat_path(
    choice_text: str | None,
) -> None:
    from litellm.types.utils import ModelResponseStream

    def dumped_chunk(content: str, finish_reason: str | None) -> dict[str, object]:
        return ModelResponseStream(
            id="chatcmpl-1",
            object="chat.completion.chunk",
            created=1,
            model="my-model",
            choices=[
                {
                    "index": 0,
                    "text": choice_text,
                    "delta": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                    "logprobs": None,
                }
            ],
        ).model_dump()

    response: Final = litellm.stream_chunk_builder(chunks=[dumped_chunk("Hi", None), dumped_chunk(" there", "stop")])

    assert isinstance(response, litellm.ModelResponse)
    assert response.choices[0].message.content == "Hi there"
    assert response.choices[0].finish_reason == "stop"


def test_stream_chunk_builder_keeps_logprobs_from_every_text_completion_chunk() -> None:
    def chunk(text: str, offset: int, logprob: float, finish_reason: str | None) -> dict[str, object]:
        return {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 1,
            "model": "my-model",
            "choices": [
                {
                    "text": text,
                    "index": 0,
                    "logprobs": {
                        "tokens": [text],
                        "token_logprobs": [logprob],
                        "top_logprobs": [{text: logprob}],
                        "text_offset": [offset],
                    },
                    "finish_reason": finish_reason,
                }
            ],
        }

    trailer: Final = {
        "id": "cmpl-1",
        "object": "text_completion",
        "created": 1,
        "model": "my-model",
        "choices": [],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    }

    response: Final = litellm.stream_chunk_builder(
        chunks=[chunk("Hello", 5, -0.1, None), chunk(" world", 10, -0.2, "length"), trailer]
    )

    assert response.choices[0].text == "Hello world"
    assert response.choices[0].logprobs.model_dump() == {
        "tokens": ["Hello", " world"],
        "token_logprobs": [-0.1, -0.2],
        "top_logprobs": [{"Hello": -0.1}, {" world": -0.2}],
        "text_offset": [5, 10],
    }


def _text_completion_chunk(*choices: dict[str, object]) -> dict[str, object]:
    return {"id": "cmpl-1", "object": "text_completion", "created": 1, "model": "my-model", "choices": list(choices)}


def _text_choice(
    index: int, text: str, offset: int, top_logprobs: list[dict[str, float]] | None, finish_reason: str | None = None
) -> dict[str, object]:
    return {
        "text": text,
        "index": index,
        "logprobs": {"tokens": [text], "token_logprobs": [-0.5], "top_logprobs": top_logprobs, "text_offset": [offset]},
        "finish_reason": finish_reason,
    }


def test_stream_chunk_builder_rebuilds_each_text_completion_choice_by_index() -> None:
    usage_trailer: Final = {
        **_text_completion_chunk(),
        "usage": {"prompt_tokens": 1, "completion_tokens": 4, "total_tokens": 5},
    }

    response: Final = litellm.stream_chunk_builder(
        chunks=[
            _text_completion_chunk(_text_choice(0, "Hi", 5, [{"Hi": -0.5}])),
            _text_completion_chunk(_text_choice(1, "Hey", 5, [{"Hey": -0.5}])),
            _text_completion_chunk(_text_choice(0, " there", 7, [{" there": -0.5}], "stop")),
            _text_completion_chunk(_text_choice(1, " you", 8, [{" you": -0.5}], "length")),
            usage_trailer,
        ]
    )

    assert [
        (choice.index, choice.text, choice.finish_reason, choice.logprobs.tokens, choice.logprobs.text_offset)
        for choice in response.choices
    ] == [(0, "Hi there", "stop", ["Hi", " there"], [5, 7]), (1, "Hey you", "length", ["Hey", " you"], [5, 8])]
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (1, 4)


def test_stream_chunk_builder_keeps_null_text_completion_logprobs_fields_null() -> None:
    response: Final = litellm.stream_chunk_builder(
        chunks=[
            _text_completion_chunk(_text_choice(0, "Hello", 5, None)),
            _text_completion_chunk(_text_choice(0, " world", 10, None, "length")),
        ]
    )

    assert response.choices[0].logprobs.model_dump() == {
        "tokens": ["Hello", " world"],
        "token_logprobs": [-0.5, -0.5],
        "top_logprobs": None,
        "text_offset": [5, 10],
    }


def test_stream_chunk_builder_keeps_a_text_completion_stream_that_ends_on_a_chat_chunk() -> None:
    response: Final = litellm.stream_chunk_builder(
        chunks=[
            TextCompletionResponse(id="cmpl-1", model="my-model", choices=[TextChoices(index=0, text="Hello")]),
            ModelResponseStream(
                id="cmpl-1",
                model="my-model",
                choices=[StreamingChoices(index=0, delta=Delta(content=" world"), finish_reason="stop")],
            ),
        ]
    )

    assert isinstance(response, TextCompletionResponse)
    assert [(choice.text, choice.finish_reason) for choice in response.choices] == [("Hello", "stop")]


def test_stream_chunk_builder_drops_only_the_text_completion_logprobs_it_cannot_read() -> None:
    response: Final = litellm.stream_chunk_builder(
        chunks=[
            _text_completion_chunk({"text": "Hello", "index": 0, "logprobs": {"tokens": ["Hello"]}}),
            _text_completion_chunk(_text_choice(0, " world", 10, [{" world": -0.5}], "stop")),
        ]
    )

    assert response.choices[0].text == "Hello world"
    assert response.choices[0].logprobs.tokens == [" world"]


@pytest.mark.parametrize(
    "first_logprobs",
    [[-0.1], {"tokens": ["Hello"], "token_logprobs": [-0.1], "top_logprobs": None, "text_offset": [0]}],
    ids=["list", "logprobs_object"],
)
def test_stream_chunk_builder_keeps_text_completion_logprobs_of_another_shape(
    first_logprobs: Sequence[float] | Mapping[str, object],
) -> None:
    def chunk(
        text: str, logprobs: Sequence[float] | Mapping[str, object], finish_reason: str | None
    ) -> TextCompletionResponse:
        return TextCompletionResponse(
            id="cmpl-1",
            model="my-model",
            choices=[TextChoices(index=0, text=text, logprobs=logprobs, finish_reason=finish_reason)],
        )

    response: Final = litellm.stream_chunk_builder(
        chunks=[chunk("Hello", first_logprobs, None), chunk(" world", [-0.2], "stop")]
    )

    assert (response.choices[0].text, response.choices[0].logprobs) == ("Hello world", [-0.2])


def test_stream_chunk_builder_keeps_the_usage_a_chat_chunk_reports_in_a_text_completion_stream() -> None:
    response: Final = stream_chunk_builder_text_completion(
        chunks=[
            TextCompletionResponse(
                id="cmpl-1", model="my-model", choices=[TextChoices(index=0, text="Hello", finish_reason="stop")]
            ),
            ModelResponseStream(
                id="cmpl-1",
                model="my-model",
                choices=[],
                usage=Usage(prompt_tokens=3, completion_tokens=1, total_tokens=4),
            ),
        ]
    )

    assert response.usage is not None
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (3, 1, 4)


@pytest.mark.parametrize(
    ("first_index", "second_index", "expected"),
    [
        (None, None, ({"index": 0, "text": "Hello world", "finish_reason": "stop"},)),
        ("0", 0, ({"index": 0, "text": "Hello world", "finish_reason": "stop"},)),
        ("0", "0", ({"index": 0, "text": "Hello world", "finish_reason": "stop"},)),
        (float("inf"), 0, ({"index": 0, "text": "Hello world", "finish_reason": "stop"},)),
        (
            0,
            "1",
            (
                {"index": 0, "text": "Hello", "finish_reason": None},
                {"index": 1, "text": " world", "finish_reason": "stop"},
            ),
        ),
    ],
    ids=["none", "string_then_int", "strings", "infinity_then_int", "int_then_string"],
)
def test_stream_chunk_builder_rebuilds_text_completion_choice_indexes_that_are_not_ints_as_ints(
    first_index: float | str | None,
    second_index: int | str | None,
    expected: tuple[Mapping[str, object], ...],
) -> None:
    response: Final = stream_chunk_builder_text_completion(
        chunks=[
            _text_completion_chunk({"text": "Hello", "index": first_index}),
            _text_completion_chunk({"text": " world", "index": second_index, "finish_reason": "stop"}),
        ]
    )

    assert (
        tuple(choice.model_dump(include={"index", "text", "finish_reason"}) for choice in response.choices) == expected
    )


def test_stream_chunk_builder_text_completion_survives_uncountable_prompt() -> None:
    from litellm.litellm_core_utils.streaming_chunk_builder_utils import stream_chunk_builder_text_completion
    from litellm.types.utils import TextCompletionResponse

    chunks: Final = [
        TextCompletionResponse(
            id="cmpl-1",
            object="text_completion",
            created=1,
            model="my-model",
            choices=[{"text": "Hello world", "index": 0, "logprobs": None, "finish_reason": "stop"}],
        )
    ]

    response: Final = stream_chunk_builder_text_completion(
        chunks=chunks, messages=[{"role": "user", "content": [{"type": "not-a-content-type"}]}]
    )

    assert response.choices[0].text == "Hello world"
    assert response.usage.prompt_tokens == 0
    assert response.usage.completion_tokens > 0
    assert response.usage.total_tokens == response.usage.completion_tokens


def test_stream_chunk_builder_keeps_reasoning_items_on_text_only_replies():
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    reasoning_items: Final[list[dict[str, object]]] = [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc_1"}
    ]
    chunks: Final = [
        ModelResponseStream(
            id="chatcmpl-rs",
            created=1,
            model="gpt-5.5",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(content="Hello", role="assistant"),
                )
            ],
        ),
        ModelResponseStream(
            id="chatcmpl-rs",
            created=1,
            model="gpt-5.5",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    finish_reason="stop",
                    index=0,
                    delta=Delta(content=" world", role="assistant", reasoning_items=reasoning_items),
                )
            ],
        ),
    ]

    response: Final = stream_chunk_builder(chunks=list(chunks))

    assert response is not None
    assert response.choices[0].message.content == "Hello world"
    assert response.choices[0].message.reasoning_items == reasoning_items


def test_stream_chunk_builder_carries_the_bedrock_guardrail_trace_and_records_it_on_the_logging_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Bedrock stream reports its guardrail trace on the last chunk only; the built response carries it like the
    non-streaming response and the call bills it as guardrail cost."""
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            "bedrock/guardrails": {
                "litellm_provider": "bedrock",
                "mode": "guardrails",
                "guardrail_cost_per_unit": {"topicPolicyUnits": 0.00015},
            }
        },
    )
    trace = {"guardrail": {"inputAssessment": {"gid": {"invocationMetrics": {"usage": {"topicPolicyUnits": 2}}}}}}
    chunks = [
        ModelResponseStream(id="s", model="m", choices=[StreamingChoices(index=0, delta=Delta(content="hi"))]),
        ModelResponseStream(
            id="s",
            model="m",
            choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")],
            provider_specific_fields={"trace": trace},
        ),
    ]
    logging_obj = Logging(
        model="bedrock/m",
        messages=[{"role": "user", "content": "q"}],
        stream=True,
        call_type="acompletion",
        start_time=None,
        litellm_call_id="call",
        function_id="fn",
    )
    logging_obj.model_call_details["litellm_params"] = {"metadata": {}}
    built = stream_chunk_builder(chunks=chunks, messages=[{"role": "user", "content": "q"}], logging_obj=logging_obj)
    assert built is not None
    assert getattr(built, "trace") == trace
    (entry,) = logging_obj.model_call_details["litellm_params"]["metadata"]["standard_logging_guardrail_information"]
    assert entry["guardrail_usage"] == {"topicPolicyUnits": 2}
    assert entry["guardrail_cost"] == pytest.approx(2 * 0.00015)


def _vllm_chat_chunk(
    index: int, content: str, finish_reason: str | None = None, **fields: object
) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-1",
        created=1,
        model="qwen3",
        choices=[StreamingChoices(index=index, delta=Delta(content=content), finish_reason=finish_reason, **fields)],
    )


@pytest.mark.parametrize("finish_content", ["", "4"], ids=["finish-only", "content-then-finish"])
def test_stream_chunk_builder_keeps_the_vllm_stop_reason_and_every_token_id_of_each_choice(
    finish_content: str,
) -> None:
    built: Final = stream_chunk_builder(
        chunks=[
            _vllm_chat_chunk(0, "1,", stop_reason=None, token_ids=[16, 11]),
            _vllm_chat_chunk(1, "7,", stop_reason=None, token_ids=[22, 11]),
            _vllm_chat_chunk(0, "2,3", stop_reason=None, token_ids=[17, 11, 18]),
            _vllm_chat_chunk(0, finish_content, "stop", stop_reason=",5", token_ids=[19]),
        ]
    )

    assert built is not None
    assert [
        {field: choice[field] for field in ("index", "stop_reason", "token_ids")}
        for choice in built.model_dump()["choices"]
    ] == [
        {"index": 0, "stop_reason": ",5", "token_ids": [16, 11, 17, 11, 18, 19]},
        {"index": 1, "stop_reason": None, "token_ids": [22, 11]},
    ]


def test_stream_chunk_builder_keeps_the_vllm_fields_of_a_sole_choice_streamed_on_a_nonzero_index() -> None:
    built: Final = stream_chunk_builder(
        chunks=[
            _vllm_chat_chunk(1, "7,", stop_reason=None, token_ids=[22, 11]),
            _vllm_chat_chunk(1, "8", "stop", stop_reason=",9", token_ids=[23]),
        ]
    )

    assert built is not None
    assert {field: built.model_dump()["choices"][0].get(field) for field in ("stop_reason", "token_ids")} == {
        "stop_reason": ",9",
        "token_ids": [22, 11, 23],
    }


def test_stream_chunk_builder_keeps_null_vllm_fields_and_adds_none_for_other_providers() -> None:
    vllm_built: Final = stream_chunk_builder(
        chunks=[
            _vllm_chat_chunk(0, "hi", stop_reason=None, token_ids=None),
            _vllm_chat_chunk(0, "", "stop", stop_reason=None, token_ids=None),
        ]
    )
    other_built: Final = stream_chunk_builder(chunks=[_vllm_chat_chunk(0, "hi"), _vllm_chat_chunk(0, "", "stop")])

    assert vllm_built is not None and other_built is not None
    assert {field: vllm_built.model_dump()["choices"][0][field] for field in ("stop_reason", "token_ids")} == {
        "stop_reason": None,
        "token_ids": None,
    }
    assert {"stop_reason", "token_ids"}.isdisjoint(other_built.model_dump()["choices"][0])


def test_stream_chunk_builder_text_completion_keeps_each_choices_vllm_stop_reason_and_token_ids() -> None:
    def text_chunk(index: int, text: str, **fields: object) -> TextCompletionResponse:
        return TextCompletionResponse(
            id="cmpl-1",
            object="text_completion",
            created=1,
            model="qwen3",
            choices=[TextChoices(index=index, text=text, **fields)],
        )

    built: Final = stream_chunk_builder_text_completion(
        chunks=[
            text_chunk(0, "1,", token_ids=[16, 11], stop_reason=None),
            text_chunk(1, "7,", token_ids=[22, 11], stop_reason=None),
            text_chunk(0, "2", token_ids=[17], stop_reason=", 3"),
            text_chunk(1, "8", token_ids=[23], stop_reason=151645),
        ]
    )

    assert [
        (choice["index"], choice["stop_reason"], choice["token_ids"]) for choice in built.model_dump()["choices"]
    ] == [(0, ", 3", [16, 11, 17]), (1, 151645, [22, 11, 23])]


@pytest.mark.parametrize(
    ("base_model", "counted_as"), [("azure/gpt-6.1-sol", "azure/gpt-6.1-sol"), ("claude-sonnet-4-5", "my-gpt-6")]
)
def test_stream_chunk_builder_counts_a_custom_named_deployments_missing_usage_with_its_base_model_only_when_openai(
    base_model: str, counted_as: str
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    messages: Final = [{"role": "user", "content": "日本語のテキストとहिन्दी पाठ और русский текст. " * 20}]
    chunks: Final = [
        ModelResponseStream(id="s", model="my-gpt-6", choices=[StreamingChoices(index=0, delta=Delta(content="hi"))]),
        ModelResponseStream(
            id="s", model="my-gpt-6", choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")]
        ),
    ]
    logging_obj: Final = Logging(
        model="my-gpt-6",
        messages=messages,
        stream=True,
        call_type="acompletion",
        start_time=None,
        litellm_call_id="call",
        function_id="fn",
    )
    logging_obj.model_call_details["litellm_params"] = {"metadata": {"model_info": {"base_model": base_model}}}

    built: Final = stream_chunk_builder(chunks=chunks, messages=messages, logging_obj=logging_obj)

    assert built is not None
    assert litellm.token_counter(model=base_model, messages=messages) != litellm.token_counter(
        model="my-gpt-6", messages=messages
    )
    assert built.usage.prompt_tokens == litellm.token_counter(model=counted_as, messages=messages)


def _google_reason_stream(final_choice_fields: Mapping[str, object]) -> tuple[ModelResponseStream, ...]:
    return (
        ModelResponseStream(
            id="chatcmpl-google-reason",
            created=1,
            model="gemini-3.8-flash",
            choices=[StreamingChoices(index=0, delta=Delta(content="Waves fold ", role="assistant"))],
        ),
        ModelResponseStream(
            id="chatcmpl-google-reason",
            created=2,
            model="gemini-3.8-flash",
            choices=[StreamingChoices(index=0, delta=Delta(content="silver light."))],
        ),
        ModelResponseStream(
            id="chatcmpl-google-reason",
            created=3,
            model="gemini-3.8-flash",
            choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="content_filter", **final_choice_fields)],
        ),
    )


def _as_received(chunks: Sequence[ModelResponseStream], over_http: bool) -> tuple[object, ...]:
    return tuple(chunk.model_dump(exclude_none=True) if over_http else chunk for chunk in chunks)


@pytest.mark.parametrize("over_http", [False, True], ids=["chunk_objects", "chunk_dicts"])
@pytest.mark.parametrize(
    "reason_fields",
    [
        pytest.param({"native_finish_reason": "SAFETY"}, id="finish_reason"),
        pytest.param({"block_reason": "PROHIBITED_CONTENT"}, id="block_reason"),
    ],
)
def test_stream_chunk_builder_keeps_the_final_choices_provider_specific_fields(
    over_http: bool, reason_fields: Mapping[str, str]
) -> None:
    chunks: Final = _as_received(_google_reason_stream({"provider_specific_fields": dict(reason_fields)}), over_http)

    response: Final = stream_chunk_builder(chunks=list(chunks))

    assert response is not None
    assert response.choices[0].message.content == "Waves fold silver light."
    assert response.choices[0].finish_reason == "content_filter"
    assert getattr(response.choices[0], "provider_specific_fields", None) == reason_fields


@pytest.mark.parametrize("over_http", [False, True], ids=["chunk_objects", "chunk_dicts"])
def test_stream_chunk_builder_adds_no_choice_provider_specific_fields_when_no_chunk_carries_them(
    over_http: bool,
) -> None:
    response: Final = stream_chunk_builder(chunks=list(_as_received(_google_reason_stream({}), over_http)))

    assert response is not None
    assert response.choices[0].message.content == "Waves fold silver light."
    assert response.choices[0].finish_reason == "content_filter"
    assert getattr(response.choices[0], "provider_specific_fields", None) is None


_TWO_CHOICE_REASON_FIELDS: Final[Mapping[int, Mapping[str, str]]] = {
    0: {"native_finish_reason": "STOP"},
    1: {"native_finish_reason": "SAFETY"},
}


@pytest.mark.parametrize("over_http", [False, True], ids=["chunk_objects", "chunk_dicts"])
def test_stream_chunk_builder_keeps_each_choices_own_provider_specific_fields(over_http: bool) -> None:
    chunks: Final = tuple(
        ModelResponseStream(
            id="chatcmpl-two-reasons",
            created=1,
            model="gemini-3.8-flash",
            choices=[
                StreamingChoices(
                    index=index,
                    delta=Delta(content=f"choice {index}"),
                    finish_reason="stop" if index == 0 else "content_filter",
                    provider_specific_fields=dict(fields),
                )
            ],
        )
        for index, fields in _TWO_CHOICE_REASON_FIELDS.items()
    )

    response: Final = stream_chunk_builder(chunks=list(_as_received(chunks, over_http)))

    assert response is not None
    assert {
        choice.index: getattr(choice, "provider_specific_fields", None) for choice in response.choices
    } == _TWO_CHOICE_REASON_FIELDS


@pytest.mark.parametrize("over_http", [False, True], ids=["chunk_objects", "chunk_dicts"])
def test_stream_chunk_builder_keeps_the_last_chunks_provider_specific_fields(over_http: bool) -> None:
    chunks: Final = (
        ModelResponseStream(
            id="chatcmpl-later-reason",
            created=1,
            model="gemini-3.8-flash",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content="Waves fold ", role="assistant"),
                    provider_specific_fields={"native_finish_reason": "CONTINUATION"},
                )
            ],
        ),
        *_google_reason_stream({"provider_specific_fields": {"native_finish_reason": "SAFETY"}})[1:],
    )

    response: Final = stream_chunk_builder(chunks=list(_as_received(chunks, over_http)))

    assert response is not None
    assert getattr(response.choices[0], "provider_specific_fields", None) == {"native_finish_reason": "SAFETY"}


def test_anthropic_fallback_attempts_survive_stream_assembly():
    """Anthropic bills each server-side fallback attempt on its own, so a streamed call that ends in an unbilled
    refusal is only free when ``usage.iterations`` shows a single attempt. Dropping the list while reassembling
    the stream would zero the earlier attempts' charges."""
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import Choices, Message, ModelResponse

    attempt: Final = {"type": "message", "input_tokens": 1000, "output_tokens": 0}

    def _refusal_cost(iterations: list[dict[str, object]]) -> float:
        usage: Final = Usage(
            completion_tokens=0, prompt_tokens=1000 * len(iterations), total_tokens=1000 * len(iterations)
        )
        usage.iterations = iterations
        chunk: Final = ModelResponseStream(
            id="chatcmpl-1",
            created=1745513206,
            model="claude-opus-4-8",
            choices=[StreamingChoices(finish_reason="content_filter", index=0, delta=Delta(content=None))],
            usage=usage,
        )
        assembled: Final = ChunkProcessor(chunks=[chunk]).calculate_usage(
            chunks=[chunk], model="claude-opus-4-8", completion_output=""
        )
        response: Final = ModelResponse(
            model="claude-opus-4-8",
            choices=[
                Choices(
                    finish_reason="content_filter",
                    message=Message(content=None, provider_specific_fields={"stop_reason": "refusal"}),
                )
            ],
            usage=assembled,
        )
        return completion_cost(completion_response=response, model="claude-opus-4-8", custom_llm_provider="anthropic")

    assert _refusal_cost([attempt]) == 0
    assert _refusal_cost([attempt, attempt]) > 0


def _provider_fields_chunk(provider_specific_fields: dict[str, object]) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-1",
        created=1,
        model="gemini-4-argon",
        choices=[
            StreamingChoices(
                index=0, delta=Delta(role="assistant", content="", provider_specific_fields=provider_specific_fields)
            )
        ],
    )


def test_rebuilt_gemini_stream_keeps_every_signature_and_the_whole_server_side_tool_invocation():
    """Live on 2026-12-17, Gemini answered a replayed stream with 400 "Corrupted tool call context" when the
    rebuilt message kept only the last chunk's signature and the toolResponse half of the invocation."""
    rebuilt = stream_chunk_builder(
        chunks=[
            _provider_fields_chunk(
                {
                    "thought_signatures": ["call-signature"],
                    "server_side_tool_invocations": [
                        {"id": "call_1", "tool_type": "MEDIA_PROCESSING", "args": None, "thought_signature": "call-sig"}
                    ],
                }
            ),
            _provider_fields_chunk(
                {
                    "thought_signatures": ["response-signature"],
                    "server_side_tool_invocations": [
                        {
                            "id": "call_1",
                            "tool_type": None,
                            "response": None,
                            "response_thought_signature": "response-sig",
                        }
                    ],
                }
            ),
            _provider_fields_chunk({"thought_signatures": ["answer-signature"]}),
        ]
    )

    assert rebuilt.choices[0].message.provider_specific_fields == {
        "thought_signatures": ["call-signature", "response-signature", "answer-signature"],
        "server_side_tool_invocations": [
            {
                "id": "call_1",
                "tool_type": "MEDIA_PROCESSING",
                "args": None,
                "thought_signature": "call-sig",
                "response": None,
                "response_thought_signature": "response-sig",
            }
        ],
    }


def _logprob_entry(token: str, logprob: float) -> dict[str, object]:
    return {"token": token, "logprob": logprob, "bytes": None, "top_logprobs": []}


def _logprobs_chunk(index: int, token: str, logprobs: object) -> dict[str, object]:
    choice: Final = {
        "index": index,
        "delta": {"role": "assistant", "content": token},
        "logprobs": logprobs,
        "finish_reason": None,
    }
    return {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o", "choices": [choice]}


def test_rebuilt_chat_stream_keeps_the_logprobs_of_every_chunk() -> None:
    rebuilt: Final = stream_chunk_builder(
        [
            _logprobs_chunk(0, "Yes", {"content": [_logprob_entry("Yes", -0.1)]}),
            _logprobs_chunk(0, " sure", {"content": [_logprob_entry(" sure", -0.7)]}),
            _logprobs_chunk(0, "", None),
        ]
    )

    assert rebuilt.choices[0].message.content == "Yes sure"
    assert rebuilt.choices[0].logprobs.model_dump() == {
        "content": [_logprob_entry("Yes", -0.1), _logprob_entry(" sure", -0.7)],
        "refusal": None,
    }


def test_rebuilt_chat_stream_keeps_each_choice_its_own_logprobs() -> None:
    rebuilt: Final = stream_chunk_builder(
        [
            _logprobs_chunk(0, "Yes", {"content": [_logprob_entry("Yes", -0.1)]}),
            _logprobs_chunk(1, "No", {"content": [_logprob_entry("No", -0.9)]}),
            _logprobs_chunk(0, " sure", {"content": [_logprob_entry(" sure", -0.7)]}),
        ]
    )

    assert [choice.logprobs.model_dump()["content"] for choice in rebuilt.choices] == [
        [_logprob_entry("Yes", -0.1), _logprob_entry(" sure", -0.7)],
        [_logprob_entry("No", -0.9)],
    ]


def test_rebuilt_chat_stream_joins_refusal_logprobs() -> None:
    rebuilt: Final = stream_chunk_builder(
        [
            _logprobs_chunk(0, "", {"content": None, "refusal": [_logprob_entry("I", -0.2)]}),
            _logprobs_chunk(0, "", {"content": None, "refusal": [_logprob_entry(" can't", -0.3)]}),
        ]
    )

    assert rebuilt.choices[0].logprobs.model_dump() == {
        "content": None,
        "refusal": [_logprob_entry("I", -0.2), _logprob_entry(" can't", -0.3)],
    }


@pytest.mark.parametrize("logprobs", [None, {"content": []}, {"content": None}])
def test_rebuilt_chat_stream_without_token_logprobs_has_no_logprobs(logprobs: object) -> None:
    rebuilt: Final = stream_chunk_builder([_logprobs_chunk(0, "Yes", logprobs), _logprobs_chunk(0, " sure", logprobs)])

    assert rebuilt.choices[0].message.content == "Yes sure"
    assert getattr(rebuilt.choices[0], "logprobs", None) is None


def test_rebuilt_chat_stream_a_guardrail_may_rewrite_has_no_logprobs() -> None:
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "q"}],
        stream=True,
        call_type="acompletion",
        start_time=None,
        litellm_call_id="call",
        function_id="fn",
    )
    logging_obj.drops_stream_token_ids = True

    rebuilt: Final = stream_chunk_builder(
        [
            _logprobs_chunk(0, "Yes", {"content": [_logprob_entry("Yes", -0.1)]}),
            _logprobs_chunk(0, " sure", {"content": [_logprob_entry(" sure", -0.7)]}),
        ],
        logging_obj=logging_obj,
    )

    assert rebuilt.choices[0].message.content == "Yes sure"
    assert getattr(rebuilt.choices[0], "logprobs", None) is None


class _GuardrailReplayingACopy(CustomGuardrail):
    pass


class _CallbackRewritingTheStream(CustomLogger):
    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
        async for chunk in response:
            yield chunk


class _CallbackRewritingEachChunk(CustomLogger):
    async def async_post_call_streaming_hook(self, user_api_key_dict, response):
        return response


class _CallbackRewritingTheReply(CustomLogger):
    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        return response


@pytest.mark.parametrize(
    "callback",
    [
        _GuardrailReplayingACopy(guardrail_name="mask"),
        _CallbackRewritingTheStream(),
        _CallbackRewritingEachChunk(),
        _CallbackRewritingTheReply(),
    ],
    ids=lambda callback: type(callback).__name__,
)
def test_rebuilt_chat_stream_has_no_logprobs_while_a_callback_that_can_rewrite_replies_is_registered(
    monkeypatch: pytest.MonkeyPatch, callback: CustomLogger
) -> None:
    from litellm.llms.base_llm.base_model_iterator import convert_model_response_to_streaming

    monkeypatch.setattr(litellm, "callbacks", [callback])

    masked: Final = _masked(_rebuilt_yes_sure())
    replayed_copy: Final = convert_model_response_to_streaming(litellm.ModelResponse(**masked.model_dump()))

    assert replayed_copy.choices[0].delta.content == "<MASKED>"
    assert getattr(replayed_copy.choices[0], "logprobs", None) is None


@pytest.mark.parametrize(
    "callback", [CustomLogger(), ResponsesIDSecurity()], ids=lambda callback: type(callback).__name__
)
def test_rebuilt_chat_stream_keeps_logprobs_beside_a_logger_and_a_hook_litellm_ships(
    monkeypatch: pytest.MonkeyPatch, callback: CustomLogger
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [callback])

    assert [entry.token for entry in _rebuilt_yes_sure().choices[0].logprobs.content] == ["Yes", " sure"]


def _rebuilt_yes_sure() -> litellm.ModelResponse:
    return stream_chunk_builder(
        [
            _logprobs_chunk(0, "Yes", {"content": [_logprob_entry("Yes", -0.1)]}),
            _logprobs_chunk(0, " sure", {"content": [_logprob_entry(" sure", -0.7)]}),
        ]
    )


def _masked(response: litellm.ModelResponse) -> litellm.ModelResponse:
    choice: Final = response.choices[0]
    message: Final = choice.message.model_copy(update={"content": "<MASKED>"})
    return response.model_copy(update={"choices": [choice.model_copy(update={"message": message})]})


def test_rebuilt_logprobs_are_not_replayed_as_a_stream_whose_text_may_have_been_rewritten() -> None:
    from litellm.llms.base_llm.base_model_iterator import convert_model_response_to_streaming

    replayed: Final = convert_model_response_to_streaming(_masked(_rebuilt_yes_sure()))

    assert replayed.choices[0].delta.content == "<MASKED>"
    assert getattr(replayed.choices[0], "logprobs", None) is None


def test_rebuilt_logprobs_read_back_from_a_cache_are_replayed_as_a_stream() -> None:
    from litellm.llms.base_llm.base_model_iterator import convert_model_response_to_streaming

    cached: Final = litellm.ModelResponse(**json.loads(_rebuilt_yes_sure().model_dump_json()))

    replayed: Final = convert_model_response_to_streaming(cached)

    assert replayed.choices[0].logprobs.model_dump()["content"] == [
        _logprob_entry("Yes", -0.1),
        _logprob_entry(" sure", -0.7),
    ]
