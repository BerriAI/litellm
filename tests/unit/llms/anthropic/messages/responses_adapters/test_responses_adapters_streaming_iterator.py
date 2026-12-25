"""
Tests for AnthropicResponsesStreamWrapper
(litellm/llms/anthropic/messages/responses_adapters/streaming_iterator.py)
"""

import asyncio
import datetime
import itertools
import json
import os
import sys
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Annotated, Final, Literal, NamedTuple
from unittest.mock import Mock

import anyio
import httpx
import pytest
import respx
from openai.types.responses import ResponseFunctionWebSearch
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../..")))

import litellm
from litellm.exceptions import MidStreamFallbackError
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.hidden_params import get_hidden_params
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    encrypted_reasoning_signature,
)
from litellm.llms.anthropic.messages.native.streaming_iterator import aclose_superseded_attempt
from litellm.llms.anthropic.messages.native.utils import INCOMPLETE_STREAM_ERROR_MESSAGE
from litellm.llms.anthropic.messages.responses_adapters.streaming_iterator import (
    AnthropicResponsesSSEByteStream,
    AnthropicResponsesStreamWrapper,
)
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.responses.litellm_completion_transformation.streaming_iterator import LiteLLMCompletionStreamingIterator
from litellm.responses.mcp.mcp_streaming_iterator import MCPEnhancedStreamingIterator
from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator, SyncResponsesAPIStreamingIterator
from litellm.router_rust.invoke.streaming import FallbackResponsesStreamWrapper
from litellm.types.llms.openai import ResponseFailedEvent, ResponsesAPIResponse
from litellm.types.responses.main import build_web_search_call
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices


def _process_all(events: list, web_search_requested: bool = False) -> list:
    wrapper = AnthropicResponsesStreamWrapper(
        responses_stream=None, model="m", web_search_requested=web_search_requested
    )
    for event in events:
        wrapper._process_event(event)
    return list(wrapper._chunk_queue)


def _drain_async(events: list) -> list:
    async def _gen():
        for event in events:
            yield event

    async def _run() -> list:
        wrapper = AnthropicResponsesStreamWrapper(responses_stream=_gen(), model="m")
        return [chunk async for chunk in wrapper]

    return asyncio.run(_run())


def _drain_sync_upstream(events: list) -> list:
    async def _run() -> list:
        wrapper = AnthropicResponsesStreamWrapper(responses_stream=iter(events), model="m")
        return [chunk async for chunk in wrapper]

    return asyncio.run(_run())


class TestMessageStartEmittedExactlyOnce:
    """The ``__anext__`` fallback emits ``message_start`` before consuming the
    stream, so ``_process_event`` must not emit a second one when
    ``response.created`` later arrives. Two ``message_start`` events (byte
    identical, same id) break strict Anthropic SDK clients (e.g. Claude Code)
    with 'Content block is not a thinking block' once thinking blocks follow."""

    def test_response_created_does_not_duplicate_message_start(self):
        chunks = _drain_async(
            [
                {"type": "response.created"},
                {"type": "response.output_text.delta", "item_id": "m1", "delta": "hi"},
            ]
        )
        message_starts = [c for c in chunks if c["type"] == "message_start"]
        assert len(message_starts) == 1

    def test_message_start_is_first_event(self):
        chunks = _drain_async([{"type": "response.created"}])
        assert chunks[0]["type"] == "message_start"

    def test_sync_upstream_iterator_is_consumed(self):
        chunks = _drain_sync_upstream(
            [
                {"type": "response.created"},
                {"type": "response.output_text.delta", "item_id": "m1", "delta": "hi"},
            ]
        )
        assert any(chunk.get("delta", {}).get("text") == "hi" for chunk in chunks)


class TestProcessEventResponseCreatedGuard:
    """``_process_event`` must emit ``message_start`` exactly once even if
    ``response.created`` arrives more than once. The guard mirrors the
    ``__anext__`` fallback's ``_sent_message_start`` flag, so a direct caller
    and the async fallback can never double-emit. This also exercises the
    guard's emit-branch, which the async path never reaches because the
    fallback sets the flag before the upstream stream is consumed."""

    def test_first_response_created_emits_message_start(self):
        chunks = _process_all([{"type": "response.created"}])
        assert len(chunks) == 1
        assert chunks[0]["type"] == "message_start"
        assert chunks[0]["message"]["model"] == "m"

    def test_second_response_created_is_skipped(self):
        chunks = _process_all([{"type": "response.created"}, {"type": "response.created"}])
        message_starts = [c for c in chunks if c["type"] == "message_start"]
        assert len(message_starts) == 1


class TestReasoningItemWithoutSummaryText:
    """Regression: a reasoning item whose summary never produces text must not
    surface as a thinking content block.

    OpenAI emits ``response.output_item.added`` with ``type: "reasoning"`` on
    every reasoning turn, but only emits
    ``response.reasoning_summary_text.delta`` when a summary was requested and
    the model actually produced one. Eagerly opening the block on
    ``output_item.added`` left ``{"type": "thinking", "thinking": ""}`` in the
    assistant turn, which clients persist in their session transcript. Replaying
    that transcript against an Anthropic model (what ``claude --resume`` does
    once the resumed session falls back to the default Anthropic model) fails
    with::

        400 invalid_request_error - messages.2.content.0.thinking:
        each thinking block must contain thinking

    So the thinking block is opened on the first non-empty summary delta.
    """

    @staticmethod
    def _gpt_turn(reasoning_summary_deltas: list, encrypted_content: str | None = None) -> list:
        return [
            {"type": "response.created"},
            {"type": "response.output_item.added", "item": {"type": "reasoning", "id": "rs_1"}},
            *(
                {"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "delta": delta}
                for delta in reasoning_summary_deltas
            ),
            {
                "type": "response.output_item.done",
                "item": {"type": "reasoning", "id": "rs_1", "encrypted_content": encrypted_content},
            },
            {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}},
            {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hello"},
            {"type": "response.output_item.done", "item": {"type": "message", "id": "msg_1"}},
            {"type": "response.completed"},
        ]

    def test_reasoning_without_summary_emits_no_thinking_block(self):
        chunks = _drain_async(self._gpt_turn(reasoning_summary_deltas=[]))

        assert not [
            c for c in chunks if c["type"] == "content_block_start" and c["content_block"]["type"] == "thinking"
        ]
        assert [(c["type"], c.get("index")) for c in chunks[1:]] == [
            ("content_block_start", 0),
            ("content_block_delta", 0),
            ("content_block_stop", 0),
            ("message_delta", None),
            ("message_stop", None),
        ]
        assert chunks[1]["content_block"] == {"type": "text", "text": ""}

    def test_reasoning_with_only_empty_summary_deltas_emits_no_thinking_block(self):
        chunks = _drain_async(self._gpt_turn(reasoning_summary_deltas=["", ""]))

        assert not [c for c in chunks if c["type"] == "content_block_delta" and c["delta"]["type"] == "thinking_delta"]
        assert not [
            c for c in chunks if c["type"] == "content_block_start" and c["content_block"]["type"] == "thinking"
        ]

    def test_reasoning_with_summary_text_still_emits_a_thinking_block(self):
        chunks = _drain_async(self._gpt_turn(reasoning_summary_deltas=["Weigh", "ing options"]))

        assert [(c["type"], c.get("index")) for c in chunks[1:]] == [
            ("content_block_start", 0),
            ("content_block_delta", 0),
            ("content_block_delta", 0),
            ("content_block_delta", 0),
            ("content_block_stop", 0),
            ("content_block_start", 1),
            ("content_block_delta", 1),
            ("content_block_stop", 1),
            ("message_delta", None),
            ("message_stop", None),
        ]
        assert chunks[1]["content_block"] == {"type": "thinking", "thinking": "", "signature": ""}
        assert "".join(c["delta"]["thinking"] for c in chunks[2:4]) == "Weighing options"

    def test_the_reasoning_item_id_is_never_streamed_as_a_signature(self):
        """A stand-in signature would be replayed as a real one, so the block closes with an empty one."""
        chunks = _drain_async(self._gpt_turn(reasoning_summary_deltas=["Weighing options"]))

        signature_deltas: Final = [c for c in chunks if c.get("delta", {}).get("type") == "signature_delta"]
        assert [(c["index"], c["delta"]["signature"]) for c in signature_deltas] == [(0, "")]
        assert chunks[chunks.index(signature_deltas[0]) + 1] == {"type": "content_block_stop", "index": 0}


class TestRawReasoningTextIsStreamedAsThinking:
    """Servers that return a reasoning item's raw text (vLLM and OpenRouter for gpt-oss)
    stream it as ``response.reasoning_text.delta`` instead of a summary."""

    def test_reasoning_text_deltas_become_one_closed_thinking_block(self):
        chunks: Final = _drain_async(
            [
                {"type": "response.created"},
                {"type": "response.output_item.added", "item": {"type": "reasoning", "id": "rs_1"}},
                {"type": "response.reasoning_text.delta", "item_id": "rs_1", "content_index": 0, "delta": "17*23"},
                {"type": "response.reasoning_text.delta", "item_id": "rs_1", "content_index": 0, "delta": " is 391."},
                {"type": "response.output_item.done", "item": {"type": "reasoning", "id": "rs_1"}},
                {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}},
                {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "391"},
                {"type": "response.output_item.done", "item": {"type": "message", "id": "msg_1"}},
                {"type": "response.completed"},
            ]
        )

        assert [(c["type"], c.get("index"), c.get("content_block") or c.get("delta")) for c in chunks[1:-2]] == [
            ("content_block_start", 0, {"type": "thinking", "thinking": "", "signature": ""}),
            ("content_block_delta", 0, {"type": "thinking_delta", "thinking": "17*23"}),
            ("content_block_delta", 0, {"type": "thinking_delta", "thinking": " is 391."}),
            ("content_block_delta", 0, {"type": "signature_delta", "signature": ""}),
            ("content_block_stop", 0, None),
            ("content_block_start", 1, {"type": "text", "text": ""}),
            ("content_block_delta", 1, {"type": "text_delta", "text": "391"}),
            ("content_block_stop", 1, None),
        ]

    def test_a_whole_reasoning_item_without_deltas_becomes_one_closed_thinking_block(self):
        reasoning_item: Final = {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": "Just answer 391."}],
            "encrypted_content": None,
        }
        chunks: Final = _drain_async(
            [
                {"type": "response.created"},
                {"type": "response.output_item.added", "item": reasoning_item},
                {"type": "response.output_item.done", "item": reasoning_item},
                {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}},
                {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "391"},
                {"type": "response.output_item.done", "item": {"type": "message", "id": "msg_1"}},
                {"type": "response.completed"},
            ]
        )

        assert [(c["type"], c.get("index"), c.get("content_block") or c.get("delta")) for c in chunks[1:-2]] == [
            ("content_block_start", 0, {"type": "thinking", "thinking": "", "signature": ""}),
            ("content_block_delta", 0, {"type": "thinking_delta", "thinking": "Just answer 391."}),
            ("content_block_delta", 0, {"type": "signature_delta", "signature": ""}),
            ("content_block_stop", 0, None),
            ("content_block_start", 1, {"type": "text", "text": ""}),
            ("content_block_delta", 1, {"type": "text_delta", "text": "391"}),
            ("content_block_stop", 1, None),
        ]


_ENCRYPTED_REASONING = "gAAAAABp_encrypted_reasoning_bytes_only_openai_can_read"


class TestEncryptedReasoningIsStreamedForReplay:
    """Regression for https://github.com/BerriAI/litellm/issues/40288.

    The client echoes a thinking block's signature (or a redacted block's data) back on the
    next turn, so the item's ``encrypted_content`` has to reach it through one of those.
    """

    def test_encrypted_content_is_streamed_as_the_signature_before_the_block_closes(self):
        chunks = _drain_async(
            TestReasoningItemWithoutSummaryText._gpt_turn(
                reasoning_summary_deltas=["Weighing options"], encrypted_content=_ENCRYPTED_REASONING
            )
        )

        assert [(c["type"], c.get("index"), c.get("delta", {}).get("type")) for c in chunks[1:5]] == [
            ("content_block_start", 0, None),
            ("content_block_delta", 0, "thinking_delta"),
            ("content_block_delta", 0, "signature_delta"),
            ("content_block_stop", 0, None),
        ]
        assert chunks[3]["delta"]["signature"] == encrypted_reasoning_signature(_ENCRYPTED_REASONING)

    def test_reasoning_without_summary_streams_a_redacted_thinking_block(self):
        chunks = _drain_async(
            TestReasoningItemWithoutSummaryText._gpt_turn(
                reasoning_summary_deltas=[], encrypted_content=_ENCRYPTED_REASONING
            )
        )

        assert [(c["type"], c.get("index")) for c in chunks[1:]] == [
            ("content_block_start", 0),
            ("content_block_stop", 0),
            ("content_block_start", 1),
            ("content_block_delta", 1),
            ("content_block_stop", 1),
            ("message_delta", None),
            ("message_stop", None),
        ]
        assert chunks[1]["content_block"] == {
            "type": "redacted_thinking",
            "data": encrypted_reasoning_signature(_ENCRYPTED_REASONING),
        }

    def test_summary_parts_are_separated_inside_the_one_thinking_block(self):
        """Two summary parts read as two paragraphs, not as one run-on sentence."""
        events = [
            {"type": "response.created"},
            {"type": "response.output_item.added", "item": {"type": "reasoning", "id": "rs_1"}},
            {"type": "response.reasoning_summary_part.added", "item_id": "rs_1", "summary_index": 0},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "delta": "First."},
            {"type": "response.reasoning_summary_part.added", "item_id": "rs_1", "summary_index": 1},
            {"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "delta": "Second."},
            {"type": "response.output_item.done", "item": {"type": "reasoning", "id": "rs_1"}},
        ]
        chunks = _process_all(events)

        thinking = "".join(c["delta"]["thinking"] for c in chunks if c.get("delta", {}).get("type") == "thinking_delta")
        assert thinking == "First.\n\nSecond."
        assert [c["type"] for c in chunks].count("content_block_start") == 1


class TestToolUseBlockClosedExactlyOnce:
    """Regression for https://github.com/BerriAI/litellm/issues/37273.

    With ``custom_llm_provider: openai`` + ``use_chat_completions_api: true``,
    ``/v1/messages`` streams through ``LiteLLMCompletionStreamingIterator``,
    which ends a tool-call turn with two ``response.output_item.done`` events:
    one for the function_call item (id = call_id) and one for a synthetic
    message item whose id is the upstream chatcmpl id and was never opened as a
    content block. Resolving that unknown item id to ``_current_block_index``
    closed the tool_use block a second time::

        content_block_start[0](tool_use) -> content_block_stop[0]
        -> content_block_stop[0] -> message_delta(stop_reason=tool_use)

    Anthropic SDK clients (e.g. Claude Code) materialize one tool_use block per
    ``content_block_stop``, so the tool executed twice. An ``output_item.done``
    for an item that never opened a block must emit nothing.
    """

    @staticmethod
    def _chat_completions_bridge_tool_turn() -> list[dict[str, object]]:
        return [
            {"type": "response.created"},
            {
                "type": "response.output_item.added",
                "item": {"type": "function_call", "id": "call_1", "call_id": "call_1", "name": "get_weather"},
            },
            {"type": "response.function_call_arguments.delta", "item_id": "call_1", "delta": '{"city": "'},
            {"type": "response.function_call_arguments.delta", "item_id": "call_1", "delta": 'Tokyo"}'},
            {
                "type": "response.function_call_arguments.done",
                "item_id": "call_1",
                "arguments": '{"city": "Tokyo"}',
            },
            {
                "type": "response.output_item.done",
                "item": {"type": "function_call", "id": "call_1", "call_id": "call_1", "status": "completed"},
            },
            {
                "type": "response.output_item.done",
                "item": {"type": "message", "id": "chatcmpl-123", "status": "completed"},
            },
            {"type": "response.completed"},
        ]

    def test_one_content_block_stop_per_content_block_start(self):
        chunks = _drain_async(self._chat_completions_bridge_tool_turn())

        starts = [c["index"] for c in chunks if c["type"] == "content_block_start"]
        stops = [c["index"] for c in chunks if c["type"] == "content_block_stop"]
        assert starts == [0]
        assert stops == [0]

    def test_tool_turn_event_order(self):
        chunks = _drain_async(self._chat_completions_bridge_tool_turn())

        assert [(c["type"], c.get("index")) for c in chunks] == [
            ("message_start", None),
            ("content_block_start", 0),
            ("content_block_delta", 0),
            ("content_block_delta", 0),
            ("content_block_stop", 0),
            ("message_delta", None),
            ("message_stop", None),
        ]
        assert chunks[1]["content_block"] == {
            "type": "tool_use",
            "id": "call_1",
            "name": "get_weather",
            "input": {},
        }


class TestProcessEventTextDeltaWithoutOutputItemAdded:
    """Streams that skip response.output_item.added (e.g. LMStudio) must still
    open a text block before any delta and never emit index -1."""

    def test_process_event_synthesizes_content_block_start_before_delta(self):
        chunks = _process_all(
            [
                {"type": "response.output_text.delta", "item_id": "i1", "delta": "Hel"},
                {"type": "response.output_text.delta", "item_id": "i1", "delta": "lo"},
            ]
        )
        assert [c["type"] for c in chunks] == [
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
        ]
        assert chunks[0]["content_block"] == {"type": "text", "text": ""}
        assert [c["index"] for c in chunks] == [0, 0, 0]
        assert chunks[1]["delta"] == {"type": "text_delta", "text": "Hel"}

    def test_process_event_delta_without_item_id_never_yields_negative_index(self):
        chunks = _process_all([{"type": "response.output_text.delta", "delta": "Hi"}])
        assert [(c["type"], c["index"]) for c in chunks] == [
            ("content_block_start", 0),
            ("content_block_delta", 0),
        ]

    def test_process_event_unregistered_item_id_opens_new_text_block(self):
        chunks = _process_all(
            [
                {
                    "type": "response.output_item.added",
                    "item": {"type": "reasoning", "id": "rs_1"},
                },
                {"type": "response.reasoning_summary_text.delta", "item_id": "rs_1", "delta": "hm"},
                {"type": "response.output_text.delta", "item_id": "m1", "delta": "Hi"},
            ]
        )
        assert chunks[2]["type"] == "content_block_start"
        assert chunks[2]["content_block"] == {"type": "text", "text": ""}
        assert [c["index"] for c in chunks[2:]] == [1, 1]

    def test_process_event_registered_item_id_does_not_synthesize_start(self):
        chunks = _process_all(
            [
                {
                    "type": "response.output_item.added",
                    "item": {"type": "message", "id": "m1"},
                },
                {"type": "response.output_text.delta", "item_id": "m1", "delta": "Hi"},
            ]
        )
        assert [(c["type"], c["index"]) for c in chunks] == [
            ("content_block_start", 0),
            ("content_block_delta", 0),
        ]


class TestResponseCompletedUsage:
    """The Anthropic ``message_delta`` usage must report cache reads/writes and
    exclude them from ``input_tokens``, so spend is not billed at the uncached
    input rate."""

    def test_response_completed_usage_carries_cache_tokens(self):
        from litellm.types.llms.openai import ResponseAPIUsage

        response = SimpleNamespace(
            status="completed",
            output=[],
            usage=ResponseAPIUsage(
                input_tokens=4017,
                input_tokens_details={"cached_tokens": 4004, "cache_write_tokens": 10},
                output_tokens=5,
                total_tokens=4022,
            ),
        )
        chunks = _process_all([{"type": "response.completed", "response": response}])
        message_delta = next(c for c in chunks if c["type"] == "message_delta")
        assert message_delta["usage"] == {
            "input_tokens": 3,
            "output_tokens": 5,
            "cache_creation_input_tokens": 10,
            "cache_read_input_tokens": 4004,
        }


_BRIDGED_PROMPT: Final = "What is the capital of France?"
_BRIDGED_REPLY: Final = "The capital of France is Paris."


def _bridged_responses_sse(usage: Mapping[str, object]) -> bytes:
    response: Final = {
        "id": "resp_bridged",
        "object": "response",
        "created_at": 1,
        "model": "gpt-4o-mini",
        "output": [],
    }
    events: Final = (
        {"type": "response.created", "sequence_number": 0, "response": {**response, "status": "in_progress"}},
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": _BRIDGED_REPLY,
        },
        {
            "type": "response.completed",
            "sequence_number": 2,
            "response": {**response, "status": "completed", "usage": usage},
        },
    )
    return b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events)


@pytest.mark.parametrize(
    ("usage", "served"),
    [
        ({"input_tokens": 12, "output_tokens": None, "total_tokens": 30}, lambda estimated_output: (12, 18)),
        ({"input_tokens": "many", "output_tokens": 6, "total_tokens": 30}, lambda estimated_output: (24, 6)),
        (
            {"input_tokens": 12, "output_tokens": 2.5, "total_tokens": None},
            lambda estimated_output: (12, estimated_output),
        ),
    ],
    ids=["null_output_with_total", "unparseable_input_with_total", "fractional_output_without_total"],
)
async def test_messages_stream_bridged_to_the_responses_api_serves_missing_usage_counts_filled(
    usage: Mapping[str, object], served: Callable[[int], tuple[int, int]]
) -> None:
    estimated_output: Final = litellm.token_counter(
        model="gpt-4o-mini", text=_BRIDGED_REPLY, count_response_tokens=True
    )
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": _BRIDGED_PROMPT}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="bridged-messages-usage",
        function_id="bridged-messages-usage",
    )
    responses_stream: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200, content=_bridged_responses_sse(usage)),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"model": "gpt-4o-mini", "input": _BRIDGED_PROMPT},
        custom_llm_provider="openai",
    )
    bridge: Final = AnthropicResponsesStreamWrapper(responses_stream=responses_stream, model="gpt-4o-mini")

    delta_usages: Final = [
        as_str_mapping(chunk.get("usage")) or {} async for chunk in bridge if chunk.get("type") == "message_delta"
    ]

    assert estimated_output > 0
    assert [(delta_usage.get("input_tokens"), delta_usage.get("output_tokens")) for delta_usage in delta_usages] == [
        served(estimated_output)
    ]


class TestRefusalStreamEvents:
    def test_refusal_event_sequence_emits_refusal_text_and_stop_details(self):
        response = SimpleNamespace(
            status="completed",
            output=[{"type": "message", "content": [{"type": "refusal", "refusal": "I cannot fulfill this."}]}],
            usage=None,
        )
        chunks = _process_all(
            [
                {"type": "response.created"},
                {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}},
                {"type": "response.refusal.delta", "item_id": "msg_1", "delta": "I cannot fulfill this."},
                {"type": "response.output_item.done", "item": {"type": "message", "id": "msg_1"}},
                {"type": "response.completed", "response": response},
            ]
        )
        assert [chunk["type"] for chunk in chunks] == [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
        assert chunks[2]["delta"] == {"type": "text_delta", "text": "I cannot fulfill this."}
        assert chunks[4]["delta"] == {
            "stop_reason": "refusal",
            "stop_sequence": None,
            "stop_details": {
                "type": "refusal",
                "category": None,
                "explanation": "I cannot fulfill this.",
            },
        }

    def test_response_completed_with_refusal_sets_stop_reason_refusal(self):
        response = SimpleNamespace(
            status="completed",
            output=[{"type": "message", "content": [{"type": "refusal", "refusal": "Policy violation"}]}],
            usage=None,
        )
        chunks = _process_all([{"type": "response.completed", "response": response}])
        message_delta = next(c for c in chunks if c["type"] == "message_delta")
        assert message_delta["delta"]["stop_reason"] == "refusal"

    def test_incomplete_status_takes_precedence_over_refusal(self):
        response = SimpleNamespace(
            status="incomplete",
            output=[{"type": "message", "content": [{"type": "refusal", "refusal": "Partial refusal"}]}],
            usage=None,
        )
        chunks = _process_all([{"type": "response.incomplete", "response": response}])
        message_delta = next(c for c in chunks if c["type"] == "message_delta")
        assert message_delta["delta"]["stop_reason"] == "max_tokens"
        assert "stop_details" not in message_delta["delta"]


def _collect(stream) -> list:
    async def _run() -> list:
        wrapper = AnthropicResponsesStreamWrapper(responses_stream=stream, model="m")
        return [chunk async for chunk in wrapper]

    return asyncio.run(_run())


class TestUpstreamFailureEndsStreamWithErrorEvent:
    """A provider failure must reach the Anthropic client as an ``error`` event that
    ends the stream, never as a fabricated ``end_turn`` or a silent close."""

    def test_response_failed_event_emits_error_event_and_stops_pulling_upstream(self):
        failed = SimpleNamespace(
            status="failed",
            output=[],
            usage=None,
            error={"code": "rate_limit_exceeded", "message": "Rate limit reached for gpt-5.5, try again in 20s."},
        )

        async def _gen():
            yield {"type": "response.created"}
            yield {"type": "response.failed", "response": failed}
            raise AssertionError("upstream was pulled again after the failure")

        async def _run() -> list:
            wrapper = AnthropicResponsesStreamWrapper(responses_stream=_gen(), model="m")
            return [frame async for frame in wrapper.async_anthropic_sse_wrapper()]

        frames = asyncio.run(_run())
        assert [frame.split(b"\n", 1)[0] for frame in frames] == [b"event: message_start", b"event: error"]
        error_payload = json.loads(frames[1].split(b"data: ", 1)[1])
        assert error_payload["type"] == "error"
        assert error_payload["error"] == {
            "type": "rate_limit_error",
            "message": "Rate limit reached for gpt-5.5, try again in 20s.",
        }

    def test_raised_mid_stream_fallback_error_is_unwrapped_to_the_provider_failure(self):
        rate_limit = litellm.RateLimitError(message="You have no credits remaining.", llm_provider="openai", model="m")
        wrapped = MidStreamFallbackError(
            message=str(rate_limit),
            model="m",
            llm_provider="openai",
            original_exception=rate_limit,
            is_pre_first_chunk=True,
        )

        async def _gen():
            yield {"type": "response.created"}
            raise wrapped

        chunks = _collect(_gen())
        assert [chunk["type"] for chunk in chunks] == ["message_start", "error"]
        assert chunks[1]["error"] == {"type": "rate_limit_error", "message": rate_limit.message}

    def test_sync_upstream_transport_error_after_content_becomes_api_error_event(self):
        def _events():
            yield {"type": "response.created"}
            yield {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}}
            yield {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hi"}
            raise ConnectionResetError("Response payload is not completed")

        chunks = _collect(_events())
        assert [chunk["type"] for chunk in chunks] == [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "error",
        ]
        assert chunks[-1]["error"] == {"type": "api_error", "message": "Response payload is not completed"}

    def test_error_event_message_is_redacted_before_it_reaches_the_client(self):
        async def _gen():
            yield {"type": "response.created"}
            raise RuntimeError("upstream failed with key sk-proj-abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJ")

        chunks = _collect(_gen())
        assert chunks[-1]["type"] == "error"
        assert "sk-proj-" not in chunks[-1]["error"]["message"]
        assert chunks[-1]["error"]["message"].startswith("upstream failed with key")

    @pytest.mark.parametrize(
        ("raised", "expected_error"),
        [
            (
                MidStreamFallbackError(message="boom", model="m", llm_provider="openai"),
                {"type": "api_error", "message": "litellm.MidStreamFallbackError: boom"},
            ),
            (
                type("StringStatusError", (Exception,), {"status_code": "429"})("throttled"),
                {"type": "rate_limit_error", "message": "throttled"},
            ),
            (
                type("NonErrorStatusError", (Exception,), {"status_code": 200})("odd status"),
                {"type": "api_error", "message": "odd status"},
            ),
        ],
        ids=["mid-stream-fallback-without-original", "digit-string-status", "status-outside-4xx-5xx"],
    )
    def test_raised_failure_status_is_normalized_into_the_error_type(self, raised, expected_error):
        async def _gen():
            yield {"type": "response.created"}
            raise raised

        chunks = _collect(_gen())
        assert [chunk["type"] for chunk in chunks] == ["message_start", "error"]
        assert chunks[1]["error"] == expected_error

    def test_pydantic_response_failed_event_is_mapped_like_a_dict_event(self):
        failed = ResponsesAPIResponse(
            id="resp_1",
            created_at=1,
            error={"code": "server_error", "message": "The server had an error while processing your request."},
            status="failed",
            output=[],
            model="m",
            object="response",
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        )

        async def _gen():
            yield {"type": "response.created"}
            yield ResponseFailedEvent(type="response.failed", response=failed)

        chunks = _collect(_gen())
        assert [chunk["type"] for chunk in chunks] == ["message_start", "error"]
        assert chunks[1]["error"] == {
            "type": "api_error",
            "message": "The server had an error while processing your request.",
        }

    def test_upstream_ending_without_a_terminal_event_is_an_error_not_a_silent_close(self):
        async def _gen():
            yield {"type": "response.created"}
            yield {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}}
            yield {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hi"}

        chunks = _collect(_gen())
        assert [chunk["type"] for chunk in chunks] == [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "error",
        ]
        assert chunks[-1]["error"] == {"type": "api_error", "message": INCOMPLETE_STREAM_ERROR_MESSAGE}

    def test_sync_upstream_ending_before_any_event_is_an_error_not_a_silent_close(self):
        chunks = _collect(iter(()))
        assert [chunk["type"] for chunk in chunks] == ["message_start", "error"]
        assert chunks[1]["error"] == {"type": "api_error", "message": INCOMPLETE_STREAM_ERROR_MESSAGE}


def _text_then_completed() -> Iterator[Mapping[str, object]]:
    yield {"type": "response.created"}
    yield {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}}
    yield {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hi"}
    yield {"type": "response.output_item.done", "item": {"type": "message", "id": "msg_1"}}
    yield {"type": "response.completed"}


def _text_then_transport_error() -> Iterator[Mapping[str, object]]:
    yield {"type": "response.created"}
    yield {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}}
    yield {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hi"}
    raise ConnectionResetError("Response payload is not completed")


def _text_without_a_terminal_event() -> Iterator[Mapping[str, object]]:
    yield {"type": "response.created"}
    yield {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}}
    yield {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hi"}


def _failed_then_pulled_again() -> Iterator[Mapping[str, object]]:
    yield {"type": "response.created"}
    yield {
        "type": "response.failed",
        "response": {"status": "failed", "output": [], "error": {"code": "server_error", "message": "boom"}},
    }
    raise AssertionError("upstream was pulled again after the failure")


def _message_start_without_id(chunk: Mapping[str, object]) -> Mapping[str, object]:
    message: Final = chunk.get("message")
    if chunk["type"] != "message_start" or not isinstance(message, Mapping):
        return chunk
    return {**chunk, "message": {**message, "id": None}}


def _without_message_id(chunks: Iterable[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    return tuple(_message_start_without_id(chunk) for chunk in chunks)


@pytest.mark.parametrize(
    ("upstream", "last_event"),
    [
        (_text_then_completed, "message_stop"),
        (_text_then_transport_error, "error"),
        (_text_without_a_terminal_event, "error"),
        (_failed_then_pulled_again, "error"),
        (lambda: iter(()), "error"),
    ],
    ids=["completed", "transport-error", "no-terminal-event", "response-failed", "no-events"],
)
def test_a_for_loop_gets_the_events_an_async_caller_gets(
    upstream: Callable[[], Iterator[Mapping[str, object]]], last_event: str
) -> None:
    sync_chunks: Final = tuple(AnthropicResponsesStreamWrapper(responses_stream=upstream(), model="m"))

    assert _without_message_id(sync_chunks) == _without_message_id(_collect(upstream()))
    assert sync_chunks[0]["type"] == "message_start"
    assert sync_chunks[-1]["type"] == last_event


def test_a_for_loop_reads_the_upstream_only_as_far_as_the_caller_has_read() -> None:
    upstream: Final = _text_then_completed()
    stream: Final = AnthropicResponsesStreamWrapper(responses_stream=upstream, model="m")

    first_three: Final = tuple(chunk["type"] for chunk in itertools.islice(stream, 3))

    assert first_three == ("message_start", "content_block_start", "content_block_delta")
    assert next(upstream)["type"] == "response.output_item.done"


class _FailureHookRecorder:
    def __init__(self) -> None:
        self.received: tuple[Exception, ...] = ()

    async def __call__(self, _logging_obj: object, failure: Exception) -> None:
        self.received = (*self.received, failure)


def _logging_obj_with_failure_hook(
    on_failure: Callable[[LitellmLogging, Exception], Awaitable[None]],
) -> LitellmLogging:
    logging_obj = LitellmLogging(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="lit-6871-test",
        function_id="lit-6871-test",
    )
    logging_obj._on_detached_stream_failure = on_failure
    return logging_obj


def _collect_with_logging(
    stream: AsyncIterator[dict[str, object]], logging_obj: LitellmLogging
) -> list[dict[str, object]]:
    async def _run() -> list[dict[str, object]]:
        wrapper = AnthropicResponsesStreamWrapper(responses_stream=stream, model="m", litellm_logging_obj=logging_obj)
        return [chunk async for chunk in wrapper]

    return asyncio.run(_run())


class _DeliveryCountingConsumer:
    def __init__(self) -> None:
        self.delivered: tuple[dict[str, object], ...] = ()
        self.delivered_when_hook_fired: tuple[int, ...] = ()

    async def hook(self, _logging_obj: object, failure: Exception) -> None:
        self.delivered_when_hook_fired = (*self.delivered_when_hook_fired, len(self.delivered))

    async def drain(self, wrapper: AnthropicResponsesStreamWrapper) -> None:
        async for chunk in wrapper:
            self.delivered = (*self.delivered, chunk)


def _failing_after_one_delta() -> AsyncIterator[dict[str, object]]:
    async def _gen() -> AsyncIterator[dict[str, object]]:
        yield {"type": "response.created"}
        yield {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}}
        yield {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hi"}
        raise litellm.RateLimitError(message="You have no credits remaining.", llm_provider="openai", model="m")

    return _gen()


class TestUpstreamFailureReachesTheProxyFailureHook:
    def test_raised_upstream_failure_reaches_the_hook_unwrapped_once_the_error_event_was_consumed(self):
        rate_limit = litellm.RateLimitError(message="You have no credits remaining.", llm_provider="openai", model="m")
        wrapped = MidStreamFallbackError(
            message=str(rate_limit),
            model="m",
            llm_provider="openai",
            original_exception=rate_limit,
            is_pre_first_chunk=False,
        )
        recorder = _FailureHookRecorder()

        async def _gen() -> AsyncIterator[dict[str, object]]:
            yield {"type": "response.created"}
            yield {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}}
            yield {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Hi"}
            raise wrapped

        chunks = _collect_with_logging(_gen(), _logging_obj_with_failure_hook(recorder))
        assert [chunk["type"] for chunk in chunks] == [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "error",
        ]
        assert recorder.received == (rate_limit,)

    def test_response_failed_event_reaches_the_hook_as_an_exception_carrying_the_upstream_status(self):
        recorder = _FailureHookRecorder()
        failed = SimpleNamespace(
            status="failed",
            output=[],
            usage=None,
            error={"code": "rate_limit_exceeded", "message": "Rate limit reached for gpt-5.5, try again in 20s."},
        )

        async def _gen() -> AsyncIterator[dict[str, object]]:
            yield {"type": "response.created"}
            yield {"type": "response.failed", "response": failed}

        chunks = _collect_with_logging(_gen(), _logging_obj_with_failure_hook(recorder))
        assert chunks[-1]["type"] == "error"
        (failure,) = recorder.received
        assert isinstance(failure, litellm.RateLimitError)
        assert failure.status_code == 429
        assert "Rate limit reached for gpt-5.5, try again in 20s." in failure.message

    def test_a_raising_hook_never_hides_the_error_event_from_the_client(self):
        async def _exploding_hook(_logging_obj: object, failure: Exception) -> None:
            raise RuntimeError("spend writer is down")

        logging_obj = _logging_obj_with_failure_hook(_exploding_hook)

        async def _gen() -> AsyncIterator[dict[str, object]]:
            yield {"type": "response.created"}
            raise ConnectionResetError("Response payload is not completed")

        chunks = _collect_with_logging(_gen(), logging_obj)
        assert [chunk["type"] for chunk in chunks] == ["message_start", "error"]
        assert chunks[-1]["error"] == {"type": "api_error", "message": "Response payload is not completed"}

    def test_the_hook_fires_only_after_the_consumer_took_the_error_event(self):
        consumer = _DeliveryCountingConsumer()

        async def _run() -> None:
            wrapper = AnthropicResponsesStreamWrapper(
                responses_stream=_failing_after_one_delta(),
                model="m",
                litellm_logging_obj=_logging_obj_with_failure_hook(consumer.hook),
            )
            await consumer.drain(wrapper)
            with pytest.raises(StopAsyncIteration):
                await wrapper.__anext__()

        asyncio.run(_run())
        assert [chunk["type"] for chunk in consumer.delivered] == [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "error",
        ]
        assert consumer.delivered_when_hook_fired == (len(consumer.delivered),)

    @pytest.mark.parametrize(
        ("close", "expected_reports"),
        [
            pytest.param(lambda sse: sse.aclose(), 1, id="client_closes"),
            pytest.param(aclose_superseded_attempt, 0, id="fallback_takes_over"),
        ],
    )
    def test_closing_the_stream_on_the_error_event_reports_unless_a_fallback_takes_over(self, close, expected_reports):
        recorder = _FailureHookRecorder()

        async def _close_on_the_error_event() -> None:
            wrapper = AnthropicResponsesStreamWrapper(
                responses_stream=_failing_after_one_delta(),
                model="m",
                litellm_logging_obj=_logging_obj_with_failure_hook(recorder),
            )
            sse = wrapper.async_anthropic_sse_wrapper()
            async for frame in sse:
                if frame.startswith(b"event: error\n"):
                    await close(sse)
                    return
            pytest.fail("the stream ended without an error event")

        asyncio.run(_close_on_the_error_event())
        assert len(recorder.received) == expected_reports

    def test_a_client_disconnect_during_the_failure_hook_lets_the_hook_finish(self):
        hook_started = anyio.Event()
        hook_released = anyio.Event()
        finished: list[Exception] = []

        async def _held_hook(_logging_obj: object, failure: Exception) -> None:
            hook_started.set()
            await hook_released.wait()
            finished.append(failure)

        async def _disconnect_mid_hook() -> None:
            wrapper = AnthropicResponsesStreamWrapper(
                responses_stream=_failing_after_one_delta(),
                model="m",
                litellm_logging_obj=_logging_obj_with_failure_hook(_held_hook),
            )

            async def _consume() -> None:
                async for _ in wrapper.async_anthropic_sse_wrapper():
                    pass

            async with anyio.create_task_group() as task_group:
                task_group.start_soon(_consume)
                await hook_started.wait()
                task_group.cancel_scope.cancel()
                hook_released.set()

        asyncio.run(_disconnect_mid_hook())
        assert len(finished) == 1


_RESPONSE_CREATED: Final = (
    b'data: {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress", "output": []}}\n\n'
)
_MESSAGE_ADDED: Final = (
    b'data: {"type": "response.output_item.added", "output_index": 0, "item": '
    b'{"type": "message", "id": "msg_1", "role": "assistant", "content": [], "status": "in_progress"}}\n\n'
)
_TEXT_DELTA: Final = (
    b'data: {"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, '
    b'"content_index": 0, "delta": "word "}\n\n'
)


class _EndlessProviderStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _RESPONSE_CREATED
        yield _MESSAGE_ADDED
        while True:
            yield _TEXT_DELTA

    async def aclose(self) -> None:
        self.closed = True


class _EndlessSyncProviderStream(httpx.SyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        yield _RESPONSE_CREATED
        yield _MESSAGE_ADDED
        while True:
            yield _TEXT_DELTA

    def close(self) -> None:
        self.closed = True


class _ProviderStreamThatPausesAfterTheFirstTextDelta(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False
        self.paused = asyncio.Event()
        self.resume = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _RESPONSE_CREATED
        yield _MESSAGE_ADDED
        yield _TEXT_DELTA
        self.paused.set()
        await self.resume.wait()
        yield _TEXT_DELTA

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("provider_stream", "upstream_class"),
    [
        (_EndlessProviderStream(), ResponsesAPIStreamingIterator),
        (_EndlessSyncProviderStream(), SyncResponsesAPIStreamingIterator),
    ],
    ids=["async_responses_call", "sync_responses_call"],
)
def test_closing_the_sse_stream_mid_response_closes_the_provider_response(
    provider_stream: _EndlessProviderStream | _EndlessSyncProviderStream,
    upstream_class: type[ResponsesAPIStreamingIterator] | type[SyncResponsesAPIStreamingIterator],
):
    async def _close_after_the_first_text_delta() -> bool:
        upstream: Final = upstream_class(
            response=httpx.Response(200, stream=provider_stream),
            model="m",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=_logging_obj_with_failure_hook(_FailureHookRecorder()),
        )
        sse: Final = AnthropicResponsesStreamWrapper(responses_stream=upstream, model="m").async_anthropic_sse_wrapper()
        async for frame in sse:
            if b'"text_delta"' in frame:
                await sse.aclose()
                return provider_stream.closed
        pytest.fail("the stream ended without a text delta")

    assert asyncio.run(_close_after_the_first_text_delta())


def test_a_close_refused_while_another_task_reads_leaves_the_provider_response_to_that_read():
    async def _close_from_another_task_mid_read() -> tuple[bool, bytes]:
        provider_stream: Final = _ProviderStreamThatPausesAfterTheFirstTextDelta()
        upstream: Final = ResponsesAPIStreamingIterator(
            response=httpx.Response(200, stream=provider_stream),
            model="m",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=_logging_obj_with_failure_hook(_FailureHookRecorder()),
        )
        sse: Final = AnthropicResponsesStreamWrapper(responses_stream=upstream, model="m").async_anthropic_sse_wrapper()
        text_deltas: Final = (frame async for frame in sse if b'"text_delta"' in frame)
        await text_deltas.__anext__()
        second_text_delta: Final = asyncio.ensure_future(text_deltas.__anext__())
        await provider_stream.paused.wait()
        with pytest.raises(RuntimeError, match="already running"):
            await sse.aclose()
        closed_by_the_refused_close: Final = provider_stream.closed
        provider_stream.resume.set()
        return closed_by_the_refused_close, await second_text_delta

    closed_by_the_refused_close, second_frame = asyncio.run(_close_from_another_task_mid_read())
    assert not closed_by_the_refused_close
    assert b'"text_delta"' in second_frame


class _SyncProviderStreamThatGoesQuietAfterTheFirstTextDelta(httpx.SyncByteStream):
    def __init__(self) -> None:
        self.closed = False
        self.quiet = threading.Event()
        self.next_bytes = threading.Event()
        self.sent_next_bytes = False

    def __iter__(self) -> Iterator[bytes]:
        yield _RESPONSE_CREATED
        yield _MESSAGE_ADDED
        yield _TEXT_DELTA
        self.quiet.set()
        self.sent_next_bytes = self.next_bytes.wait(timeout=5)
        if self.closed:
            raise httpx.ReadError("[Errno 9] Bad file descriptor")
        yield _TEXT_DELTA

    def close(self) -> None:
        self.closed = True


class _FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: tuple[object, ...] = ()

    async def async_log_failure_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self.failures = (*self.failures, kwargs.get("exception"))


def _logging_obj_that_records_failures(failure_recorder: _FailureRecorder) -> LitellmLogging:
    return LitellmLogging(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="close-test",
        function_id="close-test",
        dynamic_async_failure_callbacks=[failure_recorder],
    )


_SSE_BYTE_STREAMS_OVER_A_SYNC_UPSTREAM: Final = pytest.mark.parametrize(
    "sse_byte_stream",
    [
        AnthropicResponsesStreamWrapper.async_anthropic_sse_wrapper,
        AnthropicResponsesStreamWrapper.anthropic_sse_wrapper,
    ],
    ids=["async_sse_wrapper", "sync_sse_wrapper"],
)


async def _close_after_cancelling_a_quiet_read(
    provider_stream: _SyncProviderStreamThatGoesQuietAfterTheFirstTextDelta,
    logging_obj: LitellmLogging,
    sse_byte_stream: Callable[[AnthropicResponsesStreamWrapper], AnthropicResponsesSSEByteStream],
) -> None:
    upstream: Final = SyncResponsesAPIStreamingIterator(
        response=httpx.Response(200, stream=provider_stream),
        model="m",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
    )
    sse: Final = sse_byte_stream(AnthropicResponsesStreamWrapper(responses_stream=upstream, model="m"))
    while b'"text_delta"' not in await sse.__anext__():
        pass
    quiet_read: Final = asyncio.ensure_future(sse.__anext__())
    assert await asyncio.to_thread(provider_stream.quiet.wait, 5)
    _ = quiet_read.cancel()
    with pytest.raises(asyncio.CancelledError):
        await quiet_read
    await sse.aclose()


@_SSE_BYTE_STREAMS_OVER_A_SYNC_UPSTREAM
def test_closing_a_sync_stream_after_a_cancelled_read_closes_the_provider_response_once_that_read_returns(
    sse_byte_stream: Callable[[AnthropicResponsesStreamWrapper], AnthropicResponsesSSEByteStream],
):
    provider_stream: Final = _SyncProviderStreamThatGoesQuietAfterTheFirstTextDelta()
    failure_recorder: Final = _FailureRecorder()

    async def _give_up_while_the_provider_is_quiet() -> None:
        await _close_after_cancelling_a_quiet_read(
            provider_stream, _logging_obj_that_records_failures(failure_recorder), sse_byte_stream
        )
        provider_stream.next_bytes.set()

    asyncio.run(_give_up_while_the_provider_is_quiet())
    assert provider_stream.sent_next_bytes
    assert provider_stream.closed
    assert failure_recorder.failures == ()


@_SSE_BYTE_STREAMS_OVER_A_SYNC_UPSTREAM
def test_closing_a_sync_stream_during_a_quiet_read_leaves_the_other_worker_threads_free(
    sse_byte_stream: Callable[[AnthropicResponsesStreamWrapper], AnthropicResponsesSSEByteStream],
):
    provider_stream: Final = _SyncProviderStreamThatGoesQuietAfterTheFirstTextDelta()

    async def _run_other_work_while_the_provider_is_quiet() -> int:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=2))
        try:
            await _close_after_cancelling_a_quiet_read(
                provider_stream, _logging_obj_that_records_failures(_FailureRecorder()), sse_byte_stream
            )
            return await asyncio.wait_for(asyncio.to_thread(threading.get_ident), timeout=2)
        finally:
            provider_stream.next_bytes.set()

    _ = asyncio.run(_run_other_work_while_the_provider_is_quiet())
    assert provider_stream.closed


_RESPONSE_IN_PROGRESS: Final = (
    b'data: {"type": "response.in_progress", "response": {"id": "resp_1", "status": "in_progress", "output": []}}\n\n'
)


class _SyncProviderStreamThatSendsNoTextAfterGoingQuiet(httpx.SyncByteStream):
    def __init__(self) -> None:
        self.closed = False
        self.quiet = threading.Event()
        self.next_bytes = threading.Event()
        self.read_after_close = False

    def __iter__(self) -> Iterator[bytes]:
        yield _RESPONSE_CREATED
        yield _MESSAGE_ADDED
        yield _TEXT_DELTA
        self.quiet.set()
        _ = self.next_bytes.wait(timeout=5)
        yield _RESPONSE_IN_PROGRESS
        self.read_after_close = self.closed
        if self.closed:
            raise httpx.ReadError("[Errno 9] Bad file descriptor")
        yield _TEXT_DELTA

    def close(self) -> None:
        self.closed = True


def test_closing_a_sync_stream_while_another_task_reads_ends_that_read_without_reading_the_closed_provider_response():
    provider_stream: Final = _SyncProviderStreamThatSendsNoTextAfterGoingQuiet()
    failure_recorder: Final = _FailureRecorder()

    async def _close_while_the_provider_is_quiet() -> None:
        upstream: Final = SyncResponsesAPIStreamingIterator(
            response=httpx.Response(200, stream=provider_stream),
            model="m",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=_logging_obj_that_records_failures(failure_recorder),
        )
        sse: Final = AnthropicResponsesStreamWrapper(responses_stream=upstream, model="m").anthropic_sse_wrapper()
        while b'"text_delta"' not in await sse.__anext__():
            pass
        quiet_read: Final = asyncio.ensure_future(sse.__anext__())
        assert await asyncio.to_thread(provider_stream.quiet.wait, 5)
        sse.close()
        provider_stream.next_bytes.set()
        with pytest.raises(StopAsyncIteration):
            await quiet_read

    asyncio.run(_close_while_the_provider_is_quiet())
    assert provider_stream.closed
    assert not provider_stream.read_after_close
    assert failure_recorder.failures == ()


_RESPONSE_COMPLETED: Final = (
    b'data: {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": []}}\n\n'
)
_PARALLEL_CALLS: Final = (
    ("fc_a", "call_98145f1b9bdb40fc82c5b2415ed291a5", "read_file", '{"path": "notes/a.md"}'),
    ("fc_b", "call_0c8a1d2e3f4b5a6978695a4b3c2d1e0f", "run_command", '{"cmd": ["ls", "-la"]}'),
)


@dataclass(frozen=True, slots=True)
class _ToolCallStreamShape:
    argument_deltas: tuple[str, ...] = ()
    deltas_carry_item_id: bool = True
    sends_arguments_done: bool = True
    output_item_done_carries_arguments: bool = True


def _halves(arguments: str) -> tuple[str, ...]:
    return (arguments[: len(arguments) // 2], arguments[len(arguments) // 2 :])


class _ToolCallProviderStream(httpx.AsyncByteStream):
    def __init__(
        self,
        shape: _ToolCallStreamShape,
        split_arguments: Callable[[str], tuple[str, ...]],
        created: bytes = _RESPONSE_CREATED,
        hangs_before_completing: bool = False,
    ) -> None:
        self._shape: Final = shape
        self._split_arguments: Final = split_arguments
        self._created: Final = created
        self._hangs_before_completing: Final = hangs_before_completing

    def call_events(
        self, output_index: int, item_id: str, call_id: str, name: str, arguments: str
    ) -> Iterator[Mapping[str, object]]:
        item: Final = {"type": "function_call", "id": item_id, "call_id": call_id, "name": name}
        yield {
            "type": "response.output_item.added",
            "output_index": output_index,
            "item": {**item, "arguments": "", "status": "in_progress"},
        }
        for piece in self._split_arguments(arguments):
            yield {
                "type": "response.function_call_arguments.delta",
                "output_index": output_index,
                "delta": piece,
                **({"item_id": item_id} if self._shape.deltas_carry_item_id else {}),
            }
        if self._shape.sends_arguments_done:
            yield {
                "type": "response.function_call_arguments.done",
                "output_index": output_index,
                "item_id": item_id,
                "arguments": arguments,
            }
        yield {
            "type": "response.output_item.done",
            "output_index": output_index,
            "item": {
                **item,
                "arguments": arguments if self._shape.output_item_done_carries_arguments else "",
                "status": "completed",
            },
        }

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._created
        for output_index, call in enumerate(_PARALLEL_CALLS):
            for event in self.call_events(output_index, *call):
                yield f"data: {json.dumps(event)}\n\n".encode()
        if self._hangs_before_completing:
            await asyncio.Event().wait()
        yield _RESPONSE_COMPLETED


def _delta(chunk: Mapping[str, object], key: str) -> object:
    delta: Final = chunk["delta"]
    assert isinstance(delta, Mapping)
    return delta[key]


def _streamed_tool_uses(provider_stream: _ToolCallProviderStream) -> tuple[tuple[str, str, str | None], ...]:
    async def _run() -> list[Mapping[str, object]]:
        upstream: Final = ResponsesAPIStreamingIterator(
            response=httpx.Response(200, stream=provider_stream),
            model="m",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=_logging_obj_that_records_failures(_FailureRecorder()),
        )
        return [chunk async for chunk in AnthropicResponsesStreamWrapper(responses_stream=upstream, model="m")]

    events: Final = tuple(
        _BLOCK_EVENT.validate_python(chunk) for chunk in asyncio.run(_run()) if chunk["type"] in _BLOCK_EVENT_TYPES
    )
    return tuple(
        (event.content_block.id, event.content_block.name, _input_before_block_stop(events, event.index))
        for event in events
        if isinstance(event, _BlockStart)
    )


class _ToolUseBlock(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    name: str


class _BlockStart(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: Literal["content_block_start"]
    index: int
    content_block: _ToolUseBlock


class _InputJsonDelta(BaseModel):
    model_config = ConfigDict(frozen=True)
    partial_json: str


class _BlockDelta(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: Literal["content_block_delta"]
    index: int
    delta: _InputJsonDelta


class _BlockStop(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: Literal["content_block_stop"]
    index: int


_BlockEvent = Annotated[_BlockStart | _BlockDelta | _BlockStop, Field(discriminator="type")]
_BLOCK_EVENT: Final[TypeAdapter[_BlockEvent]] = TypeAdapter(_BlockEvent)
_BLOCK_EVENT_TYPES: Final = frozenset({"content_block_start", "content_block_delta", "content_block_stop"})


def _input_before_block_stop(events: tuple[_BlockEvent, ...], index: int) -> str | None:
    stop: Final = next(
        (pos for pos, event in enumerate(events) if isinstance(event, _BlockStop) and event.index == index), None
    )
    if stop is None:
        return None
    return "".join(
        event.delta.partial_json for event in events[:stop] if isinstance(event, _BlockDelta) and event.index == index
    )


def _no_deltas(arguments: str) -> tuple[str, ...]:
    return ()


def _one_empty_delta(arguments: str) -> tuple[str, ...]:
    return ("",)


@pytest.mark.parametrize(
    ("shape", "split_arguments"),
    [
        (_ToolCallStreamShape(), _no_deltas),
        (_ToolCallStreamShape(sends_arguments_done=False), _no_deltas),
        (_ToolCallStreamShape(output_item_done_carries_arguments=False), _no_deltas),
        (_ToolCallStreamShape(output_item_done_carries_arguments=False), _one_empty_delta),
        (_ToolCallStreamShape(), _halves),
        (_ToolCallStreamShape(sends_arguments_done=False), _halves),
        (_ToolCallStreamShape(deltas_carry_item_id=False), _halves),
    ],
    ids=[
        "done_events_only",
        "output_item_done_only",
        "arguments_done_only",
        "empty_delta_then_arguments_done",
        "deltas_then_done_events",
        "deltas_then_output_item_done",
        "deltas_without_item_id",
    ],
)
def test_each_parallel_tool_use_streams_its_arguments_exactly_once(
    shape: _ToolCallStreamShape, split_arguments: Callable[[str], tuple[str, ...]]
):
    tool_uses: Final = _streamed_tool_uses(_ToolCallProviderStream(shape, split_arguments))

    assert tool_uses == tuple((call_id, name, arguments) for _, call_id, name, arguments in _PARALLEL_CALLS)


_CREATED_TOOL_RESPONSE_EVENT: Final[Mapping[str, object]] = {
    "type": "response.created",
    "sequence_number": 0,
    "response": {
        "id": "resp_tools",
        "object": "response",
        "created_at": 1700000000.0,
        "model": "gpt-5.4-nano",
        "status": "in_progress",
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    },
}


async def _read_until_blocks_close(sse: AnthropicResponsesSSEByteStream, open_blocks: int) -> None:
    if open_blocks == 0:
        return
    frame: Final = await sse.__anext__()
    await _read_until_blocks_close(sse, open_blocks - (b'"content_block_stop"' in frame))


def _output_tokens_billed_on_disconnect(
    shape: _ToolCallStreamShape, split_arguments: Callable[[str], tuple[str, ...]]
) -> int | None:
    async def _disconnect_after_the_tool_calls() -> int | None:
        upstream: Final = ResponsesAPIStreamingIterator(
            response=httpx.Response(
                200,
                stream=_ToolCallProviderStream(
                    shape,
                    split_arguments,
                    created=f"data: {json.dumps(_CREATED_TOOL_RESPONSE_EVENT)}\n\n".encode(),
                    hangs_before_completing=True,
                ),
            ),
            model="gpt-5.4-nano",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=_logging_obj_that_records_failures(_FailureRecorder()),
            request_data={"model": "gpt-5.4-nano", "input": "read the notes and list the files"},
            custom_llm_provider="openai",
        )
        sse: Final = AnthropicResponsesStreamWrapper(responses_stream=upstream, model="m").async_anthropic_sse_wrapper()
        await _read_until_blocks_close(sse, len(_PARALLEL_CALLS))
        partial: Final = sse.partial_response_on_disconnect()
        await sse.aclose()
        return partial.response.usage.output_tokens if partial is not None and partial.response.usage else None

    return asyncio.run(_disconnect_after_the_tool_calls())


@pytest.mark.parametrize(
    "shape",
    [
        _ToolCallStreamShape(),
        _ToolCallStreamShape(sends_arguments_done=False),
        _ToolCallStreamShape(output_item_done_carries_arguments=False),
    ],
    ids=["done_events_only", "output_item_done_only", "arguments_done_only"],
)
def test_a_disconnect_after_done_only_tool_calls_bills_the_arguments_the_client_received(shape: _ToolCallStreamShape):
    billed_for_done_only: Final = _output_tokens_billed_on_disconnect(shape, _no_deltas)
    billed_for_deltas: Final = _output_tokens_billed_on_disconnect(_ToolCallStreamShape(), _halves)

    assert billed_for_deltas
    assert billed_for_done_only == billed_for_deltas


class _SearchesThenHangingProviderStream(httpx.AsyncByteStream):
    def __init__(
        self, searches: tuple[Mapping[str, object], ...], created: Mapping[str, object] = _CREATED_TOOL_RESPONSE_EVENT
    ) -> None:
        self._searches: Final = searches
        self._created: Final = created

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield f"data: {json.dumps(self._created)}\n\n".encode()
        for output_index, search in enumerate(self._searches):
            added: Final = {"type": "web_search_call", "id": search["id"], "status": "in_progress"}
            for event in (
                {"type": "response.output_item.added", "output_index": output_index, "item": added},
                {"type": "response.output_item.done", "output_index": output_index, "item": search},
            ):
                yield f"data: {json.dumps(event)}\n\n".encode()
        await asyncio.Event().wait()


@pytest.mark.parametrize("model_has_router_fallbacks", [False, True])
def test_a_disconnect_right_after_the_search_blocks_bills_each_search_as_provider_output(
    model_has_router_fallbacks: bool,
) -> None:
    searches: Final = tuple(
        {
            "type": "web_search_call",
            "id": call_id,
            "status": "completed",
            "action": {"type": "search", "query": query, "sources": []},
        }
        for call_id, query in (("ws_0abc", "latest Python release"), ("ws_0def", "Python 3.15 release date"))
    )

    async def _disconnect_after_the_search_blocks() -> tuple[tuple[str, ...] | None, bool]:
        provider_stream: Final = ResponsesAPIStreamingIterator(
            response=httpx.Response(200, stream=_SearchesThenHangingProviderStream(searches)),
            model="gpt-5.4-nano",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=_logging_obj_that_records_failures(_FailureRecorder()),
            request_data={"model": "gpt-5.4-nano", "input": "what is the latest Python release?"},
            custom_llm_provider="openai",
        )
        relayed: Final = (
            FallbackResponsesStreamWrapper(
                async_generator=_relayed(provider_stream), attempt=Mock(), source_iterator=provider_stream
            )
            if model_has_router_fallbacks
            else provider_stream
        )
        sse: Final = AnthropicResponsesStreamWrapper(
            responses_stream=relayed, model="m", web_search_requested=True
        ).async_anthropic_sse_wrapper()
        await _read_until_blocks_close(sse, 2 * len(searches))
        partial: Final = sse.partial_response_on_disconnect()
        left_before_provider_output: Final = sse.relayed_no_provider_output
        await sse.aclose()
        if partial is None:
            return None, left_before_provider_output
        return (
            tuple(item.id for item in partial.response.output if isinstance(item, ResponseFunctionWebSearch)),
            left_before_provider_output,
        )

    billed_searches, left_before_provider_output = asyncio.run(_disconnect_after_the_search_blocks())

    assert billed_searches == ("ws_0abc", "ws_0def")
    assert left_before_provider_output is False, "relayed searches are provider output the proxy must settle"


class _ChatCompletionChunks:
    chunks: tuple[ModelResponseStream, ...] = ()

    def __init__(self, chunks: tuple[ModelResponseStream, ...]) -> None:
        self._unread: Final = iter(chunks)
        self.logging_obj: Final = Mock()

    def __aiter__(self) -> "_ChatCompletionChunks":
        return self

    async def __anext__(self) -> ModelResponseStream:
        chunk: Final = next(self._unread, None)
        if chunk is None:
            raise StopAsyncIteration
        return chunk


def test_a_search_relayed_from_the_chat_completions_bridge_comes_back_as_search_blocks() -> None:
    call_id: Final = "srvtoolu_01Search"
    result: Final = {
        "type": "web_search_tool_result",
        "tool_use_id": call_id,
        "content": [{"type": "web_search_result", "url": "https://example.com/one"}],
    }
    chunk: Final = ModelResponseStream(
        id="chatcmpl-search",
        created=1748575031,
        model="claude-sonnet-5",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                finish_reason="stop",
                delta=Delta(
                    role="assistant",
                    content="answer",
                    tool_calls=[
                        {
                            "index": 0,
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "web_search", "arguments": '{"query":"one"}'},
                        }
                    ],
                    provider_specific_fields={
                        "web_search_results": [result],
                        "web_search_calls": [build_web_search_call(call_id, {"query": "one"}, result)],
                    },
                ),
            )
        ],
    )
    provider_stream: Final = LiteLLMCompletionStreamingIterator(
        model="claude-sonnet-5",
        litellm_custom_stream_wrapper=_ChatCompletionChunks((chunk,)),
        request_input="search",
        responses_api_request={"tools": [{"type": "web_search"}]},
        custom_llm_provider="anthropic",
    )

    async def _relayed_events() -> tuple[Mapping[str, object], ...]:
        sse: Final = AnthropicResponsesStreamWrapper(
            responses_stream=provider_stream, model="m", web_search_requested=True
        ).async_anthropic_sse_wrapper()
        frames: Final = b"".join([frame async for frame in sse]).decode()
        return tuple(
            json.loads(line.removeprefix("data: ")) for line in frames.splitlines() if line.startswith("data: ")
        )

    events: Final = asyncio.run(_relayed_events())
    block_types: Final = [event["content_block"]["type"] for event in events if event["type"] == "content_block_start"]

    assert ("server_tool_use", "web_search_tool_result") in zip(block_types, block_types[1:])
    assert events[-1]["type"] == "message_stop"


# Shape of OpenAI's response.created for a gpt-5-mini web search, observed live 2026-12-10, reports zero searches
_OPENAI_SEARCH_RESPONSE_CREATED: Final[Mapping[str, object]] = {
    "type": "response.created",
    "sequence_number": 0,
    "response": {
        "id": "resp_search",
        "object": "response",
        "created_at": 1700000000.0,
        "model": "gpt-5-mini",
        "status": "in_progress",
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "tool_usage": {"web_search": {"num_requests": 0}},
    },
}


def _search_that_ended(call_id: str, status: Literal["completed", "failed"]) -> Mapping[str, object]:
    return {
        "type": "web_search_call",
        "id": call_id,
        "status": status,
        "action": {"type": "search", "query": call_id, "sources": []},
    }


def _bill_on_disconnect_after(searches: tuple[Mapping[str, object], ...]) -> float | None:
    async def _disconnect_after_the_search_blocks() -> float | None:
        logging_obj: Final = LitellmLogging(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "what is the latest Python release?"}],
            stream=True,
            call_type="anthropic_messages",
            start_time=datetime.datetime(2026, 1, 1),
            litellm_call_id="search-bill-test",
            function_id="search-bill-test",
        )
        logging_obj.update_environment_variables(
            model="gpt-5-mini", optional_params={"stream": True}, litellm_params={"custom_llm_provider": "openai"}
        )
        upstream: Final = ResponsesAPIStreamingIterator(
            response=httpx.Response(
                200, stream=_SearchesThenHangingProviderStream(searches, created=_OPENAI_SEARCH_RESPONSE_CREATED)
            ),
            model="gpt-5-mini",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=logging_obj,
            request_data={"model": "gpt-5-mini", "input": "what is the latest Python release?"},
            custom_llm_provider="openai",
        )
        sse: Final = AnthropicResponsesStreamWrapper(
            responses_stream=upstream, model="m", web_search_requested=True
        ).async_anthropic_sse_wrapper()
        await _read_until_blocks_close(sse, 2 * sum("sources" in search["action"] for search in searches))
        partial: Final = sse.partial_response_on_disconnect()
        await sse.aclose()
        return partial.response.usage.cost if partial is not None and partial.response.usage else None

    return asyncio.run(_disconnect_after_the_search_blocks())


def test_a_disconnect_after_the_search_blocks_bills_one_search_fee_per_search_that_ran() -> None:
    one: Final = _bill_on_disconnect_after((_search_that_ended("ws_1", "completed"),))
    two: Final = _bill_on_disconnect_after(
        (_search_that_ended("ws_1", "completed"), _search_that_ended("ws_2", "completed"))
    )
    three: Final = _bill_on_disconnect_after(
        (
            _search_that_ended("ws_1", "completed"),
            _search_that_ended("ws_2", "completed"),
            _search_that_ended("ws_3", "completed"),
        )
    )
    one_and_a_failed: Final = _bill_on_disconnect_after(
        (_search_that_ended("ws_1", "completed"), _search_that_ended("ws_2", "failed"))
    )

    assert one is not None and two is not None and three is not None
    assert two > one
    assert three - two == pytest.approx(two - one)
    assert one_and_a_failed == pytest.approx(one)


def test_a_disconnect_bills_a_search_the_reply_did_not_show() -> None:
    without_sources: Final = {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": "ws_1"},
    }

    hidden_then_shown: Final = _bill_on_disconnect_after((without_sources, _search_that_ended("ws_2", "completed")))
    both_shown: Final = _bill_on_disconnect_after(
        (_search_that_ended("ws_1", "completed"), _search_that_ended("ws_2", "completed"))
    )

    assert hidden_then_shown == pytest.approx(both_shown)


def test_searches_from_the_mcp_tool_loop_stream_as_search_blocks_and_are_billed_on_disconnect() -> None:
    searches: Final = (_search_that_ended("ws_1", "completed"), _search_that_ended("ws_2", "completed"))

    async def _disconnect_after_the_search_blocks() -> tuple[str, ...] | None:
        provider_stream: Final = ResponsesAPIStreamingIterator(
            response=httpx.Response(200, stream=_SearchesThenHangingProviderStream(searches)),
            model="gpt-5.4-nano",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=_logging_obj_that_records_failures(_FailureRecorder()),
            request_data={"model": "gpt-5.4-nano", "input": "what is the latest Python release?"},
            custom_llm_provider="openai",
        )
        upstream: Final = MCPEnhancedStreamingIterator(base_iterator=provider_stream, mcp_events=[], tool_server_map={})
        sse: Final = AnthropicResponsesStreamWrapper(
            responses_stream=upstream, model="m", web_search_requested=True
        ).async_anthropic_sse_wrapper()
        await _read_until_blocks_close(sse, 2 * len(searches))
        partial: Final = sse.partial_response_on_disconnect()
        await sse.aclose()
        if partial is None:
            return None
        return tuple(item.id for item in partial.response.output if isinstance(item, ResponseFunctionWebSearch))

    assert asyncio.run(_disconnect_after_the_search_blocks()) == ("ws_1", "ws_2")


class _ProviderStreamThatHangsAfterAWholeReasoningItem(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        reasoning_item: Final = {
            "type": "reasoning",
            "id": "rs_whole",
            "summary": [{"type": "summary_text", "text": "Weighing which fox story fits best."}],
            "encrypted_content": None,
        }
        for event in (
            _CREATED_TOOL_RESPONSE_EVENT,
            {"type": "response.output_item.done", "sequence_number": 1, "output_index": 0, "item": reasoning_item},
        ):
            yield f"data: {json.dumps(event)}\n\n".encode()
        await asyncio.Event().wait()


async def _relayed(stream: ResponsesAPIStreamingIterator) -> AsyncGenerator[object, None]:
    async for event in stream:
        yield event


@pytest.mark.parametrize("model_has_router_fallbacks", [False, True])
@pytest.mark.asyncio
async def test_a_disconnect_after_a_whole_reasoning_item_bills_the_thinking_the_client_received(
    model_has_router_fallbacks: bool,
) -> None:
    provider_stream: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200, stream=_ProviderStreamThatHangsAfterAWholeReasoningItem()),
        model="gpt-5.4-nano",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_logging_obj_that_records_failures(_FailureRecorder()),
        request_data={"model": "gpt-5.4-nano", "input": "tell me a story"},
        custom_llm_provider="openai",
    )
    upstream: Final = (
        FallbackResponsesStreamWrapper(
            async_generator=_relayed(provider_stream), attempt=Mock(), source_iterator=provider_stream
        )
        if model_has_router_fallbacks
        else provider_stream
    )
    sse: Final = AnthropicResponsesStreamWrapper(responses_stream=upstream, model="m").async_anthropic_sse_wrapper()
    await _read_until_blocks_close(sse, 1)

    partial: Final = sse.partial_response_on_disconnect()
    left_before_provider_output: Final = sse.relayed_no_provider_output
    await sse.aclose()

    assert left_before_provider_output is False, "relayed thinking is provider output the proxy must settle"
    assert partial is not None, "thinking relayed from a whole reasoning item must still be billed"
    assert partial.response.usage.output_tokens == litellm.token_counter(
        model="gpt-5.4-nano", text="Weighing which fox story fits best."
    )


class _ProviderStreamThatSendsDeltasWithoutAnItemIdThenAWholeReasoningItem(httpx.AsyncByteStream):
    def __init__(self, delta_type: str, streamed: str, whole_item_parts: tuple[str, ...]) -> None:
        self._delta_type: Final = delta_type
        self._streamed: Final = streamed
        self._whole_item_parts: Final = whole_item_parts

    async def __aiter__(self) -> AsyncIterator[bytes]:
        reasoning_item: Final = {
            "type": "reasoning",
            "id": "rs_whole",
            "summary": [{"type": "summary_text", "text": text} for text in self._whole_item_parts],
            "encrypted_content": None,
        }
        for event in (
            _CREATED_TOOL_RESPONSE_EVENT,
            {"type": self._delta_type, "sequence_number": 1, "delta": self._streamed},
            {"type": "response.output_item.done", "sequence_number": 2, "output_index": 0, "item": reasoning_item},
        ):
            yield f"data: {json.dumps(event)}\n\n".encode()
        await asyncio.Event().wait()


async def _frames_until_blocks_close(sse: AnthropicResponsesSSEByteStream, blocks: int) -> tuple[bytes, ...]:
    frame: Final = await sse.__anext__()
    still_to_close: Final = blocks - (b'"content_block_stop"' in frame)
    return (frame, *(await _frames_until_blocks_close(sse, still_to_close) if still_to_close else ()))


class _RelayedThinking(NamedTuple):
    blocks_opened_and_closed: tuple[str, ...]
    thinking: tuple[str, ...]
    billed_output_tokens: int


async def _relay_deltas_without_an_item_id_then_their_whole_item(
    delta_type: str, streamed: str, whole_item_parts: tuple[str, ...], blocks: int
) -> _RelayedThinking:
    upstream: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(
            200,
            stream=_ProviderStreamThatSendsDeltasWithoutAnItemIdThenAWholeReasoningItem(
                delta_type, streamed, whole_item_parts
            ),
        ),
        model="gpt-5.4-nano",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_logging_obj_that_records_failures(_FailureRecorder()),
        request_data={"model": "gpt-5.4-nano", "input": "tell me a story"},
        custom_llm_provider="openai",
    )
    sse: Final = AnthropicResponsesStreamWrapper(responses_stream=upstream, model="m").async_anthropic_sse_wrapper()
    events: Final = [
        json.loads(frame.split(b"data: ", 1)[1]) for frame in await _frames_until_blocks_close(sse, blocks)
    ]
    partial: Final = sse.partial_response_on_disconnect()
    await sse.aclose()
    assert partial is not None
    return _RelayedThinking(
        blocks_opened_and_closed=tuple(
            f"{event['type']} {event['index']}"
            for event in events
            if event["type"] in ("content_block_start", "content_block_stop")
        ),
        thinking=tuple(
            event["delta"]["thinking"]
            for event in events
            if event["type"] == "content_block_delta" and event["delta"]["type"] == "thinking_delta"
        ),
        billed_output_tokens=partial.response.usage.output_tokens,
    )


@pytest.mark.parametrize(
    ("streamed", "whole_item_parts", "thinking_sent_once"),
    [
        pytest.param(
            "Weighing which fox story fits best.",
            ("Weighing which fox story fits best.",),
            "Weighing which fox story fits best.",
            id="whole_item_repeats_the_deltas",
        ),
        pytest.param(
            "Weighing which fox story fits best.Picking the river one.",
            ("Weighing which fox story fits best.", "Picking the river one."),
            "Weighing which fox story fits best.Picking the river one.",
            id="whole_item_repeats_the_deltas_as_two_summary_parts",
        ),
        pytest.param(
            "Weighing which",
            ("Weighing which fox story fits best.",),
            "Weighing which fox story fits best.",
            id="whole_item_carries_more_than_the_deltas",
        ),
        pytest.param(
            "Weighing which fox story fits best.Picking",
            ("Weighing which fox story fits best.", "Picking the river one."),
            "Weighing which fox story fits best.Picking the river one.",
            id="whole_item_carries_more_in_its_second_summary_part",
        ),
    ],
)
@pytest.mark.asyncio
async def test_thinking_streamed_without_an_item_id_is_sent_and_billed_once_when_its_whole_item_follows(
    streamed: str, whole_item_parts: tuple[str, ...], thinking_sent_once: str
) -> None:
    relayed: Final = await _relay_deltas_without_an_item_id_then_their_whole_item(
        "response.reasoning_summary_text.delta", streamed, whole_item_parts, blocks=1
    )

    assert relayed.blocks_opened_and_closed == ("content_block_start 0", "content_block_stop 0")
    assert "".join(relayed.thinking) == thinking_sent_once
    assert relayed.billed_output_tokens == litellm.token_counter(model="gpt-5.4-nano", text=thinking_sent_once)


@pytest.mark.parametrize(
    ("delta_type", "streamed", "whole_item_text"),
    [
        pytest.param(
            "response.reasoning_text.delta",
            "Foxes like rivers, so the river story fits.",
            "Weighing which fox story fits best.",
            id="summary_of_raw_reasoning_the_client_already_has",
        ),
        pytest.param(
            "response.reasoning_summary_text.delta",
            "Weighing which fox story fits best.",
            "Picked the river story after all.",
            id="summary_reworded_since_it_was_streamed",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_whole_reasoning_item_that_does_not_continue_thinking_streamed_without_an_item_id_is_sent_and_billed_whole(
    delta_type: str, streamed: str, whole_item_text: str
) -> None:
    relayed: Final = await _relay_deltas_without_an_item_id_then_their_whole_item(
        delta_type, streamed, (whole_item_text,), blocks=2
    )

    assert relayed.blocks_opened_and_closed == (
        "content_block_start 0",
        "content_block_stop 0",
        "content_block_start 1",
        "content_block_stop 1",
    )
    assert relayed.thinking == (streamed, whole_item_text)
    assert relayed.billed_output_tokens == litellm.token_counter(model="gpt-5.4-nano", text=streamed + whole_item_text)


@pytest.mark.asyncio
async def test_a_whole_reasoning_item_from_the_mcp_tool_loop_is_relayed_as_thinking_and_billed_on_disconnect() -> None:
    provider_stream: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200, stream=_ProviderStreamThatHangsAfterAWholeReasoningItem()),
        model="gpt-5.4-nano",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=_logging_obj_that_records_failures(_FailureRecorder()),
        request_data={"model": "gpt-5.4-nano", "input": "tell me a story"},
        custom_llm_provider="openai",
    )
    upstream: Final = MCPEnhancedStreamingIterator(base_iterator=provider_stream, mcp_events=[], tool_server_map={})
    frames: Final = AnthropicResponsesStreamWrapper(responses_stream=upstream, model="m").__aiter__()
    thinking: Final = [await frames.__anext__() for _ in range(3)][-1]

    partial: Final = provider_stream.partial_response_on_disconnect()
    await provider_stream.aclose()

    assert thinking["delta"] == {"type": "thinking_delta", "thinking": "Weighing which fox story fits best."}
    assert partial is not None, "thinking relayed through the MCP tool loop must still be billed"
    assert partial.response.usage.output_tokens == litellm.token_counter(
        model="gpt-5.4-nano", text="Weighing which fox story fits best."
    )


def test_an_mcp_call_streams_as_its_tool_use_and_result_blocks_before_the_answer() -> None:
    call: Final = {
        "type": "mcp_call",
        "id": "mcp_0abc",
        "server_label": "docs",
        "name": "read_wiki_structure",
        "arguments": '{"repoName": "BerriAI/litellm"}',
        "output": "1 Overview",
        "error": None,
    }

    chunks: Final = _process_all(
        [
            {"type": "response.output_item.added", "item": {**call, "arguments": "", "output": None}},
            {"type": "response.mcp_call_arguments.delta", "item_id": "mcp_0abc", "delta": '{"repoName"'},
            {"type": "response.output_item.done", "item": call},
            {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}},
            {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Overview"},
            {"type": "response.output_item.done", "item": {"type": "message", "id": "msg_1"}},
        ]
    )

    assert chunks == [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "mcp_tool_use",
                "id": "mcp_0abc",
                "name": "read_wiki_structure",
                "server_name": "docs",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"repoName": "BerriAI/litellm"}'},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "mcp_tool_result",
                "tool_use_id": "mcp_0abc",
                "is_error": False,
                "content": [{"type": "text", "text": "1 Overview"}],
            },
        },
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "Overview"}},
        {"type": "content_block_stop", "index": 2},
    ]


@pytest.mark.parametrize(
    "sources",
    [{}, {"sources": [{"type": "api", "name": "oai-weather"}]}],
    ids=["no_sources", "only_api_sources"],
)
def test_a_search_that_came_back_without_its_sources_streams_only_the_answer(sources: Mapping[str, object]) -> None:
    search: Final = {
        "type": "web_search_call",
        "id": "ws_0abc",
        "status": "completed",
        "action": {"type": "search", "query": "latest Python release", **sources},
    }

    chunks: Final = _process_all(
        [
            {"type": "response.output_item.added", "item": {"type": "web_search_call", "id": "ws_0abc"}},
            {"type": "response.output_item.done", "item": search},
            {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}},
            {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Python 3.15.3"},
            {"type": "response.output_item.done", "item": {"type": "message", "id": "msg_1"}},
        ],
        web_search_requested=True,
    )

    assert [chunk["content_block"]["type"] for chunk in chunks if chunk["type"] == "content_block_start"] == ["text"]


def test_each_web_search_streams_as_the_search_blocks_claude_code_counts() -> None:
    search: Final = {
        "type": "web_search_call",
        "id": "ws_0abc",
        "status": "completed",
        "action": {
            "type": "search",
            "query": "latest Python release",
            "sources": [
                {"type": "api", "name": "oai-weather"},
                {"type": "url", "url": "https://www.python.org/downloads/"},
            ],
        },
    }
    page_open: Final = {
        "type": "web_search_call",
        "id": "ws_0def",
        "status": "completed",
        "action": {"type": "open_page", "url": "https://www.python.org/downloads/"},
    }

    chunks: Final = _process_all(
        [
            {"type": "response.output_item.added", "item": {"type": "web_search_call", "id": "ws_0abc"}},
            {"type": "response.web_search_call.searching", "item_id": "ws_0abc"},
            {"type": "response.output_item.done", "item": search},
            {"type": "response.output_item.added", "item": {"type": "web_search_call", "id": "ws_0def"}},
            {"type": "response.output_item.done", "item": page_open},
            {"type": "response.output_item.added", "item": {"type": "message", "id": "msg_1"}},
            {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "Python 3.15.3"},
            {"type": "response.output_item.done", "item": {"type": "message", "id": "msg_1"}},
        ],
        web_search_requested=True,
    )

    assert chunks == [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "server_tool_use", "id": "srvtoolu_ws_0abc", "name": "web_search", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"query": "latest Python release"}'},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_ws_0abc",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://www.python.org/downloads/",
                        "title": "www.python.org",
                        "page_age": None,
                        "encrypted_content": "",
                    }
                ],
            },
        },
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "Python 3.15.3"}},
        {"type": "content_block_stop", "index": 2},
    ]


class TestClientToolSearchStream:
    @staticmethod
    def _search_turn() -> list[object]:
        done_item: Final = {
            "type": "tool_search_call",
            "id": "tsc_1",
            "call_id": "call_search",
            "execution": "client",
            "arguments": {"query": "weather forecast"},
            "status": "completed",
        }
        return [
            {"type": "response.created"},
            {
                "type": "response.output_item.added",
                "item": {
                    "type": "tool_search_call",
                    "id": "tsc_1",
                    "call_id": "call_search",
                    "execution": "client",
                    "arguments": {},
                    "status": "in_progress",
                },
            },
            {"type": "response.output_item.done", "item": done_item},
            {"type": "response.completed", "response": SimpleNamespace(output=[done_item], status="completed")},
        ]

    @staticmethod
    def _drain(events: list[object], tool_search_name: str | None) -> list[Mapping[str, object]]:
        async def _gen() -> AsyncIterator[object]:
            for event in events:
                yield event

        async def _run() -> list[Mapping[str, object]]:
            wrapper: Final = AnthropicResponsesStreamWrapper(
                responses_stream=_gen(), model="m", tool_search_name=tool_search_name
            )
            return [chunk async for chunk in wrapper]

        return asyncio.run(_run())

    def test_search_call_streams_as_one_search_tool_use_and_stops_for_the_tool(self):
        chunks: Final = self._drain(self._search_turn(), "ToolSearch")

        assert [c["content_block"] for c in chunks if c["type"] == "content_block_start"] == [
            {"type": "tool_use", "id": "call_search", "name": "ToolSearch", "input": {}}
        ]
        streamed_input: Final = "".join(
            str(_delta(c, "partial_json"))
            for c in chunks
            if c["type"] == "content_block_delta" and _delta(c, "type") == "input_json_delta"
        )
        assert json.loads(streamed_input) == {"query": "weather forecast"}
        assert [c["type"] for c in chunks if c["type"] == "content_block_stop"] == ["content_block_stop"]
        assert [_delta(c, "stop_reason") for c in chunks if c["type"] == "message_delta"] == ["tool_use"]

    def test_search_call_is_not_a_tool_use_without_a_client_search_tool(self):
        chunks: Final = self._drain(self._search_turn(), None)

        assert not [c for c in chunks if c["type"] == "content_block_start"]
        assert [_delta(c, "stop_reason") for c in chunks if c["type"] == "message_delta"] == ["end_turn"]


_RESPONSE_COMPLETED_WITH_PROVIDER_USAGE: Final = (
    b'data: {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": [], '
    b'"usage": {"input_tokens": 1200, "output_tokens": 900, "total_tokens": 2100}}}\n\n'
)


class _ProviderStreamThatHoldsItsUsageUntilReleased(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False
        self.paused = asyncio.Event()
        self.released = asyncio.Event()
        self.read_after_the_cut = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _RESPONSE_CREATED
        yield _MESSAGE_ADDED
        yield _TEXT_DELTA
        self.paused.set()
        await self.released.wait()
        self.read_after_the_cut = True
        yield _TEXT_DELTA
        yield _RESPONSE_COMPLETED_WITH_PROVIDER_USAGE

    async def aclose(self) -> None:
        self.closed = True


class _SuccessRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.billed_tokens: tuple[tuple[object, object], ...] = ()

    async def async_log_success_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        payload: Final = kwargs["standard_logging_object"]
        assert isinstance(payload, dict)
        self.billed_tokens = (*self.billed_tokens, (payload["prompt_tokens"], payload["completion_tokens"]))


def _bridged_anthropic_sse(
    provider_stream: _ProviderStreamThatHoldsItsUsageUntilReleased, success_recorder: _SuccessRecorder
) -> AnthropicResponsesSSEByteStream:
    logging_obj: Final = LitellmLogging(
        model="gpt-5.4-nano",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.datetime.now(datetime.timezone.utc),
        litellm_call_id="bridged-disconnect",
        function_id="bridged-disconnect",
        dynamic_async_success_callbacks=[success_recorder],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.4-nano", optional_params={"stream": True}, litellm_params={"custom_llm_provider": "openai"}
    )
    upstream: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200, stream=provider_stream),
        model="gpt-5.4-nano",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"model": "gpt-5.4-nano", "input": "hi"},
        custom_llm_provider="openai",
    )
    wrapper: Final = AnthropicResponsesStreamWrapper(responses_stream=upstream, model="gpt-5.4-nano")
    return wrapper.async_anthropic_sse_wrapper()


async def _cut_the_client_after_the_first_text_delta(
    sse: AnthropicResponsesSSEByteStream, provider_stream: _ProviderStreamThatHoldsItsUsageUntilReleased
) -> None:
    while b'"text_delta"' not in await sse.__anext__():
        pass
    waiting_on_the_provider: Final = asyncio.ensure_future(sse.__anext__())
    await provider_stream.paused.wait()
    _ = waiting_on_the_provider.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting_on_the_provider
    await sse.aclose()


async def _settle_and_await_the_logging_it_spawned(sse: AnthropicResponsesSSEByteStream, *, drain: bool) -> bool:
    from litellm.responses.streaming_iterator import settle_responses_stream_after_consumer_left

    tasks_before: Final = asyncio.all_tasks()
    drained: Final = await settle_responses_stream_after_consumer_left(sse, drain=drain)
    spawned: Final = asyncio.all_tasks() - tasks_before
    _ = await asyncio.wait_for(asyncio.gather(*spawned, return_exceptions=True), timeout=5)
    return drained


@pytest.mark.asyncio
async def test_a_bridged_messages_stream_cut_mid_text_bills_the_usage_the_provider_reports_once_drained():
    from litellm.responses.streaming_iterator import keep_responses_stream_open_for_disconnect_drain

    provider_stream: Final = _ProviderStreamThatHoldsItsUsageUntilReleased()
    success_recorder: Final = _SuccessRecorder()
    sse: Final = _bridged_anthropic_sse(provider_stream, success_recorder)
    keep_responses_stream_open_for_disconnect_drain(sse)

    await _cut_the_client_after_the_first_text_delta(sse, provider_stream)
    closed_when_the_client_left: Final = provider_stream.closed
    provider_stream.released.set()
    drained: Final = await _settle_and_await_the_logging_it_spawned(sse, drain=True)

    assert closed_when_the_client_left is False
    assert drained is True
    assert provider_stream.closed is True
    assert success_recorder.billed_tokens == ((1200, 900),)


@pytest.mark.asyncio
async def test_a_bridged_messages_stream_settled_without_a_drain_closes_the_provider_response_unread():
    from litellm.responses.streaming_iterator import keep_responses_stream_open_for_disconnect_drain

    provider_stream: Final = _ProviderStreamThatHoldsItsUsageUntilReleased()
    success_recorder: Final = _SuccessRecorder()
    sse: Final = _bridged_anthropic_sse(provider_stream, success_recorder)
    keep_responses_stream_open_for_disconnect_drain(sse)

    await _cut_the_client_after_the_first_text_delta(sse, provider_stream)
    provider_stream.released.set()
    drained: Final = await _settle_and_await_the_logging_it_spawned(sse, drain=False)

    assert drained is False
    assert provider_stream.closed is True
    assert provider_stream.read_after_the_cut is False
    assert success_recorder.billed_tokens == ()


@pytest.mark.asyncio
async def test_a_bridged_messages_stream_does_not_read_on_when_messages_drains_are_turned_off(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.llms.anthropic.messages.native import streaming_iterator as native_streaming_iterator
    from litellm.responses.streaming_iterator import keep_responses_stream_open_for_disconnect_drain

    monkeypatch.setattr(native_streaming_iterator, "ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS", 0)
    provider_stream: Final = _ProviderStreamThatHoldsItsUsageUntilReleased()
    success_recorder: Final = _SuccessRecorder()
    sse: Final = _bridged_anthropic_sse(provider_stream, success_recorder)
    keep_responses_stream_open_for_disconnect_drain(sse)

    await _cut_the_client_after_the_first_text_delta(sse, provider_stream)
    provider_stream.released.set()
    drained: Final = await _settle_and_await_the_logging_it_spawned(sse, drain=True)

    assert drained is False
    assert provider_stream.closed is True
    assert provider_stream.read_after_the_cut is False
    assert success_recorder.billed_tokens == ()


@pytest.mark.asyncio
async def test_a_superseded_bridged_messages_attempt_closes_its_provider_response_at_once_even_when_kept_open():
    from litellm.responses.streaming_iterator import keep_responses_stream_open_for_disconnect_drain

    provider_stream: Final = _ProviderStreamThatHoldsItsUsageUntilReleased()
    sse: Final = _bridged_anthropic_sse(provider_stream, _SuccessRecorder())
    keep_responses_stream_open_for_disconnect_drain(sse)
    while b'"text_delta"' not in await sse.__anext__():
        pass

    await aclose_superseded_attempt(sse)

    assert provider_stream.closed is True


@pytest.mark.asyncio
async def test_a_bridged_messages_read_on_stops_at_the_messages_drain_time_limit(monkeypatch: pytest.MonkeyPatch):
    from litellm.llms.anthropic.messages.responses_adapters import streaming_iterator as adapter_streaming_iterator
    from litellm.responses.streaming_iterator import keep_responses_stream_open_for_disconnect_drain

    monkeypatch.setattr(adapter_streaming_iterator, "ANTHROPIC_MESSAGES_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS", 0.05)
    provider_stream: Final = _ProviderStreamThatHoldsItsUsageUntilReleased()
    success_recorder: Final = _SuccessRecorder()
    sse: Final = _bridged_anthropic_sse(provider_stream, success_recorder)
    keep_responses_stream_open_for_disconnect_drain(sse)

    await _cut_the_client_after_the_first_text_delta(sse, provider_stream)
    drained: Final = await asyncio.wait_for(_settle_and_await_the_logging_it_spawned(sse, drain=True), timeout=5)

    assert drained is False
    assert provider_stream.closed is True
    assert provider_stream.read_after_the_cut is False
    assert success_recorder.billed_tokens == ()


def test_messages_stream_bridged_to_the_responses_api_carries_the_provider_headers_to_the_proxy():
    from litellm.litellm_core_utils.add_retry_fallback_headers import get_hidden_params_dict

    provider_headers: Final = {"llm_provider-x-firerouter-served-model": "served-model-1"}
    responses_stream: Final = SimpleNamespace(
        _hidden_params={"additional_headers": provider_headers, "model_id": "responses-deployment"}
    )
    wrapper: Final = AnthropicResponsesStreamWrapper(responses_stream=responses_stream, model="m")

    assert get_hidden_params_dict(wrapper.async_anthropic_sse_wrapper()) == {"additional_headers": provider_headers}


_PER_SECOND_API_BASE: Final = "http://upstream.test/v1"
_PER_SECOND_RESPONSE: Final = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "model": "gpt-5.4-mini",
    "status": "in_progress",
    "output": [],
}
_PER_SECOND_MESSAGE: Final = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "144", "annotations": []}],
}
_PER_SECOND_EVENTS: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "response.created", "sequence_number": 0, "response": _PER_SECOND_RESPONSE},
    {
        "type": "response.output_text.delta",
        "sequence_number": 1,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "delta": "144",
    },
    {
        "type": "response.completed",
        "sequence_number": 2,
        "response": {
            **_PER_SECOND_RESPONSE,
            "status": "completed",
            "output": [_PER_SECOND_MESSAGE],
            "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
        },
    },
)


@pytest.mark.asyncio
async def test_streamed_messages_on_the_responses_bridge_priced_per_second_reports_no_cost_before_it_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    deployment: Final = {
        "model": "openai/gpt-5.4-mini",
        "api_base": _PER_SECOND_API_BASE,
        "api_key": "local",
        "input_cost_per_second": 1.0,
    }
    router: Final = litellm.Router(model_list=[{"model_name": "per-second", "litellm_params": deployment}])
    sse: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _PER_SECOND_EVENTS)
    with respx.mock() as upstream:
        upstream.post(f"{_PER_SECOND_API_BASE}/responses").respond(
            text=sse, headers={"content-type": "text/event-stream"}
        )
        stream: Final = await router.aanthropic_messages(
            model="per-second", messages=[{"role": "user", "content": "12 * 12"}], max_tokens=16, stream=True
        )
        at_open: Final = dict(get_hidden_params(stream) or {})
        frames: Final = [frame async for frame in stream]

    assert any(b"144" in frame for frame in frames)
    assert "response_cost" not in at_open
    assert "callback_duration_ms" not in at_open
