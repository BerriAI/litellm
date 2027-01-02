"""
Tests for the Responses API streaming bridge in
litellm/responses/litellm_completion_transformation/streaming_iterator.py.

Ensures that when the underlying chat-completions stream includes tool_calls deltas,
LiteLLM emits Responses API streaming events (output_item.added + function_call_arguments.*).

Also ensures that tool calls that only appear in the final built response still get emitted
before response.completed, and that every event of a bridged stream carries the response id
spend tracking stores, so a follow-up previous_response_id still finds the conversation.
"""

import asyncio
import itertools
import json
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from itertools import accumulate, chain, islice, product
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import TypeAdapter

import litellm
from litellm.llms.bedrock.chat.invoke_handler import AWSEventStreamDecoder
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.vertex_ai.gemini.web_search_calls import gemini_web_search_calls
from litellm.responses.litellm_completion_transformation.streaming_iterator import (
    LiteLLMCompletionStreamingIterator,
)
from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import (
    BaseLiteLLMOpenAIResponseObject,
    OutputTextDeltaEvent,
    ResponsesAPIStreamEvents,
)
from litellm.types.responses.main import build_web_search_call
from litellm.types.utils import (
    Delta,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    Usage,
)
from litellm.utils import ModelResponseListIterator

CHAT_COMPLETION_ID = "chatcmpl-77d33d09-effa-4cd2-9c0d-c742d4358256"
RESPONSE_ID_EVENT_TYPES = frozenset({"response.created", "response.in_progress", "response.completed"})


def _chunk(content: str, finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-haiku-4-5",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(role="assistant", content=content),
                finish_reason=finish_reason,
            )
        ],
    )


class _FakeStreamWrapper:
    def __init__(self, chunks: Iterable[ModelResponseStream], records_chunks: bool = True) -> None:
        self._chunks = list(chunks)
        self._records_chunks: Final = records_chunks
        self.chunks: list[ModelResponseStream] = []
        self.logging_obj = MagicMock()

    def _next_chunk(self) -> ModelResponseStream:
        chunk: Final = self._chunks.pop(0)
        if self._records_chunks:
            self.chunks.append(chunk)
        return chunk

    def __iter__(self):
        return self

    def __next__(self):
        if not self._chunks:
            raise StopIteration
        return self._next_chunk()

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._next_chunk()


def _build_iterator(
    chunks: Iterable[ModelResponseStream], litellm_metadata: dict[str, object] | None = None
) -> LiteLLMCompletionStreamingIterator:
    return LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(chunks),
        request_input="What is the weather in San Francisco?",
        responses_api_request={},
        custom_llm_provider="anthropic",
        litellm_metadata=litellm_metadata or {},
    )


def _response_ids(events) -> list[str]:
    return [event.response.id for event in events if getattr(event, "type", None) in RESPONSE_ID_EVENT_TYPES]


def test_tool_call_delta_is_emitted_as_responses_events():
    iterator = LiteLLMCompletionStreamingIterator(
        model="test-model",
        litellm_custom_stream_wrapper=AsyncMock(),
        request_input="Test input",
        responses_api_request={},
    )

    # A streaming chunk with tool_calls delta but no text
    chunk = ModelResponseStream(
        id="chunk-1",
        created=123,
        model="test-model",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    role="assistant",
                    content="",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "do_thing", "arguments": '{"x":1}'},
                        }
                    ],
                ),
            )
        ],
    )

    evt1 = iterator._transform_chat_completion_chunk_to_response_api_chunk(chunk)
    assert evt1 is not None
    assert evt1.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
    assert evt1.output_index == 0

    # The arguments are now chunked, so we get the first delta chunk
    evt2 = iterator._transform_chat_completion_chunk_to_response_api_chunk(chunk)
    assert evt2 is not None
    assert evt2.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA
    assert evt2.item_id == "fc_call_1"
    assert evt2.output_index == 0
    # The delta will be a chunk of the arguments, not the full arguments
    assert len(evt2.delta) <= 10  # Chunks are max 10 characters


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    "tool_type,result_kind,expected_sources",
    [
        (
            "web_search",
            "valid",
            {"srvtoolu_01Search": ["https://example.com/one"], "srvtoolu_02Search": ["https://example.com/two"]},
        ),
        (
            "web_search_preview",
            "valid",
            {"srvtoolu_01Search": ["https://example.com/one"], "srvtoolu_02Search": ["https://example.com/two"]},
        ),
        ("function", "valid", {}),
        ("web_search", "unpaired", {"srvtoolu_01Search": ["https://example.com/one"]}),
        ("web_search", "web_fetch", {"srvtoolu_02Search": ["https://example.com/two"]}),
        ("web_search", "error", {"srvtoolu_01Search": [], "srvtoolu_02Search": ["https://example.com/two"]}),
    ],
)
async def test_web_search_stream_preserves_hosted_and_client_calls(sync_mode, tool_type, result_kind, expected_sources):
    call_ids: Final = ("srvtoolu_01Search", "srvtoolu_02Search")
    valid_results: Final = (
        {
            "type": "web_search_tool_result",
            "tool_use_id": call_ids[0],
            "content": [{"type": "web_search_result", "url": "https://example.com/one"}],
        },
        {
            "type": "web_search_tool_result",
            "tool_use_id": call_ids[1],
            "content": [{"type": "web_search_result", "url": "https://example.com/two"}],
        },
    )
    first_result: Final = (
        {**valid_results[0], "type": "web_fetch_tool_result"}
        if result_kind == "web_fetch"
        else {**valid_results[0], "content": {"type": "web_search_tool_result_error", "error_code": "unavailable"}}
        if result_kind == "error"
        else valid_results[0]
    )
    results: Final = [first_result] if result_kind == "unpaired" else [first_result, valid_results[1]]
    deltas: Final = (
        Delta(
            role="assistant",
            content=None,
            tool_calls=[
                {"index": 0, "id": call_ids[0], "type": "function", "function": {"name": "web_search", "arguments": ""}}
            ],
            provider_specific_fields={
                "web_search_calls": [
                    build_web_search_call(
                        call_ids[0],
                        {},
                        {"content": []},
                        status="in_progress",
                    )
                ]
                if tool_type != "function" and result_kind != "web_fetch"
                else [],
            },
        ),
        Delta(
            content=None,
            tool_calls=[
                {
                    "index": 1,
                    "id": "toolu_regular",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                }
            ],
        ),
        Delta(content=None, tool_calls=[{"index": 0, "function": {"arguments": '{"query":'}}]),
        Delta(content=None, tool_calls=[{"index": 0, "function": {"arguments": '"one"}'}}]),
        Delta(
            content=None,
            provider_specific_fields={
                "web_search_results": [first_result],
                "web_search_calls": [build_web_search_call(call_ids[0], {"query": "one"}, first_result)]
                if tool_type != "function" and first_result["type"] == "web_search_tool_result"
                else [],
            },
        ),
        Delta(
            content=None,
            provider_specific_fields={
                "web_search_results": results,
                "web_search_calls": [
                    build_web_search_call(
                        result["tool_use_id"],
                        {"query": "one" if result["tool_use_id"].endswith("01Search") else "two"},
                        result,
                    )
                    for result in results
                    if tool_type != "function" and result["type"] == "web_search_tool_result"
                ],
            },
        ),
        Delta(
            content="answer",
            tool_calls=[
                {
                    "index": 2,
                    "id": call_ids[1],
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query":"two"}'},
                }
            ],
        ),
    )
    chunks: Final = tuple(
        ModelResponseStream(
            id=CHAT_COMPLETION_ID,
            created=1748575031,
            model="claude-fable-5-1",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(index=0, delta=delta, finish_reason="stop" if index == len(deltas) - 1 else None)
            ],
        )
        for index, delta in enumerate(deltas)
    )
    request_tools: Final = (
        [{"type": "function", "name": "web_search", "parameters": {"type": "object"}}]
        if tool_type == "function"
        else [{"type": tool_type}]
    )
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-fable-5-1",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(chunks),
        request_input="search",
        responses_api_request={"tools": request_tools},
        custom_llm_provider="anthropic",
    )
    events: Final = (
        [event.model_dump(exclude_none=True) for event in iterator]
        if sync_mode
        else [event.model_dump(exclude_none=True) async for event in iterator]
    )
    completed: Final = events[-1]
    search_items: Final = {
        item["id"].removeprefix("ws_"): item
        for item in completed["response"]["output"]
        if item["type"] == "web_search_call"
    }
    function_items: Final = {
        item["call_id"]: item for item in completed["response"]["output"] if item["type"] == "function_call"
    }
    function_events: Final = [event for event in events if "function_call_arguments" in event["type"]]
    expected_functions: Final = set(call_ids).difference(expected_sources) | {"toolu_regular"}
    search_indexes: Final = {
        event["output_index"] for event in events if event["type"] == "response.web_search_call.completed"
    }
    completed_indexes: Final = {item["id"]: index for index, item in enumerate(completed["response"]["output"])}

    assert completed["type"] == "response.completed"
    assert [item["content"][0]["text"] for item in completed["response"]["output"] if item["type"] == "message"] == [
        "answer"
    ]
    assert set(search_items) == set(expected_sources)
    assert set(function_items) == expected_functions
    assert {event["item_id"] for event in function_events} == {item["id"] for item in function_items.values()}
    assert len(search_indexes) == len(expected_sources)
    for call_id, item in search_items.items():
        search_events = [
            event for event in events if event.get("item_id", event.get("item", {}).get("id")) == item["id"]
        ]
        assert [event["type"] for event in search_events] == [
            "response.output_item.added",
            "response.web_search_call.in_progress",
            "response.web_search_call.searching",
            "response.web_search_call.completed",
            "response.output_item.done",
        ]
        assert {event["output_index"] for event in search_events} == {completed_indexes[item["id"]]}
        assert search_events[0]["item"]["status"] == "in_progress"
        assert search_events[-1]["item"] == item
        assert item["status"] == ("failed" if result_kind == "error" and call_id.endswith("01Search") else "completed")
        assert item["action"]["type"] == "search"
        assert item["action"]["query"] == ("one" if call_id.endswith("01Search") else "two")
        assert item["action"]["queries"] == [item["action"]["query"]]
        assert [source["url"] for source in item["action"]["sources"]] == expected_sources[call_id]
    for call_id, item in function_items.items():
        argument_deltas = [
            event["delta"]
            for event in function_events
            if event["item_id"] == item["id"] and event["type"].endswith(".delta")
        ]
        assert json.loads("".join(argument_deltas)) == json.loads(item["arguments"])
        assert json.loads(item["arguments"]) == (
            {"city": "Paris"}
            if call_id == "toolu_regular"
            else {"query": "one" if call_id.endswith("01Search") else "two"}
        )
        assert any(
            event["type"] == "response.output_item.done"
            and event.get("item") == item
            and event["output_index"] == completed_indexes[item["id"]]
            for event in events
        )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_a_finished_anthropic_search_sharing_a_chunk_with_its_call_opens_after_the_text(sync_mode: bool) -> None:
    call_id: Final = "srvtoolu_01Search"
    result: Final = {
        "type": "web_search_tool_result",
        "tool_use_id": call_id,
        "content": [{"type": "web_search_result", "url": "https://example.com/one"}],
    }
    chunk: Final = ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-fable-5-1",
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
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-fable-5-1",
        litellm_custom_stream_wrapper=_FakeStreamWrapper((chunk,)),
        request_input="search",
        responses_api_request={"tools": [{"type": "web_search"}]},
        custom_llm_provider="anthropic",
    )

    events: Final = (
        [event.model_dump(exclude_none=True) for event in iterator]
        if sync_mode
        else [event.model_dump(exclude_none=True) async for event in iterator]
    )

    search_added_at: Final = tuple(
        position
        for position, event in enumerate(events)
        if event["type"] == "response.output_item.added" and event["item"]["type"] == "web_search_call"
    )
    assert len(search_added_at) == 1
    assert "response.output_text.delta" in [event["type"] for event in events[: search_added_at[0]]]


_STREAMED_WEB_FETCH_CALL: Final[tuple[dict[str, object], ...]] = (
    {
        "type": "message_start",
        "message": {
            "id": "msg_01Fetch",
            "type": "message",
            "role": "assistant",
            "content": [],
            "usage": {"input_tokens": 10, "output_tokens": 1},
        },
    },
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "server_tool_use", "id": "srvtoolu_01Fetch", "name": "web_fetch"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": '{"url": "https://example.com/"}'},
    },
    {"type": "content_block_stop", "index": 0},
)
_STREAMED_WEB_FETCH_RESULT: Final[tuple[dict[str, object], ...]] = (
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {
            "type": "web_fetch_tool_result",
            "tool_use_id": "srvtoolu_01Fetch",
            "content": {"type": "web_fetch_result", "url": "https://example.com/"},
        },
    },
    {"type": "content_block_stop", "index": 1},
)


def _streamed_text_then_weather_call(first_index: int) -> tuple[dict[str, object], ...]:
    return (
        {"type": "content_block_start", "index": first_index, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": first_index, "delta": {"type": "text_delta", "text": "Fetched."}},
        {"type": "content_block_stop", "index": first_index},
        {
            "type": "content_block_start",
            "index": first_index + 1,
            "content_block": {"type": "tool_use", "id": "toolu_01Weather", "name": "get_weather", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": first_index + 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'},
        },
        {"type": "content_block_stop", "index": first_index + 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 20},
        },
    )


def _anthropic_web_fetch_stream_events(fetch_finished: bool) -> tuple[dict[str, object], ...]:
    if fetch_finished:
        return (*_STREAMED_WEB_FETCH_CALL, *_STREAMED_WEB_FETCH_RESULT, *_streamed_text_then_weather_call(2))
    return (*_STREAMED_WEB_FETCH_CALL, *_streamed_text_then_weather_call(1))


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    ("fetch_finished", "expected_status", "expected_search_events"),
    [
        pytest.param(
            True,
            "completed",
            [
                ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                ResponsesAPIStreamEvents.WEB_SEARCH_CALL_IN_PROGRESS,
                ResponsesAPIStreamEvents.WEB_SEARCH_CALL_SEARCHING,
                ResponsesAPIStreamEvents.WEB_SEARCH_CALL_COMPLETED,
                ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            ],
            id="fetch_finished_in_this_turn",
        ),
        pytest.param(
            False,
            "in_progress",
            [
                ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                ResponsesAPIStreamEvents.WEB_SEARCH_CALL_IN_PROGRESS,
                ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            ],
            id="fetch_still_waiting_on_its_result",
        ),
    ],
)
@pytest.mark.asyncio
async def test_streamed_anthropic_web_fetch_is_a_hosted_open_page_call(
    sync_mode: bool,
    fetch_finished: bool,
    expected_status: str,
    expected_search_events: list[ResponsesAPIStreamEvents],
) -> None:
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    parser: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=sync_mode, json_mode=False)
    chunks: Final = [parser.chunk_parser(event) for event in _anthropic_web_fetch_stream_events(fetch_finished)]
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-sonnet-5-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(chunks),
        request_input="Fetch example.com and check the weather in Paris.",
        responses_api_request={
            "tools": [
                {"type": "web_fetch_20250910", "name": "web_fetch"},
                {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            ]
        },
        custom_llm_provider="anthropic",
    )

    events: Final = await _collect_events(iterator, sync_mode)

    completed: Final = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    assert [
        (item.id, item.status, item.action.model_dump())
        for item in completed.response.output
        if item.type == "web_search_call"
    ] == [("ws_srvtoolu_01Fetch", expected_status, {"type": "open_page", "url": "https://example.com/"})]
    assert [
        event.type
        for event in events
        if getattr(event, "item_id", getattr(getattr(event, "item", None), "id", None)) == "ws_srvtoolu_01Fetch"
    ] == expected_search_events
    assert [item.name for item in completed.response.output if item.type == "function_call"] == ["get_weather"]
    assert not any(
        event.item.name == "web_fetch"
        for event in events
        if getattr(event, "type", None) == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
        and event.item.type == "function_call"
    )


_STREAMED_PENDING_CODE_EXECUTION: Final[tuple[dict[str, object], ...]] = (
    _STREAMED_WEB_FETCH_CALL[0],
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "server_tool_use", "id": "srvtoolu_01Bash", "name": "bash_code_execution"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": '{"command": "ls"}'},
    },
    {"type": "content_block_stop", "index": 0},
    *_streamed_text_then_weather_call(1),
)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_streamed_anthropic_code_execution_is_never_a_client_function_call(sync_mode: bool) -> None:
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    parser: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=sync_mode, json_mode=False)
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-sonnet-5-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(
            [parser.chunk_parser(event) for event in _STREAMED_PENDING_CODE_EXECUTION]
        ),
        request_input="List the files, then check the weather in Paris.",
        responses_api_request={
            "tools": [
                {"type": "code_execution_20250825", "name": "code_execution"},
                {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            ]
        },
        custom_llm_provider="anthropic",
    )

    events: Final = await _collect_events(iterator, sync_mode)

    item_events: Final = [event for event in events if getattr(event, "item", None) is not None]
    assert {event.item.call_id for event in item_events if event.item.type == "function_call"} == {"toolu_01Weather"}
    completed: Final = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    assert [item.call_id for item in completed.response.output if item.type == "function_call"] == ["toolu_01Weather"]


def _streamed_anthropic_tool_search(search_arguments: str) -> tuple[dict[str, object], ...]:
    half: Final = len(search_arguments) // 2
    return (
        _STREAMED_WEB_FETCH_CALL[0],
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Searching."}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "server_tool_use", "id": "srvtoolu_01Search", "name": "tool_search_tool_regex"},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": search_arguments[:half]},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": search_arguments[half:]},
        },
        {"type": "content_block_stop", "index": 1},
        *_streamed_text_then_weather_call(2)[3:],
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    ("search_arguments", "expected_status", "expected_arguments"),
    [
        pytest.param('{"pattern": "weather"}', "completed", {"pattern": "weather"}, id="arguments_parse"),
        pytest.param('{"pattern": ', "incomplete", {}, id="arguments_cut_off"),
    ],
)
@pytest.mark.asyncio
async def test_streamed_anthropic_tool_search_keeps_its_place_before_the_function_call(
    sync_mode: bool, search_arguments: str, expected_status: str, expected_arguments: dict[str, str]
) -> None:
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    parser: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=sync_mode, json_mode=False)
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-sonnet-5-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(
            [parser.chunk_parser(event) for event in _streamed_anthropic_tool_search(search_arguments)]
        ),
        request_input="What is the weather in Paris right now?",
        responses_api_request={
            "tools": [
                {"type": "tool_search", "execution": "server"},
                {"type": "function", "name": "get_weather", "parameters": {"type": "object"}, "defer_loading": True},
            ]
        },
        custom_llm_provider="anthropic",
    )

    events: Final = await _collect_events(iterator, sync_mode)

    completed: Final = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    output: Final = completed.response.output
    assert [item.type for item in output] == ["message", "tool_search_call", "function_call"]
    assert (output[1].status, output[1].arguments) == (expected_status, expected_arguments)
    search_item_events: Final = [
        event for event in events if getattr(getattr(event, "item", None), "type", None) == "tool_search_call"
    ]
    assert [(event.type, event.output_index) for event in search_item_events] == [
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, 1),
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE, 1),
    ]


_STREAMED_PAUSED_WEB_SEARCH: Final[tuple[dict[str, object], ...]] = (
    _STREAMED_WEB_FETCH_CALL[0],
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "server_tool_use", "id": "srvtoolu_01Pending", "name": "web_search"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": '{"query": "next city"}'},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "pause_turn", "stop_sequence": None},
        "usage": {"output_tokens": 5},
    },
)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_streamed_paused_anthropic_web_search_lists_only_the_unrun_search(sync_mode: bool) -> None:
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    parser: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=sync_mode, json_mode=False)
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-sonnet-5-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(
            [parser.chunk_parser(event) for event in _STREAMED_PAUSED_WEB_SEARCH]
        ),
        request_input="Find the next city.",
        responses_api_request={"tools": [{"type": "web_search_20250305", "name": "web_search"}]},
        custom_llm_provider="anthropic",
    )

    events: Final = await _collect_events(iterator, sync_mode)

    completed: Final = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    assert [(item.type, item.status, item.action.query) for item in completed.response.output] == [
        ("web_search_call", "in_progress", "next city")
    ]
    assert not any(_is_message_item(event) for event in events)


def test_tool_calls_present_only_in_final_response_are_emitted_before_completed():
    iterator = LiteLLMCompletionStreamingIterator(
        model="test-model",
        litellm_custom_stream_wrapper=AsyncMock(),
        request_input="Test input",
        responses_api_request={},
    )

    # Construct a final ModelResponse with tool_calls on the message.
    # We bypass the stream builder and directly set iterator.litellm_model_response.
    response = ModelResponse(
        id="resp-1",
        created=123,
        model="test-model",
        object="chat.completion",
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "do_thing", "arguments": '{"y":2}'},
                            "index": 0,
                        }
                    ],
                },
            }
        ],
    )
    iterator.litellm_model_response = response

    # First common_done_event_logic call should yield tool events, not response.completed.
    evt1 = iterator.common_done_event_logic(sync_mode=True)
    assert evt1.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
    assert evt1.output_index == 0

    # Now delta events are emitted (arguments split into chunks)
    # Collect all delta events
    delta_events = []
    while True:
        evt = iterator.common_done_event_logic(sync_mode=True)
        if evt.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA:
            delta_events.append(evt)
        else:
            break

    # Verify we got delta events
    assert len(delta_events) > 0
    # Verify they reconstruct the original arguments
    concatenated_args = "".join(evt.delta for evt in delta_events)
    assert concatenated_args == '{"y":2}'

    # The last event should be FUNCTION_CALL_ARGUMENTS_DONE
    assert evt.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE
    assert evt.item_id == "fc_call_2"
    assert evt.output_index == 0
    assert evt.arguments == '{"y":2}'

    evt_final = iterator.common_done_event_logic(sync_mode=True)
    assert evt_final.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE
    assert evt_final.output_index == 0


def test_tool_call_arguments_are_chunked_to_match_openai_behavior():
    """
    Test that large tool call arguments are split into smaller chunks (size 10)
    to replicate OpenAI's native streaming behavior.

    This is especially important for providers like Bedrock that send complete
    arguments at once, which need to be split to match OpenAI's token-by-token streaming.
    """
    iterator = LiteLLMCompletionStreamingIterator(
        model="test-model",
        litellm_custom_stream_wrapper=AsyncMock(),
        request_input="Test input",
        responses_api_request={},
    )

    # Create a chunk with a large arguments string that should be split
    large_arguments = '{"param1": "value1", "param2": "value2", "param3": "value3"}'  # 67 chars
    chunk = ModelResponseStream(
        id="chunk-1",
        created=123,
        model="test-model",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(
                    role="assistant",
                    content="",
                    tool_calls=[
                        {
                            "id": "call_test",
                            "type": "function",
                            "function": {
                                "name": "test_function",
                                "arguments": large_arguments,
                            },
                        }
                    ],
                ),
            )
        ],
    )

    # Process the chunk once - it queues all events internally
    evt = iterator._transform_chat_completion_chunk_to_response_api_chunk(chunk)

    # First event should be OUTPUT_ITEM_ADDED
    assert evt is not None
    assert evt.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
    assert evt.output_index == 0

    # Collect all remaining delta events from the pending queue by creating empty chunks
    delta_events = []
    empty_chunk = ModelResponseStream(
        id="chunk-1",
        created=123,
        model="test-model",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                finish_reason=None,
                index=0,
                delta=Delta(role="assistant", content=""),
            )
        ],
    )

    # Keep draining pending events (expected: ceil(67 / 10) = 7 delta events)
    while iterator._pending_tool_events:
        evt = iterator._transform_chat_completion_chunk_to_response_api_chunk(empty_chunk)
        if evt and evt.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA:
            delta_events.append(evt)

    # Verify multiple delta events were created (at least 6 chunks for 67 chars)
    assert len(delta_events) >= 6  # 67 chars split into chunks of max 10 chars each

    # Verify each delta is at most 10 characters
    for evt in delta_events:
        assert len(evt.delta) <= 10
        assert evt.item_id == "fc_call_test"
        assert evt.output_index == 0

    # Verify all deltas concatenated equal the original arguments
    concatenated = "".join(evt.delta for evt in delta_events)
    assert concatenated == large_arguments


def test_tool_call_delta_without_id_uses_index_mapping():
    iterator = LiteLLMCompletionStreamingIterator(
        model="test-model",
        litellm_custom_stream_wrapper=AsyncMock(),
        request_input="Test input",
        responses_api_request={},
    )

    chunks = [
        [
            {
                "index": 0,
                "id": "call_abc123",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"lo'},
            }
        ],
        [{"index": 0, "type": "function", "function": {"arguments": 'cation":'}}],
        [{"index": 0, "type": "function", "function": {"arguments": ' "New'}}],
        [{"index": 0, "type": "function", "function": {"arguments": ' York"}'}}],
    ]

    for tool_calls in chunks:
        iterator._queue_tool_call_delta_events(tool_calls)

    all_events = []
    while iterator._pending_tool_events:
        all_events.append(iterator._pending_tool_events.pop(0))

    delta_events = [evt for evt in all_events if evt.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA]
    streamed_arguments = "".join(evt.delta for evt in delta_events)

    assert streamed_arguments == '{"location": "New York"}'

    output_item_added_events = [evt for evt in all_events if evt.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED]
    assert len(output_item_added_events) == 1
    assert output_item_added_events[0].item.id == "fc_call_abc123"
    assert output_item_added_events[0].item.call_id == "call_abc123"


def test_parallel_tool_calls_without_ids_use_index_mapping():
    iterator = LiteLLMCompletionStreamingIterator(
        model="test-model",
        litellm_custom_stream_wrapper=AsyncMock(),
        request_input="Test input",
        responses_api_request={},
    )

    iterator._queue_tool_call_delta_events(
        [
            {
                "index": 0,
                "id": "call_a",
                "type": "function",
                "function": {"name": "tool_a", "arguments": '{"x":'},
            },
            {
                "index": 1,
                "id": "call_b",
                "type": "function",
                "function": {"name": "tool_b", "arguments": '{"y":'},
            },
        ]
    )
    iterator._queue_tool_call_delta_events(
        [
            {"index": 0, "type": "function", "function": {"arguments": "1}"}},
            {"index": 1, "type": "function", "function": {"arguments": "2}"}},
        ]
    )

    all_events = []
    while iterator._pending_tool_events:
        all_events.append(iterator._pending_tool_events.pop(0))

    output_item_added_events = [evt for evt in all_events if evt.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED]
    assert len(output_item_added_events) == 2

    delta_events = [evt for evt in all_events if evt.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA]
    arguments_by_call_id = {}
    for evt in delta_events:
        arguments_by_call_id.setdefault(evt.item_id, "")
        arguments_by_call_id[evt.item_id] += evt.delta

    assert arguments_by_call_id["fc_call_a"] == '{"x":1}'
    assert arguments_by_call_id["fc_call_b"] == '{"y":2}'


def test_reused_index_with_new_call_id_marks_fallback_ambiguous():
    iterator = LiteLLMCompletionStreamingIterator(
        model="test-model",
        litellm_custom_stream_wrapper=AsyncMock(),
        request_input="Test input",
        responses_api_request={},
    )

    iterator._queue_tool_call_delta_events(
        [
            {
                "index": 0,
                "id": "call_a",
                "type": "function",
                "function": {"name": "tool_a", "arguments": '{"a":'},
            }
        ]
    )
    iterator._queue_tool_call_delta_events(
        [
            {
                "index": 0,
                "id": "call_b",
                "type": "function",
                "function": {"name": "tool_b", "arguments": '{"b":'},
            }
        ]
    )
    # Ambiguous chunk: index reused and id missing. We should skip fallback rather than misroute.
    iterator._queue_tool_call_delta_events(
        [
            {
                "index": 0,
                "type": "function",
                "function": {"arguments": "1}"},
            }
        ]
    )

    all_events = []
    while iterator._pending_tool_events:
        all_events.append(iterator._pending_tool_events.pop(0))

    delta_events = [evt for evt in all_events if evt.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA]
    arguments_by_call_id = {}
    for evt in delta_events:
        arguments_by_call_id.setdefault(evt.item_id, "")
        arguments_by_call_id[evt.item_id] += evt.delta

    assert arguments_by_call_id["fc_call_a"] == '{"a":'
    assert arguments_by_call_id["fc_call_b"] == '{"b":'
    assert arguments_by_call_id["fc_call_a"] != '{"a":1}'
    assert arguments_by_call_id["fc_call_b"] != '{"b":1}'


@pytest.mark.asyncio
async def test_streaming_events_share_the_chat_completion_response_id():
    """
    Every event of a bridged stream has to carry the same id, and that id has to decode
    to the chat completion id spend tracking stores as `request_id`. Otherwise a
    follow-up `previous_response_id` matches no session and the conversation is dropped.
    """
    iterator = _build_iterator([_chunk("Hello"), _chunk("!", finish_reason="stop")])

    events = [event async for event in iterator]

    response_ids = _response_ids(events)
    assert len(response_ids) == 3
    assert len(set(response_ids)) == 1
    decoded = ResponsesAPIRequestUtils.decode_responses_api_response_id(response_ids[0])
    assert decoded["response_id"] == CHAT_COMPLETION_ID
    assert decoded["custom_llm_provider"] == "anthropic"


class _ClosableStreamWrapper(_FakeStreamWrapper):
    def __init__(self, chunks: Iterable[ModelResponseStream]) -> None:
        super().__init__(chunks)
        self.closed = False

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_aclose_closes_the_bridged_chat_completion_stream():
    wrapper: Final = _ClosableStreamWrapper([_chunk("Hello"), _chunk("!", finish_reason="stop")])
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=wrapper,
        request_input="What is the weather in San Francisco?",
        responses_api_request={},
        custom_llm_provider="anthropic",
        litellm_metadata={},
    )

    await iterator.__anext__()
    await iterator.aclose()

    assert wrapper.closed is True


def test_sync_streaming_events_share_the_chat_completion_response_id():
    iterator = _build_iterator([_chunk("Hello"), _chunk("!", finish_reason="stop")])

    events = list(iterator)

    response_ids = _response_ids(events)
    assert len(response_ids) == 3
    assert len(set(response_ids)) == 1
    assert (
        ResponsesAPIRequestUtils.decode_responses_api_response_id(response_ids[0])["response_id"] == CHAT_COMPLETION_ID
    )


@pytest.mark.asyncio
async def test_streaming_emits_every_chunk_after_priming_the_response_id():
    iterator = _build_iterator([_chunk("Hel"), _chunk("lo"), _chunk("!", finish_reason="stop")])

    events = [event async for event in iterator]

    deltas = "".join(event.delta for event in events if getattr(event, "type", None) == "response.output_text.delta")
    assert deltas == "Hello!"


@pytest.mark.asyncio
async def test_streaming_response_id_falls_back_when_upstream_yields_nothing():
    iterator = _build_iterator([])

    events = [event async for event in iterator]

    response_ids = _response_ids(events)
    assert response_ids
    assert len(set(response_ids)) == 1
    assert response_ids[0].startswith("resp_")


def test_completed_event_restores_usage_hidden_by_stream_options_none():
    final_chunk = _chunk("", finish_reason="stop")
    final_chunk._hidden_params = {"usage": Usage(prompt_tokens=117, completion_tokens=5, total_tokens=122)}
    iterator = _build_iterator([_chunk("the document says hello"), final_chunk])

    events = list(iterator)

    completed = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    assert completed.response.usage.input_tokens == 117
    assert completed.response.usage.output_tokens == 5


def _empty_choices_chunk(usage: Usage | None = None) -> ModelResponseStream:
    return ModelResponseStream(id=CHAT_COMPLETION_ID, model="claude-haiku-4-5", choices=[], usage=usage)


@pytest.mark.asyncio
async def test_leading_empty_choices_chunk_does_not_kill_the_stream():
    """
    Azure leads some streams with a `prompt_filter_results` chunk whose `choices` is empty.
    The bridge used to index `choices[0]` on it and die before the first token.
    """
    iterator = _build_iterator([_empty_choices_chunk(), _chunk("Hello"), _chunk("!", finish_reason="stop")])

    events = [event async for event in iterator]

    event_types = [getattr(event, "type", None) for event in events]
    assert event_types.count(ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED) == 1
    assert (
        "".join(event.delta for event in events if event.type == ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA) == "Hello!"
    )
    assert event_types[-1] == ResponsesAPIStreamEvents.RESPONSE_COMPLETED


@pytest.mark.asyncio
async def test_trailing_empty_choices_usage_chunk_reaches_response_completed():
    """
    With `stream_options.include_usage` (which the bridge always sets) the last upstream chunk
    carries only usage and an empty `choices`. It must not crash the stream, and its usage must
    still land on `response.completed`.
    """
    usage: Final = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    iterator = _build_iterator([_chunk("Hello"), _chunk("", finish_reason="stop"), _empty_choices_chunk(usage)])

    events = [event async for event in iterator]

    completed = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    assert completed.response.usage.input_tokens == 10
    assert completed.response.usage.output_tokens == 5


def test_is_reasoning_end_ignores_empty_choices_chunk():
    assert _build_iterator([])._is_reasoning_end(_empty_choices_chunk()) is False


def test_object_tool_call_arguments_stream_as_valid_json():
    """A provider that sends decoded object arguments must still stream valid JSON.

    `str()` on a dict yields a Python repr with single quotes, which clients
    parsing function_call_arguments reject with errors like
    "Expecting ',' delimiter".
    """
    iterator = LiteLLMCompletionStreamingIterator(
        model="test-model",
        litellm_custom_stream_wrapper=AsyncMock(),
        request_input="Test input",
        responses_api_request={},
    )
    iterator._queue_tool_call_delta_events(
        [
            {
                "index": 0,
                "id": "call_obj",
                "type": "function",
                "function": {"name": "shell", "arguments": {"command": "ls", "flags": ["-l"]}},
            }
        ]
    )

    streamed_arguments = "".join(
        evt.delta
        for evt in iterator._pending_tool_events
        if evt.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA
    )

    assert json.loads(streamed_arguments) == {"command": "ls", "flags": ["-l"]}


def test_streamed_anthropic_tool_call_events_correlate_on_normalized_item_id():
    iterator = LiteLLMCompletionStreamingIterator(
        model="test-model",
        litellm_custom_stream_wrapper=AsyncMock(),
        request_input="Test input",
        responses_api_request={},
    )

    response = ModelResponse(
        id="resp-anthropic",
        created=123,
        model="test-model",
        object="chat.completion",
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "toolu_01AbCdEf",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                            "index": 0,
                        }
                    ],
                },
            }
        ],
    )
    iterator.litellm_model_response = response

    events = []
    while True:
        evt = iterator.common_done_event_logic(sync_mode=True)
        events.append(evt)
        if evt.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE:
            break

    added = [e for e in events if e.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED]
    deltas = [e for e in events if e.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA]
    dones = [e for e in events if e.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE]
    item_dones = [e for e in events if e.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE]

    assert len(added) == 1 and len(dones) == 1 and len(item_dones) == 1 and deltas
    assert added[0].item.id == "fc_toolu_01AbCdEf"
    assert added[0].item.call_id == "toolu_01AbCdEf"
    assert item_dones[0].item.id == "fc_toolu_01AbCdEf"
    assert item_dones[0].item.call_id == "toolu_01AbCdEf"
    for evt in deltas + dones:
        assert evt.item_id == added[0].item.id


def _tool_call_chunk(finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-haiku-4-5",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_pwd",
                            "type": "function",
                            "function": {"name": "run_command", "arguments": '{"command":"pwd"}'},
                            "index": 0,
                        }
                    ],
                ),
                finish_reason=finish_reason,
            )
        ],
    )


def test_streamed_named_tool_choice_is_echoed_in_responses_api_shape() -> None:
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper([_tool_call_chunk(finish_reason="tool_calls")]),
        request_input="Run the command pwd.",
        responses_api_request={
            "tools": [{"type": "function", "name": "run_command", "parameters": {"type": "object"}}],
            "tool_choice": {"type": "function", "name": "run_command"},
        },
        custom_llm_provider="anthropic",
        litellm_metadata={},
    )

    events: Final = list(iterator)

    response_events: Final = [event for event in events if getattr(event, "type", None) in RESPONSE_ID_EVENT_TYPES]
    assert [event.type for event in response_events] == [
        "response.created",
        "response.in_progress",
        "response.completed",
    ]
    assert [event.response.tool_choice for event in response_events] == [
        {"type": "function", "name": "run_command"},
        {"type": "function", "name": "run_command"},
        {"type": "function", "name": "run_command"},
    ]
    assert any(getattr(event, "type", None) == "response.output_item.done" for event in events)


def test_streamed_unrecognized_tool_choice_is_echoed_as_auto() -> None:
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper([_tool_call_chunk(finish_reason="tool_calls")]),
        request_input="Run the command pwd.",
        responses_api_request={
            "tools": [{"type": "function", "name": "run_command", "parameters": {"type": "object"}}],
            "tool_choice": "any",
        },
        custom_llm_provider="anthropic",
        litellm_metadata={},
    )

    response_events: Final = [event for event in iterator if getattr(event, "type", None) in RESPONSE_ID_EVENT_TYPES]

    assert [event.response.tool_choice for event in response_events] == ["auto", "auto", "auto"]


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ({"effort": "high"}, {"effort": "high", "summary": None}),
        ({"summary": "auto"}, {"effort": None, "summary": "auto"}),
    ],
)
def test_streamed_response_events_echo_requested_reasoning_with_both_keys(
    requested: dict[str, object], expected: dict[str, object]
) -> None:
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper([_tool_call_chunk(finish_reason="tool_calls")]),
        request_input="Run the command pwd.",
        responses_api_request={"reasoning": requested},
        custom_llm_provider="anthropic",
        litellm_metadata={},
    )

    echoed: Final = {
        event.type: event.model_dump(mode="json")["response"]["reasoning"]
        for event in iterator
        if getattr(event, "type", None) in RESPONSE_ID_EVENT_TYPES
    }

    assert echoed == {
        "response.created": expected,
        "response.in_progress": expected,
        "response.completed": expected,
    }


def _reasoning_chunk(reasoning: str, finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-haiku-4-5",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(role="assistant", reasoning_content=reasoning),
                finish_reason=finish_reason,
            )
        ],
    )


def _with_reasoning(chunk: ModelResponseStream, reasoning: str) -> ModelResponseStream:
    choice: Final = chunk.choices[0]
    delta: Final = Delta(**{**choice.delta.model_dump(), "reasoning_content": reasoning})
    return chunk.model_copy(
        update={"choices": [StreamingChoices(index=0, delta=delta, finish_reason=choice.finish_reason)]}
    )


def _with_citation(chunk: ModelResponseStream) -> ModelResponseStream:
    choice: Final = chunk.choices[0]
    annotations: Final = _annotation_only_chunk().choices[0].delta.annotations
    delta: Final = Delta(**{**choice.delta.model_dump(), "annotations": annotations})
    return chunk.model_copy(
        update={"choices": [StreamingChoices(index=0, delta=delta, finish_reason=choice.finish_reason)]}
    )


def _reasoning_then_text_chunks() -> tuple[ModelResponseStream, ...]:
    return (_reasoning_chunk("let me think"), _chunk("Hello"), _chunk("!", finish_reason="stop"))


def _reasoning_and_text_in_one_chunk() -> tuple[ModelResponseStream, ...]:
    return (_with_reasoning(_chunk("Hello!", finish_reason="stop"), "let me think"),)


def _signed_thinking_and_text_in_one_chunk() -> tuple[ModelResponseStream, ...]:
    chunk: Final = _chunk("Hello!", finish_reason="stop")
    signed_block: Final = {"type": "thinking", "thinking": "", "signature": "sig_only"}
    delta: Final = Delta(**{**chunk.choices[0].delta.model_dump(), "thinking_blocks": [signed_block]})
    return (chunk.model_copy(update={"choices": [StreamingChoices(index=0, delta=delta, finish_reason="stop")]}),)


StreamChunks = Callable[[], tuple[ModelResponseStream, ...]]

REASONING_THEN_TEXT_STREAMS: Final = pytest.mark.parametrize(
    "stream_chunks",
    [_reasoning_then_text_chunks, _reasoning_and_text_in_one_chunk],
    ids=["reasoning_then_text_chunks", "reasoning_and_text_in_one_chunk"],
)


def _event_text(events: list[BaseLiteLLMOpenAIResponseObject], event_type: ResponsesAPIStreamEvents) -> str:
    return "".join(event.delta for event in events if getattr(event, "type", None) == event_type)


def _annotation_only_chunk() -> ModelResponseStream:
    citation: Final = {"start_index": 0, "end_index": 2, "url": "https://example.com", "title": "Example"}
    return ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-haiku-4-5",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(role="assistant", annotations=[{"type": "url_citation", "url_citation": citation}]),
                finish_reason=None,
            )
        ],
    )


def _signature_only_thinking_chunk(signature: str) -> ModelResponseStream:
    return ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-haiku-4-5",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(
                    role="assistant",
                    thinking_blocks=[{"type": "thinking", "thinking": "", "signature": signature}],
                ),
                finish_reason=None,
            )
        ],
    )


async def _collect_events(
    iterator: LiteLLMCompletionStreamingIterator, sync_mode: bool
) -> list[BaseLiteLLMOpenAIResponseObject]:
    if sync_mode:
        return list(iterator)
    return [event async for event in iterator]


def _is_message_item(event: BaseLiteLLMOpenAIResponseObject) -> bool:
    return getattr(getattr(event, "item", None), "type", None) == "message"


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_tool_only_stream_emits_no_message_item_events(sync_mode: bool):
    iterator: Final = _build_iterator([_tool_call_chunk(), _chunk("", finish_reason="tool_calls")])

    events: Final = await _collect_events(iterator, sync_mode)

    message_item_events = [
        event
        for event in events
        if getattr(event, "type", None)
        in (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
        and _is_message_item(event)
    ]
    assert message_item_events == []
    assert [
        event
        for event in events
        if str(getattr(event, "type", "")).startswith("response.output_text")
        or getattr(event, "type", None)
        in (ResponsesAPIStreamEvents.CONTENT_PART_ADDED, ResponsesAPIStreamEvents.CONTENT_PART_DONE)
    ] == []
    assert any(getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED for event in events)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    "leading_chunk",
    [pytest.param(_chunk(""), id="empty-text-delta"), pytest.param(_reasoning_chunk(""), id="empty-reasoning-delta")],
)
@pytest.mark.asyncio
async def test_empty_leading_delta_does_not_open_a_message_item_ahead_of_a_tool_call(
    sync_mode: bool, leading_chunk: ModelResponseStream
):
    iterator: Final = _build_iterator([leading_chunk, _tool_call_chunk(), _chunk("", finish_reason="tool_calls")])

    events: Final = await _collect_events(iterator, sync_mode)

    item_events: Final = [
        (event.type, event.item.type)
        for event in events
        if getattr(event, "type", None)
        in (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
    ]
    assert item_events == [
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, "function_call"),
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE, "function_call"),
    ]
    completed: Final = [
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    ]
    assert [item.type for item in completed[0].response.output] == ["function_call"]


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_empty_leading_delta_still_opens_the_message_item_for_the_first_text_delta(sync_mode: bool):
    iterator: Final = _build_iterator([_chunk(""), _chunk("Hi"), _chunk("", finish_reason="stop")])

    events: Final = await _collect_events(iterator, sync_mode)

    added_types: Final = [
        event.item.type
        for event in events
        if getattr(event, "type", None) == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
    ]
    assert added_types == ["message"]
    completed: Final = [
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    ]
    assert completed[0].response.output_text == "Hi"


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_annotation_only_leading_delta_opens_the_message_item_before_its_annotation(sync_mode: bool):
    iterator: Final = _build_iterator([_annotation_only_chunk(), _chunk("Hi"), _chunk("", finish_reason="stop")])

    events: Final = await _collect_events(iterator, sync_mode)

    event_types: Final = [getattr(event, "type", None) for event in events]
    assert ResponsesAPIStreamEvents.OUTPUT_TEXT_ANNOTATION_ADDED in event_types
    assert event_types.index(ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED) < event_types.index(
        ResponsesAPIStreamEvents.OUTPUT_TEXT_ANNOTATION_ADDED
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_signature_only_thinking_streams_a_replayable_reasoning_item(sync_mode: bool):
    iterator: Final = _build_iterator([_signature_only_thinking_chunk("sig_only"), _chunk("4", finish_reason="stop")])

    events: Final = await _collect_events(iterator, sync_mode)

    added_item_types: Final = [
        event.item.type
        for event in events
        if getattr(event, "type", None) == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
    ]
    completed: Final = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    reasoning_items: Final = [item for item in completed.response.output if getattr(item, "type", None) == "reasoning"]
    assert added_item_types[0] == "reasoning"
    assert len(reasoning_items) == 1
    assert json.loads(reasoning_items[0].encrypted_content)[0]["signature"] == "sig_only"


@REASONING_THEN_TEXT_STREAMS
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_reasoning_then_text_announces_message_item_before_text_events(
    stream_chunks: StreamChunks, sync_mode: bool
):
    iterator: Final = _build_iterator(stream_chunks())

    events: Final = await _collect_events(iterator, sync_mode)

    announced_message_ids: set[str] = set()
    announced_indexes_by_item_type: dict[str, int] = {}
    content_part_added_seen = False
    saw_text_delta = False
    for event in events:
        event_type = getattr(event, "type", None)
        if event_type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED:
            announced_indexes_by_item_type[event.item.type] = event.output_index
            if _is_message_item(event):
                announced_message_ids.add(event.item.id)
        elif event_type == ResponsesAPIStreamEvents.CONTENT_PART_ADDED:
            content_part_added_seen = True
        elif event_type in (
            ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
            ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE,
            ResponsesAPIStreamEvents.CONTENT_PART_DONE,
        ):
            assert event.item_id in announced_message_ids
            if event_type == ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA:
                assert content_part_added_seen
                saw_text_delta = True
        elif event_type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE and _is_message_item(event):
            assert event.item.id in announced_message_ids
    assert saw_text_delta
    assert _event_text(events, ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA) == "Hello!"
    assert _event_text(events, ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA) == "let me think"
    assert announced_indexes_by_item_type["message"] != announced_indexes_by_item_type["reasoning"]


@pytest.mark.parametrize(
    "stream_chunks",
    [_reasoning_then_text_chunks, _reasoning_and_text_in_one_chunk, _signed_thinking_and_text_in_one_chunk],
    ids=["reasoning_then_text_chunks", "reasoning_and_text_in_one_chunk", "signed_thinking_and_text_in_one_chunk"],
)
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_reasoning_item_closes_before_message_item_opens(stream_chunks: StreamChunks, sync_mode: bool):
    iterator: Final = _build_iterator(stream_chunks())

    events: Final = await _collect_events(iterator, sync_mode)

    item_lifecycle: Final = [
        (event.type, event.item.type)
        for event in events
        if getattr(event, "type", None)
        in (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
    ]
    assert item_lifecycle == [
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, "reasoning"),
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE, "reasoning"),
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, "message"),
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE, "message"),
    ]
    assert _event_text(events, ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA) == "Hello!"


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_tool_then_reasoning_then_text_gives_message_its_own_output_index(sync_mode: bool):
    iterator: Final = _build_iterator(
        [
            _tool_call_chunk(),
            _reasoning_chunk("thinking"),
            _chunk("Hello"),
            _chunk("!", finish_reason="stop"),
        ]
    )

    events: Final = await _collect_events(iterator, sync_mode)
    output_item_added_events: Final = [
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
    ]
    message_item_adds: Final = [event for event in output_item_added_events if _is_message_item(event)]
    function_call_adds: Final = [
        event for event in output_item_added_events if getattr(event.item, "type", None) == "function_call"
    ]

    assert len(message_item_adds) == 1
    assert all(message_item_adds[0].output_index != event.output_index for event in function_call_adds)

    output_indexes_by_item_id: Final = {event.item.id: event.output_index for event in output_item_added_events}
    assert len(output_indexes_by_item_id) == len(set(output_indexes_by_item_id.values()))


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_reasoning_item_closes_before_a_tool_call_from_the_same_chunk_opens(sync_mode: bool):
    iterator: Final = _build_iterator([_with_reasoning(_tool_call_chunk(finish_reason="tool_calls"), "let me think")])

    events: Final = await _collect_events(iterator, sync_mode)

    item_lifecycle: Final = [
        (event.type, event.item.type)
        for event in events
        if getattr(event, "type", None)
        in (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE)
    ]
    assert item_lifecycle == [
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, "reasoning"),
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE, "reasoning"),
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, "function_call"),
        (ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE, "function_call"),
    ]


def _text_opening_a_tool_call_chunk(content: str, arguments: str = "") -> ModelResponseStream:
    return ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-haiku-5-5",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(
                    role="assistant",
                    content=content,
                    tool_calls=[
                        {
                            "id": "call_weather",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": arguments},
                            "index": 0,
                        }
                    ],
                ),
                finish_reason=None,
            )
        ],
    )


def _tool_arguments_chunk(arguments: str, finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-haiku-5-5",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(
                    content=None,
                    tool_calls=[{"type": "function", "function": {"arguments": arguments}, "index": 0}],
                ),
                finish_reason=finish_reason,
            )
        ],
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_tool_call_opened_in_a_text_chunk_streams_each_argument_delta(sync_mode: bool) -> None:
    argument_pieces: Final = ('{"', "city", '"', ': "', "Paris", '"', "}")
    iterator: Final = _build_iterator(
        [
            _text_opening_a_tool_call_chunk("</think>"),
            *(_tool_arguments_chunk(piece) for piece in argument_pieces),
            _chunk("", finish_reason="tool_calls"),
        ]
    )

    events: Final = await _collect_events(iterator, sync_mode)

    assert _event_text(events, ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA) == "</think>"
    assert [
        event.delta
        for event in events
        if getattr(event, "type", None) == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA
    ] == list(argument_pieces)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_tool_call_sharing_a_chunk_with_text_opens_after_the_whole_message(sync_mode: bool) -> None:
    iterator: Final = _build_iterator(
        [
            _text_opening_a_tool_call_chunk("Checking ", arguments='{"city": "Paris"}'),
            _chunk("the "),
            _chunk("weather now."),
            _chunk("", finish_reason="tool_calls"),
        ]
    )

    events: Final = await _collect_events(iterator, sync_mode)

    event_types: Final = [getattr(event, "type", None) for event in events]
    function_call_added_at: Final = next(
        position
        for position, event in enumerate(events)
        if event_types[position] == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED and event.item.type == "function_call"
    )
    streamed: Final = [
        event
        for event in events
        if getattr(event, "type", None)
        in (ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA, ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA)
    ]
    assert ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA not in event_types[function_call_added_at:]
    assert [event.sequence_number for event in streamed] == sorted(event.sequence_number for event in streamed)
    assert _event_text(events, ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA) == "Checking the weather now."
    assert _event_text(events, ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA) == '{"city": "Paris"}'


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_tool_only_stream_puts_the_function_call_at_output_index_zero(sync_mode: bool):
    iterator: Final = _build_iterator([_tool_call_chunk(), _chunk("", finish_reason="tool_calls")])

    events: Final = await _collect_events(iterator, sync_mode)

    indexed_events: Final = [event for event in events if hasattr(event, "output_index")]
    assert indexed_events
    assert {event.output_index for event in indexed_events} == {0}
    completed: Final = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    assert [item.type for item in completed.response.output] == ["function_call"]


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_completed_output_follows_the_streamed_output_indexes(sync_mode: bool):
    iterator: Final = _build_iterator(
        [
            _reasoning_chunk("thinking"),
            _tool_call_chunk(),
            _chunk("Hello"),
            _chunk("!", finish_reason="stop"),
        ]
    )

    events: Final = await _collect_events(iterator, sync_mode)

    added: Final = [
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
    ]
    assert [event.output_index for event in added] == list(range(len(added)))
    completed: Final = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    assert [item.type for item in completed.response.output] == [event.item.type for event in added]
    assert [item.id for item in completed.response.output] == [event.item.id for event in added]


_REASONING_ITEM_EVENT_TYPES: Final = frozenset(
    {
        ResponsesAPIStreamEvents.RESPONSE_PART_ADDED,
        ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA,
        ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DONE,
        ResponsesAPIStreamEvents.REASONING_SUMMARY_PART_DONE,
    }
)


def _reasoning_item_ids(events: list[BaseLiteLLMOpenAIResponseObject]) -> set[str]:
    completed: Final = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    streamed_items: Final = {
        event.item.id for event in events if getattr(getattr(event, "item", None), "type", None) == "reasoning"
    }
    scoped_events: Final = {
        event.item_id for event in events if getattr(event, "type", None) in _REASONING_ITEM_EVENT_TYPES
    }
    completed_items: Final = {item.id for item in completed.response.output if item.type == "reasoning"}
    return streamed_items | scoped_events | completed_items


@pytest.mark.parametrize(
    "stream_chunks",
    [_reasoning_then_text_chunks, _signed_thinking_and_text_in_one_chunk],
    ids=["reasoning_then_text_chunks", "signed_thinking_and_text_in_one_chunk"],
)
@pytest.mark.parametrize(
    "litellm_metadata, origin",
    [({"encrypted_content_affinity_enabled": True, "model_info": {"id": "dep-1"}}, "dep-1"), ({}, None)],
    ids=["affinity-on", "affinity-off"],
)
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_reasoning_item_keeps_one_id_across_bridged_events_and_completed_output(
    stream_chunks: StreamChunks, litellm_metadata: dict[str, object], origin: str | None, sync_mode: bool
):
    events: Final = await _collect_events(_build_iterator(stream_chunks(), litellm_metadata), sync_mode)

    reasoning_ids: Final = _reasoning_item_ids(events)
    assert len(reasoning_ids) == 1
    decoded: Final = ResponsesAPIRequestUtils.decode_encrypted_item_id(next(iter(reasoning_ids)))
    assert (decoded or {}).get("model_id") == origin
    message_ids: Final = {event.item.id for event in events if _is_message_item(event)}
    assert message_ids
    assert [ResponsesAPIRequestUtils.decode_encrypted_item_id(item_id) for item_id in message_ids] == [None]


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_reasoning_only_stream_lists_no_message_item_it_never_announced(sync_mode: bool):
    iterator: Final = _build_iterator([_reasoning_chunk("thinking"), _chunk("", finish_reason="stop")])

    events: Final = await _collect_events(iterator, sync_mode)

    added: Final = [
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
    ]
    assert [event.item.type for event in added] == ["reasoning"]
    completed: Final = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    assert [item.type for item in completed.response.output] == ["reasoning"]


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_empty_answer_stream_keeps_the_message_item_it_announced(sync_mode: bool):
    iterator: Final = _build_iterator([_chunk("", finish_reason="stop")])

    events: Final = await _collect_events(iterator, sync_mode)

    added: Final = [
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
    ]
    assert [event.item.type for event in added] == ["message"]
    completed: Final = next(
        event for event in events if getattr(event, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    assert [item.type for item in completed.response.output] == ["message"]
    assert [item.id for item in completed.response.output] == [added[0].item.id]


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_plain_text_stream_announces_exactly_one_message_item(sync_mode: bool):
    iterator: Final = _build_iterator([_chunk("Hel"), _chunk("lo", finish_reason="stop")])

    events: Final = await _collect_events(iterator, sync_mode)

    message_item_adds = [
        event
        for event in events
        if getattr(event, "type", None) == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED and _is_message_item(event)
    ]
    assert len(message_item_adds) == 1
    for event in events:
        if getattr(event, "type", None) in (
            ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
            ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE,
        ):
            assert event.item_id == message_item_adds[0].item.id


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_anthropic_tool_search_call_streams_as_tool_search_call_item(sync_mode: bool):
    deltas: Final = (
        Delta(
            content=None,
            tool_calls=[
                {
                    "index": 0,
                    "id": "srvtoolu_01Search",
                    "type": "function",
                    "function": {"name": "tool_search_tool_regex", "arguments": ""},
                }
            ],
        ),
        Delta(content=None, tool_calls=[{"index": 0, "function": {"arguments": '{"pattern": '}}]),
        Delta(content=None, tool_calls=[{"index": 0, "function": {"arguments": '"weather|forecast"}'}}]),
        Delta(
            content=None,
            tool_calls=[
                {
                    "index": 1,
                    "id": "toolu_01Weather",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                }
            ],
        ),
    )
    chunks: Final = tuple(
        ModelResponseStream(
            id=CHAT_COMPLETION_ID,
            created=1748575031,
            model="claude-sonnet-5-5",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(index=0, delta=delta, finish_reason="tool_calls" if index == len(deltas) - 1 else None)
            ],
        )
        for index, delta in enumerate(deltas)
    )
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-sonnet-5-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(chunks),
        request_input="What is the weather in Paris right now?",
        responses_api_request={
            "tools": [
                {"type": "tool_search", "execution": "server"},
                {"type": "function", "name": "get_weather", "parameters": {"type": "object"}, "defer_loading": True},
            ]
        },
        custom_llm_provider="anthropic",
    )
    events: Final = (
        [event.model_dump(exclude_none=True) for event in iterator]
        if sync_mode
        else [event.model_dump(exclude_none=True) async for event in iterator]
    )
    completed: Final = events[-1]
    output: Final = completed["response"]["output"]
    search_item: Final = next(item for item in output if item["type"] == "tool_search_call")
    function_item: Final = next(item for item in output if item["type"] == "function_call")
    search_events: Final = [
        event for event in events if event.get("item_id", event.get("item", {}).get("id")) == search_item["id"]
    ]
    function_events: Final = [
        event for event in events if event.get("item_id", event.get("item", {}).get("id")) == function_item["id"]
    ]

    assert completed["type"] == "response.completed"
    assert search_item["id"] == "tsc_srvtoolu_01Search"
    assert search_item["call_id"] == "srvtoolu_01Search"
    assert search_item["arguments"] == {"pattern": "weather|forecast"}
    assert search_item["execution"] == "server"
    assert search_item["status"] == "completed"
    assert [event["type"] for event in search_events] == [
        "response.output_item.added",
        "response.output_item.done",
    ]
    assert search_events[0]["item"]["status"] == "in_progress"
    assert search_events[0]["item"]["arguments"] == {}
    assert search_events[-1]["item"] == search_item
    assert function_item["name"] == "get_weather"
    assert json.loads(function_item["arguments"]) == {"city": "Paris"}
    assert "response.function_call_arguments.done" in [event["type"] for event in function_events]
    assert {event["output_index"] for event in search_events}.isdisjoint(
        {event["output_index"] for event in function_events}
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_caller_function_named_like_the_search_tool_streams_as_function_call(sync_mode: bool):
    chunk: Final = ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-sonnet-5-5",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                finish_reason="tool_calls",
                delta=Delta(
                    content=None,
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "call_01Mine",
                            "type": "function",
                            "function": {"name": "tool_search_tool_regex", "arguments": '{"pattern": "weather"}'},
                        }
                    ],
                ),
            )
        ],
    )
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-sonnet-5-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper((chunk,)),
        request_input="What is the weather in Paris right now?",
        responses_api_request={
            "tools": [
                {"type": "tool_search", "execution": "server"},
                {"type": "function", "name": "tool_search_tool_regex", "parameters": {"type": "object"}},
            ]
        },
        custom_llm_provider="anthropic",
    )
    events: Final = (
        [event.model_dump(exclude_none=True) for event in iterator]
        if sync_mode
        else [event.model_dump(exclude_none=True) async for event in iterator]
    )
    output: Final = events[-1]["response"]["output"]

    assert [(item["type"], item["name"]) for item in output] == [("function_call", "tool_search_tool_regex")]
    assert "response.function_call_arguments.done" in [event["type"] for event in events]


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_a_compaction_block_without_its_summary_streams_no_compaction_item(sync_mode: bool):
    deltas: Final = (
        Delta(
            role="assistant",
            content="",
            provider_specific_fields={"compaction_blocks": [{"type": "compaction", "content": None}]},
        ),
        Delta(content="Ok."),
    )
    chunks: Final = tuple(
        ModelResponseStream(
            id=CHAT_COMPLETION_ID,
            created=1748575031,
            model="claude-sonnet-5-5",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(index=0, delta=delta, finish_reason="stop" if index == len(deltas) - 1 else None)
            ],
        )
        for index, delta in enumerate(deltas)
    )
    iterator: Final = _build_iterator(chunks)
    events: Final = (
        [event.model_dump(exclude_none=True) for event in iterator]
        if sync_mode
        else [event.model_dump(exclude_none=True) async for event in iterator]
    )

    assert [event["item"]["type"] for event in events if "item" in event] == ["message", "message"]
    assert [item["type"] for item in events[-1]["response"]["output"]] == ["message"]


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("batches", [(5,), (2, 3)])
@pytest.mark.parametrize("with_text", [True, False])
@pytest.mark.parametrize("reasoning_first", [True, False])
@pytest.mark.asyncio
async def test_all_citation_batches_stream_before_message_done(
    sync_mode: bool, batches: tuple[int, ...], with_text: bool, reasoning_first: bool
) -> None:
    annotations: Final = [
        {
            "type": "url_citation",
            "url_citation": {
                "start_index": 0,
                "end_index": 5,
                "url": f"https://example.com/{index}",
                "title": f"Source {index}",
            },
        }
        for index in range(sum(batches))
    ]
    citation_chunks: Final = tuple(
        ModelResponseStream(
            id=CHAT_COMPLETION_ID,
            created=1748575031,
            model="claude-haiku-4-5",
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        role="assistant",
                        content="!" if with_text else "",
                        annotations=annotations[end - size : end],
                    ),
                    finish_reason="stop" if end == len(annotations) else None,
                )
            ],
        )
        for size, end in zip(batches, accumulate(batches), strict=True)
    )
    reasoning_chunks: Final = _reasoning_then_text_chunks()[:1] if reasoning_first else ()
    chunks: Final = (*reasoning_chunks, _chunk("Claim"), *citation_chunks)

    events: Final = await _collect_events(_build_iterator(chunks), sync_mode)

    added: Final = [event for event in events if event.type == "response.output_text.annotation.added"]
    terminal: Final = events[-1]
    message: Final = next(item for item in terminal.response.output if item.type == "message")
    final_annotations: Final = [annotation.model_dump() for annotation in message.content[0].annotations]
    assert [event.annotation for event in added] == final_annotations
    assert len(added) == len(annotations)
    assert [event.annotation_index for event in added] == list(range(len(annotations)))
    message_index: Final = next(
        event.output_index
        for event in events
        if event.type == "response.output_item.added" and event.item.type == "message"
    )
    assert all(event.item_id == message.id and event.output_index == message_index for event in added)
    done_index: Final = next(index for index, event in enumerate(events) if event.type == "response.output_text.done")
    assert all(events.index(event) < done_index for event in added)
    assert message.content[0].text == "Claim" + ("!" * len(batches) if with_text else "")


def _citation_after_reasoning_chunks() -> tuple[ModelResponseStream, ...]:
    return (_reasoning_chunk("let me think"), _annotation_only_chunk())


def _citation_with_reasoning_chunks() -> tuple[ModelResponseStream, ...]:
    return (_with_reasoning(_annotation_only_chunk(), "let me think"),)


def _citation_between_reasoning_chunks() -> tuple[ModelResponseStream, ...]:
    return (_reasoning_chunk("let me "), _annotation_only_chunk(), _reasoning_chunk("think"))


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    "stream_chunks",
    [_citation_after_reasoning_chunks, _citation_with_reasoning_chunks, _citation_between_reasoning_chunks],
    ids=["citation_after_reasoning", "citation_with_reasoning", "citation_between_reasoning"],
)
@pytest.mark.asyncio
async def test_citation_during_reasoning_streams_once_reasoning_closes(
    stream_chunks: StreamChunks, sync_mode: bool
) -> None:
    chunks: Final = (*stream_chunks(), _chunk("Claim", finish_reason="stop"))
    events: Final = await _collect_events(_build_iterator(chunks), sync_mode)

    output: Final = events[-1].response.output
    message_index: Final = next(index for index, item in enumerate(output) if item.type == "message")
    message: Final = output[message_index]
    reasoning: Final = next(item for item in output if item.type == "reasoning")
    reasoning_done: Final = next(
        index
        for index, event in enumerate(events)
        if event.type == "response.output_item.done" and event.item.type == "reasoning"
    )
    message_added: Final = next(index for index, event in enumerate(events) if _is_message_item(event))
    part_added: Final = next(index for index, event in enumerate(events) if event.type == "response.content_part.added")
    text_done: Final = next(index for index, event in enumerate(events) if event.type == "response.output_text.done")
    citations: Final = [event for event in events if event.type == "response.output_text.annotation.added"]
    reasoning_deltas: Final = [
        index for index, event in enumerate(events) if event.type == "response.reasoning_summary_text.delta"
    ]
    summary_done: Final = next(event for event in events if event.type == "response.reasoning_summary_text.done")
    text_delta: Final = next(event for event in events if event.type == "response.output_text.delta")

    assert len(citations) == 1
    assert reasoning_done < message_added < part_added < events.index(citations[0]) < text_done
    assert all(index < reasoning_done for index in reasoning_deltas)
    assert summary_done.text == reasoning.content[0].text == "let me think"
    assert citations[0].item_id == message.id
    assert citations[0].output_index == message_index
    assert citations[0].annotation_index == 0
    assert [event.annotation for event in citations] == [entry.model_dump() for entry in message.content[0].annotations]
    assert ("sequence_number" in citations[0].model_dump()) == ("sequence_number" in text_delta.model_dump())
    assert message.content[0].text == "Claim"


def _citation_then_tool_call_finishing_chunks() -> tuple[ModelResponseStream, ...]:
    return (_annotation_only_chunk(), _tool_call_chunk(finish_reason="tool_calls"))


def _reasoning_citation_then_tool_call_finishing_chunks() -> tuple[ModelResponseStream, ...]:
    return (_reasoning_chunk("let me think"), *_citation_then_tool_call_finishing_chunks())


def _reasoning_citation_tool_call_then_empty_finish_chunks() -> tuple[ModelResponseStream, ...]:
    return (
        _reasoning_chunk("let me think"),
        _annotation_only_chunk(),
        _tool_call_chunk(),
        _chunk("", finish_reason="tool_calls"),
    )


def _citation_between_reasoning_then_empty_finish_chunks() -> tuple[ModelResponseStream, ...]:
    return (*_citation_between_reasoning_chunks(), _chunk("", finish_reason="stop"))


def _tool_call_then_citation_finishing_chunks() -> tuple[ModelResponseStream, ...]:
    return (_tool_call_chunk(), _annotation_only_chunk())


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    "stream_chunks",
    [
        _citation_then_tool_call_finishing_chunks,
        _reasoning_citation_then_tool_call_finishing_chunks,
        _reasoning_citation_tool_call_then_empty_finish_chunks,
        _citation_between_reasoning_then_empty_finish_chunks,
        _citation_between_reasoning_chunks,
        _tool_call_then_citation_finishing_chunks,
    ],
    ids=[
        "citation_then_tool_call",
        "reasoning_citation_then_tool_call",
        "reasoning_citation_tool_call_then_empty_finish",
        "citation_between_reasoning_then_empty_finish",
        "citation_between_reasoning_without_finish",
        "tool_call_then_citation_without_text",
    ],
)
@pytest.mark.asyncio
async def test_streamed_citations_match_the_completed_message(stream_chunks: StreamChunks, sync_mode: bool) -> None:
    events: Final = await _collect_events(_build_iterator(stream_chunks()), sync_mode)

    output: Final = events[-1].response.output
    completed_message_indexes: Final = [index for index, item in enumerate(output) if item.type == "message"]
    completed_citations: Final = chain.from_iterable(
        output[index].content[0].annotations for index in completed_message_indexes
    )
    completed_annotations: Final = [annotation.model_dump() for annotation in completed_citations]
    streamed_message_indexes: Final = [event.output_index for event in events if _is_message_item(event)]
    citations: Final = [event for event in events if event.type == "response.output_text.annotation.added"]
    reasoning_done: Final = [
        index
        for index, event in enumerate(events)
        if event.type == "response.output_item.done" and event.item.type == "reasoning"
    ]
    message_added: Final = [index for index, event in enumerate(events) if _is_message_item(event)]

    assert len(citations) == 1
    assert [event.annotation for event in citations] == completed_annotations
    assert sorted(set(streamed_message_indexes)) == completed_message_indexes
    assert all(event.output_index in completed_message_indexes for event in citations)
    assert len(reasoning_done) == sum(item.type == "reasoning" for item in output)
    assert all(index < added for index, added in product(reasoning_done, message_added))


def _empty_text_citation_then_tool_call_chunks() -> tuple[ModelResponseStream, ...]:
    return (_chunk(""), *_citation_then_tool_call_finishing_chunks())


def _reasoning_empty_text_citation_then_tool_call_chunks() -> tuple[ModelResponseStream, ...]:
    return (_reasoning_chunk("let me think"), *_empty_text_citation_then_tool_call_chunks())


def _empty_text_then_cited_tool_call_chunks() -> tuple[ModelResponseStream, ...]:
    return (_chunk(""), _with_citation(_tool_call_chunk(finish_reason="tool_calls")))


def _citation_tool_call_then_text_chunks() -> tuple[ModelResponseStream, ...]:
    return (_annotation_only_chunk(), _tool_call_chunk(), _chunk("Claim", finish_reason="tool_calls"))


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    ("stream_chunks", "expected_order"),
    [
        (_empty_text_citation_then_tool_call_chunks, ("message", "function_call")),
        (_reasoning_empty_text_citation_then_tool_call_chunks, ("reasoning", "message", "function_call")),
        (_empty_text_then_cited_tool_call_chunks, ("message", "function_call")),
        (_citation_tool_call_then_text_chunks, ("message", "function_call")),
        (_citation_then_tool_call_finishing_chunks, ("message", "function_call")),
        (_reasoning_citation_tool_call_then_empty_finish_chunks, ("reasoning", "message", "function_call")),
    ],
    ids=[
        "empty_text_citation_then_tool_call",
        "reasoning_empty_text_citation_then_tool_call",
        "empty_text_then_cited_tool_call",
        "citation_tool_call_then_text",
        "citation_then_tool_call_without_text",
        "reasoning_citation_tool_call_then_empty_finish",
    ],
)
@pytest.mark.asyncio
async def test_citation_before_a_tool_call_keeps_the_message_ahead_of_it(
    stream_chunks: StreamChunks, expected_order: tuple[str, ...], sync_mode: bool
) -> None:
    events: Final = await _collect_events(_build_iterator(stream_chunks()), sync_mode)

    added: Final = [event for event in events if event.type == "response.output_item.added"]
    output: Final = events[-1].response.output
    message_index: Final = expected_order.index("message")
    citations: Final = [event for event in events if event.type == "response.output_text.annotation.added"]

    assert tuple(event.item.type for event in added) == expected_order
    assert [event.output_index for event in added] == list(range(len(expected_order)))
    assert tuple(item.type for item in output) == expected_order
    assert [event.output_index for event in citations] == [message_index]
    assert [event.annotation for event in citations] == [
        annotation.model_dump() for annotation in output[message_index].content[0].annotations
    ]


def test_disconnect_after_a_held_citation_still_bills_it() -> None:
    iterator: Final = _build_iterator((*_citation_between_reasoning_chunks(), _chunk("Claim", finish_reason="stop")))
    reasoning_deltas: Final = (event for event in iterator if event.type == "response.reasoning_summary_text.delta")
    assert len(list(islice(reasoning_deltas, 2))) == 2

    incomplete: Final = iterator.partial_response_on_disconnect()

    assert incomplete is not None
    messages: Final = [item for item in incomplete.response.output if item.type == "message"]
    annotations: Final = chain.from_iterable(message.content[0].annotations for message in messages)
    assert [annotation.url for annotation in annotations] == ["https://example.com"]


def _anthropic_stream_cut_after_message_start(message_start_usage: Usage) -> CustomStreamWrapper:
    logging_obj: Final = Logging(
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "What is the weather in San Francisco?"}],
        stream=True,
        call_type="completion",
        start_time=1.0,
        litellm_call_id="cut-anthropic-stream",
        function_id="test",
    )
    logging_obj.update_environment_variables(
        litellm_params={}, optional_params={}, model="claude-haiku-4-5", custom_llm_provider="anthropic"
    )
    message_start: Final = ModelResponseStream(
        id=CHAT_COMPLETION_ID, created=1748575031, model="claude-haiku-4-5", choices=[], usage=message_start_usage
    )
    return CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[
                message_start,
                _chunk("It is"),
                _chunk(" foggy"),
                _chunk(" and cool", finish_reason="stop"),
            ]
        ),
        model="claude-haiku-4-5",
        logging_obj=logging_obj,
        custom_llm_provider="anthropic",
        stream_options={"include_usage": True},
    )


def test_a_cut_stream_bills_the_input_and_cache_tokens_the_provider_reported_before_the_cut() -> None:
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=_anthropic_stream_cut_after_message_start(
            Usage(
                prompt_tokens=4321,
                completion_tokens=1,
                total_tokens=4322,
                cache_read_input_tokens=4000,
                cache_creation_input_tokens=300,
            )
        ),
        request_input="What is the weather in San Francisco?",
        responses_api_request={},
        custom_llm_provider="anthropic",
    )
    first_delta: Final = next(event for event in iterator if isinstance(event, OutputTextDeltaEvent))

    incomplete: Final = iterator.partial_response_on_disconnect()

    assert incomplete is not None
    usage: Final = incomplete.response.usage
    assert usage is not None and usage.input_tokens_details is not None
    assert usage.input_tokens == 4321
    assert (usage.input_tokens_details.cached_tokens, usage.input_tokens_details.cache_write_tokens) == (4000, 300)
    assert usage.output_tokens == litellm.token_counter(model="claude-haiku-4-5", text=first_delta.delta)


class _MessageStartThenSilence:
    def __init__(self, message_start: ModelResponseStream) -> None:
        self._message_start: Final = message_start
        self._sent = False

    def __aiter__(self) -> AsyncIterator[ModelResponseStream]:
        return self

    async def __anext__(self) -> ModelResponseStream:
        if self._sent:
            await asyncio.Event().wait()
        self._sent = True
        return self._message_start


@pytest.mark.asyncio
async def test_a_stream_cut_before_the_first_relayed_chunk_bills_the_input_the_provider_reported() -> None:
    logging_obj: Final = Logging(
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "What is the weather in San Francisco?"}],
        stream=True,
        call_type="completion",
        start_time=1.0,
        litellm_call_id="cut-before-first-chunk",
        function_id="test",
    )
    logging_obj.update_environment_variables(
        litellm_params={}, optional_params={}, model="claude-haiku-4-5", custom_llm_provider="anthropic"
    )
    wrapper: Final = CustomStreamWrapper(
        completion_stream=_MessageStartThenSilence(
            ModelResponseStream(
                id=CHAT_COMPLETION_ID,
                created=1748575031,
                model="claude-haiku-4-5",
                choices=[],
                usage=Usage(prompt_tokens=4321, completion_tokens=1, total_tokens=4322, cache_read_input_tokens=4000),
            )
        ),
        model="claude-haiku-4-5",
        logging_obj=logging_obj,
        custom_llm_provider="anthropic",
        stream_options={"include_usage": True},
    )
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=wrapper,
        request_input="What is the weather in San Francisco?",
        responses_api_request={},
        custom_llm_provider="anthropic",
    )

    async def relay() -> None:
        async for _ in iterator:
            pass

    relaying: Final = asyncio.ensure_future(relay())
    while not wrapper.chunks:
        await asyncio.sleep(0)
    relaying.cancel()
    await asyncio.gather(relaying, return_exceptions=True)

    incomplete: Final = iterator.partial_response_on_disconnect()

    assert incomplete is not None
    usage: Final = incomplete.response.usage
    assert usage is not None and usage.input_tokens_details is not None
    assert (usage.input_tokens, usage.input_tokens_details.cached_tokens) == (4321, 4000)
    assert incomplete.response.output == []


def test_a_cut_stream_logs_the_cost_of_the_usage_it_bills() -> None:
    wrapper: Final = _anthropic_stream_cut_after_message_start(
        Usage(
            prompt_tokens=4321,
            completion_tokens=1,
            total_tokens=4322,
            cache_read_input_tokens=4000,
            cache_creation_input_tokens=300,
        )
    )
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=wrapper,
        request_input="What is the weather in San Francisco?",
        responses_api_request={},
        custom_llm_provider="anthropic",
    )
    next(event for event in iterator if isinstance(event, OutputTextDeltaEvent))

    incomplete: Final = iterator.partial_response_on_disconnect()

    assert incomplete is not None and incomplete.response.usage is not None
    billed_cost: Final = getattr(incomplete.response.usage, "cost", None)
    assert isinstance(billed_cost, float) and billed_cost > 0
    assert wrapper.logging_obj.response_cost_calculator(result=incomplete.response) == pytest.approx(billed_cost)


def test_a_cut_stream_bills_the_relayed_text_when_the_wrapper_kept_no_chunks_of_its_own() -> None:
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(  # pyright: ignore[reportArgumentType]  # the fake stands in for CustomStreamWrapper, as in _build_iterator
            [_chunk("Hello"), _chunk(" world", finish_reason="stop")], records_chunks=False
        ),
        request_input="What is the weather in San Francisco?",
        responses_api_request={},
        custom_llm_provider="anthropic",
    )
    first_delta: Final = next(event for event in iterator if isinstance(event, OutputTextDeltaEvent))

    incomplete: Final = iterator.partial_response_on_disconnect()

    assert incomplete is not None and incomplete.response.usage is not None
    assert incomplete.response.usage.input_tokens > 0
    assert incomplete.response.usage.output_tokens == litellm.token_counter(
        model="claude-haiku-4-5", text=first_delta.delta
    )


def _input_tokens_billed_for_a_cut_stream(request_input: list[dict[str, object]]) -> int:
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(  # pyright: ignore[reportArgumentType]  # the fake stands in for CustomStreamWrapper, as in _build_iterator
            [_chunk("Hello"), _chunk(" world", finish_reason="stop")]
        ),
        request_input=request_input,
        responses_api_request={},
        custom_llm_provider="anthropic",
    )
    next(event for event in iterator if isinstance(event, OutputTextDeltaEvent))
    incomplete: Final = iterator.partial_response_on_disconnect()
    assert incomplete is not None and incomplete.response.usage is not None
    return incomplete.response.usage.input_tokens


def test_a_cut_stream_bills_no_input_for_resent_gemini_web_searches() -> None:
    question: Final = {"role": "user", "content": "Find a fruit tree"}
    follow_up: Final = {"role": "user", "content": "Which one fruits first?"}
    searches: Final = [search.model_dump() for search in gemini_web_search_calls("resp_1", ["persimmon", "fig"])]

    with_searches: Final = _input_tokens_billed_for_a_cut_stream([question, *searches, follow_up])

    assert with_searches == _input_tokens_billed_for_a_cut_stream([question, follow_up])


def test_a_cut_stream_still_bills_the_relayed_text_when_the_kept_chunks_cannot_be_rebuilt() -> None:
    wrapper: Final = _FakeStreamWrapper([_chunk("Hello"), _chunk(" world", finish_reason="stop")])
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=wrapper,  # pyright: ignore[reportArgumentType]  # the fake stands in for CustomStreamWrapper, as in _build_iterator
        request_input="What is the weather in San Francisco?",
        responses_api_request={},
        custom_llm_provider="anthropic",
    )
    first_delta: Final = next(event for event in iterator if isinstance(event, OutputTextDeltaEvent))
    wrapper.chunks.append(object())  # pyright: ignore[reportArgumentType]  # a kept chunk the builder cannot read

    incomplete: Final = iterator.partial_response_on_disconnect()

    assert incomplete is not None and incomplete.response.usage is not None
    assert incomplete.response.usage.output_tokens == litellm.token_counter(
        model="claude-haiku-4-5", text=first_delta.delta
    )


def test_the_partial_response_billed_on_disconnect_carries_the_logging_objects_bill_as_hidden_response_cost() -> None:
    from litellm.litellm_core_utils.hidden_params import get_hidden_params

    wrapper: Final = _FakeStreamWrapper([_chunk("Hello"), _chunk(" world", finish_reason="stop")])
    wrapper.logging_obj.response_cost_calculator.return_value = 0.00032
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=wrapper,  # pyright: ignore[reportArgumentType]  # the fake stands in for CustomStreamWrapper, as in _build_iterator
        request_input="What is the weather in San Francisco?",
        responses_api_request={},
        custom_llm_provider="anthropic",
        litellm_metadata={},
    )
    relayed: Final = tuple(itertools.takewhile(lambda event: not isinstance(event, OutputTextDeltaEvent), iterator))
    assert relayed, "the stream must relay at least one chunk before the client goes away"

    partial: Final = iterator.partial_response_on_disconnect()

    assert partial is not None
    hidden: Final = get_hidden_params(partial.response)
    assert hidden is not None and hidden["response_cost"] == 0.00032
    priced: Final = wrapper.logging_obj.response_cost_calculator.call_args.kwargs["result"]
    assert priced.id == partial.response.id
    assert (priced.usage.prompt_tokens, priced.usage.completion_tokens) == (
        partial.response.usage.input_tokens,
        partial.response.usage.output_tokens,
    ), "the bill is priced on the partial's own usage"


@pytest.mark.parametrize(
    ("finish_reason", "status"),
    [("length", "incomplete"), ("content_filter", "incomplete"), ("stop", "completed")],
)
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_streamed_message_item_done_status_agrees_with_the_terminal_response(
    finish_reason: str, status: str, sync_mode: bool
) -> None:
    iterator: Final = _build_iterator([_chunk("Hello"), _chunk(" wor", finish_reason=finish_reason)])

    events: Final = await _collect_events(iterator, sync_mode)

    message_item_done: Final = next(
        event
        for event in events
        if getattr(event, "type", None) == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE and _is_message_item(event)
    )
    terminal_message_statuses: Final = [item.status for item in events[-1].response.output if item.type == "message"]
    assert terminal_message_statuses == [status]
    assert message_item_done.item.status == status


def _serialized_sequence_numbers(events: Iterable[BaseLiteLLMOpenAIResponseObject]) -> list[int]:
    payloads: Final = tuple(json.loads(event.model_dump_json()) for event in events)
    assert all("sequence_number" in payload for payload in payloads), [
        payload["type"] for payload in payloads if "sequence_number" not in payload
    ]
    return [payload["sequence_number"] for payload in payloads]


def _long_text_chunks() -> tuple[ModelResponseStream, ...]:
    return (*(_chunk(f"word{i} ") for i in range(300)), _chunk("end", finish_reason="stop"))


def _text_then_tool_call_chunks() -> tuple[ModelResponseStream, ...]:
    return (
        _text_opening_a_tool_call_chunk("Checking. "),
        _tool_arguments_chunk('{"x": 1}', finish_reason="tool_calls"),
    )


@pytest.mark.parametrize(
    "stream",
    [
        lambda: (_chunk("Hello"), _chunk("!", finish_reason="stop")),
        _long_text_chunks,
        _text_then_tool_call_chunks,
        _reasoning_then_text_chunks,
        _reasoning_and_text_in_one_chunk,
        _reasoning_citation_then_tool_call_finishing_chunks,
        lambda: (_tool_call_chunk(), _chunk("", finish_reason="tool_calls")),
        lambda: (_refusal_chunk("I can't "), _refusal_chunk("help."), _chunk("", finish_reason="stop")),
        lambda: (_chunk("Sure. "), _refusal_chunk("I can't help."), _chunk("", finish_reason="stop")),
    ],
    ids=[
        "text",
        "long_text",
        "text_then_tool",
        "reasoning_then_text",
        "reasoning_and_text",
        "citation_tool",
        "tool",
        "refusal",
        "text_then_refusal",
    ],
)
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_every_event_serializes_its_position_in_the_stream_from_zero(stream: StreamChunks, sync_mode: bool):
    iterator: Final = _build_iterator(stream())
    events: Final = list(iterator) if sync_mode else [event async for event in iterator]

    assert _serialized_sequence_numbers(events) == list(range(len(events)))


def test_bridged_events_answer_dict_reads_of_their_number():
    events: Final = list(_build_iterator((_chunk("Hello"), _chunk("!", finish_reason="stop"))))
    positions: Final = list(range(len(events)))

    assert [event["sequence_number"] for event in events] == positions
    assert [event.get("sequence_number") for event in events] == positions
    assert all("sequence_number" in event for event in events)


def _refusal_chunk(refusal: str, finish_reason: str | None = None) -> ModelResponseStream:
    return ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="gpt-5.5",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(role="assistant", content=None, refusal=refusal),
                finish_reason=finish_reason,
            )
        ],
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_streamed_refusal_deltas_become_one_refusal_part_of_the_message(sync_mode: bool):
    iterator: Final = _build_iterator(
        [_refusal_chunk("I'm sorry, "), _refusal_chunk("I can't help with that."), _chunk("", finish_reason="stop")]
    )

    events: Final = await _collect_events(iterator, sync_mode)

    parts_added: Final = [
        event.model_dump()["part"] for event in events if event.type == ResponsesAPIStreamEvents.CONTENT_PART_ADDED
    ]
    refusal_done: Final = [event for event in events if event.type == ResponsesAPIStreamEvents.REFUSAL_DONE]
    message_done: Final = [event.item for event in events if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE]
    finished: Final = events[-1]
    expected_content: Final = [{"type": "refusal", "refusal": "I'm sorry, I can't help with that."}]
    assert parts_added == [{"type": "refusal", "refusal": ""}]
    assert [event.refusal for event in refusal_done] == [expected_content[0]["refusal"]]
    assert [item.model_dump()["content"] for item in message_done] == [expected_content]
    assert [item.model_dump()["content"] for item in finished.response.output] == [expected_content]


def _thinking_text_chunk(thinking: str) -> ModelResponseStream:
    chunk: Final = _reasoning_chunk(thinking)
    delta: Final = Delta(
        **{**chunk.choices[0].delta.model_dump(), "thinking_blocks": [{"type": "thinking", "thinking": thinking}]}
    )
    return chunk.model_copy(update={"choices": [StreamingChoices(index=0, delta=delta, finish_reason=None)]})


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_reasoning_item_done_carries_the_signed_thinking_the_completed_response_carries(sync_mode: bool):
    iterator: Final = _build_iterator(
        [
            _thinking_text_chunk("let me "),
            _thinking_text_chunk("think"),
            _signature_only_thinking_chunk("sig_streamed"),
            _tool_call_chunk(),
            _chunk("", finish_reason="tool_calls"),
        ]
    )

    events: Final = await _collect_events(iterator, sync_mode)

    done_items: Final = [
        event.item.model_dump()
        for event in events
        if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE and event.item.type == "reasoning"
    ]
    completed_items: Final = [item for item in events[-1].response.output if item.type == "reasoning"]
    assert [json.loads(item["encrypted_content"]) for item in done_items] == [
        [{"type": "thinking", "thinking": "let me think", "signature": "sig_streamed"}]
    ]
    assert [item["encrypted_content"] for item in done_items] == [item.encrypted_content for item in completed_items]


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_unsigned_reasoning_item_done_has_no_encrypted_content(sync_mode: bool):
    events: Final = await _collect_events(_build_iterator(_reasoning_then_text_chunks()), sync_mode)

    done_items: Final = [
        event.item.model_dump()
        for event in events
        if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE and event.item.type == "reasoning"
    ]
    assert len(done_items) == 1
    assert "encrypted_content" not in done_items[0]


def _thinking_chunk(thinking: str, signature: str | None, text_offset: int | None) -> ModelResponseStream:
    placed: Final = {} if text_offset is None else {"text_offset": text_offset}
    block: Final = {"type": "thinking", "thinking": thinking, "signature": signature, **placed}
    return ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-opus-5-6",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0, delta=Delta(role="assistant", content="", reasoning_content=thinking, thinking_blocks=[block])
            )
        ],
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_a_web_search_that_finishes_before_the_answer_is_announced_before_the_answer(sync_mode: bool) -> None:
    call_id: Final = "srvtoolu_01Search"
    result: Final = {
        "type": "web_search_tool_result",
        "tool_use_id": call_id,
        "content": [{"type": "web_search_result", "url": "https://example.com/one"}],
    }
    deltas: Final = (
        Delta(
            role="assistant",
            content="",
            provider_specific_fields={
                "web_search_calls": [build_web_search_call(call_id, {}, {"content": []}, status="in_progress")]
            },
        ),
        Delta(
            content="",
            provider_specific_fields={
                "web_search_results": [result],
                "web_search_calls": [build_web_search_call(call_id, {"query": "one"}, result)],
            },
        ),
        Delta(content="Linz has about 210,000 people."),
        Delta(content=None),
    )
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-fable-5-1",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(
            ModelResponseStream(
                id=CHAT_COMPLETION_ID,
                created=1748575031,
                model="claude-fable-5-1",
                object="chat.completion.chunk",
                choices=[
                    StreamingChoices(index=0, delta=delta, finish_reason="stop" if index == len(deltas) - 1 else None)
                ],
            )
            for index, delta in enumerate(deltas)
        ),
        request_input="search",
        responses_api_request={"tools": [{"type": "web_search"}]},
        custom_llm_provider="anthropic",
    )

    events: Final = (
        [event.model_dump(exclude_none=True) for event in iterator]
        if sync_mode
        else [event.model_dump(exclude_none=True) async for event in iterator]
    )

    assert [
        (event["output_index"], event["item"]["type"])
        for event in events
        if event["type"] == "response.output_item.added"
    ] == [(0, "web_search_call"), (1, "message")], "an SDK stream helper indexes items in the order they are added"


_STREAMED_TEXT_THEN_WEB_SEARCH_THEN_TEXT: Final[tuple[dict[str, object], ...]] = (
    {
        "type": "message_start",
        "message": {
            "id": "msg_01Search",
            "type": "message",
            "role": "assistant",
            "content": [],
            "usage": {"input_tokens": 10, "output_tokens": 1},
        },
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me look that up. "}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "server_tool_use", "id": "srvtoolu_01Search", "name": "web_search"},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '{"query": "Linz population"}'},
    },
    {"type": "content_block_stop", "index": 1},
    {
        "type": "content_block_start",
        "index": 2,
        "content_block": {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_01Search",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.com/linz",
                    "title": "Linz",
                    "encrypted_content": "encrypted",
                }
            ],
        },
    },
    {"type": "content_block_stop", "index": 2},
    {"type": "content_block_start", "index": 3, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 3,
        "delta": {"type": "text_delta", "text": "Linz has about 210,000 people."},
    },
    {"type": "content_block_stop", "index": 3},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 20},
    },
)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_a_web_search_that_finishes_after_text_started_never_interrupts_the_text(sync_mode: bool) -> None:
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    parser: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=sync_mode, json_mode=False)
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-4-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(
            [parser.chunk_parser(event) for event in _STREAMED_TEXT_THEN_WEB_SEARCH_THEN_TEXT]
        ),
        request_input="How many people live in Linz?",
        responses_api_request={"tools": [{"type": "web_search"}]},
        custom_llm_provider="anthropic",
    )

    events: Final = [event.model_dump(exclude_none=True) for event in await _collect_events(iterator, sync_mode)]

    assert [
        (event["type"], event.get("delta", event.get("item", {}).get("type")))
        for event in events
        if event["type"] in ("response.output_text.delta", "response.output_item.added", "response.output_item.done")
    ] == [
        ("response.output_item.added", "message"),
        ("response.output_text.delta", "Let me look that up. "),
        ("response.output_text.delta", "Linz has about 210,000 people."),
        ("response.output_item.added", "web_search_call"),
        ("response.output_item.done", "web_search_call"),
        ("response.output_item.done", "message"),
    ], "a client that shows one item at a time drops the text streamed after another item starts"


@pytest.mark.asyncio
async def test_thinking_streamed_after_text_opens_a_new_reasoning_item_after_the_message() -> None:
    plan: Final = "I will check Linz first. "
    iterator: Final = _build_iterator(
        [
            _thinking_chunk("Which warehouse first?", None, None),
            _thinking_chunk("", "sig-over-nothing", None),
            _chunk(plan),
            _thinking_chunk("Linz or Graz? Linz.", None, len(plan)),
            _thinking_chunk("", "sig-over-the-plan", len(plan)),
            _chunk("Checking Linz now.", finish_reason="stop"),
        ]
    )

    events: Final = [event async for event in iterator]

    done_items: Final = [event.item for event in events if event.type == "response.output_item.done"]
    completed: Final = next(event.response.output for event in events if event.type == "response.completed")
    assert [
        (item.type, json.loads(item.encrypted_content) if item.type == "reasoning" else item.content[0].text)
        for item in completed
    ] == [
        ("reasoning", [{"type": "thinking", "thinking": "Which warehouse first?", "signature": "sig-over-nothing"}]),
        ("message", plan),
        (
            "reasoning",
            [
                {
                    "type": "thinking",
                    "thinking": "Linz or Graz? Linz.",
                    "signature": "sig-over-the-plan",
                    "text_offset": 0,
                }
            ],
        ),
        ("message", "Checking Linz now."),
    ]
    assert [(item.id, item.type, getattr(item, "encrypted_content", None)) for item in done_items] == [
        (item.id, item.type, getattr(item, "encrypted_content", None)) for item in completed
    ]
    assert [item.content[0]["text"] for item in done_items if item.type == "message"] == [plan, "Checking Linz now."]
    assert [
        (event.type, event.output_index)
        for event in events
        if event.type in ("response.output_item.added", "response.output_item.done")
    ] == [
        ("response.output_item.added", 0),
        ("response.output_item.done", 0),
        ("response.output_item.added", 1),
        ("response.output_item.done", 1),
        ("response.output_item.added", 2),
        ("response.output_item.done", 2),
        ("response.output_item.added", 3),
        ("response.output_item.done", 3),
    ]


def _unsigned_reasoning_chunk(reasoning: str) -> ModelResponseStream:
    return ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="gemini-3-flash-preview",
        object="chat.completion.chunk",
        choices=[StreamingChoices(index=0, delta=Delta(role="assistant", content="", reasoning_content=reasoning))],
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("opening_reasoning", [(), ("Which warehouse first?",)])
@pytest.mark.asyncio
async def test_unsigned_reasoning_streamed_after_text_closes_the_message_and_opens_a_new_reasoning_item(
    sync_mode: bool, opening_reasoning: tuple[str, ...]
) -> None:
    plan: Final = "I will check Linz first. "
    iterator: Final = _build_iterator(
        [
            *map(_unsigned_reasoning_chunk, opening_reasoning),
            _chunk(plan),
            _unsigned_reasoning_chunk("Linz or Graz? "),
            _unsigned_reasoning_chunk("Linz."),
            _chunk("Checking Linz now.", finish_reason="stop"),
        ]
    )

    events: Final = list(iterator) if sync_mode else [event async for event in iterator]

    written: Final = [
        *(("reasoning", text) for text in opening_reasoning),
        ("message", plan),
        ("reasoning", "Linz or Graz? Linz."),
        ("message", "Checking Linz now."),
    ]
    done_items: Final = [event.item for event in events if event.type == "response.output_item.done"]
    completed: Final = next(event.response.output for event in events if event.type == "response.completed")
    assert [(item.type, item.content[0].text) for item in completed] == written
    assert [
        (item.id, item.type, item.summary[0]["text"] if item.type == "reasoning" else item.content[0]["text"])
        for item in done_items
    ] == [(item.id, kind, text) for item, (kind, text) in zip(completed, written, strict=True)]
    assert [
        (event.type, event.output_index, event.delta)
        for event in events
        if event.type in ("response.output_text.delta", "response.reasoning_summary_text.delta")
    ] == [
        *(("response.reasoning_summary_text.delta", index, text) for index, text in enumerate(opening_reasoning)),
        ("response.output_text.delta", len(opening_reasoning), plan),
        ("response.reasoning_summary_text.delta", len(opening_reasoning) + 1, "Linz or Graz? "),
        ("response.reasoning_summary_text.delta", len(opening_reasoning) + 1, "Linz."),
        ("response.output_text.delta", len(opening_reasoning) + 2, "Checking Linz now."),
    ], "a delta is written to the item that is open when it arrives"
    assert [
        (event.type, event.output_index)
        for event in events
        if event.type in ("response.output_item.added", "response.output_item.done")
    ] == list(
        chain.from_iterable(
            (("response.output_item.added", index), ("response.output_item.done", index))
            for index in range(len(written))
        )
    ), "an item is done before the next one is added"


def test_unsigned_reasoning_streamed_on_both_sides_of_a_tool_call_after_text_is_all_in_the_completed_response() -> None:
    iterator: Final = _build_iterator(
        [
            _chunk("I will check Linz first. "),
            _unsigned_reasoning_chunk("Linz or Graz? "),
            _tool_call_chunk(),
            _unsigned_reasoning_chunk("Linz."),
            _chunk("", finish_reason="tool_calls"),
        ]
    )

    events: Final = list(iterator)

    completed: Final = next(event.response.output for event in events if event.type == "response.completed")
    assert "".join(item.content[0].text for item in completed if item.type == "reasoning") == "".join(
        event.delta for event in events if event.type == "response.reasoning_summary_text.delta"
    )
    assert [item.type for item in completed][0] == "message"


def _streamed_and_completed_items(
    chunks: list[ModelResponseStream],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    events: Final = list(_build_iterator(chunks))
    completed: Final = next(event.response.output for event in events if event.type == "response.completed")
    return (
        [(event.item.id, event.item.type) for event in events if event.type == "response.output_item.done"],
        [(item.id, item.type) for item in completed],
    )


def test_unsigned_reasoning_after_text_that_follows_a_thinking_block_completes_with_the_items_it_streamed() -> None:
    streamed, completed = _streamed_and_completed_items(
        [
            _thinking_chunk("Which warehouse first?", "sig-over-nothing", None),
            _chunk("I will check Linz first. "),
            _unsigned_reasoning_chunk("Linz or Graz? Linz."),
            _chunk("Checking Linz now.", finish_reason="stop"),
        ]
    )

    assert [kind for _, kind in streamed] == ["reasoning", "message", "reasoning", "message"]
    assert completed == streamed


def test_unsigned_reasoning_after_whitespace_only_text_is_written_to_an_item_that_is_still_open() -> None:
    events: Final = list(
        _build_iterator(
            [
                _unsigned_reasoning_chunk("Which warehouse first? "),
                _chunk("\n"),
                _unsigned_reasoning_chunk("Linz."),
                _chunk("Checking Linz now.", finish_reason="stop"),
            ]
        )
    )

    done_before_the_later_reasoning: Final = [
        event.output_index
        for event in itertools.takewhile(lambda event: getattr(event, "delta", None) != "Linz.", events)
        if event.type == "response.output_item.done"
    ]
    later_reasoning: Final = next(event for event in events if getattr(event, "delta", None) == "Linz.")
    assert later_reasoning.output_index not in done_before_the_later_reasoning


@pytest.mark.parametrize("signed", [False, True])
def test_a_citation_sent_after_reasoning_split_the_text_sits_on_the_message_it_cites(signed: bool) -> None:
    first: Final = "Linz is in Austria. "
    reasoning: Final = (
        _thinking_chunk("Which river?", "sig-over-the-first-text", len(first))
        if signed
        else _unsigned_reasoning_chunk("Which river?")
    )
    cited: Final = "Linz is on the Danube."
    citation: Final = {
        "type": "url_citation",
        "url_citation": {
            "start_index": len(first) + cited.index("Danube"),
            "end_index": len(first) + len(cited) - 1,
            "url": "https://example.com/linz",
            "title": "Linz",
        },
    }
    across_the_split: Final = {
        "type": "url_citation",
        "url_citation": {
            "start_index": first.index("Austria"),
            "end_index": len(first) + len("Linz"),
            "url": "https://example.com/austria",
            "title": "Austria",
        },
    }
    closing: Final = _chunk("", finish_reason="stop")
    closing.choices[0].delta.annotations = [across_the_split, citation]

    events: Final = list(_build_iterator([_chunk(first), reasoning, _chunk(cited), closing]))

    completed: Final = next(event.response.output for event in events if event.type == "response.completed")
    cited_spans_by_item: Final = [
        [item.content[0].text[cite.start_index : cite.end_index] for cite in item.content[0].annotations]
        for item in completed
        if item.type == "message"
    ]
    assert cited_spans_by_item == [["Austria. "], ["Danube"]]
    assert [
        max(cite.end_index for cite in item.content[0].annotations) <= len(item.content[0].text)
        for item in completed
        if item.type == "message"
    ] == [True, True]
    assert [
        cited[event.annotation["start_index"] : event.annotation["end_index"]]
        for event in events
        if event.type == "response.output_text.annotation.added"
    ] == ["Danube"]


def test_a_citation_streamed_on_a_message_that_later_reasoning_closes_is_in_that_message_done_events() -> None:
    first: Final = "Linz is in Austria. "
    cited_early: Final = _chunk("")
    cited_early.choices[0].delta.annotations = [
        {
            "type": "url_citation",
            "url_citation": {"start_index": 0, "end_index": 4, "url": "https://example.com/linz", "title": "Linz"},
        }
    ]

    events: Final = list(
        _build_iterator(
            [
                _chunk(first),
                cited_early,
                _unsigned_reasoning_chunk("Which river?"),
                _chunk("It is on the Danube.", finish_reason="stop"),
            ]
        )
    )

    announced: Final = next(event for event in events if event.type == "response.output_text.annotation.added")
    part_done: Final = next(
        event
        for event in events
        if event.type == "response.content_part.done" and event.output_index == announced.output_index
    )
    item_done: Final = next(
        event
        for event in events
        if event.type == "response.output_item.done" and event.output_index == announced.output_index
    )
    assert [first[cite.start_index : cite.end_index] for cite in part_done.part.annotations] == ["Linz"]
    assert [first[cite["start_index"] : cite["end_index"]] for cite in item_done.item.content[0]["annotations"]] == [
        "Linz"
    ]


def test_citations_on_a_message_opened_after_reasoning_are_numbered_from_zero() -> None:
    first: Final = "Linz is in Austria. "
    second: Final = "It is on the Danube."

    def citation_at(start: int, end: int) -> dict[str, object]:
        return {
            "type": "url_citation",
            "url_citation": {
                "start_index": start,
                "end_index": end,
                "url": "https://example.com/linz",
                "title": "Linz",
            },
        }

    cited_early: Final = _chunk("")
    cited_early.choices[0].delta.annotations = [citation_at(0, 4)]
    closing: Final = _chunk("", finish_reason="stop")
    closing.choices[0].delta.annotations = [citation_at(len(first), len(first) + 2)]

    events: Final = list(
        _build_iterator(
            [_chunk(first), cited_early, _unsigned_reasoning_chunk("Which river?"), _chunk(second), closing]
        )
    )

    announced: Final = [event for event in events if event.type == "response.output_text.annotation.added"]
    assert len({event.output_index for event in announced}) == 2
    assert [event.annotation_index for event in announced] == [0, 0]


def test_a_disconnect_during_unsigned_reasoning_after_text_keeps_that_reasoning_in_the_partial_response() -> None:
    plan: Final = "I will check Linz first. "
    iterator: Final = _build_iterator(
        [
            _chunk(plan),
            _unsigned_reasoning_chunk("Linz or Graz? Linz."),
            _chunk("Checking Linz now."),
            _unsigned_reasoning_chunk("Is the stock "),
            _unsigned_reasoning_chunk("low?"),
        ]
    )
    streamed: Final = list(itertools.takewhile(lambda event: getattr(event, "delta", None) != "low?", iterator))

    partial: Final = iterator.partial_response_on_disconnect()

    assert streamed, "the stream reached the reasoning written after the text"
    assert partial is not None
    assert [(item.type, item.content[0].text) for item in partial.response.output] == [
        ("message", plan),
        ("reasoning", "Linz or Graz? Linz."),
        ("message", "Checking Linz now."),
        ("reasoning", "Is the stock low?"),
    ]


@pytest.mark.asyncio
async def test_a_stream_that_sent_all_thinking_before_the_text_completes_with_the_items_it_streamed() -> None:
    plan: Final = "I will check Linz first. "
    iterator: Final = _build_iterator(
        [
            _thinking_chunk("Which warehouse first?", "sig-over-nothing", None),
            _thinking_chunk("Linz or Graz? Linz.", "sig-over-the-plan", len(plan)),
            _chunk(plan),
            _chunk("Checking Linz now.", finish_reason="stop"),
        ]
    )

    events: Final = [event async for event in iterator]

    done_items: Final = [event.item for event in events if event.type == "response.output_item.done"]
    completed: Final = next(event.response.output for event in events if event.type == "response.completed")
    assert [(item.id, item.type) for item in completed] == [(item.id, item.type) for item in done_items]
    assert [item.type for item in completed] == ["reasoning", "message"]
    assert completed[1].content[0].text == plan + "Checking Linz now."


@pytest.mark.asyncio
async def test_a_refusal_after_thinking_written_after_text_completes_with_the_items_it_streamed() -> None:
    plan: Final = "I will check Linz first. "
    iterator: Final = _build_iterator(
        [
            _thinking_chunk("Which warehouse first?", "sig-over-nothing", None),
            _chunk(plan),
            _thinking_chunk("Linz or Graz? Linz.", "sig-over-the-plan", len(plan)),
            _chunk("Checking Linz now."),
            _refusal_chunk("I can't help."),
            _chunk("", finish_reason="stop"),
        ]
    )

    events: Final = [event async for event in iterator]

    done_items: Final = [event.item for event in events if event.type == "response.output_item.done"]
    completed: Final = next(event.response.output for event in events if event.type == "response.completed")
    assert [(item.id, item.type) for item in completed] == [(item.id, item.type) for item in done_items]
    assert [item.type for item in completed] == ["reasoning", "message", "reasoning", "message"]
    assert [part.type for part in completed[3].content] == ["output_text", "refusal"]


@pytest.mark.asyncio
async def test_a_refusal_right_after_thinking_written_after_text_completes_as_its_own_message() -> None:
    plan: Final = "I will check Linz first. "
    iterator: Final = _build_iterator(
        [
            _thinking_chunk("Which warehouse first?", "sig-over-nothing", None),
            _chunk(plan),
            _thinking_chunk("Linz or Graz? Linz.", "sig-over-the-plan", len(plan)),
            _refusal_chunk("I can't help."),
            _chunk("", finish_reason="stop"),
        ]
    )

    events: Final = [event async for event in iterator]

    done_items: Final = [event.item for event in events if event.type == "response.output_item.done"]
    completed: Final = next(event.response.output for event in events if event.type == "response.completed")
    assert [(item.id, item.type) for item in completed] == [(item.id, item.type) for item in done_items]
    assert [item.type for item in completed] == ["reasoning", "message", "reasoning", "message"]
    assert [[part.type for part in item.content] for item in completed if item.type == "message"] == [
        ["output_text"],
        ["refusal"],
    ]


def _signed_thinking(signature: str, thinking: str = "") -> dict[str, object]:
    return {"type": "thinking", "thinking": thinking, "signature": signature}


def _written_text(text: str) -> dict[str, object]:
    return {"type": "text", "text": text}


def _bash_run(step: str, command: str) -> dict[str, object]:
    return {
        "type": "server_tool_use",
        "id": f"srvtoolu_{step}",
        "name": "bash_code_execution",
        "input": {"command": command},
    }


def _bash_run_result(step: str, stdout: str, stderr: str = "", return_code: int = 0) -> dict[str, object]:
    return {
        "type": "bash_code_execution_tool_result",
        "tool_use_id": f"srvtoolu_{step}",
        "content": {
            "type": "bash_code_execution_result",
            "stdout": stdout,
            "stderr": stderr,
            "return_code": return_code,
            "content": [],
        },
    }


def _script_created(step: str) -> tuple[dict[str, object], dict[str, object]]:
    return (
        {
            "type": "server_tool_use",
            "id": f"srvtoolu_{step}",
            "name": "text_editor_code_execution",
            "input": {"command": "create", "path": "/tmp/calc.py", "file_text": "print(37 * 91 + 12)\n"},
        },
        {
            "type": "text_editor_code_execution_tool_result",
            "tool_use_id": f"srvtoolu_{step}",
            "content": {"type": "text_editor_code_execution_create_result", "is_file_update": False},
        },
    )


_STREAMED_RUN_BEFORE_THE_LOOKUP: Final = (
    _written_text("Let me compute it. "),
    _bash_run("calc", "echo $((37 * 91 + 12))"),
    _bash_run_result("calc", "3379\n"),
)
_STREAMED_INVENTORY_LOOKUP: Final = {
    "type": "tool_use",
    "id": "toolu_inventory",
    "name": "get_inventory",
    "input": {"sku": "SKU-3379"},
}
_CODE_EXECUTION_REQUEST: Final = {
    "tools": [
        {"type": "code_execution_20250825", "name": "code_execution"},
        {"type": "function", "name": "get_inventory", "parameters": {"type": "object"}},
    ],
    "reasoning": {"effort": "high"},
}
_STREAMED_CODE_EXECUTION_TURNS: Final = (
    pytest.param(
        (
            _signed_thinking("sig-plan"),
            _bash_run("calc", "echo $((37 * 91 + 12))"),
            _bash_run_result("calc", "3379\n"),
            _signed_thinking("sig-check"),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="thinking-code-thinking-call",
    ),
    pytest.param(
        (
            _bash_run("calc", "echo $((37 * 91 + 12))"),
            _bash_run_result("calc", "3379\n"),
            _signed_thinking("sig-check"),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="code-thinking-call",
    ),
    pytest.param(
        (
            _signed_thinking("sig-opening"),
            _signed_thinking("sig-plan"),
            _written_text("Let me compute it. "),
            _bash_run("calc", "echo $((37 * 91 + 12))"),
            _bash_run_result("calc", "3379\n"),
            _signed_thinking("sig-check"),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="two-thinking-text-code-thinking-call",
    ),
    pytest.param(
        (
            _written_text("Let me compute it. "),
            _bash_run("calc", "echo $((37 * 91 + 12))"),
            _bash_run_result("calc", "3379\n"),
            _signed_thinking("sig-check"),
            _written_text("Now the lookup."),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="text-code-thinking-text-call",
    ),
    pytest.param(
        (
            *_script_created("write"),
            _bash_run("run", "python3 /tmp/calc.py"),
            _bash_run_result("run", "3379\n"),
            _signed_thinking("sig-check"),
            _signed_thinking("sig-plan-lookup"),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="editor-bash-two-thinking-call",
    ),
    pytest.param(
        (
            _signed_thinking("sig-plan", "Write a script, then run it."),
            _written_text("Creating the script. "),
            *_script_created("write"),
            _written_text("Running it. "),
            _bash_run("run", "python3 /tmp/calc.py"),
            _bash_run_result("run", "3379\n"),
            _signed_thinking("sig-check", "3379 looks right."),
            _written_text("Looking up SKU-3379."),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="thinking-text-editor-text-bash-thinking-text-call",
    ),
    pytest.param(
        (
            _signed_thinking("sig-plan"),
            _bash_run("calc", "python3 -c 'print(37 * 91 + x)'"),
            _bash_run_result("calc", "", "NameError: name 'x' is not defined\n", 1),
            _signed_thinking("sig-retry"),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="failing-bash-run",
    ),
    pytest.param(
        (
            _signed_thinking("sig-plan"),
            _bash_run("calc", "echo $((37 * 91 + 12))"),
            {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srvtoolu_calc",
                "content": {"type": "bash_code_execution_tool_result_error", "error_code": "unavailable"},
            },
            _signed_thinking("sig-by-hand"),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="code-execution-error",
    ),
)


_STREAMED_PARALLEL_CODE_CALLS: Final = (
    pytest.param(
        (
            _signed_thinking("sig-plan"),
            _bash_run("first", "python3 -c 'print(17**5 % 1000)'"),
            _bash_run("second", "python3 -c 'print(23**4 % 997)'"),
            _bash_run_result("first", "857\n"),
            _bash_run_result("second", "717\n"),
            _signed_thinking("sig-check"),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="parallel-bash-calls-then-thinking",
    ),
    pytest.param(
        (
            _signed_thinking("sig-plan"),
            _script_created("write")[0],
            _bash_run("first", "python3 -c 'print(17**5 % 1000)'"),
            _script_created("write")[1],
            _bash_run_result("first", "857\n"),
            _signed_thinking("sig-check"),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="parallel-editor-and-bash-calls",
    ),
    pytest.param(
        (
            _signed_thinking("sig-plan"),
            _bash_run("first", "python3 -c 'print(17**5 % 1000)'"),
            _bash_run("second", "python3 -c 'print(23**4 % 997)'"),
            _bash_run_result("second", "717\n"),
            _bash_run_result("first", "857\n"),
            _signed_thinking("sig-check"),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="parallel-results-in-the-opposite-order",
    ),
    pytest.param(
        (
            _written_text("Running both. "),
            _bash_run("first", "python3 -c 'print(17**5 % 1000)'"),
            _bash_run("second", "python3 -c 'print(23**4 % 997)'"),
            _bash_run_result("first", "857\n"),
            _bash_run_result("second", "717\n"),
            _written_text("Both are in."),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="parallel-calls-without-thinking",
    ),
)


def _claude_stream_events(written: tuple[dict[str, object], ...]) -> tuple[dict[str, object], ...]:
    def block_events(index: int, block: dict[str, object]) -> tuple[dict[str, object], ...]:
        match block:
            case {"type": "thinking", "thinking": thinking, "signature": signature}:
                start = {"type": "thinking", "thinking": "", "signature": ""}
                deltas = (
                    *(({"type": "thinking_delta", "thinking": thinking},) if thinking else ()),
                    {"type": "signature_delta", "signature": signature},
                )
            case {"type": "text", "text": text}:
                start = {"type": "text", "text": ""}
                deltas = ({"type": "text_delta", "text": text},)
            case {"type": "tool_use" | "server_tool_use", "input": tool_input}:
                start = {**block, "input": {}}
                deltas = ({"type": "input_json_delta", "partial_json": json.dumps(tool_input)},)
            case _:
                start = block
                deltas = ()
        return (
            {"type": "content_block_start", "index": index, "content_block": start},
            *({"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas),
            {"type": "content_block_stop", "index": index},
        )

    return (
        {
            "type": "message_start",
            "message": {
                "id": "msg_code_execution",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-6",
                "content": [],
                "usage": {"input_tokens": 40, "output_tokens": 1},
            },
        },
        *chain.from_iterable(block_events(index, block) for index, block in enumerate(written)),
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "container": {"id": "container_calc", "expires_at": "2026-12-24T00:00:00Z"},
            },
            "usage": {"output_tokens": 30},
        },
        {"type": "message_stop"},
    )


def _replayed_claude_turn(output: Iterable[object]) -> list[object]:
    question: Final = {"role": "user", "content": "Compute 37 * 91 + 12 with code, then look up SKU-<result>."}
    chat_request: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(
        model="anthropic/claude-opus-5-6",
        input=[
            question,
            *(item.model_dump(exclude_none=True) for item in output),
            {"type": "function_call_output", "call_id": "toolu_inventory", "output": "42 units"},
        ],
        responses_api_request=_CODE_EXECUTION_REQUEST,
    )
    return litellm.AnthropicConfig().transform_request(
        model="claude-opus-5-6",
        messages=chat_request["messages"],
        optional_params={"thinking": {"type": "adaptive"}},
        litellm_params={},
        headers={},
    )["messages"]


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("written", _STREAMED_CODE_EXECUTION_TURNS)
@pytest.mark.asyncio
async def test_a_streamed_claude_turn_with_code_execution_streams_the_items_that_go_back_in_written_order(
    sync_mode: bool, written: tuple[dict[str, object], ...]
) -> None:
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    parser: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=sync_mode, json_mode=False)
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-opus-5-6",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(
            [parser.chunk_parser(event) for event in _claude_stream_events(written)]
        ),
        request_input="Compute 37 * 91 + 12 with code, then look up SKU-<result>.",
        responses_api_request=_CODE_EXECUTION_REQUEST,
        custom_llm_provider="anthropic",
    )

    events: Final = await _collect_events(iterator, sync_mode)

    streamed, completed_items, completed = _streamed_and_completed(events)
    assert streamed == completed_items
    assert _replayed_claude_turn(completed)[1]["content"] == list(written)


def _responses_output_of_parsed_claude_turn(written: tuple[dict[str, object], ...]) -> list[object]:
    anthropic_response: Final = {
        "id": "msg_code_execution",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [dict(block) for block in written],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 40, "output_tokens": 30},
    }
    chat_response: Final = litellm.AnthropicConfig().transform_parsed_response(
        completion_response=anthropic_response,
        raw_response=httpx.Response(
            200, json=anthropic_response, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        ),
        model_response=ModelResponse(),
    )
    return LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="Compute 37 * 91 + 12 with code, then look up SKU-<result>.",
        responses_api_request=_CODE_EXECUTION_REQUEST,
        chat_completion_response=chat_response,
    ).output


def _reasoning_and_messages(output: Iterable[object]) -> list[tuple[str, object]]:
    return [
        (item.type, item.encrypted_content if item.type == "reasoning" else [part.text for part in item.content])
        for item in output
        if item.type in ("reasoning", "message")
    ]


@pytest.mark.parametrize(
    "written",
    [
        *_STREAMED_CODE_EXECUTION_TURNS,
        pytest.param(
            (
                _bash_run("calc", "echo 3379"),
                _bash_run_result("calc", "3379\n"),
                _signed_thinking("sig-check"),
                _written_text("It is 3379. "),
                _bash_run("verify", "echo $((3379 - 12))"),
                _bash_run_result("verify", "3367\n"),
                _STREAMED_INVENTORY_LOOKUP,
            ),
            id="code-step-after-the-last-text",
        ),
        pytest.param(
            (
                _signed_thinking("sig-plan"),
                _written_text("Running it. "),
                _bash_run("calc", "echo 3379"),
                _bash_run_result("calc", "3379\n"),
                _written_text("It is 3379."),
                _STREAMED_INVENTORY_LOOKUP,
            ),
            id="code-step-between-texts-with-no-thinking-after",
        ),
        pytest.param(
            (*_STREAMED_RUN_BEFORE_THE_LOOKUP, _STREAMED_INVENTORY_LOOKUP),
            id="code-step-then-the-call-without-thinking",
        ),
        pytest.param(
            (
                *_STREAMED_RUN_BEFORE_THE_LOOKUP,
                _written_text("Checking it. "),
                _bash_run("verify", "echo $((3379 - 12))"),
                _bash_run_result("verify", "3367\n"),
                _written_text("Both runs agree."),
                _STREAMED_INVENTORY_LOOKUP,
            ),
            id="two-code-runs-without-thinking",
        ),
        pytest.param(
            (_bash_run("calc", "echo 3379"), _bash_run_result("calc", "3379\n"), _written_text("It is 3379.")),
            id="code-step-before-any-text-without-thinking",
        ),
        pytest.param(
            (_bash_run("calc", "echo 3379"), _bash_run_result("calc", "3379\n"), _STREAMED_INVENTORY_LOOKUP),
            id="code-step-and-the-call-only",
        ),
        pytest.param(_STREAMED_RUN_BEFORE_THE_LOOKUP, id="text-then-code-step-at-the-end"),
        *_STREAMED_PARALLEL_CODE_CALLS,
    ],
)
@pytest.mark.asyncio
async def test_a_streamed_claude_turn_with_code_execution_has_the_items_of_the_same_turn_not_streamed(
    written: tuple[dict[str, object], ...],
) -> None:
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    parser: Final = ModelResponseIterator(streaming_response=MagicMock(), sync_stream=False, json_mode=False)
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-opus-5-6",
        litellm_custom_stream_wrapper=_FakeStreamWrapper(
            [parser.chunk_parser(event) for event in _claude_stream_events(written)]
        ),
        request_input="Compute 37 * 91 + 12 with code, then look up SKU-<result>.",
        responses_api_request=_CODE_EXECUTION_REQUEST,
        custom_llm_provider="anthropic",
    )

    events: Final = await _collect_events(iterator, sync_mode=False)

    completed: Final = next(event.response.output for event in events if event.type == "response.completed")
    assert _reasoning_and_messages(completed) == _reasoning_and_messages(
        _responses_output_of_parsed_claude_turn(written)
    )


@pytest.mark.asyncio
async def test_a_cached_claude_turn_replayed_as_one_chunk_completes_with_the_items_it_streamed() -> None:
    plan: Final = "I will run it first. "
    run: Final = _bash_run("calc", "echo 3379")
    run_result: Final = _bash_run_result("calc", "3379\n")
    replayed_turn: Final = ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-opus-5-6",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                finish_reason="stop",
                delta=Delta(
                    role="assistant",
                    content=plan + "It is 3379.",
                    reasoning_content="Run it.Checked.",
                    thinking_blocks=[
                        _signed_thinking("sig-plan", "Run it."),
                        {**_signed_thinking("sig-check", "Checked."), "text_offset": len(plan)},
                    ],
                    provider_specific_fields={
                        "server_tool_calls": [
                            {
                                "id": "srvtoolu_calc",
                                "type": "function",
                                "function": {"name": "bash_code_execution", "arguments": json.dumps(run["input"])},
                                "index": 0,
                            }
                        ],
                        "tool_results": [run_result],
                        "code_execution_positions": [
                            {
                                "id": "srvtoolu_calc",
                                "text_offset": len(plan),
                                "thinking_offset": 1,
                                "block_offset": 0,
                                "result_text_offset": len(plan),
                                "result_thinking_offset": 1,
                                "result_block_offset": 1,
                            }
                        ],
                    },
                ),
            )
        ],
    )
    iterator: Final = _build_iterator([replayed_turn])

    events: Final = [event async for event in iterator]

    streamed, completed_items, completed = _streamed_and_completed(events)
    assert streamed == completed_items
    assert [item.type for item in completed] == ["reasoning", "message"]


class _ScriptedClaudeStream:
    def __init__(self, *turns: tuple[dict[str, object], ...]) -> None:
        self._turns: Final = turns
        self.request_bodies: tuple[dict[str, object], ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        streamed_before: Final = sum(1 for earlier in self.request_bodies if earlier.get("stream"))
        self.request_bodies = (*self.request_bodies, body)
        if body.get("stream"):
            events: Final = _claude_stream_events(self._turns[min(streamed_before, len(self._turns) - 1)])
            return httpx.Response(
                200,
                content="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode(),
                headers={"content-type": "text/event-stream"},
                request=request,
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_follow_up",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-6",
                "content": [_written_text("42 in stock.")],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 60, "output_tokens": 5},
            },
            request=request,
        )


async def _streamed_claude_turn(
    server: _ScriptedClaudeStream,
    model: str,
    reasoning: dict[str, object] | None,
    request_fields: Mapping[str, object] = MappingProxyType({}),
) -> tuple[list[BaseLiteLLMOpenAIResponseObject], dict[str, object]]:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    request: Final = {
        "model": model,
        "api_key": "anthropic-test-key",
        "tools": _CODE_EXECUTION_REQUEST["tools"],
        **({} if reasoning is None else {"reasoning": reasoning}),
        "store": False,
        "client": AsyncHTTPHandler(transport=httpx.MockTransport(server)),
        **request_fields,
    }
    stream: Final = await litellm.aresponses(
        input=[{"role": "user", "content": "Compute 37 * 91 + 12 with code, then look up SKU-<result>."}],
        stream=True,
        **request,
    )
    return [event async for event in stream], request


_SCRIPT_RUN_BETWEEN_TEXTS_BEFORE_THINKING: Final = (
    _written_text("Creating the script. "),
    *_script_created("write"),
    _written_text("Running it. "),
    _bash_run("run", "python3 /tmp/calc.py"),
    _bash_run_result("run", "3379\n"),
    _signed_thinking("sig-check"),
    _signed_thinking("sig-plan-lookup"),
    _STREAMED_INVENTORY_LOOKUP,
)


_STREAMED_EVERY_CODE_STEP_CELLS: Final = (
    pytest.param(
        "anthropic/claude-opus-5-6",
        {"effort": "high"},
        MappingProxyType({}),
        (*_STREAMED_RUN_BEFORE_THE_LOOKUP, _STREAMED_INVENTORY_LOOKUP),
        id="adaptive-thinking-skipped",
    ),
    pytest.param(
        "anthropic/claude-sonnet-4-6",
        None,
        MappingProxyType({}),
        (
            *_STREAMED_RUN_BEFORE_THE_LOOKUP,
            _written_text("Checking it. "),
            _bash_run("verify", "echo $((3379 - 12))"),
            _bash_run_result("verify", "3367\n"),
            _written_text("Both runs agree."),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="two-code-runs-without-thinking",
    ),
    pytest.param(
        "anthropic/claude-opus-5-6",
        {"effort": "high"},
        MappingProxyType({}),
        (
            _bash_run("calc", "echo $((37 * 91 + 12))"),
            _bash_run_result("calc", "3379\n"),
            _signed_thinking("sig-check"),
            _written_text("It is 3379. "),
            _bash_run("verify", "echo $((3379 - 12))"),
            _bash_run_result("verify", "3367\n"),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="two-code-runs-the-second-after-the-last-text",
    ),
    pytest.param(
        "anthropic/claude-opus-5-6",
        None,
        MappingProxyType(
            {
                "tools": [
                    {"type": "code_execution_20260521", "name": "code_execution"},
                    _CODE_EXECUTION_REQUEST["tools"][1],
                ]
            }
        ),
        (*_STREAMED_RUN_BEFORE_THE_LOOKUP, _STREAMED_INVENTORY_LOOKUP),
        id="code-execution-20260521-without-effort",
    ),
    pytest.param(
        "bedrock/claude_platform/claude-opus-5-6",
        None,
        MappingProxyType(
            {"api_key": "platform-test-key", "workspace_id": "wrkspc_test", "aws_region_name": "us-west-2"}
        ),
        (*_STREAMED_RUN_BEFORE_THE_LOOKUP, _STREAMED_INVENTORY_LOOKUP),
        id="claude-platform-on-aws",
    ),
    pytest.param(
        "anthropic/claude-sonnet-4-6",
        None,
        MappingProxyType({}),
        (*_STREAMED_RUN_BEFORE_THE_LOOKUP, _written_text("It is 3379."), _STREAMED_INVENTORY_LOOKUP),
        id="sonnet-with-thinking-off",
    ),
    pytest.param(
        "anthropic/claude-opus-5-6",
        None,
        MappingProxyType({}),
        (*_STREAMED_RUN_BEFORE_THE_LOOKUP, _STREAMED_INVENTORY_LOOKUP),
        id="opus-without-thinking",
    ),
    pytest.param(
        "anthropic/claude-sonnet-4-6",
        None,
        MappingProxyType({}),
        (
            _bash_run("calc", "echo $((37 * 91 + 12))"),
            _bash_run_result("calc", "3379\n"),
            _written_text("It is 3379."),
            _STREAMED_INVENTORY_LOOKUP,
        ),
        id="code-step-before-any-text",
    ),
    pytest.param(
        "anthropic/claude-opus-5-6",
        {"effort": "high"},
        MappingProxyType({}),
        _SCRIPT_RUN_BETWEEN_TEXTS_BEFORE_THINKING,
        id="code-steps-between-texts-before-thinking",
    ),
    *(
        pytest.param("anthropic/claude-opus-5-6", {"effort": "high"}, MappingProxyType({}), *case.values, id=case.id)
        for case in _STREAMED_PARALLEL_CODE_CALLS
    ),
)


def _item_shape(item: object) -> tuple[object, ...]:
    outputs: Final = getattr(item, "outputs", None)
    return (
        getattr(item, "id", None),
        getattr(item, "type", None),
        getattr(item, "encrypted_content", None),
        getattr(item, "code", None),
        getattr(item, "container_id", None),
        None
        if outputs is None
        else json.dumps([output.model_dump() if hasattr(output, "model_dump") else output for output in outputs]),
    )


def _streamed_and_completed(
    events: Sequence[BaseLiteLLMOpenAIResponseObject],
) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]], list[object]]:
    """
    The items the stream finished, with the output index each was added and
    finished at, against the completed response's items at their places in it.
    """
    done_items: Final = sorted(
        ((event.output_index, event.item) for event in events if event.type == "response.output_item.done"),
        key=lambda done: done[0],
    )
    added_indexes: Final = {
        event.item.id: event.output_index for event in events if event.type == "response.output_item.added"
    }
    completed: Final = next(event.response.output for event in events if event.type == "response.completed")
    return (
        [(added_indexes.get(item.id), index, _item_shape(item)) for index, item in done_items],
        [(place, place, _item_shape(item)) for place, item in enumerate(completed)],
        list(completed),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "reasoning", "request_fields", "written"), _STREAMED_EVERY_CODE_STEP_CELLS)
async def test_every_streamed_code_step_of_a_claude_turn_goes_back_once_where_claude_wrote_it(
    model: str,
    reasoning: dict[str, object] | None,
    request_fields: Mapping[str, object],
    written: tuple[dict[str, object], ...],
) -> None:
    server: Final = _ScriptedClaudeStream(written)

    events, request = await _streamed_claude_turn(server, model, reasoning, request_fields)

    streamed, completed, output = _streamed_and_completed(events)
    assert streamed == completed
    await litellm.aresponses(
        input=[
            {"role": "user", "content": "Compute 37 * 91 + 12 with code, then look up SKU-<result>."},
            *(item.model_dump(exclude_none=True) for item in output),
            {"type": "function_call_output", "call_id": "toolu_inventory", "output": "42 units"},
        ],
        **request,
    )
    assert server.request_bodies[1]["messages"][1] == {"role": "assistant", "content": list(written)}


_SCRIPT_WRITTEN_THEN_RUN_STREAMED: Final = (
    *_script_created("write"),
    _bash_run("run", "python3 /tmp/calc.py"),
    _bash_run_result("run", "3379\n"),
    _signed_thinking("sig-check"),
    _STREAMED_INVENTORY_LOOKUP,
)


def _finished_items(events: Sequence[BaseLiteLLMOpenAIResponseObject]) -> list[object]:
    return [event.item for event in events if event.type == "response.output_item.done"]


def _completed_items(events: Sequence[BaseLiteLLMOpenAIResponseObject]) -> list[object]:
    return list(next(event.response.output for event in events if event.type == "response.completed"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kept_items",
    [
        pytest.param(_completed_items, id="the-completed-response"),
        pytest.param(_finished_items, id="the-output-item-done-events"),
    ],
)
async def test_a_follow_up_to_a_finished_streamed_code_turn_gets_a_new_container(
    kept_items: Callable[[Sequence[BaseLiteLLMOpenAIResponseObject]], list[object]],
) -> None:
    server: Final = _ScriptedClaudeStream(_SCRIPT_WRITTEN_THEN_RUN_STREAMED)
    events, request = await _streamed_claude_turn(server, "anthropic/claude-opus-5-6", {"effort": "high"})

    await litellm.aresponses(
        input=[
            {"role": "user", "content": "Write calc.py, run it, then look up SKU-<result>."},
            *(item.model_dump(exclude_none=True) for item in kept_items(events)),
            {"type": "function_call_output", "call_id": "toolu_inventory", "output": "42 units"},
        ],
        **request,
    )

    assert server.request_bodies[1].get("container") is None


@pytest.mark.asyncio
async def test_a_streamed_code_run_streams_the_code_interpreter_call_the_completed_response_lists() -> None:
    from openai.types.responses import ResponseStreamEvent

    server: Final = _ScriptedClaudeStream(_SCRIPT_WRITTEN_THEN_RUN_STREAMED)
    events, _ = await _streamed_claude_turn(server, "anthropic/claude-opus-5-6", {"effort": "high"})

    code_call: Final = next(item for item in _completed_items(events) if item.type == "code_interpreter_call")
    code_events: Final = [
        event
        for event in events
        if getattr(event, "item_id", None) == code_call.id
        or getattr(getattr(event, "item", None), "id", None) == code_call.id
    ]
    assert [event.type for event in code_events] == [
        "response.output_item.added",
        "response.code_interpreter_call.in_progress",
        "response.code_interpreter_call_code.delta",
        "response.code_interpreter_call_code.done",
        "response.code_interpreter_call.interpreting",
        "response.code_interpreter_call.completed",
        "response.output_item.done",
    ]
    assert (code_events[0].item.status, code_events[0].item.container_id) == ("in_progress", code_call.container_id)
    assert (code_events[2].delta, code_events[3].code) == (code_call.code, code_call.code)
    assert _item_shape(code_events[-1].item) == _item_shape(code_call)
    assert [item.id for item in _finished_items(events)][-1] == code_call.id
    streamed, completed, _ = _streamed_and_completed(events)
    assert streamed == completed
    openai_events: Final = TypeAdapter(ResponseStreamEvent)
    assert [openai_events.validate_python(event.model_dump()).type for event in code_events] == [
        event.type for event in code_events
    ]


_STREAMED_CODE_CALL_BESIDE_A_CLIENT_CALL: Final = (
    _signed_thinking("sig-plan"),
    _written_text("SKU-63. Running both at once. "),
    _bash_run("note", "echo SKU-63 > /tmp/qa_sku.txt && cat /tmp/qa_sku.txt"),
    _STREAMED_INVENTORY_LOOKUP,
)
_STREAMED_RESULT_OF_THE_EARLIER_CODE_CALL: Final = (
    _bash_run_result("note", "SKU-63\n"),
    _written_text("Written, and 42 units on hand."),
)
_STREAMED_CODE_CALL_AFTER_A_CLIENT_CALL: Final = (
    *_STREAMED_CODE_CALL_BESIDE_A_CLIENT_CALL[:2],
    _STREAMED_INVENTORY_LOOKUP,
    _STREAMED_CODE_CALL_BESIDE_A_CLIENT_CALL[2],
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "written",
    [
        pytest.param(_STREAMED_CODE_CALL_BESIDE_A_CLIENT_CALL, id="code-call-first"),
        pytest.param(_STREAMED_CODE_CALL_AFTER_A_CLIENT_CALL, id="client-call-first"),
    ],
)
@pytest.mark.parametrize(
    "kept_items",
    [
        pytest.param(_completed_items, id="the-completed-response"),
        pytest.param(_finished_items, id="the-output-item-done-events"),
    ],
)
async def test_a_streamed_code_call_beside_a_client_call_goes_back_unrun_and_its_result_after_it(
    kept_items: Callable[[Sequence[BaseLiteLLMOpenAIResponseObject]], list[object]],
    written: tuple[dict[str, object], ...],
) -> None:
    server: Final = _ScriptedClaudeStream(
        written, _STREAMED_RESULT_OF_THE_EARLIER_CODE_CALL, (_written_text("It holds SKU-63."),)
    )
    first, request = await _streamed_claude_turn(server, "anthropic/claude-opus-5-6", {"effort": "high"})
    answered: Final = [
        {"role": "user", "content": "Compute 37 * 91 + 12 with code, then look up SKU-<result>."},
        *(item.model_dump(exclude_none=True) for item in kept_items(first)),
        {"type": "function_call_output", "call_id": "toolu_inventory", "output": "42 units"},
    ]
    second: Final = [event async for event in await litellm.aresponses(input=answered, stream=True, **request)]
    third: Final = await litellm.aresponses(
        input=[
            *answered,
            *(item.model_dump(exclude_none=True) for item in kept_items(second)),
            {"role": "user", "content": "What does /tmp/qa_sku.txt hold?"},
        ],
        stream=True,
        **request,
    )
    _ = [event async for event in third]

    assert server.request_bodies[1]["messages"][1] == {"role": "assistant", "content": list(written)}
    assert server.request_bodies[2]["messages"][1] == {"role": "assistant", "content": list(written)}
    assert server.request_bodies[2]["messages"][3] == {
        "role": "assistant",
        "content": list(_STREAMED_RESULT_OF_THE_EARLIER_CODE_CALL),
    }
    assert [server.request_bodies[1].get("container"), server.request_bodies[2].get("container")] == [None, None]


@pytest.mark.asyncio
async def test_a_streamed_code_execution_turn_without_thinking_streams_its_texts_and_the_step_between_them() -> None:
    server: Final = _ScriptedClaudeStream((*_STREAMED_RUN_BEFORE_THE_LOOKUP, _written_text("It is 3379.")))

    events, _ = await _streamed_claude_turn(server, "anthropic/claude-sonnet-4-6", None)

    streamed, completed, output = _streamed_and_completed(events)
    assert streamed == completed
    assert [
        (
            item.type,
            [part.text for part in item.content] if item.type == "message" else [],
            json.loads(getattr(item, "encrypted_content", None) or "null"),
        )
        for item in output
    ] == [
        ("message", ["Let me compute it. "], None),
        ("reasoning", [], [_bash_run("calc", "echo $((37 * 91 + 12))"), _bash_run_result("calc", "3379\n")]),
        ("message", ["It is 3379."], None),
        ("code_interpreter_call", [], None),
    ]


_STREAMED_CODE_ONLY_CHAT: Final = (
    (*_STREAMED_RUN_BEFORE_THE_LOOKUP, _written_text("It is 3379.")),
    (
        _written_text("Doubling it. "),
        _bash_run("double", "echo $((3379 * 2))"),
        _bash_run_result("double", "6758\n"),
        _written_text("It is 6758."),
    ),
    (_written_text("Glad to help."),),
)


@pytest.mark.asyncio
async def test_a_streamed_three_turn_chat_with_only_the_code_tool_resends_each_turn_as_claude_wrote_it() -> None:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    server: Final = _ScriptedClaudeStream(*_STREAMED_CODE_ONLY_CHAT)
    request: Final = {
        "model": "anthropic/claude-sonnet-4-6",
        "api_key": "anthropic-test-key",
        "tools": _CODE_EXECUTION_REQUEST["tools"][:1],
        "store": False,
        "client": AsyncHTTPHandler(transport=httpx.MockTransport(server)),
    }
    questions: Final = (
        {"role": "user", "content": "Compute 37 * 91 + 12 with code."},
        {"role": "user", "content": "Now double it with code."},
        {"role": "user", "content": "Thanks."},
    )

    async def streamed_turn(turn_input: list[object]) -> list[object]:
        events: Final = [event async for event in await litellm.aresponses(input=turn_input, stream=True, **request)]
        streamed, completed, output = _streamed_and_completed(events)
        assert streamed == completed
        return [item.model_dump(exclude_none=True) for item in output]

    first: Final = await streamed_turn([questions[0]])
    second: Final = await streamed_turn([questions[0], *first, questions[1]])
    await streamed_turn([questions[0], *first, questions[1], *second, questions[2]])

    resent: Final = server.request_bodies[2]["messages"]
    assert isinstance(resent, list)
    assert [message["role"] for message in resent] == ["user", "assistant", "user", "assistant", "user"]
    assert [message["content"] for message in resent if message["role"] == "assistant"] == [
        list(_STREAMED_CODE_ONLY_CHAT[0]),
        list(_STREAMED_CODE_ONLY_CHAT[1]),
    ]


_PLAN: Final = "I will check Linz first. "


@pytest.mark.parametrize(
    ("chunks_after_the_plan", "message_statuses"),
    [
        pytest.param(
            (
                _thinking_chunk("Linz or Graz? Linz.", "sig-over-the-plan", len(_PLAN)),
                _chunk("Checking Linz", finish_reason="length"),
            ),
            ["completed", "incomplete"],
            id="cut_on_the_text_after_the_thinking",
        ),
        pytest.param(
            (_thinking_chunk("Linz or Graz? Li", "sig-cut", len(_PLAN)), _chunk("", finish_reason="length")),
            ["completed"],
            id="cut_on_the_thinking",
        ),
        pytest.param(
            (
                _thinking_chunk("Linz or Graz? Linz.", "sig-over-the-plan", len(_PLAN)),
                _tool_call_chunk(finish_reason="length"),
            ),
            ["completed"],
            id="cut_on_a_tool_call_after_the_thinking",
        ),
        pytest.param(
            (
                _thinking_chunk("Linz or Graz? Linz.", "sig-over-the-plan", len(_PLAN)),
                _refusal_chunk("I can't help."),
                _chunk("", finish_reason="content_filter"),
            ),
            ["completed", "incomplete"],
            id="refused_after_the_thinking",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_cut_turn_that_wrote_thinking_after_text_marks_only_its_last_written_message_incomplete(
    chunks_after_the_plan: tuple[ModelResponseStream, ...], message_statuses: list[str]
) -> None:
    iterator: Final = _build_iterator(
        [_thinking_chunk("Which warehouse first?", "sig-over-nothing", None), _chunk(_PLAN), *chunks_after_the_plan]
    )

    events: Final = [event async for event in iterator]

    done_messages: Final = [
        (event.item.id, event.item.status)
        for event in events
        if event.type == "response.output_item.done" and event.item.type == "message"
    ]
    finished: Final = next(event.response.output for event in events if event.type == "response.incomplete")
    assert done_messages == [(item.id, item.status) for item in finished if item.type == "message"]
    assert [status for _, status in done_messages] == message_statuses


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_a_message_written_before_a_cut_tool_call_says_incomplete_in_both_events(sync_mode: bool) -> None:
    iterator: Final = _build_iterator([_chunk("I will run it. "), _tool_call_chunk(finish_reason="length")])

    events: Final = await _collect_events(iterator, sync_mode)

    done_statuses: Final = [
        event.item.status
        for event in events
        if getattr(event, "type", None) == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE and _is_message_item(event)
    ]
    assert events[-1].type == ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE
    assert done_statuses == ["incomplete"]
    assert [item.status for item in events[-1].response.output if item.type == "message"] == ["incomplete"]


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    ("field", "requested", "echoed"),
    [
        ("user", 5, None),
        ("user", ["a"], None),
        ("user", {"a": 1}, None),
        ("user", True, None),
        ("truncation", "foo", None),
        ("instructions", 5, None),
        ("text", "plain", None),
        ("user", "alice", "alice"),
        ("truncation", "auto", "auto"),
        ("instructions", "be brief", "be brief"),
        ("text", {"format": {"type": "text"}}, {"format": {"type": "text"}}),
        ("temperature", 0.5, 0.5),
        ("top_p", 0.9, 0.9),
        ("metadata", {"team": "search"}, {"team": "search"}),
        (
            "tools",
            [{"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}],
            [{"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}],
        ),
    ],
)
@pytest.mark.asyncio
async def test_streamed_bridge_turn_echoes_only_request_fields_a_response_can_hold(
    sync_mode: bool, field: str, requested: object, echoed: object
) -> None:
    iterator: Final = LiteLLMCompletionStreamingIterator(
        model="claude-haiku-5-5",
        litellm_custom_stream_wrapper=_FakeStreamWrapper([_chunk("Hello"), _chunk(" there", finish_reason="stop")]),
        request_input="Say hello.",
        responses_api_request={field: requested},
        custom_llm_provider="anthropic",
        litellm_metadata={},
    )

    events: Final = await _collect_events(iterator, sync_mode)

    assert [event.type for event in events[:2]] == ["response.created", "response.in_progress"]
    assert events[-1].type == "response.completed"
    assert _event_text(events, ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA) == "Hello there"
    assert events[-1].response.output[0].content[0].text == "Hello there"
    assert [event.model_dump(mode="json", exclude_none=True)["response"].get(field) for event in events[:2]] == [
        echoed,
        echoed,
    ]


def test_a_citation_for_text_closed_by_reasoning_opens_no_empty_message() -> None:
    closing: Final = _chunk("", finish_reason="stop")
    closing.choices[0].delta.annotations = [
        {
            "type": "url_citation",
            "url_citation": {"start_index": 0, "end_index": 4, "url": "https://example.com/linz", "title": "Linz"},
        }
    ]

    events: Final = list(
        _build_iterator([_chunk("Linz is in Austria."), _unsigned_reasoning_chunk("Which river?"), closing])
    )

    streamed: Final = [event.item.type for event in events if event.type == "response.output_item.done"]
    completed: Final = next(event for event in events if event.type == "response.completed")
    assert streamed == ["message", "reasoning"]
    assert [item.type for item in completed.response.output] == streamed


def _thinking_fragment_chunk(
    fragment: dict[str, object], finish_reason: str | None = None, content: str = ""
) -> ModelResponseStream:
    return ModelResponseStream(
        id=CHAT_COMPLETION_ID,
        created=1748575031,
        model="claude-opus-5-6",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(role="assistant", content=content, thinking_blocks=[{"type": "thinking", **fragment}]),
                finish_reason=finish_reason,
            )
        ],
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_a_position_sent_after_its_thinking_block_ended_opens_no_empty_message(sync_mode: bool) -> None:
    plan: Final = "I will check Linz first."
    events: Final = await _collect_events(
        _build_iterator(
            [
                _thinking_fragment_chunk({"thinking": "Which warehouse first?", "index": 0}),
                _thinking_fragment_chunk({"thinking": "", "signature": "sig-over-nothing", "index": 0}),
                _thinking_fragment_chunk({"thinking": "Linz or Graz? Linz.", "index": 1}),
                _thinking_fragment_chunk({"thinking": "", "signature": "sig-over-the-plan", "index": 1}),
                _chunk(plan),
                _thinking_fragment_chunk({"thinking": "", "index": 1, "text_offset": len(plan)}, finish_reason="stop"),
            ]
        ),
        sync_mode,
    )

    added: Final = [event.item.type for event in events if event.type == "response.output_item.added"]
    messages: Final = [
        event.item.content[0]["text"]
        for event in events
        if event.type == "response.output_item.done" and event.item.type == "message"
    ]
    completed: Final = next(event.response.output for event in events if event.type == "response.completed")
    assert (added, messages, [item.type for item in completed]) == (
        ["reasoning", "message"],
        [plan],
        ["reasoning", "message"],
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_bedrock_thinking_that_opens_with_an_empty_piece_after_text_keeps_its_place(sync_mode: bool) -> None:
    decoder: Final = AWSEventStreamDecoder(model="us.anthropic.claude-opus-5-6")
    converse_events: Final = [
        {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "Which warehouse first?"}}},
        {"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "sig-over-nothing"}}},
        {"contentBlockIndex": 1, "delta": {"text": "I will check Linz first."}},
        {"contentBlockIndex": 2, "delta": {"reasoningContent": {"text": ""}}},
        {"contentBlockIndex": 2, "delta": {"reasoningContent": {"text": "Linz or Graz? Linz."}}},
        {"contentBlockIndex": 2, "delta": {"reasoningContent": {"signature": "sig-over-the-plan"}}},
        {"contentBlockIndex": 3, "delta": {"text": "Checking Linz now."}},
        {"stopReason": "end_turn"},
    ]

    events: Final = await _collect_events(
        _build_iterator([decoder.converse_chunk_parser(event) for event in converse_events]), sync_mode
    )

    assert [
        json.loads(event.item.encrypted_content) if event.item.type == "reasoning" else event.item.content[0]["text"]
        for event in events
        if event.type == "response.output_item.done"
    ] == [
        [{"type": "thinking", "thinking": "Which warehouse first?", "signature": "sig-over-nothing"}],
        "I will check Linz first.",
        [{"type": "thinking", "thinking": "Linz or Graz? Linz.", "signature": "sig-over-the-plan", "text_offset": 0}],
        "Checking Linz now.",
    ], "a resend puts each thinking block back after the text it was signed over"
