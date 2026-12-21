import datetime
import json
import sys
import types
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from itertools import chain
from types import SimpleNamespace
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException
from mcp.types import CallToolResult, TextContent

import litellm  # noqa: F401 - ensures litellm.responses.main is registered in sys.modules
from litellm._logging import turn_on_json
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    OpenAiResponsesToChatCompletionStreamIterator,
)
from litellm.exceptions import BadRequestError, ContentPolicyViolationError
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.anthropic.messages.responses_adapters.streaming_iterator import AnthropicResponsesStreamWrapper
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context
from litellm.responses.mcp.mcp_streaming_iterator import (
    ROUND_CAP_NOTE,
    MCPEnhancedStreamingIterator,
    create_mcp_list_tools_events,
)
from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator
from litellm.types.llms.openai import (
    BaseLiteLLMOpenAIResponseObject,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
)

# `litellm.__init__` re-exports a function named `responses`, which shadows the
# `litellm.responses` subpackage as an attribute — `import litellm.responses.main`
# can resolve to the unrelated third-party `responses` package instead. Look the
# real submodule up in sys.modules directly to sidestep the shadowing.
responses_main_module = sys.modules["litellm.responses.main"]


class _FakeAsyncStream:
    """Minimal async iterator yielding pre-built chunks, one per __anext__ call."""

    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


def _output_item_added_chunk():
    return SimpleNamespace(type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED)


def _created_chunk(response_id: str):
    response = ResponsesAPIResponse(id=response_id, created_at=0, output=[])
    return SimpleNamespace(type=ResponsesAPIStreamEvents.RESPONSE_CREATED, response=response)


def _completed_chunk(output, response_id: str = "resp-1"):
    response = ResponsesAPIResponse(id=response_id, created_at=0, output=output)
    return SimpleNamespace(type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED, response=response)


def _function_call(call_id: str, name: str, arguments: str = "{}"):
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": arguments}


def _text_message(text: str):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def _item_type(item: dict[str, object] | BaseLiteLLMOpenAIResponseObject) -> str:
    return str(item["type"]) if isinstance(item, dict) else str(item.type)


def _follow_up_tool_history(input_items: list[object]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (str(item.get("type")), str(item.get("call_id")))
        for item in input_items
        if isinstance(item, dict) and item.get("type") in ("function_call", "function_call_output")
    )


def _tool_call_stream(call_id: str, tool_name: str, response_id: str = "resp-1") -> _FakeAsyncStream:
    return _FakeAsyncStream([_completed_chunk([_function_call(call_id, tool_name)], response_id=response_id)])


def _text_only_stream(text: str, response_id: str = "resp-1") -> _FakeAsyncStream:
    return _FakeAsyncStream([_completed_chunk([_text_message(text)], response_id=response_id)])


def _mock_mcp_environment(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Patch the MCP tool-call plumbing so _execute_tool_calls can run in tests."""
    call_tool = AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="ok")], isError=False))
    fake_manager = types.SimpleNamespace(
        catalog=types.SimpleNamespace(operation=nullcontext),
        get_registry=MagicMock(return_value={}),
        call_tool=call_tool,
        guardrails_for_tool_call=MagicMock(return_value=()),
        get_mcp_server_from_tool_name=MagicMock(return_value=None),
        get_mcp_server_by_name=MagicMock(return_value=None),
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        fake_manager,
    )
    monkeypatch.setitem(
        sys.modules,
        "litellm.proxy.proxy_server",
        types.SimpleNamespace(proxy_logging_obj=MagicMock(), prisma_client=None),
    )
    return call_tool


def _make_iterator(initial_chunks, max_agentic_loops: int | str | None = None) -> MCPEnhancedStreamingIterator:
    return MCPEnhancedStreamingIterator(
        base_iterator=_FakeAsyncStream(initial_chunks),
        mcp_events=[],
        tool_server_map={"read_wiki_contents": "deepwiki"},
        mcp_tools_with_litellm_proxy=[{"require_approval": "never"}],
        user_api_key_auth=None,
        original_request_params={
            "model": "gpt-4",
            "input": "what is berriai/litellm?",
            "tools": [{"type": "mcp"}],
            **({"max_agentic_loops": max_agentic_loops} if max_agentic_loops is not None else {}),
        },
    )


@pytest.mark.asyncio
async def test_second_round_tool_call_is_executed_and_reaches_final_text(monkeypatch):
    """
    Regression test: a tool call that errors, followed by the model retrying
    the tool in its follow-up turn, must have that second tool call executed
    too — the stream should not silently end after round 1 with no final
    text (see PR discussion: deepwiki tool call errors, model retries once,
    reply used to just stop with no explanation).
    """
    call_tool = _mock_mcp_environment(monkeypatch)

    aresponses_mock = AsyncMock(
        side_effect=[
            _tool_call_stream("call_2", "read_wiki_contents"),  # round 2: model retries
            _text_only_stream("Here's what I found after retrying."),  # round 3: final answer
        ]
    )
    monkeypatch.setattr(responses_main_module, "aresponses", aresponses_mock)

    iterator = _make_iterator(
        [
            _output_item_added_chunk(),
            _completed_chunk([_function_call("call_1", "read_wiki_contents")]),  # round 1: errors
        ]
    )

    iterator.original_request_params["litellm_metadata"] = {"guardrails": ["block-all"]}
    chunks = [chunk async for chunk in iterator]

    # Both rounds' tool calls were actually executed, not just streamed unexecuted.
    assert call_tool.call_count == 2
    assert all(call.kwargs["guardrail_context"]["metadata"]["guardrails"] == ("block-all",) for call in call_tool.call_args_list)
    assert iterator.tool_call_round == 2

    # The stream reached round 3 and produced the final text response instead
    # of stopping after round 1 or round 2. The client sees one lifecycle whose
    # final output lists every round's items in order, each executed call as
    # the gateway's mcp_call rather than the function_call the model emitted.
    completed_chunks = [c for c in chunks if getattr(c, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED]
    assert len(completed_chunks) == 1
    final_output = completed_chunks[-1].response.output
    assert [_item_type(item) for item in final_output] == ["mcp_call", "mcp_call", "message"]
    assert final_output[-1]["content"][0]["text"] == "Here's what I found after retrying."


@pytest.mark.asyncio
async def test_follow_up_input_keeps_every_previous_tool_round(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_mcp_environment(monkeypatch)

    aresponses_mock: Final = AsyncMock(
        side_effect=[
            _tool_call_stream("call_2", "read_wiki_contents"),
            _tool_call_stream("call_3", "read_wiki_contents"),
            _text_only_stream("All three tool rounds are done."),
        ]
    )
    monkeypatch.setattr(responses_main_module, "aresponses", aresponses_mock)
    iterator: Final = _make_iterator(
        [
            _output_item_added_chunk(),
            _completed_chunk([_function_call("call_1", "read_wiki_contents")]),
        ]
    )

    _ = [chunk async for chunk in iterator]

    second_follow_up_input: Final = cast("list[object]", aresponses_mock.call_args_list[1].kwargs["input"])
    third_follow_up_input: Final = cast("list[object]", aresponses_mock.call_args_list[2].kwargs["input"])
    assert _follow_up_tool_history(second_follow_up_input) == (
        ("function_call", "call_1"),
        ("function_call_output", "call_1"),
        ("function_call", "call_2"),
        ("function_call_output", "call_2"),
    )
    assert _follow_up_tool_history(third_follow_up_input) == (
        ("function_call", "call_1"),
        ("function_call_output", "call_1"),
        ("function_call", "call_2"),
        ("function_call_output", "call_2"),
        ("function_call", "call_3"),
        ("function_call_output", "call_3"),
    )
    user_messages: Final = [
        item for item in third_follow_up_input if isinstance(item, dict) and item.get("role") == "user"
    ]
    assert user_messages == [{"type": "message", "role": "user", "content": "what is berriai/litellm?"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_agentic_loops", "expected_cap"),
    (
        pytest.param(None, 5, id="unset"),
        pytest.param(7, 7, id="integer"),
        pytest.param("7", 7, id="integer-string"),
        pytest.param(2, 2, id="custom-cap"),
    ),
)
async def test_tool_call_rounds_are_capped(monkeypatch, max_agentic_loops, expected_cap):
    """
    A model that keeps calling tools every round must not loop forever —
    auto-execution stops at the configured round cap, and the follow-up made
    at the cap drops "tools" from the request so the model is forced to
    answer in text instead of the stream just hanging. That follow-up also
    ends with a note that the cap was hit, so the model reports what its tool
    calls did instead of writing more tool calls as text.
    """
    call_tool = _mock_mcp_environment(monkeypatch)

    tool_call_streams: Final = tuple(
        _tool_call_stream(f"call_{i}", "read_wiki_contents") for i in range(2, expected_cap + 1)
    )
    aresponses_mock: Final = AsyncMock(side_effect=(*tool_call_streams, _text_only_stream("giving up on tools")))
    monkeypatch.setattr(responses_main_module, "aresponses", aresponses_mock)

    iterator = _make_iterator(
        [
            _output_item_added_chunk(),
            _completed_chunk([_function_call("call_1", "read_wiki_contents")]),
        ],
        max_agentic_loops=max_agentic_loops,
    )

    _ = [chunk async for chunk in iterator]

    assert iterator.tool_call_round == expected_cap
    assert call_tool.call_count == expected_cap
    assert aresponses_mock.call_count == expected_cap

    # Every follow-up before the cap still offered tools; only the capped one drops them.
    for call in aresponses_mock.call_args_list[:-1]:
        assert "tools" in call.kwargs
        assert ROUND_CAP_NOTE not in call.kwargs["input"], "the cap note was sent before the cap was hit"
    assert "tools" not in aresponses_mock.call_args_list[-1].kwargs

    capped_input: Final = aresponses_mock.call_args_list[-1].kwargs["input"]
    assert capped_input[-1] == ROUND_CAP_NOTE, capped_input[-1]
    assert capped_input.count(ROUND_CAP_NOTE) == 1, capped_input
    assert _follow_up_tool_history(capped_input) == tuple(
        chain.from_iterable(
            (("function_call", f"call_{i}"), ("function_call_output", f"call_{i}")) for i in range(1, expected_cap + 1)
        )
    )


@pytest.mark.asyncio
async def test_capped_follow_up_is_retried_without_the_note_when_the_provider_rejects_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Some chat templates only accept a system message at the start, so the
    provider answers 400 to the cap note. The stream must still end with the
    model's answer instead of an error.
    """
    _ = _mock_mcp_environment(monkeypatch)
    rejection: Final = BadRequestError(
        message="System message must be at the beginning", model="strict-template", llm_provider="together_ai"
    )
    aresponses_mock: Final = AsyncMock(side_effect=(rejection, _text_only_stream("answer without the note")))
    monkeypatch.setattr(responses_main_module, "aresponses", aresponses_mock)

    iterator: Final = _make_iterator(
        [
            _output_item_added_chunk(),
            _completed_chunk([_function_call("call_1", "read_wiki_contents")]),
        ],
        max_agentic_loops=1,
    )

    chunks: Final = [chunk async for chunk in iterator]

    assert "answer without the note" in str(chunks[-1])
    rejected_call, retried_call = aresponses_mock.call_args_list
    assert rejected_call.kwargs["input"][-1] == ROUND_CAP_NOTE
    assert retried_call.kwargs["input"] == rejected_call.kwargs["input"][:-1]
    assert "tools" not in retried_call.kwargs


@pytest.mark.asyncio
async def test_capped_follow_up_is_not_retried_after_a_content_policy_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refusal of the capped follow-up must reach the caller, never be hidden behind a second request."""
    _ = _mock_mcp_environment(monkeypatch)
    refusal: Final = ContentPolicyViolationError(
        message="blocked by the provider", model="any-model", llm_provider="openai"
    )
    aresponses_mock: Final = AsyncMock(side_effect=(refusal, _text_only_stream("answer that hides the refusal")))
    monkeypatch.setattr(responses_main_module, "aresponses", aresponses_mock)

    iterator: Final = _make_iterator(
        [
            _output_item_added_chunk(),
            _completed_chunk([_function_call("call_1", "read_wiki_contents")]),
        ],
        max_agentic_loops=1,
    )

    chunks: Final = [chunk async for chunk in iterator]

    assert aresponses_mock.call_count == 1
    assert "blocked by the provider" in str(chunks[-1])


@pytest.mark.parametrize(("max_agentic_loops", "expected_error"), ((0, ValueError), ("three", TypeError)))
def test_invalid_max_agentic_loops_raises_when_creating_iterator(max_agentic_loops, expected_error):
    with pytest.raises(expected_error, match=r"litellm_params\.max_agentic_loops"):
        _make_iterator([], max_agentic_loops=max_agentic_loops)


@pytest.mark.asyncio
async def test_continuation_id_is_final_round_not_interim_tool_call(monkeypatch):
    """
    Regression test for the broken `previous_response_id` continuation after a
    gateway-executed MCP tool call. Each auto-execute round is a distinct
    upstream response: the interim round holds only the model's function_call
    (no tool output), the final round holds the answer. The client must be
    handed the FINAL round's response id, because that is the one whose stored
    chain includes the function_call_output. Pinning every event to the interim
    round's id made the next turn continue from a response with a dangling
    function_call, which the provider rejects with
    "No tool output found for function call ...".
    """
    _mock_mcp_environment(monkeypatch)

    aresponses_mock = AsyncMock(side_effect=[_text_only_stream("The first item is Alpha.", response_id="resp-final")])
    monkeypatch.setattr(responses_main_module, "aresponses", aresponses_mock)

    iterator = _make_iterator(
        [
            _created_chunk("resp-interim"),
            _output_item_added_chunk(),
            _completed_chunk([_function_call("call_1", "read_wiki_contents")], response_id="resp-interim"),
        ]
    )

    chunks = [chunk async for chunk in iterator]
    completed = [c for c in chunks if getattr(c, "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED]

    assert completed[-1].response.output[-1]["content"][0]["text"] == "The first item is Alpha."
    assert completed[-1].response.id == "resp-final"
    assert completed[-1].response.id != "resp-interim"


@pytest.mark.asyncio
async def test_opted_in_guardrail_block_emits_terminal_error_without_follow_up(monkeypatch):
    call_tool: Final = _mock_mcp_environment(monkeypatch)
    callback: Final = CustomGuardrail(guardrail_name="blocked")
    callback.mcp_block_behavior = "raise"
    error: Final = HTTPException(status_code=400, detail={"error": "guardrail denied", "guardrail_name": "blocked"})
    enrich_http_exception_with_guardrail_context(error, callback)
    call_tool.side_effect = error
    follow_up: Final = AsyncMock(return_value=_text_only_stream("unguarded follow-up"))
    monkeypatch.setattr(responses_main_module, "aresponses", follow_up)
    iterator: Final = _make_iterator([_completed_chunk([_function_call("call_1", "read_wiki_contents")])])

    chunks: Final = [chunk async for chunk in iterator]

    assert chunks[-1].type == ResponsesAPIStreamEvents.ERROR
    assert chunks[-1].error.code == "400"
    assert "guardrail denied" in chunks[-1].error.message
    assert all(chunk.type != ResponsesAPIStreamEvents.RESPONSE_COMPLETED for chunk in chunks)
    follow_up.assert_not_awaited()


@pytest.mark.asyncio
async def test_follow_up_call_failure_emits_terminal_error_event(monkeypatch):
    """
    Regression test for the silent-swallow path: when the follow-up LLM call
    raises, the stream must emit a terminal `error` event instead of ending
    silently after the tool events (which surfaced to clients as a successful
    but empty completion).
    """
    _mock_mcp_environment(monkeypatch)

    aresponses_mock = AsyncMock(side_effect=RuntimeError("boom from provider"))
    monkeypatch.setattr(responses_main_module, "aresponses", aresponses_mock)

    iterator = _make_iterator(
        [
            _output_item_added_chunk(),
            _completed_chunk([_function_call("call_1", "read_wiki_contents")]),
        ]
    )

    chunks = [chunk async for chunk in iterator]
    error_events = [c for c in chunks if getattr(c, "type", None) == ResponsesAPIStreamEvents.ERROR]

    assert len(error_events) == 1
    assert error_events[0].error.type == "mcp_gateway_error"
    assert "boom from provider" in error_events[0].error.message


def _logged_stacktraces(capfd: pytest.CaptureFixture[str], message_prefix: str) -> list[str]:
    records: Final = [json.loads(line) for line in capfd.readouterr().err.splitlines() if line.strip()]
    return [str(record.get("stacktrace", "")) for record in records if str(record["message"]).startswith(message_prefix)]


def _starts_a_traceback(stacktrace: str) -> bool:
    return stacktrace.startswith("Traceback (most recent call last)")


class _UnreadableLabel:
    def __str__(self) -> str:
        raise RuntimeError("server label cannot be read")


@pytest.mark.asyncio
async def test_follow_up_call_failure_logs_one_json_record_with_its_traceback(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """With JSON logs on, a failed follow-up call logs one JSON record carrying the traceback, never a plain
    multi-line traceback on stderr that a log shipper would split into one error per line."""
    turn_on_json()
    _mock_mcp_environment(monkeypatch)
    monkeypatch.setattr(responses_main_module, "aresponses", AsyncMock(side_effect=RuntimeError("boom from provider")))
    iterator: Final = _make_iterator(
        [_output_item_added_chunk(), _completed_chunk([_function_call("call_1", "read_wiki_contents")])]
    )
    capfd.readouterr()

    _ = [chunk async for chunk in iterator]

    assert [_starts_a_traceback(trace) for trace in _logged_stacktraces(capfd, "Error creating follow-up")] == [True]


@pytest.mark.asyncio
async def test_initial_call_failure_logs_one_json_record_with_its_traceback(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    turn_on_json()
    _mock_mcp_environment(monkeypatch)
    monkeypatch.setattr(responses_main_module, "aresponses", AsyncMock(side_effect=RuntimeError("boom from provider")))
    iterator: Final = _make_iterator([_output_item_added_chunk()])
    capfd.readouterr()

    await iterator._create_initial_response_iterator()

    assert [_starts_a_traceback(trace) for trace in _logged_stacktraces(capfd, "Error creating initial")] == [True]


@pytest.mark.asyncio
async def test_list_tools_failure_logs_one_json_record_with_its_traceback(capfd: pytest.CaptureFixture[str]) -> None:
    turn_on_json()
    capfd.readouterr()

    events: Final = await create_mcp_list_tools_events(
        mcp_tools_with_litellm_proxy=[{"server_label": _UnreadableLabel()}],
        user_api_key_auth=None,
        base_item_id="mcp_1",
        pre_processed_mcp_tools=[],
    )

    assert ResponsesAPIStreamEvents.MCP_LIST_TOOLS_FAILED in [event.type for event in events]
    assert [_starts_a_traceback(trace) for trace in _logged_stacktraces(capfd, "Error creating MCP list")] == [True]


@pytest.mark.asyncio
async def test_tool_execution_failure_logs_one_json_record_with_its_traceback(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    turn_on_json()
    _mock_mcp_environment(monkeypatch)
    monkeypatch.setattr(responses_main_module, "aresponses", AsyncMock(return_value=_text_only_stream("done")))
    tool_use_with_object_input: Final = {
        "type": "function_call",
        "call_id": "call_1",
        "name": "read_wiki_contents",
        "input": {"repo": "berriai/litellm"},
    }
    iterator: Final = _make_iterator([_completed_chunk([tool_use_with_object_input])])
    capfd.readouterr()

    _ = [chunk async for chunk in iterator]

    assert [_starts_a_traceback(trace) for trace in _logged_stacktraces(capfd, "Error in tool execution")] == [True]


@pytest.mark.asyncio
async def test_guardrail_block_logs_one_json_record_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    turn_on_json()
    call_tool: Final = _mock_mcp_environment(monkeypatch)
    callback: Final = CustomGuardrail(guardrail_name="blocked")
    callback.mcp_block_behavior = "raise"
    error: Final = HTTPException(status_code=400, detail={"error": "guardrail denied", "guardrail_name": "blocked"})
    enrich_http_exception_with_guardrail_context(error, callback)
    call_tool.side_effect = error
    iterator: Final = _make_iterator([_completed_chunk([_function_call("call_1", "read_wiki_contents")])])
    capfd.readouterr()

    _ = [chunk async for chunk in iterator]

    assert _logged_stacktraces(capfd, "Error in tool execution") == [""]


@pytest.mark.asyncio
async def test_initial_call_failure_is_stashed_for_eager_reraise(monkeypatch):
    """
    Regression test: a failing initial LLM call must be stashed as
    `_initial_creation_error` so `aresponses_api_with_mcp` can re-raise it as a
    real 4xx before any SSE bytes are written, instead of returning HTTP 200
    with an empty stream.
    """
    _mock_mcp_environment(monkeypatch)

    aresponses_mock = AsyncMock(side_effect=RuntimeError("initial boom"))
    monkeypatch.setattr(responses_main_module, "aresponses", aresponses_mock)

    iterator = _make_iterator([_output_item_added_chunk()])
    await iterator._create_initial_response_iterator()

    assert iterator._initial_creation_error is not None
    assert "initial boom" in str(iterator._initial_creation_error)


def _reasoning_item(encrypted_content: str):
    return {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": encrypted_content}


@pytest.mark.asyncio
async def test_streaming_follow_up_replays_reasoning_when_store_is_false(monkeypatch):
    """
    Regression test (LIT-5427): with store=false the provider persisted nothing, so the
    streaming follow-up must replay the reasoning item (carrying reasoning.encrypted_content).
    The caller's own previous_response_id was valid for the first call and stays on the follow-up.
    """
    _mock_mcp_environment(monkeypatch)

    aresponses_mock = AsyncMock(side_effect=[_text_only_stream("done")])
    monkeypatch.setattr(responses_main_module, "aresponses", aresponses_mock)

    iterator = MCPEnhancedStreamingIterator(
        base_iterator=_FakeAsyncStream(
            [
                _output_item_added_chunk(),
                _completed_chunk(
                    [_reasoning_item("gAAAAA-opaque-blob"), _function_call("call_1", "read_wiki_contents")]
                ),
            ]
        ),
        mcp_events=[],
        tool_server_map={"read_wiki_contents": "deepwiki"},
        mcp_tools_with_litellm_proxy=[{"require_approval": "never"}],
        user_api_key_auth=None,
        original_request_params={
            "model": "gpt-5",
            "input": "what is berriai/litellm?",
            "tools": [{"type": "mcp"}],
            "store": False,
            "previous_response_id": "resp_prev",
        },
    )

    _ = [chunk async for chunk in iterator]

    assert aresponses_mock.call_count == 1
    follow_up_kwargs = aresponses_mock.call_args_list[0].kwargs
    assert follow_up_kwargs["previous_response_id"] == "resp_prev"
    assert _reasoning_item("gAAAAA-opaque-blob") in follow_up_kwargs["input"]


@pytest.mark.asyncio
async def test_streaming_follow_up_keeps_previous_response_id_when_stored(monkeypatch):
    """The stateful default is unchanged: previous_response_id still links the follow-up."""
    _mock_mcp_environment(monkeypatch)

    aresponses_mock = AsyncMock(side_effect=[_text_only_stream("done")])
    monkeypatch.setattr(responses_main_module, "aresponses", aresponses_mock)

    iterator = MCPEnhancedStreamingIterator(
        base_iterator=_FakeAsyncStream(
            [
                _output_item_added_chunk(),
                _completed_chunk(
                    [_reasoning_item("gAAAAA-opaque-blob"), _function_call("call_1", "read_wiki_contents")]
                ),
            ]
        ),
        mcp_events=[],
        tool_server_map={"read_wiki_contents": "deepwiki"},
        mcp_tools_with_litellm_proxy=[{"require_approval": "never"}],
        user_api_key_auth=None,
        original_request_params={
            "model": "gpt-5",
            "input": "what is berriai/litellm?",
            "tools": [{"type": "mcp"}],
            "previous_response_id": "resp_prev",
        },
    )

    _ = [chunk async for chunk in iterator]

    follow_up_kwargs = aresponses_mock.call_args_list[0].kwargs
    assert follow_up_kwargs["previous_response_id"] == "resp_prev"
    assert not [item for item in follow_up_kwargs["input"] if item.get("type") == "reasoning"]


def _event(event_type: ResponsesAPIStreamEvents, **fields: object) -> SimpleNamespace:
    return SimpleNamespace(type=event_type, **fields)


def _lifecycle_round(response_id: str, item: dict[str, object], sequence_start: int = 0) -> list[SimpleNamespace]:
    """One upstream Responses round as a provider streams it: its own id, indexes from 0, numbering from 0."""
    return [
        _event(
            ResponsesAPIStreamEvents.RESPONSE_CREATED,
            response=ResponsesAPIResponse(id=response_id, created_at=0, output=[]),
            sequence_number=sequence_start,
        ),
        _event(
            ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, output_index=0, item=item, sequence_number=sequence_start + 1
        ),
        _event(
            ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE, output_index=0, item=item, sequence_number=sequence_start + 2
        ),
        _completed_chunk([item], response_id=response_id),
    ]


@pytest.mark.asyncio
async def test_auto_execute_rounds_share_one_public_lifecycle(monkeypatch):
    """
    Every auto-execute round is a distinct upstream response, but the client
    reads one stream. It must see one response.created, one response.completed,
    and no output_index reused for a different item, otherwise accumulating
    clients such as the OpenAI SDK's responses.stream() abort mid-stream.
    """
    _mock_mcp_environment(monkeypatch)

    follow_up = _FakeAsyncStream(_lifecycle_round("resp-final", _text_message("Alpha.")))
    monkeypatch.setattr(responses_main_module, "aresponses", AsyncMock(side_effect=[follow_up]))

    iterator = _make_iterator(_lifecycle_round("resp-interim", _function_call("call_1", "read_wiki_contents")))
    chunks = [chunk async for chunk in iterator]
    types = [chunk.type for chunk in chunks]

    assert types.count(ResponsesAPIStreamEvents.RESPONSE_CREATED) == 1
    assert types.count(ResponsesAPIStreamEvents.RESPONSE_COMPLETED) == 1
    assert types[-1] == ResponsesAPIStreamEvents.RESPONSE_COMPLETED

    # The function call, the gateway's mcp_call, and the final message each own an index.
    added = [c for c in chunks if c.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED]
    assert [(c.output_index, _item_type(c.item)) for c in added] == [
        (0, "function_call"),
        (1, "mcp_call"),
        (2, "message"),
    ]
    mcp_item_ids = {c.item_id for c in chunks if c.type == ResponsesAPIStreamEvents.MCP_CALL_IN_PROGRESS}
    mcp_done = [
        c for c in chunks if c.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE and _item_type(c.item) == "mcp_call"
    ]
    assert [c.output_index for c in mcp_done] == [1]
    assert {c.item.id for c in mcp_done} == mcp_item_ids
    round_two = [
        c for c in chunks if getattr(c, "item_id", None) is None and getattr(c, "output_index", None) is not None
    ]
    assert max(c.output_index for c in round_two) == 2

    # The single completed event lists every round's items and keeps the final round's id for continuation.
    completed = chunks[-1]
    assert completed.response.id == "resp-final"
    assert [_item_type(item) for item in completed.response.output] == ["mcp_call", "message"]
    assert completed.response.output[-1]["content"][0]["text"] == "Alpha."
    # The proxy serializes every chunk; the merged output must still be a valid response.
    assert '"type":"mcp_call"' in completed.response.model_dump_json(exclude_none=True, exclude_unset=True)

    # Numbering stays strictly increasing across rounds and gateway events.
    sequence_numbers = [c.sequence_number for c in chunks if getattr(c, "sequence_number", None) is not None]
    assert sequence_numbers == sorted(sequence_numbers)
    assert len(set(sequence_numbers)) == len(sequence_numbers)


@pytest.mark.asyncio
async def test_final_output_lists_executed_call_as_completed_mcp_call(monkeypatch):
    """
    A function_call the gateway executed must not reach the final output: an
    agent framework reading it (the OpenAI Agents SDK) tries to run a tool the
    caller never declared and aborts the run. The final output lists the
    gateway's completed mcp_call in its place, next to the round's other items.
    """
    _mock_mcp_environment(monkeypatch)

    follow_up = _FakeAsyncStream(_lifecycle_round("resp-final", _text_message("Alpha.")))
    monkeypatch.setattr(responses_main_module, "aresponses", AsyncMock(side_effect=[follow_up]))

    reasoning = {"type": "reasoning", "id": "rs_1", "summary": []}
    iterator = _make_iterator(
        [
            _created_chunk("resp-interim"),
            _completed_chunk([reasoning, _function_call("call_1", "read_wiki_contents")], response_id="resp-interim"),
        ]
    )
    chunks = [chunk async for chunk in iterator]

    final_output = chunks[-1].response.output
    assert [_item_type(item) for item in final_output] == ["reasoning", "mcp_call", "message"]
    executed_call = final_output[1]
    assert executed_call["status"] == "completed"
    assert executed_call["name"] == "read_wiki_contents"
    assert executed_call["arguments"] == "{}"

    done_mcp_items = [
        c.item for c in chunks if c.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE and _item_type(c.item) == "mcp_call"
    ]
    assert [item.status for item in done_mcp_items] == ["completed"]


@pytest.mark.asyncio
async def test_executed_mcp_call_arguments_reach_a_snapshot_reader_once(monkeypatch):
    _mock_mcp_environment(monkeypatch)
    follow_up = _FakeAsyncStream(_lifecycle_round("resp-final", _text_message("Alpha.")))
    monkeypatch.setattr(responses_main_module, "aresponses", AsyncMock(side_effect=[follow_up]))
    arguments = '{"repoName": "berriai/litellm"}'
    iterator = _make_iterator(
        [
            _created_chunk("resp-interim"),
            _completed_chunk([_function_call("call_1", "read_wiki_contents", arguments)], response_id="resp-interim"),
        ]
    )

    chunks = [chunk async for chunk in iterator]

    opened = [
        c.item.arguments
        for c in chunks
        if c.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED and _item_type(c.item) == "mcp_call"
    ]
    deltas = [c.delta for c in chunks if c.type == ResponsesAPIStreamEvents.MCP_CALL_ARGUMENTS_DELTA]
    assert len(opened) == 1
    assert opened[0] + "".join(deltas) == arguments


@pytest.mark.asyncio
async def test_stream_without_auto_execute_is_forwarded_unchanged(monkeypatch):
    """With approval required there is one round, and it passes through untouched."""
    _mock_mcp_environment(monkeypatch)
    aresponses_mock = AsyncMock()
    monkeypatch.setattr(responses_main_module, "aresponses", aresponses_mock)

    upstream = _lifecycle_round("resp-1", _function_call("call_1", "read_wiki_contents"))
    iterator = MCPEnhancedStreamingIterator(
        base_iterator=_FakeAsyncStream(list(upstream)),
        mcp_events=[],
        tool_server_map={"read_wiki_contents": "deepwiki"},
        mcp_tools_with_litellm_proxy=[{"require_approval": "always"}],
        user_api_key_auth=None,
        original_request_params={"model": "gpt-4", "input": "hi", "tools": [{"type": "mcp"}]},
    )

    chunks = [chunk async for chunk in iterator]

    assert chunks == upstream
    assert [c.output_index for c in chunks if hasattr(c, "output_index")] == [0, 0]
    assert [c.sequence_number for c in chunks if hasattr(c, "sequence_number")] == [0, 1, 2]
    aresponses_mock.assert_not_called()


_UNCOUNTED_PROMPT: Final = "Reply with periwinkle"
_UNCOUNTED_REPLY: Final = "periwinkle"


def _only_round_without_an_output_count() -> ResponsesAPIStreamingIterator:
    response: Final = {"id": "resp_uncounted", "object": "response", "created_at": 1, "model": "gpt-4o-mini", "output": []}
    usage: Final = {"input_tokens": 12, "output_tokens": None, "total_tokens": None}
    events: Final = (
        {"type": "response.created", "sequence_number": 0, "response": {**response, "status": "in_progress"}},
        {"type": "response.output_text.delta", "sequence_number": 1, "item_id": "msg_1", "output_index": 0,
         "content_index": 0, "delta": _UNCOUNTED_REPLY},
        {"type": "response.completed", "sequence_number": 2,
         "response": {**response, "status": "completed", "usage": usage}},
    )
    return ResponsesAPIStreamingIterator(
        response=httpx.Response(200, content=b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events)),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=Logging(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": _UNCOUNTED_PROMPT}],
            stream=True,
            call_type="aresponses",
            start_time=datetime.datetime(2026, 1, 1),
            litellm_call_id="mcp-uncounted-output",
            function_id="mcp-uncounted-output",
        ),
        request_data={"model": "gpt-4o-mini", "input": _UNCOUNTED_PROMPT},
        custom_llm_provider="openai",
    )


async def _served_through_messages(stream: MCPEnhancedStreamingIterator) -> tuple[tuple[object, object], ...]:
    bridge: Final = AnthropicResponsesStreamWrapper(responses_stream=stream, model="gpt-4o-mini")
    usages: Final = [as_str_mapping(chunk.get("usage")) or {} async for chunk in bridge if chunk.get("type") == "message_delta"]
    return tuple((usage.get("input_tokens"), usage.get("output_tokens")) for usage in usages)


async def _served_through_chat(stream: MCPEnhancedStreamingIterator) -> tuple[tuple[object, object], ...]:
    bridge: Final = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=stream, sync_stream=False)
    usages: Final = [chunk.usage async for chunk in bridge if getattr(chunk, "usage", None) is not None]
    return tuple((usage.prompt_tokens, usage.completion_tokens) for usage in usages)


@pytest.mark.asyncio
@pytest.mark.parametrize("served_through", (_served_through_messages, _served_through_chat), ids=("messages", "chat"))
async def test_auto_execute_stream_whose_only_round_omits_output_count_reaches_a_bridged_client_filled(
    served_through: Callable[[MCPEnhancedStreamingIterator], Awaitable[tuple[tuple[object, object], ...]]],
) -> None:
    estimated_output: Final = litellm.token_counter(
        model="gpt-4o-mini", text=_UNCOUNTED_REPLY, count_response_tokens=True
    )
    stream: Final = MCPEnhancedStreamingIterator(
        base_iterator=_only_round_without_an_output_count(),
        mcp_events=[],
        tool_server_map={},
        mcp_tools_with_litellm_proxy=[{"require_approval": "never"}],
        user_api_key_auth=None,
        original_request_params={"model": "gpt-4o-mini", "input": _UNCOUNTED_PROMPT, "tools": [{"type": "mcp"}]},
    )

    assert estimated_output > 0
    assert await served_through(stream) == ((12, estimated_output),)

