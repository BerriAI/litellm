import itertools
import json
import time
from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.proxy.guardrails.guardrail_hooks.headroom.headroom import HEADROOM_RETRIEVE_TOOL_NAME, HeadroomGuardrail
from litellm.types.proxy.guardrails.guardrail_hooks.headroom import (
    HEADROOM_REQUEST_CONTEXT_KEY,
    HeadroomGatewayTurn,
    HeadroomRequestContext,
)
from tests.test_litellm_rust.support.recording_server import ResponseSpec, recording_service

RETRIEVE_TOOL: Final = {"name": HEADROOM_RETRIEVE_TOOL_NAME, "input_schema": {"type": "object"}}
RETRIEVE_CALL: Final = {
    "type": "tool_use",
    "id": "toolu_1",
    "name": HEADROOM_RETRIEVE_TOOL_NAME,
    "input": {"hash": "b573993006976af767214fac"},
}


def _block_events(index: int, block: Mapping[str, object]) -> tuple[tuple[str, dict[str, object]], ...]:
    start, delta = (
        ({"type": "text", "text": ""}, {"type": "text_delta", "text": block["text"]})
        if block["type"] == "text"
        else ({**block, "input": {}}, {"type": "input_json_delta", "partial_json": json.dumps(block["input"])})
    )
    return (
        ("content_block_start", {"type": "content_block_start", "index": index, "content_block": start}),
        ("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta}),
        ("content_block_stop", {"type": "content_block_stop", "index": index}),
    )


def _anthropic_stream(message_id: str, stop_reason: str, *content: Mapping[str, object]) -> ResponseSpec:
    message: Final = {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [],
        "stop_reason": None,
        "usage": {"input_tokens": 100, "output_tokens": 1},
    }
    return ResponseSpec(
        body=None,
        events=(
            ("message_start", {"type": "message_start", "message": message}),
            *itertools.chain.from_iterable(_block_events(index, block) for index, block in enumerate(content)),
            (
                "message_delta",
                {"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 20}},
            ),
            ("message_stop", {"type": "message_stop"}),
        ),
    )


@pytest.mark.asyncio
async def test_redriven_streaming_messages_turn_keeps_streaming_and_continues_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redrive_rows: Final = [
        {"role": "user", "content": "which row holds the needle?"},
        {"role": "assistant", "content": [{"type": "text", "text": "Checking. "}, RETRIEVE_CALL]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": "the original 40-row table; row 37 reads NEEDLE-4417",
                }
            ],
        },
    ]
    with recording_service() as anthropic, recording_service() as headroom:
        anthropic.expected_requests = 2
        anthropic.enqueue(_anthropic_stream("msg_1", "tool_use", {"type": "text", "text": "Checking. "}, RETRIEVE_CALL))
        anthropic.enqueue(_anthropic_stream("msg_2", "end_turn", {"type": "text", "text": "Row 37: NEEDLE-4417"}))
        headroom.expected_requests = 2
        headroom.enqueue(
            ResponseSpec(
                body={
                    "action": "redrive",
                    "turn_id": "turn-1",
                    "round": 1,
                    "request": {"messages": redrive_rows, "tools": [RETRIEVE_TOOL]},
                }
            )
        )
        headroom.enqueue(ResponseSpec(body={"action": "done", "turn_id": "turn-1", "response": None}))
        monkeypatch.setenv("ANTHROPIC_API_KEY", "<API_KEY>")
        monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
        monkeypatch.setenv("ANTHROPIC_API_BASE", anthropic.base_url)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        guardrail: Final = HeadroomGuardrail(
            api_base=headroom.base_url,
            api_key="<API_KEY>",
            guardrail_name="headroom",
            default_on=True,
            gateway_turn=True,
            gateway_turn_redrive=True,
            compression_mode="ccr",
        )
        monkeypatch.setattr(litellm, "callbacks", [guardrail])

        stream: Final = await litellm.anthropic_interface.messages.acreate(
            model="anthropic/claude-haiku-5-5",
            messages=redrive_rows[:1],
            tools=[RETRIEVE_TOOL],
            max_tokens=256,
            stream=True,
            **{
                HEADROOM_REQUEST_CONTEXT_KEY: (
                    HeadroomRequestContext(
                        frozenset(),
                        "turn-affinity",
                        time.monotonic() + 600,
                        owner=guardrail.request_context_owner,
                        api_base=headroom.base_url,
                        api_key=None,
                        gateway_turn=HeadroomGatewayTurn("turn-1", 0, (RETRIEVE_TOOL,), is_messages_request=True),
                    ),
                )
            },
        )
        lines: Final = b"".join([chunk async for chunk in stream]).decode().split("\n")

    events: Final = tuple(json.loads(line.removeprefix("data: ")) for line in lines if line.startswith("data: "))
    types: Final = [event["type"] for event in events]
    assert types.count("message_start") == 1 and types[-1] == "message_stop"
    text: Final = "".join(event["delta"].get("text", "") for event in events if event["type"] == "content_block_delta")
    assert text == "Checking. Row 37: NEEDLE-4417"
    assert not any(event.get("content_block", {}).get("type") == "tool_use" for event in events)
    assert json.loads(anthropic.requests[1].raw_body)["messages"] == redrive_rows
    assert [
        (request.path, request.headers["x-headroom-affinity"], json.loads(request.raw_body)["round"])
        for request in headroom.requests
    ] == [("/v1/compress/response", "turn-affinity", 0), ("/v1/compress/response", "turn-affinity", 1)]


@pytest.mark.asyncio
async def test_a_fourth_fetch_in_one_streamed_messages_turn_ends_with_the_models_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redrive_rows: Final = [
        {"role": "user", "content": "which row holds the needle?"},
        {"role": "assistant", "content": [RETRIEVE_CALL]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "row 37"}]},
    ]
    with recording_service() as anthropic, recording_service() as headroom:
        anthropic.expected_requests = 5
        for message_id in ("msg_1", "msg_2", "msg_3", "msg_4"):
            anthropic.enqueue(_anthropic_stream(message_id, "tool_use", RETRIEVE_CALL))
        anthropic.enqueue(_anthropic_stream("msg_5", "end_turn", {"type": "text", "text": "Row 37: NEEDLE-4417"}))
        headroom.expected_requests = 3
        for round_number in (1, 2, 3):
            headroom.enqueue(
                ResponseSpec(
                    body={
                        "action": "redrive",
                        "turn_id": "turn-1",
                        "round": round_number,
                        "request": {"messages": redrive_rows, "tools": [RETRIEVE_TOOL]},
                    }
                )
            )
        monkeypatch.setenv("ANTHROPIC_API_KEY", "<API_KEY>")
        monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
        monkeypatch.setenv("ANTHROPIC_API_BASE", anthropic.base_url)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        guardrail: Final = HeadroomGuardrail(
            api_base=headroom.base_url,
            api_key="<API_KEY>",
            guardrail_name="headroom",
            default_on=True,
            gateway_turn=True,
            gateway_turn_redrive=True,
            compression_mode="ccr",
        )
        monkeypatch.setattr(litellm, "callbacks", [guardrail])

        stream: Final = await litellm.anthropic_interface.messages.acreate(
            model="anthropic/claude-haiku-5-5",
            messages=redrive_rows[:1],
            tools=[RETRIEVE_TOOL],
            max_tokens=256,
            stream=True,
            **{
                HEADROOM_REQUEST_CONTEXT_KEY: (
                    HeadroomRequestContext(
                        frozenset(),
                        "turn-affinity",
                        time.monotonic() + 600,
                        owner=guardrail.request_context_owner,
                        api_base=headroom.base_url,
                        api_key=None,
                        gateway_turn=HeadroomGatewayTurn("turn-1", 0, (RETRIEVE_TOOL,), is_messages_request=True),
                    ),
                )
            },
        )
        lines: Final = b"".join([chunk async for chunk in stream]).decode().split("\n")

    events: Final = tuple(json.loads(line.removeprefix("data: ")) for line in lines if line.startswith("data: "))
    assert not any(event["type"] == "error" for event in events)
    text: Final = "".join(event["delta"].get("text", "") for event in events if event["type"] == "content_block_delta")
    assert text == "Row 37: NEEDLE-4417"
    assert not any(event.get("content_block", {}).get("type") == "tool_use" for event in events)
    assert json.loads(anthropic.requests[-1].raw_body)["tool_choice"] == {"type": "none"}


THINKING: Final = {"type": "thinking", "thinking": "Fetch the cut rows.", "signature": "sig-round-0"}
READ_LOG_TOOL: Final = {"name": "read_log", "input_schema": {"type": "object", "properties": {}}}


def _message(*content: Mapping[str, object], stop_reason: str = "end_turn") -> ResponseSpec:
    return ResponseSpec(
        body={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-6",
            "content": list(content),
            "stop_reason": stop_reason,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        }
    )


def _redrive_answer(tools: list[Mapping[str, object]]) -> ResponseSpec:
    rows: Final = [
        {"role": "user", "content": "which row holds the needle?"},
        {"role": "assistant", "content": [THINKING, RETRIEVE_CALL]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "row 37"}]},
    ]
    return ResponseSpec(
        body={"action": "redrive", "turn_id": "turn-1", "round": 1, "request": {"messages": rows, "tools": tools}}
    )


async def _whole_messages_turn(
    monkeypatch: pytest.MonkeyPatch,
    model_answers: tuple[ResponseSpec, ...],
    headroom_answers: tuple[ResponseSpec, ...],
    **request: object,
) -> tuple[Mapping[str, object], list[Mapping[str, object]]]:
    """A non-streamed /v1/messages turn on a native Claude target; the answer and each body the target got."""
    with recording_service() as anthropic, recording_service() as headroom:
        anthropic.expected_requests = len(model_answers)
        for answer in model_answers:
            anthropic.enqueue(answer)
        headroom.expected_requests = None
        for answer in headroom_answers:
            headroom.enqueue(answer)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "<API_KEY>")
        monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
        monkeypatch.setenv("ANTHROPIC_API_BASE", anthropic.base_url)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()
        guardrail: Final = HeadroomGuardrail(
            api_base=headroom.base_url,
            api_key="<API_KEY>",
            guardrail_name="headroom",
            default_on=True,
            gateway_turn=True,
            gateway_turn_redrive=True,
            compression_mode="ccr",
        )
        monkeypatch.setattr(litellm, "callbacks", [guardrail])
        tools: Final = request.pop("tools", [RETRIEVE_TOOL])
        response: Final = await litellm.anthropic_interface.messages.acreate(
            model="anthropic/claude-sonnet-5-6",
            messages=[{"role": "user", "content": "which row holds the needle?"}],
            tools=tools,
            max_tokens=2048,
            **request,
            **{
                HEADROOM_REQUEST_CONTEXT_KEY: (
                    HeadroomRequestContext(
                        frozenset(),
                        "turn-affinity",
                        time.monotonic() + 600,
                        owner=guardrail.request_context_owner,
                        api_base=headroom.base_url,
                        api_key=None,
                        gateway_turn=HeadroomGatewayTurn("turn-1", 0, tuple(tools), is_messages_request=True),
                    ),
                )
            },
        )
    return response, [json.loads(sent.raw_body) for sent in anthropic.requests]


@pytest.mark.asyncio
async def test_a_redriven_claude_answer_reaches_the_client_without_thinking_signed_for_the_hidden_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude rejects the client's next request when it replays thinking signed over a round it never saw."""
    response, _ = await _whole_messages_turn(
        monkeypatch,
        (
            _message(THINKING, RETRIEVE_CALL, stop_reason="tool_use"),
            _message({**THINKING, "signature": "sig-round-1"}, {"type": "text", "text": "Row 37: NEEDLE-4417"}),
        ),
        (
            _redrive_answer([RETRIEVE_TOOL]),
            ResponseSpec(body={"action": "done", "turn_id": "turn-1", "response": None}),
        ),
        thinking={"type": "enabled", "budget_tokens": 1024},
    )

    assert response["content"] == [{"type": "text", "text": "Row 37: NEEDLE-4417"}]


@pytest.mark.asyncio
async def test_a_fetch_at_the_loop_cap_keeps_the_signed_thinking_the_follow_up_needs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claude rejects a tool_result turn whose assistant tool_use lost the thinking block that came with it."""
    response, sent = await _whole_messages_turn(
        monkeypatch,
        (
            _message(THINKING, RETRIEVE_CALL, stop_reason="tool_use"),
            _message(THINKING, {**RETRIEVE_CALL, "id": "toolu_2"}, stop_reason="tool_use"),
            _message({"type": "text", "text": "Row 37: NEEDLE-4417"}),
        ),
        (_redrive_answer([RETRIEVE_TOOL]),),
        thinking={"type": "enabled", "budget_tokens": 1024},
        max_agentic_loops=1,
    )

    assert response["content"][-1]["text"] == "Row 37: NEEDLE-4417"
    assert sent[-1]["messages"][-2]["content"][0] == THINKING
    assert sent[-1]["tool_choice"] == {"type": "none"}


@pytest.mark.asyncio
async def test_a_redrive_that_drops_the_forced_tool_stops_forcing_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _, sent = await _whole_messages_turn(
        monkeypatch,
        (_message(RETRIEVE_CALL, stop_reason="tool_use"), _message({"type": "text", "text": "Row 37: NEEDLE-4417"})),
        (
            _redrive_answer([RETRIEVE_TOOL]),
            ResponseSpec(body={"action": "done", "turn_id": "turn-1", "response": None}),
        ),
        tools=[READ_LOG_TOOL, RETRIEVE_TOOL],
        tool_choice={"type": "tool", "name": "read_log"},
    )

    assert [tool["name"] for tool in sent[1]["tools"]] == [HEADROOM_RETRIEVE_TOOL_NAME]
    assert sent[1]["tool_choice"] == {"type": "auto"}
