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
