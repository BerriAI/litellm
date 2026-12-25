import json
import uuid
from collections.abc import Sequence
from typing import Final, Literal

import pytest
from integration._support.anthropic_thinking import (
    JSON_OBJECT,
    MODEL,
    identity,
    marker_of,
    message_body,
    message_events,
    prompt,
    stream_reply,
    streams,
    text_events,
    thinking_events,
)
from integration._support.client import Gateway, Scenario
from integration._support.vertex import service_account_json
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

Route = Literal["anthropic", "vertex_ai"]
Entry = Literal["chat", "responses", "responses-stream"]

_VERTEX_PROJECT: Final = "scripted-project"
_VERTEX_LOCATION: Final = "us-east5"
_EVENT: Final = TypeAdapter(dict[str, JsonValue])
_CALL_ID: Final = "toolu_scripted_inventory_call"
_WRITTEN: Final[tuple[dict[str, JsonValue], ...]] = (
    {"type": "thinking", "thinking": "Which warehouse first?", "signature": "signature-over-nothing"},
    {"type": "text", "text": "I will check Linz first. "},
    {"type": "thinking", "thinking": "Linz or Graz? Linz.", "signature": "signature-over-the-plan"},
    {"type": "text", "text": "Checking Linz now."},
    {"type": "tool_use", "id": _CALL_ID, "name": "get_inventory", "input": {"warehouse": "Linz"}},
)
_PARAMETERS: Final[dict[str, JsonValue]] = {
    "type": "object",
    "properties": {"warehouse": {"type": "string"}},
    "required": ["warehouse"],
}


def _tool_use_events(index: int) -> tuple[dict[str, JsonValue], ...]:
    return (
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "tool_use", "id": _CALL_ID, "name": "get_inventory", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps({"warehouse": "Linz"})},
        },
        {"type": "content_block_stop", "index": index},
    )


def _block_events(index: int, block: dict[str, JsonValue]) -> Sequence[dict[str, JsonValue]]:
    match block:
        case {"type": "thinking", "thinking": thinking, "signature": signature}:
            return thinking_events(index, [thinking], [signature])
        case {"type": "text", "text": str(text)}:
            return text_events(index, text)
        case _:
            return _tool_use_events(index)


def _peer(request: Request) -> Reply:
    marker: Final = marker_of(request)
    if len(JSON_OBJECT.validate_json(request.body).get("messages") or []) > 1:
        return Reply(body=message_body(marker))
    if streams(request):
        blocks: Final = tuple(_block_events(index, block) for index, block in enumerate(_WRITTEN))
        return stream_reply(request, message_events(marker, blocks))
    turn: Final[dict[str, JsonValue]] = {
        "id": identity(marker),
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": list(_WRITTEN),
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 9},
    }
    return Reply(body=json.dumps(turn).encode())


def _deployment(scenario: Scenario, route: Route, wire_url: str, upstream_url: str) -> str:
    match route:
        case "anthropic":
            return scenario.model(model=f"anthropic/{MODEL}", api_base=wire_url, api_key="scripted-key")
        case "vertex_ai":
            return scenario.model(
                model=f"vertex_ai/{MODEL}",
                api_base=(
                    f"{wire_url}/v1/projects/{_VERTEX_PROJECT}/locations/{_VERTEX_LOCATION}"
                    f"/publishers/anthropic/models/{MODEL}"
                ),
                api_key=None,
                vertex_project=_VERTEX_PROJECT,
                vertex_location=_VERTEX_LOCATION,
                vertex_credentials=service_account_json(_VERTEX_PROJECT, upstream_url.rstrip("/")),
            )


def _completed_response(sse: str) -> dict[str, JsonValue]:
    events: Final = (_EVENT.validate_json(line[6:]) for line in sse.splitlines() if line.startswith("data: {"))
    completed: Final = next(event["response"] for event in events if event["type"] == "response.completed")
    assert isinstance(completed, dict), sse
    return completed


def _chat_follow_up(gateway: Gateway, common: dict[str, JsonValue], user: dict[str, JsonValue]) -> dict[str, JsonValue]:
    tool: Final[dict[str, JsonValue]] = {
        "type": "function",
        "function": {"name": "get_inventory", "parameters": _PARAMETERS},
    }
    first: Final = gateway.request("POST", "/v1/chat/completions", {**common, "messages": [user], "tools": [tool]})
    assert first.status_code == 200, first.text
    assistant: Final = first.json()["choices"][0]["message"]
    result: Final[dict[str, JsonValue]] = {"role": "tool", "tool_call_id": _CALL_ID, "content": "Linz: 42 units"}
    return {**common, "messages": [user, assistant, result], "tools": [tool]}


def _responses_follow_up(
    gateway: Gateway, common: dict[str, JsonValue], user: dict[str, JsonValue], stream: bool
) -> dict[str, JsonValue]:
    tool: Final[dict[str, JsonValue]] = {"type": "function", "name": "get_inventory", "parameters": _PARAMETERS}
    first: Final = gateway.request(
        "POST", "/v1/responses", {**common, "input": [user], "tools": [tool], "stream": stream}
    )
    assert first.status_code == 200, first.text
    output: Final = _completed_response(first.text)["output"] if stream else first.json()["output"]
    assert [item["type"] for item in output] == ["reasoning", "message", "reasoning", "message", "function_call"], (
        output
    )
    assert [json.loads(item["encrypted_content"]) for item in output if item["type"] == "reasoning"] == [
        [_WRITTEN[0]],
        [{**_WRITTEN[2], "text_offset": 0}],
    ], output
    result: Final[dict[str, JsonValue]] = {"type": "function_call_output", "call_id": _CALL_ID, "output": "42 units"}
    return {**common, "input": [user, *output, result], "tools": [tool]}


@pytest.mark.parametrize("route", ["anthropic", "vertex_ai"])
@pytest.mark.parametrize("entry", ["chat", "responses", "responses-stream"])
def test_tool_result_follow_up_sends_thinking_and_text_back_in_the_order_claude_wrote_them(
    gateway: Gateway, route: Route, entry: Entry
) -> None:
    user: Final[dict[str, JsonValue]] = {"role": "user", "content": prompt(uuid.uuid4().hex)}
    with wire_server(_peer) as wire, gateway.scenario() as scenario:
        common: Final[dict[str, JsonValue]] = {
            "model": _deployment(scenario, route, wire.url, gateway.upstream_url),
            "reasoning_effort": "high",
            "num_retries": 0,
            "cache": {"no-cache": True},
        }
        if entry == "chat":
            follow_up = gateway.request("POST", "/v1/chat/completions", _chat_follow_up(gateway, common, user))
        else:
            follow_up = gateway.request(
                "POST", "/v1/responses", _responses_follow_up(gateway, common, user, entry == "responses-stream")
            )
        sent: Final = wire.drain()
    assert follow_up.status_code == 200, follow_up.text
    assert len(sent) == 2, [request.body for request in sent]
    replayed: Final = JSON_OBJECT.validate_json(sent[1].body)["messages"]
    assert isinstance(replayed, list) and isinstance(replayed[1], dict), sent[1].body
    assert replayed[1]["content"] == list(_WRITTEN), sent[1].body
