import json
import uuid
from collections.abc import Mapping
from hashlib import sha256
from itertools import count
from typing import Final, Literal

import pytest
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows
from integration._support.mcp import register_mcp, scripted_peer, slow_tool, tool_calls
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

TOOL_SECONDS: Final = 2.0
ANSWER: Final = "The tool is done."
MCP_TOOL: Final[Mapping[str, JsonValue]] = {
    "type": "mcp",
    "server_url": "litellm_proxy",
    "server_label": "litellm",
    "require_approval": "never",
}


def _seconds(row: Mapping[str, JsonValue], column: str) -> float:
    value: Final = row[column]
    assert isinstance(value, float), row
    return value


def _sse(frames: tuple[Mapping[str, JsonValue], ...], done: bytes = b"") -> Reply:
    return Reply(
        content_type="text/event-stream",
        chunks=(*(f"data: {json.dumps(frame)}\n\n".encode() for frame in frames), *((done,) if done else ())),
    )


def _chat_round(tool: str, answered: bool) -> Reply:
    chunk: Final = {
        "id": "chatcmpl-first-token",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-4o-mini",
    }
    delta: Final[dict[str, JsonValue]] = (
        {"role": "assistant", "content": ANSWER}
        if answered
        else {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"index": 0, "id": "call_1", "type": "function", "function": {"name": tool, "arguments": "{}"}}
            ],
        }
    )
    usage: Final = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    return _sse(
        (
            {**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {
                **chunk,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop" if answered else "tool_calls"}],
                "usage": usage,
            },
        ),
        b"data: [DONE]\n\n",
    )


def _responses_round(tool: str, answered: bool) -> Reply:
    item: Final[dict[str, JsonValue]] = (
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": ANSWER, "annotations": []}],
        }
        if answered
        else {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": tool,
            "arguments": "{}",
            "status": "completed",
        }
    )
    response: Final[dict[str, JsonValue]] = {
        "id": "resp_first_token",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [item],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }
    events: Final[tuple[dict[str, JsonValue], ...]] = (
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "output_index": 0, "item": item},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": response},
    )
    return _sse(tuple({**event, "sequence_number": number} for number, event in enumerate(events)))


@pytest.mark.parametrize(
    ("route", "model", "call_type"),
    [
        ("/v1/chat/completions", "openai/gpt-4o-mini", "acompletion"),
        ("/v1/responses", "openai/responses/gpt-4o-mini", "aresponses"),
    ],
)
def test_a_streamed_mcp_tool_call_logs_the_first_token_the_caller_got_before_the_tool_ran(
    gateway: Gateway, route: Literal["/v1/chat/completions", "/v1/responses"], model: str, call_type: str
) -> None:
    alias: Final = "ttft" + uuid.uuid4().hex[:8]
    served: Final = count(1)

    def respond(request: Request) -> Reply:
        if request.method == "GET" and request.target.endswith("/models"):
            return Reply(body=b'{"object":"list","data":[]}')
        answered: Final = next(served) > 1
        tool: Final = f"{alias}-wait"
        return _chat_round(tool, answered) if route == "/v1/chat/completions" else _responses_round(tool, answered)

    with (
        scripted_peer(slow_tool("wait", TOOL_SECONDS)) as peer,
        wire_server(respond) as wire,
        gateway.scenario() as scenario,
    ):
        server_id: Final = register_mcp(scenario, peer, alias)
        deployment: Final = scenario.model(model=model, api_base=wire.url + "/v1")
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        peer.drain()
        content: Final[dict[str, JsonValue]] = (
            {"messages": [{"role": "user", "content": "wait for the tool"}]}
            if route == "/v1/chat/completions"
            else {"input": "wait for the tool"}
        )
        response: Final = gateway.client.post(
            route,
            headers={"Authorization": f"Bearer {key}"},
            json={"model": deployment, **content, "stream": True, "tools": [dict(MCP_TOOL)]},
            timeout=90,
        )
        assert response.status_code == 200, response.text
        assert ANSWER in response.text, response.text
        rounds: Final = tuple(request.target for request in wire.drain() if not request.target.endswith("/models"))
        assert len(rounds) == 2, rounds
        assert len(tool_calls(peer.drain())) == 1

    rows: Final = eventually(
        lambda: read_rows(
            'SELECT call_type, EXTRACT(EPOCH FROM "startTime")::float8 AS started, '
            'EXTRACT(EPOCH FROM "completionStartTime")::float8 AS first_token '
            'FROM "LiteLLM_SpendLogs" WHERE api_key=%s AND call_type IN (%s, %s)',
            (sha256(key.encode()).hexdigest(), call_type, "call_mcp_tool"),
        ),
        lambda found: {row["call_type"] for row in found} == {call_type, "call_mcp_tool"},
        seconds=70,
    )
    tool_started: Final = min(_seconds(row, "started") for row in rows if row["call_type"] == "call_mcp_tool")
    assert all(
        _seconds(row, "started") <= _seconds(row, "first_token") < tool_started
        for row in rows
        if row["call_type"] == call_type
    ), rows
