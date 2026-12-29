import base64
import json
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.device_login import device_login_peers, write_copilot_access
from integration._support.process import owned_proxy
from integration._support.upstream import _aws_event_frame
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.shares_worker_state

BEDROCK_MODEL: Final = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
BEDROCK_STREAM_TARGET: Final = f"/model/{BEDROCK_MODEL}/invoke-with-response-stream"
COPILOT_MODEL: Final = "claude-haiku-4.5"
COPILOT_MESSAGES_TARGET: Final = "/v1/messages"
SEARCH_TARGET: Final = "/tavily/search"
WEB_SEARCH_TOOL: Final[dict[str, JsonValue]] = {"type": "web_search_20250305", "name": "web_search"}
CLIENT_TOOL: Final[dict[str, JsonValue]] = {
    "name": "get_weather",
    "description": "Get weather for a city",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}


def _request_tools(provider: str) -> list[dict[str, JsonValue]]:
    if provider == "github_copilot":
        return [WEB_SEARCH_TOOL, CLIENT_TOOL]
    return [WEB_SEARCH_TOOL]


_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def _json_body(request: Request) -> dict[str, JsonValue]:
    return _JSON_OBJECT.validate_json(request.body)


def _sse_event(event: str, payload: Mapping[str, JsonValue]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()


def _bedrock_event(payload: Mapping[str, JsonValue]) -> bytes:
    encoded: Final = base64.b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()
    return _aws_event_frame("chunk", {"bytes": encoded}, "", "")


def _encode_frames(provider: str, frames: Sequence[tuple[str, Mapping[str, JsonValue]]]) -> bytes:
    if provider == "bedrock":
        return b"".join(_bedrock_event(payload) for _, payload in frames)
    return b"".join(_sse_event(event, payload) for event, payload in frames)


def _message_start_frame(message_id: str, model: str) -> tuple[str, Mapping[str, JsonValue]]:
    return (
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 0},
            },
        },
    )


def _text_start_and_delta(index: int, text: str) -> tuple[tuple[str, Mapping[str, JsonValue]], ...]:
    return (
        (
            "content_block_start",
            {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}},
        ),
    )


def _text_delta_and_end(
    index: int, text: str, stop_reason: str = "end_turn"
) -> tuple[tuple[str, Mapping[str, JsonValue]], ...]:
    return (
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}},
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": index}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 8},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )


def _tool_use_tail(
    *,
    text_block_index: int | None,
    tool_block_index: int,
    tool_use_id: str,
    query: str,
) -> tuple[tuple[str, Mapping[str, JsonValue]], ...]:
    frames: list[tuple[str, Mapping[str, JsonValue]]] = []
    if text_block_index is not None:
        frames.append(("content_block_stop", {"type": "content_block_stop", "index": text_block_index}))
    frames.extend(
        (
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": tool_block_index,
                    "content_block": {
                        "type": "tool_use",
                        "id": tool_use_id,
                        "name": "litellm_web_search",
                        "input": {},
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": tool_block_index,
                    "delta": {"type": "input_json_delta", "partial_json": json.dumps({"query": query})},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": tool_block_index}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                    "usage": {"output_tokens": 10},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        )
    )
    return tuple(frames)


def _parse_sse_events(lines: Iterator[str]) -> Iterator[tuple[str, dict[str, JsonValue]]]:
    event_name = ""
    data_lines: list[str] = []
    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line:
            if data_lines:
                payload = _JSON_OBJECT.validate_json("\n".join(data_lines))
                yield event_name or str(payload.get("type", "")), payload
                event_name = ""
                data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line.partition(":")[2].strip()
        elif line.startswith("data:"):
            data_lines.append(line.partition(":")[2].strip())


def _proxy_config(directory: Path, wire_url: str) -> Path:
    config: Final = directory / "websearch_live_stream_config.yaml"
    config.write_text(
        json.dumps(
            {
                "model_list": [
                    {
                        "model_name": "bedrock-claude",
                        "litellm_params": {
                            "model": f"bedrock/{BEDROCK_MODEL}",
                            "aws_access_key_id": "synthetic-access-key",
                            "aws_secret_access_key": "synthetic-secret-key",
                            "aws_region_name": "us-east-1",
                            "api_base": wire_url,
                        },
                    },
                    {
                        "model_name": "copilot-claude",
                        "litellm_params": {
                            "model": f"github_copilot/{COPILOT_MODEL}",
                            "api_base": f"{wire_url}/v1",
                        },
                    },
                ],
                "search_tools": [
                    {
                        "search_tool_name": "tavily-search",
                        "litellm_params": {
                            "search_provider": "tavily",
                            "api_key": "synthetic-tavily-key",
                            "api_base": f"{wire_url}/tavily",
                        },
                    }
                ],
                "litellm_settings": {
                    "callbacks": ["websearch_interception"],
                    "websearch_interception_params": {
                        "enabled_providers": ["bedrock", "github_copilot"],
                        "search_tool_name": "tavily-search",
                        "max_agentic_loops": 1,
                    },
                },
                "router_settings": {"num_retries": 0},
            }
        )
    )
    return config


@dataclass
class _Harness:
    gateway: Gateway
    wire: Wire
    drain_copilot: Callable[[], tuple[Request, ...]]
    responder: Callable[[Request], Reply] = field(
        default=lambda req: Reply(status=500, body=f"no responder set for {req.target}".encode())
    )

    def set_responder(self, responder: Callable[[Request], Reply]) -> None:
        self.wire.drain()
        self.drain_copilot()
        self.responder = responder

    def drain(self, provider: str) -> tuple[Request, ...]:
        if provider == "github_copilot":
            return (*self.drain_copilot(), *self.wire.drain())
        return self.wire.drain()


@pytest.fixture(scope="module")
def websearch_stream_harness(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Harness]:
    directory: Final = tmp_path_factory.mktemp("websearch-live-stream")
    write_copilot_access(directory, "synthetic-copilot-token")
    active: list[Callable[[Request], Reply]] = [
        lambda req: Reply(status=500, body=f"unconfigured target {req.target}".encode())
    ]

    def dispatch(request: Request) -> Reply:
        return active[0](request)

    with wire_server(dispatch) as wire, device_login_peers(directory, dispatch) as peers:
        config: Final = _proxy_config(directory, wire.url)
        with owned_proxy(
            session_gateway,
            directory,
            {
                **peers.environment(),
                "GITHUB_COPILOT_TOKEN_DIR": str(directory),
            },
            config=config,
            workers=1,
        ) as proxy:
            harness = _Harness(gateway=proxy, wire=wire, drain_copilot=peers.api.drain)

            def _bind(responder: Callable[[Request], Reply]) -> None:
                wire.drain()
                peers.api.drain()
                active[0] = responder

            harness.set_responder = _bind  # type: ignore[method-assign]
            yield harness


@pytest.mark.parametrize(
    ("provider", "model_alias", "expected_target"),
    [
        pytest.param("bedrock", "bedrock-claude", BEDROCK_STREAM_TARGET, id="bedrock"),
        pytest.param("github_copilot", "copilot-claude", COPILOT_MESSAGES_TARGET, id="github_copilot"),
    ],
)
def test_websearch_interception_streams_no_search_turn_live(
    websearch_stream_harness: _Harness,
    provider: str,
    model_alias: str,
    expected_target: str,
) -> None:
    gate: Final = threading.Event()
    content_type: Final = "application/vnd.amazon.eventstream" if provider == "bedrock" else "text/event-stream"
    model_id: Final = BEDROCK_MODEL if provider == "bedrock" else COPILOT_MODEL

    def respond(request: Request) -> Reply:
        if request.target == expected_target:
            chunk_1 = _encode_frames(
                provider,
                (_message_start_frame("msg_no_search", model_id), *_text_start_and_delta(0, "Live first ")),
            )
            chunk_2 = _encode_frames(provider, _text_delta_and_end(0, "and second."))
            return Reply(content_type=content_type, chunks=(chunk_1, chunk_2), gate_after_first=gate)
        return Reply(status=400, body=json.dumps({"error": f"unexpected target {request.target}"}).encode())

    websearch_stream_harness.set_responder(respond)
    received_events: list[tuple[str, dict[str, JsonValue]]] = []
    first_delta_seen_before_gate = False
    try:
        with websearch_stream_harness.gateway.client.stream(
            "POST",
            "/v1/messages",
            headers={
                "Authorization": f"Bearer {websearch_stream_harness.gateway.key}",
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": model_alias,
                "max_tokens": 128,
                "stream": True,
                "tools": _request_tools(provider),
                "messages": [{"role": "user", "content": "Say hello without searching."}],
            },
            timeout=30.0,
        ) as response:
            assert response.status_code == 200, response.read().decode()
            for event_name, payload in _parse_sse_events(response.iter_lines()):
                received_events.append((event_name, payload))
                if (
                    not first_delta_seen_before_gate
                    and event_name == "content_block_delta"
                    and isinstance(payload.get("delta"), dict)
                    and payload["delta"].get("text") == "Live first "
                ):
                    first_delta_seen_before_gate = True
                    gate.set()
    finally:
        gate.set()

    assert first_delta_seen_before_gate, f"first text_delta did not stream live before gate release: {received_events}"
    text_parts = [
        str(payload["delta"]["text"])
        for name, payload in received_events
        if name == "content_block_delta"
        and isinstance(payload.get("delta"), dict)
        and payload["delta"].get("type") == "text_delta"
    ]
    assert "".join(text_parts) == "Live first and second."
    assert any(name == "message_stop" for name, _ in received_events)

    requests = websearch_stream_harness.drain(provider)
    assert len(requests) == 1
    assert requests[0].target == expected_target
    if provider == "github_copilot":
        assert _json_body(requests[0]).get("stream") is True


@pytest.mark.parametrize(
    ("provider", "model_alias", "expected_target"),
    [
        pytest.param("bedrock", "bedrock-claude", BEDROCK_STREAM_TARGET, id="bedrock"),
        pytest.param("github_copilot", "copilot-claude", COPILOT_MESSAGES_TARGET, id="github_copilot"),
    ],
)
def test_websearch_interception_streams_preamble_holds_tool_and_streams_followup_live(
    websearch_stream_harness: _Harness,
    provider: str,
    model_alias: str,
    expected_target: str,
) -> None:
    round1_gate: Final = threading.Event()
    round2_gate: Final = threading.Event()
    content_type: Final = "application/vnd.amazon.eventstream" if provider == "bedrock" else "text/event-stream"
    model_id: Final = BEDROCK_MODEL if provider == "bedrock" else COPILOT_MODEL
    llm_calls = 0

    def respond(request: Request) -> Reply:
        nonlocal llm_calls
        if request.target == SEARCH_TARGET:
            return Reply(
                body=json.dumps(
                    {
                        "results": [
                            {
                                "title": "LiteLLM Live Streaming",
                                "url": "https://docs.litellm.ai/docs/websearch",
                                "content": "Hold-back streaming is enabled.",
                            }
                        ]
                    }
                ).encode()
            )
        if request.target == expected_target:
            llm_calls += 1
            if llm_calls == 1:
                chunk_1 = _encode_frames(
                    provider,
                    (_message_start_frame("msg_round1", model_id), *_text_start_and_delta(0, "Checking web... ")),
                )
                chunk_2 = _encode_frames(
                    provider,
                    _tool_use_tail(
                        text_block_index=0,
                        tool_block_index=1,
                        tool_use_id="toolu_ws_1",
                        query="litellm hold-back streaming",
                    ),
                )
                return Reply(content_type=content_type, chunks=(chunk_1, chunk_2), gate_after_first=round1_gate)
            chunk_1 = _encode_frames(
                provider,
                (_message_start_frame("msg_round2", model_id), *_text_start_and_delta(0, "Found it: ")),
            )
            chunk_2 = _encode_frames(provider, _text_delta_and_end(0, "live streaming works."))
            return Reply(content_type=content_type, chunks=(chunk_1, chunk_2), gate_after_first=round2_gate)
        return Reply(status=400, body=json.dumps({"error": f"unexpected target {request.target}"}).encode())

    websearch_stream_harness.set_responder(respond)
    received_events: list[tuple[str, dict[str, JsonValue]]] = []
    preamble_streamed_live = False
    followup_streamed_live = False
    try:
        with websearch_stream_harness.gateway.client.stream(
            "POST",
            "/v1/messages",
            headers={
                "Authorization": f"Bearer {websearch_stream_harness.gateway.key}",
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": model_alias,
                "max_tokens": 256,
                "stream": True,
                "tools": _request_tools(provider),
                "messages": [{"role": "user", "content": "Search for litellm hold-back streaming"}],
            },
            timeout=30.0,
        ) as response:
            assert response.status_code == 200, response.read().decode()
            for event_name, payload in _parse_sse_events(response.iter_lines()):
                received_events.append((event_name, payload))
                delta = payload.get("delta") if event_name == "content_block_delta" else None
                if isinstance(delta, dict) and delta.get("type") == "text_delta":
                    if not preamble_streamed_live and delta.get("text") == "Checking web... ":
                        preamble_streamed_live = True
                        round1_gate.set()
                    elif not followup_streamed_live and delta.get("text") == "Found it: ":
                        followup_streamed_live = True
                        round2_gate.set()
    finally:
        round1_gate.set()
        round2_gate.set()

    assert preamble_streamed_live, f"preamble did not stream live before round1_gate: {received_events}"
    assert followup_streamed_live, f"follow-up did not stream live before round2_gate: {received_events}"

    starts = [payload for name, payload in received_events if name == "content_block_start"]
    indices = [start["index"] for start in starts]
    assert indices == list(range(len(indices))), f"non-monotonic content block indices: {indices}"

    block_types = [start["content_block"]["type"] for start in starts if isinstance(start.get("content_block"), dict)]
    assert "server_tool_use" in block_types, f"missing native server_tool_use: {block_types}"
    assert "web_search_tool_result" in block_types, f"missing native web_search_tool_result: {block_types}"
    assert not any(
        isinstance(start.get("content_block"), dict)
        and start["content_block"].get("type") == "tool_use"
        and start["content_block"].get("name") == "litellm_web_search"
        for start in starts
    ), f"internal litellm_web_search leaked to client: {starts}"

    assert sum(1 for name, _ in received_events if name == "message_start") == 1
    assert sum(1 for name, _ in received_events if name == "message_stop") == 1

    text_parts = [
        str(payload["delta"]["text"])
        for name, payload in received_events
        if name == "content_block_delta"
        and isinstance(payload.get("delta"), dict)
        and payload["delta"].get("type") == "text_delta"
    ]
    assert "".join(text_parts) == "Checking web... Found it: live streaming works."

    requests = websearch_stream_harness.drain(provider)
    assert sorted(r.target for r in requests) == sorted([expected_target, SEARCH_TARGET, expected_target])


@pytest.mark.parametrize(
    ("provider", "model_alias", "expected_target"),
    [
        pytest.param("bedrock", "bedrock-claude", BEDROCK_STREAM_TARGET, id="bedrock"),
        pytest.param("github_copilot", "copilot-claude", COPILOT_MESSAGES_TARGET, id="github_copilot"),
    ],
)
def test_websearch_interception_stream_terminates_cleanly_when_search_fails(
    websearch_stream_harness: _Harness,
    provider: str,
    model_alias: str,
    expected_target: str,
) -> None:
    content_type: Final = "application/vnd.amazon.eventstream" if provider == "bedrock" else "text/event-stream"
    model_id: Final = BEDROCK_MODEL if provider == "bedrock" else COPILOT_MODEL

    def respond(request: Request) -> Reply:
        if request.target == SEARCH_TARGET:
            return Reply(status=500, body=json.dumps({"error": "search backend unavailable"}).encode())
        if request.target == expected_target:
            payload = _encode_frames(
                provider,
                (
                    _message_start_frame("msg_fail_search", model_id),
                    *_text_start_and_delta(0, "Looking up... "),
                    *_tool_use_tail(
                        text_block_index=0,
                        tool_block_index=1,
                        tool_use_id="toolu_ws_err",
                        query="litellm outage",
                    ),
                ),
            )
            return Reply(content_type=content_type, chunks=(payload,))
        return Reply(status=400, body=json.dumps({"error": f"unexpected target {request.target}"}).encode())

    websearch_stream_harness.set_responder(respond)
    with websearch_stream_harness.gateway.client.stream(
        "POST",
        "/v1/messages",
        headers={
            "Authorization": f"Bearer {websearch_stream_harness.gateway.key}",
            "anthropic-version": "2023-06-01",
        },
        json={
            "model": model_alias,
            "max_tokens": 128,
            "stream": True,
            "tools": _request_tools(provider),
            "messages": [{"role": "user", "content": "Search for litellm outage"}],
        },
        timeout=30.0,
    ) as response:
        assert response.status_code == 200, response.read().decode()
        events = list(_parse_sse_events(response.iter_lines()))

    starts = [payload for name, payload in events if name == "content_block_start"]
    assert not any(
        isinstance(start.get("content_block"), dict)
        and start["content_block"].get("type") == "tool_use"
        and start["content_block"].get("name") == "litellm_web_search"
        for start in starts
    )
    block_types = [start["content_block"]["type"] for start in starts if isinstance(start.get("content_block"), dict)]
    assert "server_tool_use" in block_types
    assert "web_search_tool_result" in block_types
    text_parts = [
        str(payload["delta"]["text"])
        for name, payload in events
        if name == "content_block_delta"
        and isinstance(payload.get("delta"), dict)
        and payload["delta"].get("type") == "text_delta"
    ]
    assert text_parts == ["Looking up... "]
    assert sum(1 for name, _ in events if name == "message_stop") == 1


def test_websearch_interception_stream_respects_max_agentic_loops_cap(
    websearch_stream_harness: _Harness,
) -> None:
    llm_calls = 0

    def respond(request: Request) -> Reply:
        nonlocal llm_calls
        if request.target == SEARCH_TARGET:
            return Reply(
                body=json.dumps(
                    {"results": [{"title": "Doc", "url": "https://docs.litellm.ai", "content": "Result"}]}
                ).encode()
            )
        if request.target == COPILOT_MESSAGES_TARGET:
            llm_calls += 1
            payload = _encode_frames(
                "github_copilot",
                (
                    _message_start_frame(f"msg_cap_{llm_calls}", COPILOT_MODEL),
                    *_text_start_and_delta(0, f"Round {llm_calls} "),
                    *_tool_use_tail(
                        text_block_index=0,
                        tool_block_index=1,
                        tool_use_id=f"toolu_cap_{llm_calls}",
                        query=f"query {llm_calls}",
                    ),
                ),
            )
            return Reply(content_type="text/event-stream", chunks=(payload,))
        return Reply(status=400, body=json.dumps({"error": f"unexpected target {request.target}"}).encode())

    websearch_stream_harness.set_responder(respond)
    with websearch_stream_harness.gateway.client.stream(
        "POST",
        "/v1/messages",
        headers={
            "Authorization": f"Bearer {websearch_stream_harness.gateway.key}",
            "anthropic-version": "2023-06-01",
        },
        json={
            "model": "copilot-claude",
            "max_tokens": 128,
            "stream": True,
            "tools": _request_tools("github_copilot"),
            "messages": [{"role": "user", "content": "Keep searching"}],
        },
        timeout=30.0,
    ) as response:
        assert response.status_code == 200, response.read().decode()
        events = list(_parse_sse_events(response.iter_lines()))

    starts = [payload for name, payload in events if name == "content_block_start"]
    assert not any(
        isinstance(start.get("content_block"), dict)
        and start["content_block"].get("type") == "tool_use"
        and start["content_block"].get("name") == "litellm_web_search"
        for start in starts
    )
    assert any(name == "error" for name, _ in events), f"expected loop-limit SSE error event, got: {events}"
