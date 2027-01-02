import gzip
import io
import json
import os
import random
import string
import subprocess
import sys
import threading
import uuid
import wave
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.mcp import McpCaller, mcp_peer, register_mcp, tool_calls
from integration._support.openai_wire import chat_reply
from integration._support.otlp_sink import (
    AuditConfigWriter,
    Span,
    SpanSinks,
    langfuse_callback_variables,
    recorded_spans,
    spans_for_trace,
)
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(180)

SERVER: Final = 2
CALLER_SPAN: Final = "00f067aa0ba902b7"


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    ignores: bool


def _with_environment_variables(config: Path, environment_variables: Mapping[str, str]) -> Path:
    settings: Final = yaml.safe_load(config.read_text())
    variables: Final = {**settings.get("environment_variables", {}), **environment_variables}
    config.write_text(yaml.safe_dump({**settings, "environment_variables": variables}))
    return config


@pytest.fixture(
    scope="module",
    params=[("true", "environment"), ("false", "environment"), ("true", "config")],
    ids=["ignoring", "propagating", "ignoring-from-config"],
)
def rig(
    request: pytest.FixtureRequest,
    otel_audit_config: AuditConfigWriter,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Rig]:
    setting, source = request.param
    flag: Final = {"OTEL_IGNORE_CONTEXT_PROPAGATION": setting}
    directory: Final = tmp_path_factory.mktemp("context-propagation")
    with gateway_from_environment() as base:
        environment: Final = {"LITELLM_OTEL_V2": "true", **(flag if source == "environment" else {})}
        config: Final = _with_environment_variables(
            otel_audit_config(directory, {}), flag if source == "config" else {}
        )
        with owned_proxy(base, directory, environment, remove_environment=tuple(flag), config=config) as proxy:
            yield Rig(proxy, setting == "true")


def _caller_traceparent(trace_id: str) -> str:
    return f"00-{trace_id}-{CALLER_SPAN}-01"


def _is_model_call(span: Span) -> bool:
    return span["attributes"].get("gen_ai.operation.name") == "chat"


def _request_spans(spans: tuple[Span, ...], call_id: str) -> tuple[Span, ...]:
    """Every span in the trace of the server span that answered ``call_id``."""
    servers: Final = tuple(
        span for span in spans if span["kind"] == SERVER and span["attributes"].get("litellm.call_id") == call_id
    )
    return spans_for_trace(spans, servers[0]["trace_id"]) if servers else ()


def test_a_proxy_ignoring_propagation_starts_its_own_trace_for_a_request_with_a_traceparent(
    rig: Rig, audit_sinks: SpanSinks
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model()
        start, _ = recorded_spans(audit_sinks.operator)
        response: Final = rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"whose trace {uuid.uuid4().hex}"}]},
            headers={"traceparent": _caller_traceparent(caller_trace_id)},
        )
        assert response.status_code == 200, response.text
        call_id: Final = response.headers["x-litellm-call-id"]
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.operator, start)[1],
            lambda seen: any(_is_model_call(span) for span in _request_spans(seen, call_id)),
            seconds=60,
            return_last_on_timeout=True,
        )

    request_spans: Final = _request_spans(spans, call_id)
    names: Final = sorted(span["name"] for span in request_spans)
    (server,) = (span for span in request_spans if span["kind"] == SERVER)
    assert (server["parent_span_id"] == "") is rig.ignores, server
    assert (server["trace_id"] == caller_trace_id) is not rig.ignores, server
    assert any(_is_model_call(span) for span in request_spans), names
    assert (spans_for_trace(spans, caller_trace_id) == ()) is rig.ignores, names
    assert response.headers["traceresponse"].split("-")[1] == server["trace_id"], response.headers["traceresponse"]


# A /v1/messages call on a chat-completions provider reaches the upstream double's chat route.
CHAT_PROVIDER: Final[dict[str, JsonValue]] = {"model": "hosted_vllm/gpt-4o-mini"}


@pytest.mark.parametrize(
    "path, extra, flags, provider",
    [
        ("/v1/chat/completions", {"stream": True}, "01", {}),
        ("/v1/messages", {"max_tokens": 16}, "01", CHAT_PROVIDER),
        ("/v1/messages", {"max_tokens": 16, "stream": True}, "01", CHAT_PROVIDER),
        ("/v1/chat/completions", {}, "00", {}),
    ],
    ids=["chat-stream", "messages", "messages-stream", "unsampled-caller"],
)
def test_a_proxy_ignoring_propagation_roots_each_route_and_an_unsampled_caller_in_its_own_trace(
    rig: Rig,
    audit_sinks: SpanSinks,
    path: str,
    extra: Mapping[str, JsonValue],
    flags: str,
    provider: Mapping[str, JsonValue],
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(**provider)
        start, _ = recorded_spans(audit_sinks.operator)
        with rig.proxy.client.stream(
            "POST",
            path,
            json={"model": model, "messages": [{"role": "user", "content": f"route {uuid.uuid4().hex}"}], **extra},
            headers={
                "Authorization": f"Bearer {rig.proxy.key}",
                "traceparent": f"00-{caller_trace_id}-{CALLER_SPAN}-{flags}",
            },
        ) as response:
            body: Final = response.read().decode()
        assert response.status_code == 200, body
        call_id: Final = response.headers["x-litellm-call-id"]
        if not rig.ignores and flags == "00":
            assert "traceresponse" not in response.headers, response.headers
            return
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.operator, start)[1],
            lambda seen: any(_is_model_call(span) for span in _request_spans(seen, call_id)),
            seconds=60,
            return_last_on_timeout=True,
        )

    request_spans: Final = _request_spans(spans, call_id)
    (server,) = (span for span in request_spans if span["kind"] == SERVER)
    assert (server["parent_span_id"] == "") is rig.ignores, server
    assert (server["trace_id"] == caller_trace_id) is not rig.ignores, server
    assert any(_is_model_call(span) for span in request_spans), sorted(span["name"] for span in request_spans)
    assert (spans_for_trace(spans, caller_trace_id) == ()) is rig.ignores, sorted(span["name"] for span in spans)
    assert response.headers["traceresponse"].split("-")[1] == server["trace_id"], response.headers["traceresponse"]


def test_the_callers_traceparent_and_baggage_still_set_the_session_while_ignoring_propagation(
    rig: Rig, audit_sinks: SpanSinks
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    caller_session: Final = "session-from-caller-" + uuid.uuid4().hex
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model()
        start, _ = recorded_spans(audit_sinks.operator)
        responses: Final = [
            rig.proxy.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": f"whose session {uuid.uuid4().hex}"}]},
                headers=headers,
            )
            for headers in (
                {"traceparent": _caller_traceparent(caller_trace_id)},
                {"baggage": f"session.id={caller_session}"},
            )
        ]
        assert [response.status_code for response in responses] == [200, 200], [r.text for r in responses]
        call_ids: Final = [response.headers["x-litellm-call-id"] for response in responses]
        sessions: Final = eventually(
            lambda: rig.proxy.rows(
                'SELECT litellm_call_id, session_id FROM "LiteLLM_SpendLogs" WHERE litellm_call_id IN (%s, %s)',
                (call_ids[0], call_ids[1]),
            ),
            lambda rows: len(rows) == 2,
            seconds=70,
        )
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.operator, start)[1],
            lambda seen: any(_is_model_call(span) for span in _request_spans(seen, call_ids[1])),
            seconds=60,
            return_last_on_timeout=True,
        )

    by_call: Final = {row["litellm_call_id"]: row["session_id"] for row in sessions}
    assert by_call == {call_ids[0]: caller_trace_id, call_ids[1]: caller_session}, by_call
    conversations: Final = {
        span["attributes"].get("gen_ai.conversation.id")
        for span in _request_spans(spans, call_ids[1])
        if _is_model_call(span)
    }
    assert conversations == {caller_session}, conversations


@pytest.mark.parametrize(
    ("traceparent", "body"),
    [
        pytest.param("01-{trace_id}-" + CALLER_SPAN + "-01-future", {}, id="higher-version"),
        pytest.param("00-{trace_id}-" + CALLER_SPAN + "-01", {"litellm_trace_id": None}, id="body-null"),
        pytest.param("00-{trace_id}-" + CALLER_SPAN + "-01", {"litellm_trace_id": ""}, id="body-empty"),
    ],
)
def test_the_callers_trace_sets_the_session_when_litellm_reads_it_from_the_server_span(
    rig: Rig, traceparent: str, body: Mapping[str, JsonValue]
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model()
        response: Final = rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"session {uuid.uuid4().hex}"}], **body},
            headers={"traceparent": traceparent.format(trace_id=caller_trace_id)},
        )
        assert response.status_code == 200, response.text
        call_id: Final = response.headers["x-litellm-call-id"]
        rows: Final = eventually(
            lambda: rig.proxy.rows('SELECT session_id FROM "LiteLLM_SpendLogs" WHERE litellm_call_id = %s', (call_id,)),
            lambda found: len(found) == 1,
            seconds=70,
        )

    assert rows[0]["session_id"] == caller_trace_id, rows
    assert (response.headers["traceresponse"].split("-")[1] != caller_trace_id) is rig.ignores, response.headers


def test_a_metadata_trace_id_names_the_langfuse_trace_of_a_request_with_a_traceparent_when_ignoring_propagation(
    rig: Rig, audit_sinks: SpanSinks
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    named: Final = uuid.uuid4()
    logging: Final[list[JsonValue]] = [
        {
            "callback_name": "langfuse_otel",
            "callback_type": "success",
            "callback_vars": langfuse_callback_variables(audit_sinks),
        }
    ]
    expected: Final = named.hex if rig.ignores else caller_trace_id
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model()
        key: Final = scenario.key(metadata={"logging": logging})
        start, _ = recorded_spans(audit_sinks.tenant)
        response: Final = rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": f"named {uuid.uuid4().hex}"}],
                "metadata": {"trace_id": str(named)},
            },
            key=key,
            headers={"traceparent": _caller_traceparent(caller_trace_id)},
        )
        assert response.status_code == 200, response.text
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.tenant, start)[1],
            lambda seen: any(_is_model_call(span) for span in spans_for_trace(seen, expected)),
            seconds=60,
            return_last_on_timeout=True,
        )

    in_trace: Final = spans_for_trace(spans, expected)
    assert any(_is_model_call(span) for span in in_trace), sorted(span["name"] for span in in_trace)
    assert any(span["kind"] == SERVER for span in in_trace), sorted(span["name"] for span in in_trace)


CALLER_TRACESTATE: Final = "vendor=caller"


def _caller_trace_headers(trace_id: str) -> dict[str, str]:
    return {"traceparent": _caller_traceparent(trace_id), "tracestate": CALLER_TRACESTATE}


def _tracestate_naming(caller_trace_id: str) -> str:
    return f"litellm-caller={caller_trace_id}"


def _echo_trace_headers(request: Request) -> Reply:
    return Reply(body=json.dumps({name: request.headers.get(name) for name in ("traceparent", "tracestate")}).encode())


@pytest.mark.parametrize("forward_headers", [True, False], ids=["forwarding", "not-forwarding"])
def test_a_pass_through_upstream_continues_the_proxys_own_trace_while_ignoring_propagation(
    rig: Rig, forward_headers: bool
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    route: Final = f"/ignoring-relay-{uuid.uuid4().hex[:12]}"
    with wire_server(_echo_trace_headers) as upstream:
        created: Final = rig.proxy.request(
            "POST",
            "/config/pass_through_endpoint",
            {"path": route, "target": upstream.url + "/trace", "forward_headers": forward_headers},
        )
        assert created.status_code == 200, created.text
        endpoint: Final = created.json()["endpoints"][0]["id"]
        try:
            response: Final = rig.proxy.request("POST", route, {}, headers=_caller_trace_headers(caller_trace_id))
        finally:
            rig.proxy.request("DELETE", "/config/pass_through_endpoint", params={"endpoint_id": endpoint})

    assert response.status_code == 200, response.text
    received: Final = response.json()
    _, trace_id, parent_id, _ = received["traceparent"].split("-")
    proxy_trace_id: Final = response.headers["traceresponse"].split("-")[1]
    assert (proxy_trace_id == caller_trace_id) is not rig.ignores, response.headers["traceresponse"]
    assert trace_id == proxy_trace_id, received
    assert parent_id != CALLER_SPAN, received
    assert received["tracestate"] == (
        _tracestate_naming(caller_trace_id) if rig.ignores else CALLER_TRACESTATE
    ), received


def test_a_pass_through_route_preserving_trace_context_still_relays_the_callers_context(rig: Rig) -> None:
    caller: Final = _caller_trace_headers(uuid.uuid4().hex)
    route: Final = f"/preserving-relay-{uuid.uuid4().hex[:12]}"
    with wire_server(_echo_trace_headers) as upstream:
        created: Final = rig.proxy.request(
            "POST",
            "/config/pass_through_endpoint",
            {"path": route, "target": upstream.url + "/trace", "forward_headers": True, "preserve_trace_context": True},
        )
        assert created.status_code == 200, created.text
        endpoint: Final = created.json()["endpoints"][0]["id"]
        try:
            response: Final = rig.proxy.request("POST", route, {}, headers=caller)
        finally:
            rig.proxy.request("DELETE", "/config/pass_through_endpoint", params={"endpoint_id": endpoint})

    assert response.status_code == 200, response.text
    assert response.json() == caller, response.json()


def test_an_mcp_tool_call_forwarding_the_traceparent_keeps_the_callers_session_while_ignoring_propagation(
    rig: Rig,
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    with mcp_peer() as peer, rig.proxy.scenario() as scenario:
        alias: Final = "trace" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, extra_headers=["traceparent", "tracestate"])
        caller: Final = McpCaller(
            rig.proxy, rig.proxy.key, "server_mcp", alias, headers=_caller_trace_headers(caller_trace_id)
        )
        peer.drain()
        outcome: Final = caller.call(f"{alias}-add", {"a": 2, "b": 3})
        assert outcome.ok, outcome.raw
        (call,) = tool_calls(peer.drain())
        sessions: Final = eventually(
            lambda: rig.proxy.rows(
                'SELECT session_id FROM "LiteLLM_SpendLogs" WHERE call_type = %s AND session_id = %s',
                ("call_mcp_tool", caller_trace_id),
            ),
            lambda rows: len(rows) == 1,
            seconds=70,
        )

    headers: Final = {
        name.decode() if isinstance(name, bytes) else str(name): value.decode()
        if isinstance(value, bytes)
        else str(value)
        for name, value in dict(call["headers"]).items()
    }
    _, trace_id, parent_id, _ = headers["traceparent"].split("-")
    assert sessions == [{"session_id": caller_trace_id}], sessions
    assert (trace_id == caller_trace_id) is not rig.ignores, headers
    assert parent_id != CALLER_SPAN, headers
    assert headers.get("tracestate") == (
        _tracestate_naming(caller_trace_id) if rig.ignores else CALLER_TRACESTATE
    ), headers


def _a2a_agent_card(url: str, name: str) -> dict[str, JsonValue]:
    return {
        "protocolVersion": "0.3",
        "name": name,
        "description": "Synthetic trace echo agent",
        "version": "1.0.0",
        "url": url + "/",
        "capabilities": {"streaming": True},
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "skills": [],
    }


def _a2a_agent(name: str) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        if request.method == "GET":
            host: Final = next(value for key, value in request.headers.items() if key.lower() == "host")
            return Reply(body=json.dumps(_a2a_agent_card(f"http://{host}", name)).encode())
        rpc: Final = json.loads(request.body)
        message: Final = {
            "kind": "message",
            "role": "agent",
            "messageId": uuid.uuid4().hex,
            "parts": [{"kind": "text", "text": "echo"}],
        }
        return Reply(body=json.dumps({"jsonrpc": "2.0", "id": rpc["id"], "result": message}).encode())

    return respond


@pytest.mark.parametrize("source", ["forwarded", "static"])
def test_an_a2a_agent_call_continues_the_proxys_own_trace_while_ignoring_propagation(rig: Rig, source: str) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    configured_trace_id: Final = caller_trace_id if source == "forwarded" else uuid.uuid4().hex
    name: Final = "trace" + uuid.uuid4().hex[:8]
    route_headers: Final[dict[str, JsonValue]] = (
        {"extra_headers": ["traceparent", "tracestate"]}
        if source == "forwarded"
        else {"static_headers": dict(_caller_trace_headers(configured_trace_id))}
    )
    with wire_server(_a2a_agent(name)) as agent, rig.proxy.scenario() as scenario:
        created: Final = rig.proxy.request(
            "POST",
            "/v1/agents",
            {"agent_name": name, "agent_card_params": _a2a_agent_card(agent.url, name), **route_headers},
        )
        assert created.status_code == 200, created.text
        identity: Final = created.json()["agent_id"]
        scenario.cleanups.callback(lambda: rig.proxy.request("DELETE", f"/v1/agents/{identity}"))
        response: Final = rig.proxy.request(
            "POST",
            f"/a2a/{identity}",
            {
                "jsonrpc": "2.0",
                "id": name,
                "method": "message/send",
                "params": {
                    "message": {
                        "kind": "message",
                        "role": "user",
                        "messageId": name + "-in",
                        "parts": [{"kind": "text", "text": "whose trace"}],
                    }
                },
            },
            headers=_caller_trace_headers(caller_trace_id),
        )
        assert response.status_code == 200, response.text
        assert "error" not in response.json(), response.text
        (post,) = (item for item in agent.drain() if item.method == "POST")

    _, trace_id, parent_id, _ = post.headers["traceparent"].split("-")
    proxy_trace_id: Final = response.headers["traceresponse"].split("-")[1]
    assert (proxy_trace_id == caller_trace_id) is not rig.ignores, response.headers["traceresponse"]
    assert trace_id == (proxy_trace_id if rig.ignores else configured_trace_id), post.headers
    assert (parent_id == CALLER_SPAN) is not rig.ignores, post.headers
    assert post.headers.get("tracestate") == (
        _tracestate_naming(caller_trace_id) if rig.ignores else CALLER_TRACESTATE
    ), post.headers


def test_a_chat_an_a2a_agent_sends_back_with_the_trace_headers_it_got_stays_in_the_callers_session(rig: Rig) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    name: Final = "callback" + uuid.uuid4().hex[:8]
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model()
        chats: Final[list[httpx.Response]] = []
        echo: Final = _a2a_agent(name)

        def call_back(request: Request) -> Reply:
            if request.method == "POST":
                chats.append(
                    rig.proxy.request(
                        "POST",
                        "/v1/chat/completions",
                        {"model": model, "messages": [{"role": "user", "content": f"called back by {name}"}]},
                        headers={
                            key: value
                            for key, value in request.headers.items()
                            if key.lower() in ("traceparent", "tracestate")
                        },
                    )
                )
            return echo(request)

        with wire_server(call_back) as agent:
            created: Final = rig.proxy.request(
                "POST", "/v1/agents", {"agent_name": name, "agent_card_params": _a2a_agent_card(agent.url, name)}
            )
            assert created.status_code == 200, created.text
            identity: Final = created.json()["agent_id"]
            scenario.cleanups.callback(lambda: rig.proxy.request("DELETE", f"/v1/agents/{identity}"))
            response: Final = rig.proxy.request(
                "POST",
                f"/a2a/{identity}",
                {
                    "jsonrpc": "2.0",
                    "id": name,
                    "method": "message/send",
                    "params": {
                        "message": {
                            "kind": "message",
                            "role": "user",
                            "messageId": name + "-in",
                            "parts": [{"kind": "text", "text": "call me back"}],
                        }
                    },
                },
                headers={"traceparent": _caller_traceparent(caller_trace_id)},
            )
            assert response.status_code == 200, response.text
        assert [chat.status_code for chat in chats] == [200], [chat.text for chat in chats]
        call_id: Final = chats[0].headers["x-litellm-call-id"]
        sessions: Final = eventually(
            lambda: rig.proxy.rows(
                'SELECT call_type, session_id FROM "LiteLLM_SpendLogs" WHERE session_id = %s OR litellm_call_id = %s'
                " ORDER BY call_type",
                (caller_trace_id, call_id),
            ),
            lambda rows: len(rows) == 2,
            seconds=70,
        )

    assert sessions == [
        {"call_type": "acompletion", "session_id": caller_trace_id},
        {"call_type": "asend_message", "session_id": caller_trace_id},
    ], sessions


def _mcp_call_headers(call: Mapping[str, object]) -> dict[str, str]:
    return {
        name.decode() if isinstance(name, bytes) else str(name): value.decode()
        if isinstance(value, bytes)
        else str(value)
        for name, value in dict(call["headers"]).items()
    }


@pytest.mark.parametrize("forwarding", [True, False], ids=["forwarding-server", "plain-server"])
def test_an_mcp_tool_call_with_a_higher_version_traceparent_keeps_the_callers_session(
    rig: Rig, forwarding: bool
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    with mcp_peer() as peer, rig.proxy.scenario() as scenario:
        alias: Final = "trace" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, **({"extra_headers": ["traceparent", "tracestate"]} if forwarding else {}))
        caller: Final = McpCaller(
            rig.proxy,
            rig.proxy.key,
            "server_mcp",
            alias,
            headers={"traceparent": f"01-{caller_trace_id}-{CALLER_SPAN}-01-future", "tracestate": CALLER_TRACESTATE},
        )
        peer.drain()
        outcome: Final = caller.call(f"{alias}-add", {"a": 2, "b": 3})
        assert outcome.ok, outcome.raw
        (call,) = tool_calls(peer.drain())
        sessions: Final = eventually(
            lambda: rig.proxy.rows(
                'SELECT session_id FROM "LiteLLM_SpendLogs" WHERE call_type = %s AND session_id = %s',
                ("call_mcp_tool", caller_trace_id),
            ),
            lambda rows: len(rows) == 1,
            seconds=70,
        )

    trace_id: Final = _mcp_call_headers(call)["traceparent"].split("-")[1]
    assert sessions == [{"session_id": caller_trace_id}], sessions
    assert (trace_id == caller_trace_id) is not rig.ignores, call


def _transcription(_: Request) -> Reply:
    return Reply(body=json.dumps({"text": "hello"}).encode())


def _silence() -> bytes:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(bytes(1600))
    return buffer.getvalue()


def test_a_transcription_with_an_empty_trace_id_form_field_keeps_the_callers_session(rig: Rig) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    with wire_server(_transcription) as upstream, rig.proxy.scenario() as scenario:
        model: Final = scenario.model(
            model="openai/whisper-1", api_base=upstream.url + "/v1", model_info={"mode": "audio_transcription"}
        )
        response: Final = rig.proxy.client.post(
            "/v1/audio/transcriptions",
            data={"model": model, "litellm_trace_id": ""},
            files={"file": ("silence.wav", _silence(), "audio/wav")},
            headers={"Authorization": f"Bearer {rig.proxy.key}", "traceparent": _caller_traceparent(caller_trace_id)},
        )
        assert response.status_code == 200, response.text
        call_id: Final = response.headers["x-litellm-call-id"]
        rows: Final = eventually(
            lambda: rig.proxy.rows('SELECT session_id FROM "LiteLLM_SpendLogs" WHERE litellm_call_id = %s', (call_id,)),
            lambda found: len(found) == 1,
            seconds=70,
        )

    assert rows[0]["session_id"] == caller_trace_id, rows
    assert (response.headers["traceresponse"].split("-")[1] != caller_trace_id) is rig.ignores, response.headers


SERVER_TRACESTATE: Final = "op=static"


@pytest.mark.parametrize("traced", [True, False], ids=["with-caller-trace", "without-caller-trace"])
def test_an_mcp_servers_configured_tracestate_is_dropped_only_while_ignoring_propagation(
    rig: Rig, traced: bool
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    with mcp_peer() as peer, rig.proxy.scenario() as scenario:
        alias: Final = "static" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, static_headers={"tracestate": SERVER_TRACESTATE})
        caller: Final = McpCaller(
            rig.proxy,
            rig.proxy.key,
            "server_mcp",
            alias,
            headers=_caller_trace_headers(caller_trace_id) if traced else {},
        )
        peer.drain()
        outcome: Final = caller.call(f"{alias}-add", {"a": 2, "b": 3})
        assert outcome.ok, outcome.raw
        (call,) = tool_calls(peer.drain())

    headers: Final = _mcp_call_headers(call)
    propagated: Final = CALLER_TRACESTATE if traced else SERVER_TRACESTATE
    ignoring: Final = _tracestate_naming(caller_trace_id) if traced else None
    assert headers.get("tracestate") == (ignoring if rig.ignores else propagated), headers


def _chat_upstream(_: Request) -> Reply:
    return chat_reply("chatcmpl-" + uuid.uuid4().hex, "gpt-4o-mini", "decoded", stream=False)


_PAD_PHRASE: Final = "admission queue lookahead budget " * 30
_PAD_WORD: Final = 6


def _compressible_pad(size: int, seed: str) -> str:
    """``size`` characters gzip shrinks about a hundredfold, inside the proxy's 200x decoded-to-sent limit."""
    count: Final = size // len(_PAD_PHRASE) + 1
    words: Final = "".join(random.Random(seed).choices(string.ascii_lowercase + string.digits, k=_PAD_WORD * count))
    return "".join(f"{_PAD_PHRASE}{words[index * _PAD_WORD : (index + 1) * _PAD_WORD]} " for index in range(count))[
        :size
    ]


def _named_gzip_chat(model: str, marker: str, named: str, decoded_bytes: int) -> bytes:
    plain: Final = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": marker}],
            "metadata": {"trace_id": named, "pad": _compressible_pad(decoded_bytes, marker)},
        }
    ).encode()
    return gzip.compress(plain, mtime=0)


def _gzip_headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", "content-type": "application/json", "content-encoding": "gzip"}


def _prompts(received: tuple[Request, ...]) -> list[str]:
    return [json.loads(item.body)["messages"][0]["content"] for item in received if item.method == "POST"]


def _langfuse_logging(sinks: SpanSinks) -> list[JsonValue]:
    return [
        {
            "callback_name": "langfuse_otel",
            "callback_type": "success",
            "callback_vars": langfuse_callback_variables(sinks),
        }
    ]


def _server_and_model_call_in(spans: tuple[Span, ...], trace_id: str) -> bool:
    in_trace: Final = spans_for_trace(spans, trace_id)
    return any(span["kind"] == SERVER for span in in_trace) and any(_is_model_call(span) for span in in_trace)


@pytest.mark.parametrize("traced", [True, False], ids=["with-traceparent", "without-traceparent"])
def test_a_gzip_body_naming_a_trace_names_the_langfuse_trace_and_reaches_the_upstream_decoded(
    rig: Rig, audit_sinks: SpanSinks, traced: bool
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    named: Final = uuid.uuid4()
    marker: Final = f"gzip-named {uuid.uuid4().hex}"
    expected: Final = caller_trace_id if traced and not rig.ignores else named.hex
    with wire_server(_chat_upstream) as upstream, rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=upstream.url + "/v1")
        key: Final = scenario.key(metadata={"logging": _langfuse_logging(audit_sinks)})
        start, _ = recorded_spans(audit_sinks.tenant)
        response: Final = rig.proxy.client.post(
            "/v1/chat/completions",
            content=_named_gzip_chat(model, marker, str(named), 4_000_000),
            headers={
                **_gzip_headers(key),
                **({"traceparent": _caller_traceparent(caller_trace_id)} if traced else {}),
            },
        )
        assert response.status_code == 200, response.text
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.tenant, start)[1],
            lambda seen: _server_and_model_call_in(seen, expected),
            seconds=60,
            return_last_on_timeout=True,
        )
        received: Final = upstream.drain()

    assert _prompts(received) == [marker], received
    assert all("content-encoding" not in {name.lower() for name in item.headers} for item in received), received
    assert _server_and_model_call_in(spans, expected), sorted(span["name"] for span in spans_for_trace(spans, expected))


QUEUED: Final = 44


@pytest.fixture(scope="module", params=["true", "false"], ids=["ignoring", "propagating"])
def queued(
    request: pytest.FixtureRequest,
    otel_audit_config: AuditConfigWriter,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Rig]:
    """One worker that runs one request at a time and queues up to 64 more behind it."""
    directory: Final = tmp_path_factory.mktemp("context-propagation-queued")
    config: Final = otel_audit_config(directory, {})
    settings: Final = yaml.safe_load(config.read_text())
    admission: Final = {
        "max_in_flight_requests_per_worker": 1,
        "max_queued_requests_per_worker": 64,
        "admission_queue_timeout_seconds": 300,
    }
    config.write_text(yaml.safe_dump({**settings, "general_settings": {**settings["general_settings"], **admission}}))
    environment: Final = {"LITELLM_OTEL_V2": "true", "OTEL_IGNORE_CONTEXT_PROPAGATION": request.param}
    with gateway_from_environment() as base, owned_proxy(base, directory, environment, config=config) as proxy:
        yield Rig(proxy, request.param == "true")


@pytest.mark.timeout(480)
def test_gzip_bodies_queued_behind_a_busy_worker_all_name_their_langfuse_traces(
    queued: Rig, audit_sinks: SpanSinks
) -> None:
    """44 gzip bodies decoding to 6 MB each, then two decoding to 16.6 MB, join the worker's admission queue one at
    a time, each read before the next arrives: far more than the worker's 64 MiB lookahead budget holds at once."""
    arrived: Final = threading.Event()
    release: Final = threading.Event()
    blocker: Final = f"queue-blocker {uuid.uuid4().hex}"

    def respond(request: Request) -> Reply:
        if blocker.encode() in request.body:
            arrived.set()
            release.wait(timeout=360)
        return _chat_upstream(request)

    with wire_server(respond) as upstream, queued.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=upstream.url + "/v1")
        key: Final = scenario.key(metadata={"logging": _langfuse_logging(audit_sinks)})
        sizes: Final = [6_000_000] * QUEUED + [16_600_000] * 2
        cells: Final = [
            (f"queued-{index} {uuid.uuid4().hex}", uuid.uuid4().hex, size) for index, size in enumerate(sizes)
        ]
        bodies: Final = [_named_gzip_chat(model, marker, named, size) for marker, named, size in cells]
        start, _ = recorded_spans(audit_sinks.tenant)

        def send(content: bytes, headers: Mapping[str, str]) -> httpx.Response:
            with httpx.Client(base_url=str(queued.proxy.client.base_url), timeout=400, trust_env=False) as client:
                return client.post("/v1/chat/completions", content=content, headers=headers)

        def waiting() -> JsonValue:
            return queued.proxy.get("/health/backlog")["queued_requests"]

        with ThreadPoolExecutor(max_workers=len(cells) + 1) as pool:
            first: Final = pool.submit(
                send,
                json.dumps({"model": model, "messages": [{"role": "user", "content": blocker}]}).encode(),
                {"Authorization": f"Bearer {key}", "content-type": "application/json"},
            )
            queued_calls: Final[list[Future[httpx.Response]]] = []
            try:
                assert arrived.wait(timeout=60), first.result(timeout=1).text if first.done() else "blocker not seen"
                for body in bodies:
                    queued_calls.append(pool.submit(send, body, _gzip_headers(key)))
                    eventually(waiting, lambda depth: depth == len(queued_calls), seconds=60)
            finally:
                release.set()
            responses: Final = [future.result() for future in (first, *queued_calls)]
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.tenant, start)[1],
            lambda seen: all(_server_and_model_call_in(seen, named) for _, named, _ in cells),
            seconds=120,
            return_last_on_timeout=True,
        )
        received: Final = upstream.drain()

    assert [response.status_code for response in responses] == [200] * (len(cells) + 1), [
        response.text for response in responses if response.status_code != 200
    ]
    assert sorted(_prompts(received)) == sorted([blocker, *(marker for marker, _, _ in cells)]), len(received)
    assert all("content-encoding" not in {name.lower() for name in item.headers} for item in received), received
    unnamed: Final = [(marker, named) for marker, named, _ in cells if not _server_and_model_call_in(spans, named)]
    assert unnamed == [], unnamed


_WITHOUT_THE_OTEL_SDK_UNDER_DDTRACE: Final = """
import importlib.abc
import sys


class _NotInstalled(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[:2] in (["opentelemetry", "sdk"], ["opentelemetry", "exporter"]):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


sys.meta_path.insert(0, _NotInstalled())

import ddtrace.auto  # noqa: E402,F401  # what ddtrace-run imports first
"""


def _datadog_agent(_: Request) -> Reply:
    return Reply(body=b'{"rate_by_service": {}}')


def _ddtrace_without_the_otel_sdk(directory: Path, agent_url: str) -> dict[str, str]:
    """A proxy with ``opentelemetry-sdk`` and its exporters not importable, run by ddtrace as its OpenTelemetry API
    provider. ddtrace's HTTP client integrations are off, so a trace header an upstream receives is LiteLLM's own."""
    (directory / "sitecustomize.py").write_text(_WITHOUT_THE_OTEL_SDK_UNDER_DDTRACE)
    return {
        "PYTHONPATH": os.pathsep.join(path for path in (str(directory), os.environ.get("PYTHONPATH", "")) if path),
        "PYDANTIC_DISABLE_PLUGINS": "__all__",
        "DD_TRACE_ENABLED": "true",
        "DD_TRACE_OTEL_ENABLED": "true",
        "DD_TRACE_AGENT_URL": agent_url,
        "DD_TRACE_HTTPX_ENABLED": "false",
        "DD_TRACE_HTTPX2_ENABLED": "false",
        "DD_TRACE_AIOHTTP_ENABLED": "false",
        "DD_TRACE_REQUESTS_ENABLED": "false",
        "DD_INSTRUMENTATION_TELEMETRY_ENABLED": "false",
        "DD_REMOTE_CONFIGURATION_ENABLED": "false",
    }


_PROVIDER_CHECK: Final = """
import json

import opentelemetry.trace

try:
    import opentelemetry.sdk.trace  # noqa: F401
except ModuleNotFoundError:
    sdk = False
else:
    sdk = True
print(json.dumps({"sdk": sdk, "provider": type(opentelemetry.trace.get_tracer_provider()).__module__}))
"""


@pytest.fixture(scope="module", params=["unset", "true"], ids=["without-sdk-flag-unset", "without-sdk-ignoring"])
def ddtrace_rig(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("context-propagation-ddtrace")
    flags: Final = ("LITELLM_OTEL_V2", "OTEL_IGNORE_CONTEXT_PROPAGATION")
    with wire_server(_datadog_agent) as agent:
        environment: Final = {
            **_ddtrace_without_the_otel_sdk(directory, agent.url),
            **({name: "true" for name in flags} if request.param == "true" else {}),
        }
        checked: Final = subprocess.run(
            (sys.executable, "-P", "-c", _PROVIDER_CHECK),
            env={**{k: v for k, v in os.environ.items() if k not in flags}, **environment},
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert checked.returncode == 0, checked.stderr
        loaded: Final = json.loads(checked.stdout.splitlines()[-1])
        assert loaded["sdk"] is False and loaded["provider"].startswith("ddtrace."), checked.stdout
        with (
            gateway_from_environment() as base,
            owned_proxy(base, directory, environment, remove_environment=flags) as proxy,
        ):
            yield Rig(proxy, request.param == "true")


def _traceparent_parts(headers: Mapping[str, str]) -> tuple[str, str]:
    traceparent: Final = {name.lower(): value for name, value in headers.items()}.get("traceparent")
    assert traceparent is not None, headers
    _, trace_id, parent_id, _ = traceparent.split("-")
    return trace_id, parent_id


@pytest.mark.parametrize("forward_headers", [True, False], ids=["forwarding", "not-forwarding"])
def test_a_proxy_without_the_otel_sdk_relays_a_pass_through_call_in_its_otel_providers_trace(
    ddtrace_rig: Rig, forward_headers: bool
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    route: Final = f"/ddtrace-relay-{uuid.uuid4().hex[:12]}"
    with wire_server(_echo_trace_headers) as upstream:
        created: Final = ddtrace_rig.proxy.request(
            "POST",
            "/config/pass_through_endpoint",
            {"path": route, "target": upstream.url + "/trace", "forward_headers": forward_headers},
        )
        assert created.status_code == 200, created.text
        endpoint: Final = created.json()["endpoints"][0]["id"]
        try:
            response: Final = ddtrace_rig.proxy.request(
                "POST", route, {}, headers=_caller_trace_headers(caller_trace_id)
            )
        finally:
            ddtrace_rig.proxy.request("DELETE", "/config/pass_through_endpoint", params={"endpoint_id": endpoint})

    assert response.status_code == 200, response.text
    trace_id, parent_id = _traceparent_parts(response.json())
    assert trace_id == caller_trace_id, response.json()
    assert parent_id != CALLER_SPAN, response.json()


@pytest.mark.parametrize("forwarding", [True, False], ids=["forwarding-server", "plain-server"])
def test_a_proxy_without_the_otel_sdk_sends_an_mcp_tool_call_in_its_otel_providers_trace(
    ddtrace_rig: Rig, forwarding: bool
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    with mcp_peer() as peer, ddtrace_rig.proxy.scenario() as scenario:
        alias: Final = "ddtrace" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, **({"extra_headers": ["traceparent", "tracestate"]} if forwarding else {}))
        caller: Final = McpCaller(
            ddtrace_rig.proxy,
            ddtrace_rig.proxy.key,
            "server_mcp",
            alias,
            headers=_caller_trace_headers(caller_trace_id),
        )
        peer.drain()
        outcome: Final = caller.call(f"{alias}-add", {"a": 2, "b": 3})
        assert outcome.ok, outcome.raw
        (call,) = tool_calls(peer.drain())

    trace_id, parent_id = _traceparent_parts(_mcp_call_headers(call))
    assert trace_id == caller_trace_id, call
    assert parent_id != CALLER_SPAN, call


@pytest.mark.parametrize("source", ["forwarded", "plain"])
def test_a_proxy_without_the_otel_sdk_sends_an_a2a_agent_call_in_its_otel_providers_trace(
    ddtrace_rig: Rig, source: str
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    name: Final = "ddtrace" + uuid.uuid4().hex[:8]
    route_headers: Final[dict[str, JsonValue]] = (
        {"extra_headers": ["traceparent", "tracestate"]} if source == "forwarded" else {}
    )
    with wire_server(_a2a_agent(name)) as agent, ddtrace_rig.proxy.scenario() as scenario:
        created: Final = ddtrace_rig.proxy.request(
            "POST",
            "/v1/agents",
            {"agent_name": name, "agent_card_params": _a2a_agent_card(agent.url, name), **route_headers},
        )
        assert created.status_code == 200, created.text
        identity: Final = created.json()["agent_id"]
        scenario.cleanups.callback(lambda: ddtrace_rig.proxy.request("DELETE", f"/v1/agents/{identity}"))
        response: Final = ddtrace_rig.proxy.request(
            "POST",
            f"/a2a/{identity}",
            {
                "jsonrpc": "2.0",
                "id": name,
                "method": "message/send",
                "params": {
                    "message": {
                        "kind": "message",
                        "role": "user",
                        "messageId": name + "-in",
                        "parts": [{"kind": "text", "text": "whose trace"}],
                    }
                },
            },
            headers=_caller_trace_headers(caller_trace_id),
        )
        assert response.status_code == 200, response.text
        assert "error" not in response.json(), response.text
        (post,) = (item for item in agent.drain() if item.method == "POST")

    trace_id, parent_id = _traceparent_parts(post.headers)
    assert trace_id == caller_trace_id, post.headers
    relayed_as_sent: Final = source == "forwarded" and not ddtrace_rig.ignores
    assert (parent_id == CALLER_SPAN) is relayed_as_sent, post.headers
