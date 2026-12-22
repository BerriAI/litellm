import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.mcp import mcp_peer, register_mcp, tool_names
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
CALLER_STATE: Final = "vendor=caller"
CALLER_BAGGAGE: Final = "litellm.team.id=team-from-caller,session.id=session-from-caller"
CONFIGURED_TRACE_ID: Final = "4bf92f3577b34da6a3ce929d0e0e4736"
CONFIGURED_TRACE_CONTEXT: Final = MappingProxyType(
    {"traceparent": f"00-{CONFIGURED_TRACE_ID}-{CALLER_SPAN}-01", "tracestate": CALLER_STATE, "baggage": CALLER_BAGGAGE}
)
MESSAGE: Final = {
    "model": "claude-sonnet-4-5-20250929",
    "max_tokens": 8,
    "messages": [{"role": "user", "content": "whose trace"}],
}


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    ignores: bool


def _echo_trace_context(request: Request) -> Reply:
    """An Anthropic message whose text is the trace context and baggage the upstream received."""
    received: Final = {name: request.headers.get(name) for name in ("traceparent", "tracestate", "baggage")}
    return Reply(
        body=json.dumps(
            {
                "id": "msg_" + uuid.uuid4().hex,
                "type": "message",
                "role": "assistant",
                "model": MESSAGE["model"],
                "content": [{"type": "text", "text": json.dumps(received)}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 3, "output_tokens": 2},
            }
        ).encode()
    )


def _with_relays(config: Path, upstream: str, environment_variables: Mapping[str, str]) -> Path:
    settings: Final = yaml.safe_load(config.read_text())
    relays: Final = [
        {"path": "/relay/forward", "forward_headers": True},
        {"path": "/relay/plain", "forward_headers": False},
        {"path": "/relay/preserve", "forward_headers": True, "preserve_trace_context": True},
        {"path": "/relay/forward-configured", "forward_headers": True, "headers": dict(CONFIGURED_TRACE_CONTEXT)},
        {"path": "/relay/plain-configured", "forward_headers": False, "headers": dict(CONFIGURED_TRACE_CONTEXT)},
    ]
    general: Final = {
        **settings["general_settings"],
        "pass_through_endpoints": [{**relay, "target": upstream + "/v1/messages", "auth": True} for relay in relays],
        "plugins": [{"name": "echo", "url": upstream}],
    }
    variables: Final = {**settings.get("environment_variables", {}), **environment_variables}
    config.write_text(yaml.safe_dump({**settings, "general_settings": general, "environment_variables": variables}))
    return config


@pytest.fixture(
    scope="module",
    params=[("true", "environment"), ("false", "environment"), ("true", "config")],
    ids=["ignoring", "propagating", "ignoring-from-config"],
)
def rig(
    request: pytest.FixtureRequest,
    audit_sinks: SpanSinks,
    otel_audit_config: AuditConfigWriter,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Rig]:
    setting, source = request.param
    flag: Final = {"OTEL_IGNORE_CONTEXT_PROPAGATION": setting}
    directory: Final = tmp_path_factory.mktemp("context-propagation")
    with gateway_from_environment() as base, wire_server(_echo_trace_context) as upstream:
        environment: Final = {
            "LITELLM_OTEL_V2": "true",
            "ANTHROPIC_API_BASE": upstream.url,
            "ANTHROPIC_API_KEY": "synthetic-provider-key",
            **(flag if source == "environment" else {}),
        }
        config: Final = _with_relays(otel_audit_config(directory, {}), upstream.url, flag if source == "config" else {})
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


def _is_sdk_tool_call(span: Span, tool: str) -> bool:
    """The MCP SDK's server span for a ``tools/call``, not the proxy's client span of the same name."""
    return span["kind"] == SERVER and span["name"] == f"tools/call {tool}"


def _sent_upstream(response: httpx.Response) -> Mapping[str, str | None]:
    return json.loads(response.json()["content"][0]["text"])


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
        sessions: Final = eventually(
            lambda: rig.proxy.rows('SELECT session_id FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s', (call_id,)),
            lambda rows: len(rows) == 1,
            seconds=70,
        )

    request_spans: Final = _request_spans(spans, call_id)
    names: Final = sorted(span["name"] for span in request_spans)
    (server,) = (span for span in request_spans if span["kind"] == SERVER)
    assert (server["parent_span_id"] == "") is rig.ignores, server
    assert (server["trace_id"] == caller_trace_id) is not rig.ignores, server
    assert any(_is_model_call(span) for span in request_spans), names
    assert (spans_for_trace(spans, caller_trace_id) == ()) is rig.ignores, names
    assert sessions[0]["session_id"] == (server["trace_id"] if rig.ignores else caller_trace_id), sessions


def test_a_proxy_ignoring_propagation_takes_neither_span_attributes_nor_the_session_id_from_the_callers_baggage(
    rig: Rig, audit_sinks: SpanSinks
) -> None:
    caller_team: Final = "team-from-caller-" + uuid.uuid4().hex
    caller_session: Final = "session-from-caller-" + uuid.uuid4().hex
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model()
        start, _ = recorded_spans(audit_sinks.operator)
        response: Final = rig.proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": f"whose baggage {uuid.uuid4().hex}"}]},
            headers={"baggage": f"litellm.team.id={caller_team},session.id={caller_session}"},
        )
        assert response.status_code == 200, response.text
        call_id: Final = response.headers["x-litellm-call-id"]
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.operator, start)[1],
            lambda seen: any(_is_model_call(span) for span in _request_spans(seen, call_id)),
            seconds=60,
            return_last_on_timeout=True,
        )
        sessions: Final = eventually(
            lambda: rig.proxy.rows('SELECT session_id FROM "LiteLLM_SpendLogs" WHERE litellm_call_id=%s', (call_id,)),
            lambda rows: len(rows) == 1,
            seconds=70,
        )

    request_spans: Final = _request_spans(spans, call_id)
    (server,) = (span for span in request_spans if span["kind"] == SERVER)
    stamped: Final = [
        span["name"] for span in request_spans if span["attributes"].get("litellm.team.id") == caller_team
    ]
    conversations: Final = {
        span["attributes"].get("gen_ai.conversation.id") for span in request_spans if _is_model_call(span)
    }
    assert any(_is_model_call(span) for span in request_spans), sorted(span["name"] for span in request_spans)
    assert (stamped == []) is rig.ignores, stamped
    assert (server["attributes"].get("litellm.team.id") == caller_team) is not rig.ignores, server["attributes"]
    assert (sessions[0]["session_id"] == caller_session) is not rig.ignores, sessions
    assert (conversations == {caller_session}) is not rig.ignores, conversations


@pytest.mark.parametrize("route", ["/relay/forward", "/relay/plain", "/anthropic/v1/messages"])
def test_a_relay_sends_the_proxy_trace_upstream_without_the_callers_tracestate_or_baggage_when_ignoring_propagation(
    rig: Rig, route: str
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    response: Final = rig.proxy.request(
        "POST",
        route,
        MESSAGE,
        headers={
            "traceparent": _caller_traceparent(caller_trace_id),
            "tracestate": CALLER_STATE,
            "baggage": CALLER_BAGGAGE,
        },
    )
    assert response.status_code == 200, response.text

    sent: Final = _sent_upstream(response)
    _, sent_trace, sent_span, _ = str(sent["traceparent"]).split("-")
    proxy_trace: Final = response.headers["traceresponse"].split("-")[1]
    assert sent_trace == proxy_trace, (sent, response.headers["traceresponse"])
    assert sent_span != CALLER_SPAN, sent
    assert (sent_trace == caller_trace_id) is not rig.ignores, sent
    assert sent["tracestate"] == (None if rig.ignores else CALLER_STATE), sent
    assert sent["baggage"] == (None if rig.ignores or route == "/relay/plain" else CALLER_BAGGAGE), sent


@pytest.mark.parametrize(
    "route, x_pass",
    [("/relay/preserve", None), ("/relay/forward", "own"), ("/relay/plain", "another")],
    ids=["preserve_trace_context", "x-pass-traceparent-the-callers-own", "x-pass-traceparent-another-trace"],
)
def test_a_relay_sends_the_trace_a_route_or_caller_chose_upstream_unchanged_when_ignoring_propagation(
    rig: Rig, route: str, x_pass: str | None
) -> None:
    caller_trace_id: Final = uuid.uuid4().hex
    caller: Final = _caller_traceparent(caller_trace_id)
    explicit: Final = {None: None, "own": caller, "another": _caller_traceparent(uuid.uuid4().hex)}[x_pass]
    chosen: Final = (
        {}
        if explicit is None
        else {
            "x-pass-traceparent": explicit,
            "x-pass-tracestate": "vendor=explicit",
            "x-pass-baggage": "tenant=explicit",
        }
    )
    response: Final = rig.proxy.request(
        "POST",
        route,
        MESSAGE,
        headers={"traceparent": caller, "tracestate": CALLER_STATE, "baggage": CALLER_BAGGAGE, **chosen},
    )
    assert response.status_code == 200, response.text

    sent: Final = _sent_upstream(response)
    callers_baggage: Final = None if rig.ignores else CALLER_BAGGAGE
    if rig.ignores or x_pass != "own":
        assert sent == {
            "traceparent": explicit or caller,
            "tracestate": CALLER_STATE if explicit is None else "vendor=explicit",
            "baggage": callers_baggage if explicit is None else "tenant=explicit",
        }, sent
    else:
        assert str(sent["traceparent"]).split("-")[1] == caller_trace_id, sent
        assert sent["baggage"] == "tenant=explicit", sent


@pytest.mark.parametrize("route", ["/relay/forward-configured", "/relay/plain-configured"])
def test_a_relay_sends_the_trace_context_its_route_configures_even_when_the_caller_sends_the_same_one(
    rig: Rig, route: str
) -> None:
    response: Final = rig.proxy.request("POST", route, MESSAGE, headers=dict(CONFIGURED_TRACE_CONTEXT))
    assert response.status_code == 200, response.text

    sent: Final = _sent_upstream(response)
    if rig.ignores:
        assert sent == dict(CONFIGURED_TRACE_CONTEXT), sent
    else:
        _, sent_trace, sent_span, _ = str(sent["traceparent"]).split("-")
        assert (sent_trace, sent_span != CALLER_SPAN) == (CONFIGURED_TRACE_ID, True), sent
        assert (sent["tracestate"], sent["baggage"]) == (CALLER_STATE, CALLER_BAGGAGE), sent


def test_the_plugin_proxy_sends_the_proxy_trace_in_place_of_the_callers_only_while_ignoring_its_propagation(
    rig: Rig,
) -> None:
    response: Final = rig.proxy.request(
        "POST", "/plugin-proxy/echo/v1/messages", MESSAGE, headers=dict(CONFIGURED_TRACE_CONTEXT)
    )
    assert response.status_code == 200, response.text

    sent: Final = _sent_upstream(response)
    if rig.ignores:
        proxy_trace: Final = response.headers["traceresponse"].split("-")[1]
        assert str(sent["traceparent"]).split("-")[1] == proxy_trace, (sent, response.headers["traceresponse"])
        assert (sent["tracestate"], sent["baggage"]) == (None, None), sent
    else:
        assert sent == dict(CONFIGURED_TRACE_CONTEXT), sent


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


def test_mcp_sdk_spans_join_the_meta_trace_and_take_its_baggage_only_when_propagating(
    rig: Rig, audit_sinks: SpanSinks
) -> None:
    meta_trace_id: Final = uuid.uuid4().hex
    with mcp_peer() as peer, rig.proxy.scenario() as scenario:
        identity: Final = register_mcp(scenario, peer, "ctx" + uuid.uuid4().hex[:12])
        key: Final = scenario.key(object_permission={"mcp_servers": [identity]})
        add: Final = tool_names(rig.proxy, key, identity)["add"]
        start, _ = recorded_spans(audit_sinks.operator)
        response: Final = rig.proxy.client.post(
            "/mcp",
            headers={"x-litellm-api-key": key, "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": add,
                    "arguments": {"a": 1, "b": 2},
                    "_meta": {
                        "traceparent": _caller_traceparent(meta_trace_id),
                        "baggage": "litellm.team.id=team-from-meta",
                    },
                },
            },
        )
        assert response.status_code == 200 and '"text":"3"' in response.text.replace(" ", ""), response.text
        spans: Final = eventually(
            lambda: recorded_spans(audit_sinks.operator, start)[1],
            lambda seen: any(_is_sdk_tool_call(span, add) for span in seen),
            seconds=60,
            return_last_on_timeout=True,
        )

    (sdk,) = (span for span in spans if _is_sdk_tool_call(span, add))
    assert (sdk["trace_id"] == meta_trace_id) is not rig.ignores, sdk
    assert (spans_for_trace(spans, meta_trace_id) == ()) is rig.ignores, sorted(span["name"] for span in spans)
    assert (sdk["attributes"].get("litellm.team.id") == "team-from-meta") is not rig.ignores, sdk["attributes"]
