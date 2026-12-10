"""An operator who trusts their MCP clients can have tool call and tool listing spans join the trace the client
names in ``params._meta.traceparent``; without that opt-in the spans stay in the gateway's own request trace."""

import uuid
from collections.abc import Callable, Iterator
from typing import Final, cast

import pytest
from integration._support.client import Gateway, gateway_from_environment, held
from integration._support.mcp import JsonRpc, McpCaller, echo_tool, register_mcp, scripted_peer
from integration._support.otlp_sink import AuditConfigWriter, Span, SpanSinks, recorded_spans, spans_for_trace
from integration._support.process import owned_proxy_process

SERVER_KIND: Final = 2
CLIENT_KIND: Final = 3
OPT_IN: Final = "LITELLM_OTEL_MCP_PARENT_TO_META_TRACEPARENT"
opted_in: Final = pytest.mark.parametrize("traced_proxy", [True], indirect=True)
not_opted_in: Final = pytest.mark.parametrize("traced_proxy", [False], indirect=True)
MESSAGES: Final = pytest.mark.parametrize("method", ["tools/call", "tools/list"])


def _is_transport(span: Span) -> bool:
    return span["kind"] == SERVER_KIND and str(span["name"]).startswith("POST ")


def _is_message(method: str) -> Callable[[Span], bool]:
    def matches(span: Span) -> bool:
        return span["kind"] == CLIENT_KIND and str(span["name"]).split(" ")[0] == method

    return matches


def _traceparent(trace_id: str, span_id: str, flags: str = "01") -> str:
    return f"00-{trace_id}-{span_id}-{flags}"


def _trace(url: str, trace_id: str) -> tuple[Span, ...]:
    return spans_for_trace(recorded_spans(url)[1], trace_id)


def _settled(url: str, trace_id: str, *finished: Callable[[Span], bool]) -> tuple[Span, ...]:
    held(
        lambda: _trace(url, trace_id),
        lambda spans: all(any(done(span) for span in spans) for done in finished),
        holding=3,
        seconds=40,
    )
    return _trace(url, trace_id)


def _send(caller: McpCaller, method: str, alias: str, meta: JsonRpc | None) -> None:
    arguments: Final = {"name": f"{alias}-echo", "arguments": {"note": "hi"}} if method == "tools/call" else {}
    answered: Final = caller.rpc(method, {**arguments, **({"_meta": meta} if meta is not None else {})})
    assert answered.status_code == 200, answered.text
    assert '"error"' not in answered.text, answered.text


@pytest.fixture(scope="module")
def traced_proxy(
    request: pytest.FixtureRequest,
    otel_audit_config: AuditConfigWriter,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("mcp-meta-traceparent")
    with (
        gateway_from_environment() as gateway,
        owned_proxy_process(
            gateway,
            directory,
            {
                "LITELLM_OTEL_V2": "1",
                "OTEL_BSP_SCHEDULE_DELAY": "300",
                **({OPT_IN: "true"} if cast("bool", request.param) else {}),
            },
            config=otel_audit_config(directory, {"callbacks": ["otel"]}),
            workers=2,
        ) as owned,
    ):
        yield owned.gateway


@opted_in
@MESSAGES
def test_an_opted_in_gateway_parents_the_mcp_span_under_the_clients_trace(
    method: str, traced_proxy: Gateway, audit_sinks: SpanSinks
) -> None:
    alias: Final = f"metamcp{uuid.uuid4().hex[:8]}"
    request_trace: Final = uuid.uuid4().hex
    client_trace: Final = uuid.uuid4().hex
    client_span: Final = uuid.uuid4().hex[:16]
    with scripted_peer(echo_tool("echo")) as peer, traced_proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        caller: Final = McpCaller(
            traced_proxy, key, "mcp", alias, headers={"traceparent": _traceparent(request_trace, uuid.uuid4().hex[:16])}
        )
        _send(caller, method, alias, {"traceparent": _traceparent(client_trace, client_span)})
        in_client_trace: Final = _settled(audit_sinks.operator, client_trace, _is_message(method))
        in_request_trace: Final = _settled(audit_sinks.operator, request_trace, _is_transport)

    assert [span["parent_span_id"] for span in in_client_trace if _is_message(method)(span)] == [client_span]
    assert [span["name"] for span in in_request_trace if _is_message(method)(span)] == []
    assert [span["name"] for span in in_client_trace if _is_transport(span)] == []


@not_opted_in
@MESSAGES
def test_a_default_gateway_keeps_the_mcp_span_in_its_own_request_trace(
    method: str, traced_proxy: Gateway, audit_sinks: SpanSinks
) -> None:
    alias: Final = f"metamcp{uuid.uuid4().hex[:8]}"
    request_trace: Final = uuid.uuid4().hex
    client_trace: Final = uuid.uuid4().hex
    with scripted_peer(echo_tool("echo")) as peer, traced_proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        caller: Final = McpCaller(
            traced_proxy, key, "mcp", alias, headers={"traceparent": _traceparent(request_trace, uuid.uuid4().hex[:16])}
        )
        _send(caller, method, alias, {"traceparent": _traceparent(client_trace, uuid.uuid4().hex[:16])})
        in_request_trace: Final = _settled(audit_sinks.operator, request_trace, _is_transport, _is_message(method))

    assert len([span for span in in_request_trace if _is_message(method)(span)]) == 1
    assert [span["name"] for span in _trace(audit_sinks.operator, client_trace) if _is_message(method)(span)] == []


@opted_in
@pytest.mark.parametrize(
    "meta",
    [None, {}, {"traceparent": "not-a-traceparent"}, {"traceparent": _traceparent("0" * 32, "0" * 16)}],
    ids=["no-meta", "empty-meta", "malformed", "all-zero"],
)
def test_an_opted_in_gateway_keeps_the_mcp_span_in_its_own_trace_without_a_usable_client_trace(
    meta: JsonRpc | None, traced_proxy: Gateway, audit_sinks: SpanSinks
) -> None:
    alias: Final = f"metamcp{uuid.uuid4().hex[:8]}"
    request_trace: Final = uuid.uuid4().hex
    with scripted_peer(echo_tool("echo")) as peer, traced_proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        caller: Final = McpCaller(
            traced_proxy, key, "mcp", alias, headers={"traceparent": _traceparent(request_trace, uuid.uuid4().hex[:16])}
        )
        _send(caller, "tools/call", alias, meta)
        in_request_trace: Final = _settled(
            audit_sinks.operator, request_trace, _is_transport, _is_message("tools/call")
        )

    transport: Final = next(span for span in in_request_trace if _is_transport(span))
    message: Final = next(span for span in in_request_trace if _is_message("tools/call")(span))
    assert message["parent_span_id"] == transport["span_id"]


@opted_in
def test_an_opted_in_gateway_drops_the_mcp_span_a_client_marked_unsampled(
    traced_proxy: Gateway, audit_sinks: SpanSinks
) -> None:
    alias: Final = f"metamcp{uuid.uuid4().hex[:8]}"
    request_trace: Final = uuid.uuid4().hex
    client_trace: Final = uuid.uuid4().hex
    with scripted_peer(echo_tool("echo")) as peer, traced_proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        caller: Final = McpCaller(
            traced_proxy, key, "mcp", alias, headers={"traceparent": _traceparent(request_trace, uuid.uuid4().hex[:16])}
        )
        _send(caller, "tools/call", alias, {"traceparent": _traceparent(client_trace, uuid.uuid4().hex[:16], "00")})
        in_request_trace: Final = _settled(audit_sinks.operator, request_trace, _is_transport)

    assert [span["name"] for span in in_request_trace if _is_message("tools/call")(span)] == []
    assert _trace(audit_sinks.operator, client_trace) == ()
