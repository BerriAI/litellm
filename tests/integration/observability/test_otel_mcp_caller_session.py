"""A caller that sends the same session header on its model calls and its MCP requests finds both under one session
in the tracing backend, so every span an MCP request exports has to carry that session, and only for a caller the
proxy admitted."""

import gzip
import json
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, cast

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment, held
from integration._support.mcp import INITIALIZE, EntryPoint, McpCaller, echo_tool, register_mcp, scripted_peer
from integration._support.otlp_sink import AuditConfigWriter, Span, SpanSinks, recorded_spans, spans_for_trace
from integration._support.process import OwnedProxy, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

SESSION: Final = "session.id"
CONVERSATION: Final = "gen_ai.conversation.id"
MCP_SESSION: Final = "mcp.session.id"
OPERATION: Final = "gen_ai.operation.name"
SERVER_KIND: Final = 2
CLIENT_KIND: Final = 3
CHAT_COMPLETION: Final = {
    "id": "chatcmpl-mcp-caller-session",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
}
SESSION_HEADERS: Final = ("x-litellm-session-id", "langfuse_session_id", "x-claude-code-session-id")
MODERN_PROTOCOL: Final = "2026-07-28"
_CONFIG: Final = TypeAdapter(dict[str, JsonValue])
on_every_backend: Final = pytest.mark.parametrize("traced_proxy", ["langfuse_otel", "otel"], indirect=True)
on_langfuse: Final = pytest.mark.parametrize("traced_proxy", ["langfuse_otel"], indirect=True)
on_a_collector: Final = pytest.mark.parametrize("traced_proxy", ["otel"], indirect=True)


def _session() -> str:
    return f"sess-{uuid.uuid4().hex}"


def _traced(caller: McpCaller) -> tuple[McpCaller, str]:
    trace_id: Final = uuid.uuid4().hex
    return (
        replace(caller, headers={**caller.headers, "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01"}),
        trace_id,
    )


def _is_transport(span: Span) -> bool:
    return span["kind"] == SERVER_KIND and str(span["name"]).startswith("POST ")


def _is_tool_call(span: Span) -> bool:
    return span["kind"] == CLIENT_KIND and str(span["name"]).startswith("tools/call ")


def _is_model_call(span: Span) -> bool:
    return OPERATION in span["attributes"] and not str(span["name"]).startswith("tools/")


def _is_tool_listing(span: Span) -> bool:
    return span["kind"] == CLIENT_KIND and str(span["name"]) == "tools/list"


def _settled(url: str, trace_id: str, *finished: Callable[[Span], bool]) -> tuple[Span, ...]:
    def trace() -> tuple[Span, ...]:
        return spans_for_trace(recorded_spans(url)[1], trace_id)

    held(trace, lambda spans: all(any(done(span) for span in spans) for done in finished), holding=3, seconds=40)
    return trace()


def _sessions(spans: tuple[Span, ...], *selected: Callable[[Span], bool]) -> list[JsonValue]:
    return [span["attributes"].get(SESSION) for span in spans if any(select(span) for select in selected)]


def _attribute_names(spans: tuple[Span, ...]) -> Iterator[tuple[JsonValue, str]]:
    for span in spans:
        for name in span["attributes"]:
            yield span["name"], name


def _identities(spans: tuple[Span, ...], selected: Callable[[Span], bool]) -> list[tuple[JsonValue, JsonValue]]:
    return [(span["attributes"].get(SESSION), span["attributes"].get(CONVERSATION)) for span in spans if selected(span)]


@contextmanager
def _booted(directory: Path, config: Path, environment: Mapping[str, str]) -> Iterator[OwnedProxy]:
    with (
        gateway_from_environment() as gateway,
        owned_proxy_process(
            gateway,
            directory,
            {"LITELLM_OTEL_V2": "1", "OTEL_BSP_SCHEDULE_DELAY": "300", **environment},
            config=config,
            workers=2,
        ) as owned,
    ):
        yield owned


@pytest.fixture(scope="module")
def provider() -> Iterator[Wire]:
    def reply(_request: Request) -> Reply:
        return Reply(body=json.dumps(CHAT_COMPLETION).encode())

    with wire_server(reply) as wire:
        yield wire


@pytest.fixture(scope="module")
def tool_calling_provider() -> Iterator[Wire]:
    def reply(request: Request) -> Reply:
        body: Final = json.loads(request.body)
        if any(message.get("role") == "tool" for message in body["messages"]):
            return Reply(body=json.dumps(CHAT_COMPLETION).encode())
        call: Final = {
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": body["tools"][0]["function"]["name"], "arguments": json.dumps({"note": "hi"})},
        }
        message: Final = {"role": "assistant", "content": None, "tool_calls": [call]}
        choice: Final = {"index": 0, "message": message, "finish_reason": "tool_calls"}
        return Reply(body=json.dumps({**CHAT_COMPLETION, "choices": [choice]}).encode())

    with wire_server(reply) as wire:
        yield wire


@pytest.fixture(scope="module")
def langsmith_runs() -> Iterator[Wire]:
    with wire_server(lambda _request: Reply(status=202, body=b"{}")) as wire:
        yield wire


@pytest.fixture(scope="module")
def langsmith_proxy(
    langsmith_runs: Wire, otel_audit_config: AuditConfigWriter, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("mcp-caller-session-langsmith")
    with _booted(
        directory,
        otel_audit_config(directory, {"callbacks": ["langsmith"]}),
        {
            "LANGSMITH_API_KEY": "-".join(("lsv2", "synthetic", uuid.uuid4().hex)),
            "LANGSMITH_PROJECT": "mcp-caller-session",
            "LANGSMITH_BASE_URL": langsmith_runs.url,
            "DEFAULT_FLUSH_INTERVAL_SECONDS": "1",
        },
    ) as owned:
        yield owned.gateway


def _unzipped(body: bytes) -> bytes:
    return gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body


def _batch_runs(request: Request) -> tuple[Mapping[str, JsonValue], ...]:
    if request.method != "POST" or not request.target.endswith("/runs/batch"):
        return ()
    return tuple(json.loads(_unzipped(request.body)).get("post", []))


@dataclass
class _LangsmithRuns:
    wire: Wire
    posted: tuple[Mapping[str, JsonValue], ...] = ()

    def mcp_runs(self, alias: str) -> tuple[Mapping[str, JsonValue], ...]:
        self.posted = sum((_batch_runs(request) for request in self.wire.drain()), self.posted)
        return tuple(
            run
            for run in self.posted
            if alias in json.dumps(run)
            and cast("Mapping[str, JsonValue]", run["inputs"]).get("call_type") in ("list_mcp_tools", "call_mcp_tool")
        )


@pytest.fixture(scope="module")
def traced_proxy(
    request: pytest.FixtureRequest,
    audit_sinks: SpanSinks,
    otel_audit_config: AuditConfigWriter,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[Gateway, str]]:
    callback: Final = cast("str", request.param)
    directory: Final = tmp_path_factory.mktemp("mcp-caller-session")
    with _booted(
        directory,
        otel_audit_config(directory, {"callbacks": [callback]}),
        _langfuse_environment(audit_sinks) if callback == "langfuse_otel" else {},
    ) as owned:
        yield owned.gateway, callback


@pytest.fixture(scope="module")
def modern_proxy(
    audit_sinks: SpanSinks, otel_audit_config: AuditConfigWriter, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("mcp-caller-session-modern")
    config: Final = otel_audit_config(directory, {"callbacks": ["langfuse_otel"]})
    written: Final = _CONFIG.validate_python(yaml.safe_load(config.read_text()))
    general: Final = _CONFIG.validate_python(written.get("general_settings", {}))
    config.write_text(
        yaml.safe_dump(
            {**written, "general_settings": {**general, "mcp_advertised_versions": ["2025-11-25", MODERN_PROTOCOL]}}
        )
    )
    with _booted(directory, config, _langfuse_environment(audit_sinks)) as owned:
        yield owned.gateway


def _langfuse_environment(audit_sinks: SpanSinks) -> dict[str, str]:
    return {
        "LANGFUSE_HOST": audit_sinks.operator,
        "LANGFUSE_PUBLIC_KEY": "-".join(("pk", "lf", uuid.uuid4().hex)),
        "LANGFUSE_SECRET_KEY": "-".join(("sk", "lf", uuid.uuid4().hex)),
    }


@pytest.mark.parametrize("header", SESSION_HEADERS)
def test_an_mcp_request_on_the_modern_protocol_carries_the_callers_session(
    header: str, modern_proxy: Gateway, audit_sinks: SpanSinks
) -> None:
    session: Final = _session()
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    with scripted_peer(echo_tool("echo")) as peer, modern_proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        caller: Final = McpCaller(
            modern_proxy, key, "mcp", alias, headers={header: session}, protocol_version=MODERN_PROTOCOL
        )
        listing, listing_trace = _traced(caller)
        assert listing.list_tools().error is None
        calling, calling_trace = _traced(caller)
        outcome: Final = calling.call(f"{alias}-echo", {"note": "hi"})
        assert outcome.error is None, outcome.raw
        listed_spans: Final = _settled(audit_sinks.operator, listing_trace, _is_transport, _is_tool_listing)
        called_spans: Final = _settled(audit_sinks.operator, calling_trace, _is_transport, _is_tool_call)

    assert _sessions(listed_spans, _is_transport, _is_tool_listing) == [session, session]
    assert _identities(called_spans, _is_tool_call) == [(session, session)]
    assert _sessions(called_spans, _is_transport) == [session]


@on_langfuse
@pytest.mark.parametrize("header", SESSION_HEADERS)
@pytest.mark.parametrize("entry", ["mcp", "server_mcp"])
def test_every_span_of_an_mcp_request_carries_the_callers_session(
    entry: EntryPoint, header: str, traced_proxy: tuple[Gateway, str], audit_sinks: SpanSinks
) -> None:
    proxy, _ = traced_proxy
    session: Final = _session()
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    with scripted_peer(echo_tool("echo")) as peer, proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        caller: Final = McpCaller(proxy, key, entry, alias, headers={header: session})
        opening, opening_trace = _traced(caller)
        opened: Final = opening.rpc("initialize", INITIALIZE)
        assert opened.status_code == 200, opened.text
        listing, listing_trace = _traced(caller)
        assert listing.list_tools().error is None
        calling, calling_trace = _traced(caller)
        outcome: Final = calling.call(f"{alias}-echo", {"note": "hi"})
        assert outcome.error is None, outcome.raw
        opened_spans: Final = _settled(audit_sinks.operator, opening_trace, _is_transport)
        listed_spans: Final = _settled(audit_sinks.operator, listing_trace, _is_transport, _is_tool_listing)
        called_spans: Final = _settled(audit_sinks.operator, calling_trace, _is_transport, _is_tool_call)

    assert _sessions(opened_spans, _is_transport) == [session]
    assert _sessions(listed_spans, _is_transport, _is_tool_listing) == [session, session]
    assert _sessions(called_spans, _is_transport, _is_tool_call) == [session, session]
    tool_call: Final = next(span for span in called_spans if _is_tool_call(span))
    assert tool_call["attributes"].get(CONVERSATION) == session
    assert tool_call["attributes"].get(MCP_SESSION) != session


@on_every_backend
@pytest.mark.parametrize(
    "headers",
    [
        ("x-litellm-session-id",),
        ("langfuse_session_id",),
        ("baggage",),
        ("x-litellm-trace-id",),
        ("x-litellm-trace-id", "x-litellm-session-id"),
        ("x-litellm-session-id", "langfuse_session_id"),
    ],
    ids="+".join,
)
def test_an_mcp_request_lands_in_the_session_of_the_model_call_sent_with_the_same_headers(
    headers: tuple[str, ...], traced_proxy: tuple[Gateway, str], provider: Wire, audit_sinks: SpanSinks
) -> None:
    proxy, _ = traced_proxy
    named: Final = {header: _session() for header in headers}
    sent: Final = {header: f"session.id={value}" if header == "baggage" else value for header, value in named.items()}
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    model_trace: Final = uuid.uuid4().hex
    with scripted_peer(echo_tool("echo")) as peer, proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=provider.url + "/v1")
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        answered: Final = proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "hi"}]},
            key=key,
            headers={**sent, "traceparent": f"00-{model_trace}-{uuid.uuid4().hex[:16]}-01"},
        )
        assert answered.status_code == 200, answered.text
        listing, listing_trace = _traced(McpCaller(proxy, key, "mcp", alias, headers=sent))
        assert listing.list_tools().error is None
        calling, calling_trace = _traced(McpCaller(proxy, key, "mcp", alias, headers=sent))
        outcome: Final = calling.call(f"{alias}-echo", {"note": "hi"})
        assert outcome.error is None, outcome.raw
        model_spans: Final = _settled(audit_sinks.operator, model_trace, _is_transport, _is_model_call)
        listed_spans: Final = _settled(audit_sinks.operator, listing_trace, _is_transport, _is_tool_listing)
        called_spans: Final = _settled(audit_sinks.operator, calling_trace, _is_transport, _is_tool_call)

    model_call: Final = _identities(model_spans, _is_model_call)
    model_request: Final = _sessions(model_spans, _is_transport)
    assert len(model_call) == 1 and model_call[0][1] in named.values(), model_call
    assert _identities(called_spans, _is_tool_call) == model_call
    assert _sessions(called_spans, _is_transport) == model_request
    assert _sessions(listed_spans, _is_transport, _is_tool_listing) == model_request * 2


@on_every_backend
def test_an_mcp_request_without_a_session_header_exports_no_session(
    traced_proxy: tuple[Gateway, str], audit_sinks: SpanSinks
) -> None:
    proxy, _ = traced_proxy
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    with scripted_peer(echo_tool("echo")) as peer, proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        calling, trace_id = _traced(McpCaller(proxy, key, "mcp", alias))
        outcome: Final = calling.call(f"{alias}-echo", {"note": "hi"})
        assert outcome.error is None, outcome.raw
        spans: Final = _settled(audit_sinks.operator, trace_id, _is_transport, _is_tool_call)

    assert [(span, name) for span, name in _attribute_names(spans) if name in (SESSION, CONVERSATION)] == []


@on_every_backend
def test_a_rejected_mcp_request_cannot_name_a_session_or_a_user(
    traced_proxy: tuple[Gateway, str], audit_sinks: SpanSinks
) -> None:
    proxy, _ = traced_proxy
    session: Final = _session()
    user: Final = f"user-{uuid.uuid4().hex}"
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    with scripted_peer(echo_tool("echo")) as peer, proxy.scenario() as scenario:
        register_mcp(scenario, peer, alias)
        rejected, trace_id = _traced(
            McpCaller(
                proxy,
                "-".join(("sk", "unknown", uuid.uuid4().hex)),
                "server_mcp",
                alias,
                headers={
                    "x-litellm-session-id": session,
                    "langfuse_session_id": session,
                    "langfuse_trace_user_id": user,
                },
            )
        )
        refused: Final = rejected.rpc("tools/call", {"name": f"{alias}-echo", "arguments": {"note": "hi"}})
        assert refused.status_code == 401, refused.text
        spans: Final = _settled(audit_sinks.operator, trace_id, _is_transport)

    exported: Final = str([span["attributes"] for span in spans])
    assert session not in exported
    assert user not in exported


@on_langfuse
def test_an_upstream_credential_header_named_like_a_session_header_never_reaches_a_span(
    traced_proxy: tuple[Gateway, str], audit_sinks: SpanSinks
) -> None:
    proxy, _ = traced_proxy
    credential: Final = "-".join(("upstream", "credential", uuid.uuid4().hex))
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    with scripted_peer(echo_tool("echo")) as peer, proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        caller: Final = McpCaller(proxy, key, "mcp", alias, headers={f"x-mcp-{alias}-session-id": credential})
        listing, listing_trace = _traced(caller)
        assert listing.list_tools().error is None
        calling, calling_trace = _traced(caller)
        outcome: Final = calling.call(f"{alias}-echo", {"note": "hi"})
        assert outcome.error is None, outcome.raw
        listed_spans: Final = _settled(audit_sinks.operator, listing_trace, _is_transport, _is_tool_listing)
        called_spans: Final = _settled(audit_sinks.operator, calling_trace, _is_transport, _is_tool_call)

    exported: Final = str([span["attributes"] for span in (*listed_spans, *called_spans)])
    assert credential not in exported
    assert _sessions(called_spans, _is_transport, _is_tool_call) == [None, None]


@on_langfuse
@pytest.mark.parametrize("header", SESSION_HEADERS)
def test_mcp_tools_run_inside_a_model_request_carry_the_callers_session(
    header: str, traced_proxy: tuple[Gateway, str], tool_calling_provider: Wire, audit_sinks: SpanSinks
) -> None:
    proxy, _ = traced_proxy
    session: Final = _session()
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    trace_id: Final = uuid.uuid4().hex
    gateway_tools: Final = {
        "type": "mcp",
        "server_url": "litellm_proxy",
        "server_label": "litellm",
        "require_approval": "never",
    }
    with scripted_peer(echo_tool("echo")) as peer, proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=tool_calling_provider.url + "/v1")
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        answered: Final = proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "hi"}], "tools": [gateway_tools]},
            key=key,
            headers={header: session, "traceparent": f"00-{trace_id}-{uuid.uuid4().hex[:16]}-01"},
        )
        assert answered.status_code == 200, answered.text
        spans: Final = _settled(audit_sinks.operator, trace_id, _is_transport, _is_tool_listing, _is_tool_call)

    assert _sessions(spans, _is_tool_listing) == [session]
    assert _sessions(spans, _is_tool_call) == [session]


@pytest.mark.parametrize("header", ["x-litellm-session-id", "x-claude-code-session-id"])
def test_mcp_runs_sent_to_langsmith_never_name_the_callers_session_as_a_langsmith_session(
    header: str, langsmith_proxy: Gateway, langsmith_runs: Wire, tool_calling_provider: Wire
) -> None:
    session: Final = _session()
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    gateway_tools: Final = {
        "type": "mcp",
        "server_url": "litellm_proxy",
        "server_label": "litellm",
        "require_approval": "never",
    }
    delivered: Final = _LangsmithRuns(langsmith_runs)
    with scripted_peer(echo_tool("echo")) as peer, langsmith_proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=tool_calling_provider.url + "/v1")
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        caller: Final = McpCaller(langsmith_proxy, key, "mcp", alias, headers={header: session})
        assert caller.list_tools().error is None
        outcome: Final = caller.call(f"{alias}-echo", {"note": "hi"})
        assert outcome.error is None, outcome.raw
        answered: Final = langsmith_proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "hi"}], "tools": [gateway_tools]},
            key=key,
            headers={header: session},
        )
        assert answered.status_code == 200, answered.text

        runs: Final = eventually(
            lambda: delivered.mcp_runs(alias),
            lambda found: (
                sorted(cast("Mapping[str, JsonValue]", run["inputs"])["call_type"] for run in found)
                == ["call_mcp_tool", "call_mcp_tool", "list_mcp_tools", "list_mcp_tools"]
            ),
            seconds=60,
        )

    assert [run.get("session_id") for run in runs] == [None, None, None, None]


def test_a_tool_listing_whose_only_session_is_baggage_sends_langsmith_no_session(
    langsmith_proxy: Gateway, langsmith_runs: Wire
) -> None:
    session: Final = _session()
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    delivered: Final = _LangsmithRuns(langsmith_runs)
    with scripted_peer(echo_tool("echo")) as peer, langsmith_proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        caller: Final = McpCaller(langsmith_proxy, key, "mcp", alias, headers={"baggage": f"session.id={session}"})
        assert caller.list_tools().error is None

        runs: Final = eventually(
            lambda: delivered.mcp_runs(alias),
            lambda found: (
                [cast("Mapping[str, JsonValue]", run["inputs"])["call_type"] for run in found] == ["list_mcp_tools"]
            ),
            seconds=60,
        )

    assert [run.get("session_id") for run in runs] == [None]


def test_a_session_header_the_server_forwards_upstream_never_reaches_langsmith_as_a_session(
    langsmith_proxy: Gateway, langsmith_runs: Wire
) -> None:
    session: Final = _session()
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    delivered: Final = _LangsmithRuns(langsmith_runs)
    with scripted_peer(echo_tool("echo")) as peer, langsmith_proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias, extra_headers=["x-litellm-session-id"])
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        caller: Final = McpCaller(langsmith_proxy, key, "mcp", alias, headers={"x-litellm-session-id": session})
        assert caller.list_tools().error is None
        outcome: Final = caller.call(f"{alias}-echo", {"note": "hi"})
        assert outcome.error is None, outcome.raw

        runs: Final = eventually(
            lambda: delivered.mcp_runs(alias),
            lambda found: (
                sorted(cast("Mapping[str, JsonValue]", run["inputs"])["call_type"] for run in found)
                == ["call_mcp_tool", "list_mcp_tools"]
            ),
            seconds=60,
        )

    assert [run.get("session_id") for run in runs] == [None, None]


@on_langfuse
@pytest.mark.parametrize("header", SESSION_HEADERS)
def test_a_session_header_the_server_forwards_upstream_still_names_the_session(
    traced_proxy: tuple[Gateway, str], audit_sinks: SpanSinks, header: str
) -> None:
    proxy, _ = traced_proxy
    session: Final = _session()
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    with scripted_peer(echo_tool("echo")) as peer, proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias, extra_headers=[header])
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        caller: Final = McpCaller(proxy, key, "mcp", alias, headers={header: session})
        listing, listing_trace = _traced(caller)
        assert listing.list_tools().error is None
        calling, calling_trace = _traced(caller)
        outcome: Final = calling.call(f"{alias}-echo", {"note": "hi"})
        assert outcome.error is None, outcome.raw
        listed_spans: Final = _settled(audit_sinks.operator, listing_trace, _is_transport, _is_tool_listing)
        called_spans: Final = _settled(audit_sinks.operator, calling_trace, _is_transport, _is_tool_call)

    assert _sessions(listed_spans, _is_transport) == [session]
    assert _sessions(listed_spans, _is_tool_listing) == [session]
    assert _sessions(called_spans, _is_transport) == [session]
    assert _sessions(called_spans, _is_tool_call) == [session]


@on_a_collector
def test_a_collector_gets_no_langfuse_fields_on_mcp_spans(
    traced_proxy: tuple[Gateway, str], audit_sinks: SpanSinks
) -> None:
    proxy, _ = traced_proxy
    session: Final = _session()
    alias: Final = f"sessmcp{uuid.uuid4().hex[:8]}"
    with scripted_peer(echo_tool("echo")) as peer, proxy.scenario() as scenario:
        server_id: Final = register_mcp(scenario, peer, alias)
        key: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
        calling, trace_id = _traced(
            McpCaller(
                proxy,
                key,
                "mcp",
                alias,
                headers={
                    "x-litellm-session-id": session,
                    "langfuse_trace_name": "named-by-the-caller",
                    "langfuse_trace_release": "release-by-the-caller",
                },
            )
        )
        outcome: Final = calling.call(f"{alias}-echo", {"note": "hi"})
        assert outcome.error is None, outcome.raw
        spans: Final = _settled(audit_sinks.operator, trace_id, _is_transport, _is_tool_call)

    assert [(span, name) for span, name in _attribute_names(spans) if name.startswith("langfuse.")] == []
