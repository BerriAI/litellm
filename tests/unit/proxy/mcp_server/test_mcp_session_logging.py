"""The MCP ``mcp-session-id`` is captured for tool-call logging so the otel span
can carry ``mcp.session.id``. Guards the header read against casing and absence."""

from types import SimpleNamespace
from typing import Final

import pytest

from litellm.proxy.mcp_server import server as mcp_server
from litellm.proxy.mcp_server.server import _mcp_session_id_from_headers
from litellm.proxy.mcp_server.utils import in_mcp_caller_trace_scope


def test_reads_session_id_case_insensitively():
    # Clients send varied casing (``Mcp-Session-Id``, ``mcp-session-id``); all resolve.
    assert _mcp_session_id_from_headers({"mcp-session-id": "s1"}) == "s1"
    assert _mcp_session_id_from_headers({"Mcp-Session-Id": "s2"}) == "s2"
    assert _mcp_session_id_from_headers({"MCP-SESSION-ID": "s3"}) == "s3"


def test_stateless_call_has_no_session_id():
    # No header (stateless request) and an empty value both yield None, not "".
    assert _mcp_session_id_from_headers({"authorization": "Bearer x"}) is None
    assert _mcp_session_id_from_headers({"mcp-session-id": ""}) is None
    assert _mcp_session_id_from_headers(None) is None
    assert _mcp_session_id_from_headers({}) is None


def test_an_mcp_message_reads_the_callers_trace_its_request_published() -> None:
    pytest.importorskip("opentelemetry")
    from litellm.integrations.otel.plumbing.context import mcp_caller_trace

    scope: Final[dict[str, object]] = {"type": "http", "method": "POST", "path": "/echo/mcp", "headers": []}
    mcp_server._otel_publish_caller_trace_on_scope(
        scope,  # pyright: ignore[reportArgumentType]  # minimal test ASGI scope
        {
            "x-mcp-echo-session-id": "-".join(("upstream", "credential", "value")),
            "x-litellm-session-id": "caller-sess-1",
            "langfuse_trace_user_id": "caller-user-1",
        },
    )
    message: Final = SimpleNamespace(request=SimpleNamespace(scope=scope))

    with mcp_server._otel_mcp_caller_trace_scope(message):
        published: Final = mcp_caller_trace()

    assert (published.session_id, published.user_id) == ("caller-sess-1", "caller-user-1")
    assert mcp_caller_trace().session_id is None


def test_publishing_the_callers_trace_reads_no_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("opentelemetry")
    from litellm.integrations.otel.plumbing.context import mcp_caller_trace
    from litellm.secret_managers import main as secret_managers

    def refuse_secret_read(secret_name: str, default_value: str | bool | None = None) -> str | None:
        pytest.fail(f"reading the caller's trace read the secret {secret_name}")

    monkeypatch.setattr(secret_managers, "get_secret_str", refuse_secret_read)
    scope: Final[dict[str, object]] = {"type": "http", "method": "POST", "path": "/echo/mcp", "headers": []}
    mcp_server._otel_publish_caller_trace_on_scope(
        scope,  # pyright: ignore[reportArgumentType]  # minimal test ASGI scope
        {"x-mcp-auth": "upstream-token", "x-litellm-session-id": "caller-sess-1"},
    )

    with mcp_server._otel_mcp_caller_trace_scope(SimpleNamespace(request=SimpleNamespace(scope=scope))):
        assert mcp_caller_trace().session_id == "caller-sess-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("positional", [False, True], ids=["keyword", "positional"])
async def test_a_nested_mcp_call_runs_in_the_session_its_raw_headers_name(positional: bool) -> None:
    pytest.importorskip("opentelemetry")
    from litellm.integrations.otel.plumbing.context import mcp_caller_trace

    @in_mcp_caller_trace_scope
    async def nested(tool: str, raw_headers: dict[str, str] | None = None) -> str | None:
        return mcp_caller_trace().session_id

    headers: Final = {"x-claude-code-session-id": "claude-sess-1234"}
    seen: Final = await (nested("echo", headers) if positional else nested("echo", raw_headers=headers))

    assert seen == "claude-sess-1234"
    assert await nested("echo") is None
    assert mcp_caller_trace().session_id is None


def test_keyless_mcp_request_span_carries_the_callers_session_without_becoming_the_request_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("opentelemetry")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import SpanKind

    from litellm.integrations.otel.logger import build_otel_v2_logger
    from litellm.integrations.otel.model.config import OpenTelemetryV2Config, is_otel_v2_enabled
    from litellm.integrations.otel.plumbing import context as otel_context
    from litellm.integrations.otel.plumbing import providers
    from litellm.proxy import proxy_server

    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    is_otel_v2_enabled.cache_clear()
    cfg: Final = OpenTelemetryV2Config(exporter="in_memory", mapper_names=["genai", "langfuse"])
    exporter: Final = InMemorySpanExporter()
    provider: Final = providers.build_tracer_provider(cfg, exporter=exporter)
    logger: Final = build_otel_v2_logger(config=cfg, tracer_provider=provider)
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", logger)
    otel_context._request_root_span.set(None)

    scope: Final[dict[str, object]] = {"type": "http", "method": "POST", "path": "/echo/mcp", "headers": []}
    try:
        with provider.get_tracer("server").start_as_current_span("POST /{mcp_server_name}/mcp", kind=SpanKind.SERVER):
            mcp_server._otel_publish_transport_span_on_scope(
                scope,  # pyright: ignore[reportArgumentType]  # minimal test ASGI scope
            )
            mcp_server._otel_publish_caller_trace_on_scope(
                scope,  # pyright: ignore[reportArgumentType]  # minimal test ASGI scope
                {
                    "x-mcp-echo-session-id": "-".join(("upstream", "credential", "value")),
                    "x-litellm-session-id": "keyless-init-1",
                },
            )
            assert mcp_server._MCP_TRANSPORT_SPAN_SCOPE_KEY not in scope
            assert otel_context.request_root_span() is None
    finally:
        otel_context._request_root_span.set(None)
        is_otel_v2_enabled.cache_clear()

    (finished,) = exporter.get_finished_spans()
    assert dict(finished.attributes or {})["session.id"] == "keyless-init-1"
    assert "upstream-credential-value" not in repr(dict(finished.attributes or {}))
