"""
Tests for litellm/_service_logger.py

Regression test for KeyError: 'call_type' when async_log_success_event
is called without call_type in kwargs (e.g. from batch polling callbacks).
"""

import asyncio
import asyncio.events

import pytest
from datetime import datetime
from typing import Final
from unittest.mock import AsyncMock, patch

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import litellm
from litellm._service_logger import ServiceLogging
from litellm.integrations.langfuse.langfuse_otel import LangfuseOtelLogger
from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig
from litellm.types.services import ServiceTypes


@pytest.mark.asyncio
async def test_async_log_success_event_should_not_raise_when_call_type_missing():
    """
    When async_log_success_event is called with kwargs that omit 'call_type',
    it should not raise a KeyError. This happens in the batch polling flow
    where check_batch_cost.py creates a Logging object whose model_call_details
    don't include call_type.
    """
    service_logger = ServiceLogging(mock_testing=True)

    start_time = datetime(2026, 2, 13, 22, 35, 0)
    end_time = datetime(2026, 2, 13, 22, 35, 1)
    kwargs_without_call_type = {"model": "gpt-4", "stream": False}

    with patch.object(
        service_logger, "async_service_success_hook", new_callable=AsyncMock
    ) as mock_hook:
        await service_logger.async_log_success_event(
            kwargs=kwargs_without_call_type,
            response_obj=None,
            start_time=start_time,
            end_time=end_time,
        )

        mock_hook.assert_called_once()
        call_kwargs = mock_hook.call_args
        assert call_kwargs.kwargs["call_type"] == "unknown"


@pytest.mark.asyncio
async def test_async_log_success_event_should_pass_call_type_when_present():
    """
    When call_type IS present in kwargs, it should be forwarded correctly.
    """
    service_logger = ServiceLogging(mock_testing=True)

    start_time = datetime(2026, 2, 13, 22, 35, 0)
    end_time = datetime(2026, 2, 13, 22, 35, 1)
    kwargs_with_call_type = {
        "model": "gpt-4",
        "stream": False,
        "call_type": "aretrieve_batch",
    }

    with patch.object(
        service_logger, "async_service_success_hook", new_callable=AsyncMock
    ) as mock_hook:
        await service_logger.async_log_success_event(
            kwargs=kwargs_with_call_type,
            response_obj=None,
            start_time=start_time,
            end_time=end_time,
        )

        mock_hook.assert_called_once()
        call_kwargs = mock_hook.call_args
        assert call_kwargs.kwargs["call_type"] == "aretrieve_batch"


@pytest.mark.asyncio
async def test_async_log_success_event_should_handle_float_duration():
    """
    When start_time and end_time produce a float duration (not timedelta),
    it should still work correctly.
    """
    service_logger = ServiceLogging(mock_testing=True)

    start_time = 1000.0
    end_time = 1001.5

    with patch.object(
        service_logger, "async_service_success_hook", new_callable=AsyncMock
    ) as mock_hook:
        await service_logger.async_log_success_event(
            kwargs={"call_type": "completion"},
            response_obj=None,
            start_time=start_time,
            end_time=end_time,
        )

        mock_hook.assert_called_once()
        call_kwargs = mock_hook.call_args
        assert call_kwargs.kwargs["duration"] == 1.5


@pytest.mark.asyncio
async def test_async_log_success_event_forwards_start_and_end_time():
    """The LITELLM service span must carry its real execution window, so
    ``async_log_success_event`` forwards ``start_time``/``end_time`` to the service
    hook. Without forwarding, the span emits with a synthetic now() boundary
    instead of the call's actual timing."""
    service_logger = ServiceLogging(mock_testing=True)

    start_time = datetime(2026, 2, 13, 22, 35, 0)
    end_time = datetime(2026, 2, 13, 22, 35, 1)

    with patch.object(
        service_logger, "async_service_success_hook", new_callable=AsyncMock
    ) as mock_hook:
        await service_logger.async_log_success_event(
            kwargs={"call_type": "completion"},
            response_obj=None,
            start_time=start_time,
            end_time=end_time,
        )

    mock_hook.assert_called_once()
    forwarded = mock_hook.call_args.kwargs
    assert forwarded["start_time"] == start_time
    assert forwarded["end_time"] == end_time


# --------------------------------------------------------------------------- #
#  V2 OpenTelemetry service-span dispatch (regression: service spans were always
#  dropped because the dispatch only recognized the legacy OpenTelemetry class).
# --------------------------------------------------------------------------- #


def _make_otel_v2_logger():
    pytest.importorskip("opentelemetry")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from litellm.integrations.otel import OpenTelemetryV2Config
    from litellm.integrations.otel.plumbing import providers
    from litellm.integrations.otel.logger import OpenTelemetryV2

    cfg = OpenTelemetryV2Config(exporter="in_memory")
    exporter = InMemorySpanExporter()
    tracer_provider = providers.build_tracer_provider(cfg, exporter=exporter)
    return OpenTelemetryV2(config=cfg, tracer_provider=tracer_provider), exporter


def test_resolve_otel_service_logger_recognizes_v2_instance():
    """The V2 logger is a plain CustomLogger, not a subclass of the legacy
    OpenTelemetry. The resolver must still recognize it (else service spans are
    silently dropped)."""
    service_logger = ServiceLogging()
    v2_logger, _ = _make_otel_v2_logger()
    assert service_logger._resolve_otel_service_logger(v2_logger) is v2_logger


def test_resolve_otel_service_logger_recognizes_otel_string(monkeypatch):
    # The "otel" string path resolves through the proxy's registered logger, so
    # it needs the proxy server module importable.
    try:
        import litellm.proxy.proxy_server as proxy_server
    except ImportError:
        pytest.skip("proxy server dependencies not installed")
    service_logger = ServiceLogging()
    v2_logger, _ = _make_otel_v2_logger()

    monkeypatch.setattr(proxy_server, "open_telemetry_logger", v2_logger, raising=False)
    assert service_logger._resolve_otel_service_logger("otel") is v2_logger


def test_resolve_otel_service_logger_ignores_unrelated_callback():
    service_logger = ServiceLogging()
    assert service_logger._resolve_otel_service_logger("prometheus_system") is None
    assert service_logger._resolve_otel_service_logger(object()) is None


@pytest.mark.asyncio
async def test_service_span_emitted_for_v2_logger_in_service_callback(monkeypatch):
    """End-to-end: a V2 logger registered in ``litellm.service_callback`` produces
    a service span when ``async_service_success_hook`` fires with a parent span."""
    from litellm.integrations.otel.model.spans import SpanRole

    v2_logger, exporter = _make_otel_v2_logger()
    parent = v2_logger._emitter.start_span(
        SpanRole.PROXY_REQUEST, "POST /chat/completions"
    )

    monkeypatch.setattr(litellm, "service_callback", [v2_logger])
    service_logger = ServiceLogging()

    await service_logger.async_service_success_hook(
        service=ServiceTypes.REDIS,
        call_type="async_set_cache",
        duration=0.01,
        parent_otel_span=parent,
    )
    parent.end()

    names = [s.name for s in exporter.get_finished_spans()]
    # Span name is "{service}.{verb}" (the method rides on db.operation.name) so repeated calls stay distinguishable.
    assert "redis.set" in names


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("traces_only", [False, True])
async def test_another_requests_share_of_a_call_is_traced_but_not_counted_again(
    monkeypatch: pytest.MonkeyPatch, failed: bool, traces_only: bool
) -> None:
    v2_logger, exporter = _make_otel_v2_logger()
    parent: Final = v2_logger.tracer.start_span("POST /key/generate")
    monkeypatch.setattr(litellm, "service_callback", ["prometheus_system", v2_logger])
    service_logger: Final = ServiceLogging()
    counted: Final = AsyncMock()
    service_logger.prometheusServicesLogger = counted
    event: Final = {
        "service": ServiceTypes.DB,
        "call_type": "insert",
        "duration": 0.01,
        "parent_otel_span": parent,
        "traces_only": traces_only,
    }

    if failed:
        await service_logger.async_service_failure_hook(error="pool timed out", **event)
    else:
        await service_logger.async_service_success_hook(**event)

    counts: Final = counted.async_service_success_hook.await_count, counted.async_service_failure_hook.await_count
    assert counts == ((0, 0) if traces_only else (0, 1) if failed else (1, 0))
    assert [span.parent.span_id for span in exporter.get_finished_spans()] == [parent.get_span_context().span_id]


@pytest.mark.asyncio
async def test_service_span_not_duplicated_for_string_and_instance(monkeypatch):
    """``service_callback`` can hold the ``"otel"`` string AND the registered
    logger instance — the V2 logger self-registers its instance even when the
    string is present. Both references resolve to the same logger, so the dispatch
    loop must emit only ONE span per service event, not one per reference. Before
    the dedup guard this produced duplicate ``postgres ...`` / ``redis ...`` spans.
    """
    try:
        import litellm.proxy.proxy_server as proxy_server
    except ImportError:
        pytest.skip("proxy server dependencies not installed")
    from litellm.integrations.otel.model.spans import SpanRole

    v2_logger, exporter = _make_otel_v2_logger()
    parent = v2_logger._emitter.start_span(
        SpanRole.PROXY_REQUEST, "POST /chat/completions"
    )

    # The "otel" string resolves to the proxy's registered logger (the same
    # instance), so the list holds two references to one logger.
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", v2_logger, raising=False)
    monkeypatch.setattr(litellm, "service_callback", ["otel", v2_logger])
    service_logger = ServiceLogging()

    await service_logger.async_service_success_hook(
        service=ServiceTypes.DB,
        call_type="get_user_object",
        duration=0.01,
        parent_otel_span=parent,
    )
    parent.end()

    db_spans = [
        s for s in exporter.get_finished_spans() if s.name == "postgres.select LiteLLM_UserTable"
    ]
    assert len(db_spans) == 1


@pytest.mark.asyncio
async def test_service_failure_span_not_duplicated_for_string_and_instance(
    monkeypatch,
):
    """Failure path mirror of the dedup guard — one span per failed service event,
    even with both the ``"otel"`` string and the instance in ``service_callback``."""
    try:
        import litellm.proxy.proxy_server as proxy_server
    except ImportError:
        pytest.skip("proxy server dependencies not installed")
    from litellm.integrations.otel.model.spans import SpanRole

    v2_logger, exporter = _make_otel_v2_logger()
    parent = v2_logger._emitter.start_span(
        SpanRole.PROXY_REQUEST, "POST /chat/completions"
    )

    monkeypatch.setattr(proxy_server, "open_telemetry_logger", v2_logger, raising=False)
    monkeypatch.setattr(litellm, "service_callback", ["otel", v2_logger])
    service_logger = ServiceLogging()

    await service_logger.async_service_failure_hook(
        service=ServiceTypes.DB,
        call_type="get_user_object",
        duration=0.01,
        error="boom",
        parent_otel_span=parent,
    )
    parent.end()

    db_spans = [
        s for s in exporter.get_finished_spans() if s.name == "postgres.select LiteLLM_UserTable"
    ]
    assert len(db_spans) == 1


@pytest.mark.asyncio
async def test_only_redis_service_spans_carry_the_ambient_key_family(monkeypatch):
    """A key family set for a Redis read must not label the DB write-back that a
    task spawned inside that context performs later."""
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from litellm._internal_context import service_target
    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.integrations.otel.model.config import OpenTelemetryV2Config
    from litellm.integrations.otel.model.semconv import LiteLLM
    from litellm.integrations.otel.plumbing import providers

    cfg = OpenTelemetryV2Config(exporter="in_memory")
    exporter = InMemorySpanExporter()
    otel = OpenTelemetryV2(config=cfg, tracer_provider=providers.build_tracer_provider(cfg, exporter=exporter))
    monkeypatch.setattr(litellm, "service_callback", [otel])
    service_logger = ServiceLogging()
    start = datetime(2026, 2, 13, 22, 35, 0)
    end = datetime(2026, 2, 13, 22, 35, 1)

    with service_target("router_session_pins"):
        await service_logger.async_service_success_hook(
            service=ServiceTypes.REDIS, call_type="async_get_cache", duration=1.0, start_time=start, end_time=end
        )
        await service_logger.async_service_success_hook(
            service=ServiceTypes.BATCH_WRITE_TO_DB,
            call_type="_PROXY_track_cost_callback",
            duration=1.0,
            start_time=start,
            end_time=end,
        )

    targets = {span.name: span.attributes.get(LiteLLM.SERVICE_TARGET) for span in exporter.get_finished_spans()}
    assert targets == {
        "redis.get router_session_pins": "router_session_pins",
        "batch_write_to_db _PROXY_track_cost_callback": None,
    }


def _in_memory_provider(exporter: InMemorySpanExporter) -> TracerProvider:
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider


@pytest.mark.asyncio
async def test_generic_otel_logger_receives_service_event_once_beside_langfuse_otel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    langfuse_exporter: Final = InMemorySpanExporter()
    generic_exporter: Final = InMemorySpanExporter()
    langfuse_provider: Final = _in_memory_provider(langfuse_exporter)
    generic_provider: Final = _in_memory_provider(generic_exporter)
    langfuse_logger: Final = LangfuseOtelLogger(
        config=OpenTelemetryConfig(exporter="console", skip_set_global=True), tracer_provider=langfuse_provider
    )
    generic_logger: Final = OpenTelemetry(
        config=OpenTelemetryConfig(exporter="console", skip_set_global=True), tracer_provider=generic_provider
    )
    monkeypatch.setattr(litellm, "service_callback", [langfuse_logger, generic_logger])
    parent: Final = generic_logger.tracer.start_span("parent")

    try:
        await ServiceLogging().async_service_success_hook(
            service=ServiceTypes.DB,
            call_type="success",
            duration=0.1,
            parent_otel_span=parent,
            start_time=0.0,
            end_time=1.0,
        )
    finally:
        langfuse_provider.shutdown()
        generic_provider.shutdown()

    service_spans: Final = [
        span for span in generic_exporter.get_finished_spans() if span.attributes.get("service") == ServiceTypes.DB.value
    ]
    assert len(service_spans) == 1
    assert service_spans[0].attributes.get("call_type") == "success"
    assert langfuse_exporter.get_finished_spans() == ()


_SYNC_HOOK_CALLS = [
    pytest.param("service_success_hook", {}, id="success"),
    pytest.param("service_failure_hook", {"error": RuntimeError("boom")}, id="failure"),
]


@pytest.fixture
def started_loops(monkeypatch) -> list[asyncio.AbstractEventLoop]:
    """Event loops started during the test."""
    started: list[asyncio.AbstractEventLoop] = []
    original = asyncio.events._set_running_loop

    def recording_set_running_loop(loop):
        if loop is not None:
            started.append(loop)
        original(loop)

    monkeypatch.setattr(asyncio.events, "_set_running_loop", recording_set_running_loop)
    return started


@pytest.mark.parametrize("hook_name, extra_kwargs", _SYNC_HOOK_CALLS)
def test_sync_service_hook_starts_no_event_loop_without_callbacks(monkeypatch, started_loops, hook_name, extra_kwargs):
    """With no service callback, nothing receives the event, so no loop should start."""
    monkeypatch.setattr(litellm, "service_callback", [])

    getattr(ServiceLogging(), hook_name)(service=ServiceTypes.REDIS, duration=0.1, call_type="test", **extra_kwargs)

    assert started_loops == []


@pytest.mark.parametrize("hook_name, extra_kwargs", _SYNC_HOOK_CALLS)
def test_sync_service_hook_still_delivers_to_configured_callbacks(
    monkeypatch, hook_name, extra_kwargs
):
    """With a service callback, the event still reaches it: a real OTel logger exports the span."""
    from litellm.integrations.otel.model.spans import SpanRole

    v2_logger, exporter = _make_otel_v2_logger()
    parent = v2_logger._emitter.start_span(SpanRole.PROXY_REQUEST, "POST /chat/completions")
    monkeypatch.setattr(litellm, "service_callback", [v2_logger])

    getattr(ServiceLogging(), hook_name)(
        service=ServiceTypes.REDIS,
        duration=0.1,
        call_type="test",
        parent_otel_span=parent,
        **extra_kwargs,
    )
    parent.end()

    assert "redis test" in [span.name for span in exporter.get_finished_spans()]
