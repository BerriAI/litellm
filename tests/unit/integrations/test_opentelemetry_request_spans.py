import asyncio
import json
import secrets
from collections.abc import Sequence
from typing import Final

import httpx
import pytest
import respx
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import litellm
from litellm.integrations.arize.arize import ArizeLogger
from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig
from litellm.constants import REDACTED_HEADER_VALUE
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.logging_utils import install_logged_header_redactor
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy.litellm_pre_call_utils import redact_credential_headers

_OPENAI_URL: Final = "https://api.openai.com/v1/chat/completions"
_EXPECTED_SPAN_NAMES: Final = ("litellm_request", "raw_gen_ai_request")
_USER: Final = "OTEL_USER"
_USAGE: Final = {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}
_COMPLETION: Final = {
    "id": "chatcmpl-otel",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-4.1-mini-2025-04-14",
    "service_tier": "default",
    "system_fingerprint": "fp_otel",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
    "usage": _USAGE,
}
_STREAM: Final = (
    "".join(
        f"data: {json.dumps(chunk)}\n\n"
        for chunk in (
            {
                "id": "chatcmpl-otel",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "gpt-4.1-mini-2025-04-14",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hello"}, "finish_reason": None}],
            },
            {
                "id": "chatcmpl-otel",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "gpt-4.1-mini-2025-04-14",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": _USAGE,
            },
        )
    )
    + "data: [DONE]\n\n"
)
_LITELLM_REQUEST_ATTRIBUTES: Final = (
    "gen_ai.request.model",
    "gen_ai.system",
    "gen_ai.request.temperature",
    "llm.is_streaming",
    "llm.user",
    "gen_ai.response.id",
    "gen_ai.response.model",
    "gen_ai.usage.total_tokens",
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.input_tokens",
)
_RAW_STREAMING_ATTRIBUTES: Final = (
    "llm.openai.messages",
    "llm.openai.temperature",
    "llm.openai.user",
    "llm.openai.extra_body",
    "llm.openai.model",
)
_RAW_NON_STREAMING_ATTRIBUTES: Final = (
    *_RAW_STREAMING_ATTRIBUTES,
    "llm.openai.id",
    "llm.openai.choices",
    "llm.openai.created",
    "llm.openai.object",
    "llm.openai.service_tier",
    "llm.openai.system_fingerprint",
    "llm.openai.usage",
)


def _is_our_request(span: ReadableSpan) -> bool:
    return span.name == "litellm_request" and (span.attributes or {}).get("llm.user") == _USER


def _trace_id(span: ReadableSpan) -> int:
    assert span.context is not None
    return span.context.trace_id


class _SignallingExporter(InMemorySpanExporter):
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self.loop: Final = loop
        self.request_span_exported: Final = asyncio.Event()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        result: Final = super().export(spans)
        if any(_is_our_request(span) for span in spans):
            self.loop.call_soon_threadsafe(self.request_span_exported.set)
        return result


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_otel_callback_emits_the_request_and_raw_provider_spans(
    streaming: bool, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("OTEL_SEMCONV_STABILITY_OPT_IN", raising=False)
    exporter: Final = _SignallingExporter(asyncio.get_running_loop())
    tracer_provider: Final = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [OpenTelemetry(config=OpenTelemetryConfig(exporter=exporter), tracer_provider=tracer_provider)],
    )
    respx_mock.post(_OPENAI_URL).mock(
        return_value=httpx.Response(200, text=_STREAM, headers={"content-type": "text/event-stream"})
        if streaming
        else httpx.Response(200, json=_COMPLETION)
    )

    response: Final = await litellm.acompletion(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.1,
        user=_USER,
        stream=streaming,
        api_key="sk-unit-test",
    )
    if streaming:
        assert [chunk async for chunk in response]
    await asyncio.wait_for(exporter.request_span_exported.wait(), timeout=10)

    finished: Final = exporter.get_finished_spans()
    request_span: Final = next(span for span in finished if _is_our_request(span))
    ours: Final = tuple(span for span in finished if _trace_id(span) == _trace_id(request_span))
    assert tuple(sorted(span.name for span in ours)) == _EXPECTED_SPAN_NAMES
    spans: Final = {span.name: span for span in ours}
    request_attributes: Final = spans["litellm_request"].attributes or {}
    assert all(request_attributes.get(name) is not None for name in _LITELLM_REQUEST_ATTRIBUTES)
    assert request_attributes["gen_ai.request.model"] == "gpt-4.1-mini"
    assert request_attributes["gen_ai.system"] == "openai"
    assert request_attributes["gen_ai.request.temperature"] == 0.1
    assert request_attributes["llm.is_streaming"] == str(streaming)
    assert request_attributes["llm.user"] == _USER
    assert request_attributes["gen_ai.response.id"] == "chatcmpl-otel"
    assert request_attributes["gen_ai.usage.input_tokens"] == _USAGE["prompt_tokens"]
    assert request_attributes["gen_ai.usage.output_tokens"] == _USAGE["completion_tokens"]
    assert request_attributes["gen_ai.usage.total_tokens"] == _USAGE["total_tokens"]
    raw_attributes: Final = spans["raw_gen_ai_request"].attributes or {}
    expected_raw: Final = _RAW_STREAMING_ATTRIBUTES if streaming else _RAW_NON_STREAMING_ATTRIBUTES
    assert all(raw_attributes.get(name) is not None for name in expected_raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_context", [False, True])
async def test_trace_agent_groups_calls_only_within_its_context(
    async_context: bool, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("USE_OTEL_LITELLM_REQUEST_SPAN", raising=False)
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    callback: Final = OpenTelemetry(config=OpenTelemetryConfig(exporter=exporter), tracer_provider=provider)
    monkeypatch.setattr(litellm, "callbacks", ["otel"])
    monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging._in_memory_loggers", [callback])
    respx_mock.post(_OPENAI_URL).respond(json=_COMPLETION)

    async def pipeline() -> None:
        for _ in range(2):
            await litellm.acompletion(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": "hi"}],
                api_key="sk-unit-test",
            )
        await GLOBAL_LOGGING_WORKER.flush()

    with callback.tracer.start_as_current_span("outer") as outer:
        if async_context:
            async with litellm.trace_agent("pipeline") as agent:
                await pipeline()
        else:
            with litellm.trace_agent("pipeline") as agent:
                await pipeline()
        await pipeline()

    spans: Final = exporter.get_finished_spans()
    parent: Final = next(span for span in spans if span.name == "pipeline")
    requests: Final = tuple(span for span in spans if span.name == "litellm_request")
    assert len(requests) == 2
    assert parent.attributes == {"openinference.span.kind": "AGENT", "gen_ai.agent.name": "pipeline"}
    assert parent.parent == outer.get_span_context()
    assert all(span.parent == agent.get_span_context() for span in requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("async_stream", [False, True])
async def test_trace_agent_groups_streamed_calls(
    async_stream: bool, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("USE_OTEL_LITELLM_REQUEST_SPAN", raising=False)
    exporter: Final = _SignallingExporter(asyncio.get_running_loop())
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    callback: Final = OpenTelemetry(config=OpenTelemetryConfig(exporter=exporter), tracer_provider=provider)
    monkeypatch.setattr(litellm, "callbacks", [callback])
    respx_mock.post(_OPENAI_URL).respond(200, text=_STREAM, headers={"content-type": "text/event-stream"})

    with litellm.trace_agent("streaming_pipeline") as agent:
        if async_stream:
            response: Final = await litellm.acompletion(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": "hi"}],
                user=_USER,
                stream=True,
                api_key="sk-unit-test",
            )
            assert [chunk async for chunk in response]
        else:
            sync_response: Final = litellm.completion(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": "hi"}],
                user=_USER,
                stream=True,
                api_key="sk-unit-test",
            )
            assert list(sync_response)
    await asyncio.wait_for(exporter.request_span_exported.wait(), timeout=10)

    spans: Final = exporter.get_finished_spans()
    parent: Final = next(span for span in spans if span.name == "streaming_pipeline")
    request: Final = next(span for span in spans if _is_our_request(span))
    assert (parent.attributes or {})["openinference.span.kind"] == "AGENT"
    assert request.parent == agent.get_span_context()
    assert _trace_id(request) == _trace_id(parent)


@pytest.mark.asyncio
async def test_sync_stream_without_trace_agent_keeps_its_own_trace(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("USE_OTEL_LITELLM_REQUEST_SPAN", raising=False)
    exporter: Final = _SignallingExporter(asyncio.get_running_loop())
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    callback: Final = OpenTelemetry(config=OpenTelemetryConfig(exporter=exporter), tracer_provider=provider)
    monkeypatch.setattr(litellm, "callbacks", [callback])
    respx_mock.post(_OPENAI_URL).respond(200, text=_STREAM, headers={"content-type": "text/event-stream"})

    with callback.tracer.start_as_current_span("application") as application:
        response: Final = litellm.completion(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": "hi"}],
            user=_USER,
            stream=True,
            api_key="sk-unit-test",
        )
        assert list(response)
    await asyncio.wait_for(exporter.request_span_exported.wait(), timeout=10)

    request: Final = next(span for span in exporter.get_finished_spans() if _is_our_request(span))
    assert request.parent is None
    assert _trace_id(request) != application.get_span_context().trace_id


def test_trace_agent_exports_only_the_type_of_an_escaping_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    callback: Final = OpenTelemetry(config=OpenTelemetryConfig(exporter=exporter), tracer_provider=provider)
    monkeypatch.setattr(litellm, "callbacks", [callback])
    error: Final = ValueError("sensitive test marker")

    with pytest.raises(ValueError, match="sensitive test marker") as raised, litellm.trace_agent("pipeline"):
        raise error

    (span,) = exporter.get_finished_spans()
    assert raised.value is error
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "ValueError"
    assert span.events == ()


@pytest.mark.asyncio
async def test_trace_agent_marks_cancelled_async_run_as_error(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    callback: Final = OpenTelemetry(config=OpenTelemetryConfig(exporter=exporter), tracer_provider=provider)
    monkeypatch.setattr(litellm, "callbacks", [callback])

    async def pipeline() -> None:
        async with litellm.trace_agent("pipeline"):
            task: Final = asyncio.current_task()
            assert task is not None
            task.cancel("sensitive cancellation marker")
            await asyncio.sleep(0)

    with pytest.raises(asyncio.CancelledError, match="sensitive cancellation marker"):
        await asyncio.create_task(pipeline())

    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "CancelledError"
    assert span.events == ()


@pytest.mark.parametrize("registry", ("success_callback", "_async_success_callback"))
def test_trace_agent_uses_otel_configured_only_for_success_events(
    registry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    callback: Final = OpenTelemetry(config=OpenTelemetryConfig(exporter=exporter), tracer_provider=provider)
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, registry, ["otel"])
    monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging._in_memory_loggers", [callback])

    with litellm.trace_agent("pipeline") as agent:
        assert agent.is_recording()

    (span,) = exporter.get_finished_spans()
    assert span.name == "pipeline"


@pytest.mark.parametrize("configured", (True, False))
def test_trace_agent_uses_a_cached_otel_subclass(configured: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    callback: Final = ArizeLogger(
        config=OpenTelemetryConfig(exporter=exporter), callback_name="arize", tracer_provider=provider
    )
    monkeypatch.setattr(litellm, "callbacks", ["arize"] if configured else [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging._in_memory_loggers", [callback])

    with litellm.trace_agent("pipeline"):
        pass

    (span,) = exporter.get_finished_spans()
    assert span.name == "pipeline"


def test_trace_agent_prefers_the_standard_exporter_over_an_earlier_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    preset_exporter: Final = InMemorySpanExporter()
    preset_provider: Final = TracerProvider()
    preset_provider.add_span_processor(SimpleSpanProcessor(preset_exporter))
    preset: Final = ArizeLogger(
        config=OpenTelemetryConfig(exporter=preset_exporter), callback_name="arize", tracer_provider=preset_provider
    )
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    callback: Final = OpenTelemetry(
        config=OpenTelemetryConfig(exporter=exporter), callback_name="otel", tracer_provider=provider
    )
    monkeypatch.setattr(litellm, "callbacks", ["arize"])
    monkeypatch.setattr(litellm, "success_callback", ["otel"])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging._in_memory_loggers", [preset, callback])

    with litellm.trace_agent("pipeline"):
        pass

    (span,) = exporter.get_finished_spans()
    assert span.name == "pipeline"
    assert preset_exporter.get_finished_spans() == ()


class _LoggedExtraHeaders(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final[list[object]] = []
        self.logged_args: Final[list[str]] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.logged.append(kwargs["additional_args"]["complete_input_dict"].get("extra_headers"))
        self.logged_args.append(json.dumps(kwargs["additional_args"], default=str))


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_raw_request_span_and_callbacks_mask_forwarded_credential_headers_the_provider_still_gets(
    streaming: bool, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("OTEL_SEMCONV_STABILITY_OPT_IN", raising=False)
    exporter: Final = _SignallingExporter(asyncio.get_running_loop())
    tracer_provider: Final = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    capture: Final = _LoggedExtraHeaders()
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [OpenTelemetry(config=OpenTelemetryConfig(exporter=exporter), tracer_provider=tracer_provider), capture],
    )
    route: Final = respx_mock.post(_OPENAI_URL).mock(
        return_value=httpx.Response(200, text=_STREAM, headers={"content-type": "text/event-stream"})
        if streaming
        else httpx.Response(200, json=_COMPLETION)
    )
    forwarded: Final = {
        "x-api-key": secrets.token_hex(16),
        "x-amz-security-token": secrets.token_hex(16),
        "x-team-tag": "blue",
    }
    previous: Final = install_logged_header_redactor(redact_credential_headers)
    try:
        response: Final = await litellm.acompletion(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": "hi"}],
            user=_USER,
            api_key="sk-unit-test",
            extra_headers=forwarded,
            stream=streaming,
        )
        if streaming:
            assert [chunk async for chunk in response]
        await asyncio.wait_for(exporter.request_span_exported.wait(), timeout=10)
        await GLOBAL_LOGGING_WORKER.flush()
    finally:
        install_logged_header_redactor(previous)

    sent_headers: Final = route.calls.last.request.headers
    assert all(sent_headers[name] == value for name, value in forwarded.items())
    raw_span: Final = next(
        span
        for span in exporter.get_finished_spans()
        if span.name == "raw_gen_ai_request" and "llm.openai.extra_headers" in (span.attributes or {})
    )
    exported: Final = str((raw_span.attributes or {})["llm.openai.extra_headers"])
    assert forwarded["x-api-key"] not in exported
    assert forwarded["x-amz-security-token"] not in exported
    assert REDACTED_HEADER_VALUE in exported
    assert "blue" in exported
    assert capture.logged == [
        {"x-api-key": REDACTED_HEADER_VALUE, "x-amz-security-token": REDACTED_HEADER_VALUE, "x-team-tag": "blue"}
    ]
    logged_args: Final = "".join(capture.logged_args)
    assert forwarded["x-api-key"] not in logged_args
    assert forwarded["x-amz-security-token"] not in logged_args
