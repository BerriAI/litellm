import asyncio
import logging
from collections.abc import Iterator
from datetime import datetime, timezone
from secrets import token_hex
from types import SimpleNamespace
from typing import Final

import pytest
import requests_mock
from opentelemetry import trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.trace.v1.trace_pb2 import Span
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import litellm
from litellm.integrations.arize.arize import ArizeLogger
from litellm.integrations.lens.sdk_callback import LensLogger
from litellm.integrations.opentelemetry import OpenTelemetryConfig
from litellm.litellm_core_utils.litellm_logging import Logging, build_custom_logger_compatible_class
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


def _spans_in_batch(batch: ExportTraceServiceRequest) -> Iterator[Span]:
    for resource in batch.resource_spans:
        for scope in resource.scope_spans:
            yield from scope.spans


@pytest.mark.parametrize(
    ("url", "key", "endpoint_url"),
    (
        ("https://lens.example/", "test-tracing-key", "https://lens.example/v1/traces"),
        ("https://gateway.example/proxy", "sk-test-virtual-key", "https://gateway.example/proxy/v1/traces"),
    ),
)
def test_lens_callback_exports_authenticated_otlp_without_replacing_global_provider(
    url: str,
    key: str,
    endpoint_url: str,
    monkeypatch: pytest.MonkeyPatch,
    requests_mock: requests_mock.Mocker,
) -> None:
    monkeypatch.setenv("LENS_URL", url)
    monkeypatch.setenv("LENS_TRACING_KEY", key)
    monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging._in_memory_loggers", [])
    endpoint: Final = requests_mock.post(endpoint_url, content=b"")
    global_provider: Final = trace.get_tracer_provider()
    callback: Final = build_custom_logger_compatible_class("lens", internal_usage_cache=None, llm_router=None)
    assert isinstance(callback, LensLogger)
    with callback.tracer.start_as_current_span("lens-test"):
        pass
    assert callback._tracer_provider.force_flush()
    assert trace.get_tracer_provider() is global_provider
    assert endpoint.call_count == 1
    assert endpoint.last_request.headers["Authorization"] == f"Bearer {key}"
    batch: Final = ExportTraceServiceRequest.FromString(endpoint.last_request.body)
    assert batch.resource_spans[0].scope_spans[0].spans[0].name == "lens-test"


@pytest.mark.parametrize("missing", ("LENS_URL", "LENS_TRACING_KEY"))
def test_lens_callback_without_credentials_is_not_registered(
    missing: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("LENS_URL", "https://lens.example")
    monkeypatch.setenv("LENS_TRACING_KEY", "test-tracing-key")
    monkeypatch.delenv(missing)
    monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging._in_memory_loggers", [])

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        callback: Final = build_custom_logger_compatible_class("lens", internal_usage_cache=None, llm_router=None)

    assert callback is None
    assert "Set LENS_URL and LENS_TRACING_KEY to use the Lens callback" in caplog.text


def test_gateway_lens_export_preserves_authenticated_prompt_team(
    monkeypatch: pytest.MonkeyPatch, requests_mock: requests_mock.Mocker
) -> None:
    monkeypatch.setenv("LITELLM_LENS_URL", "https://lens.example")
    monkeypatch.setenv("LITELLM_LENS_SERVICE_TOKEN", token_hex(32))
    monkeypatch.setenv("LENS_URL", "https://gateway.example")
    monkeypatch.setenv("LENS_TRACING_KEY", "<API_KEY>")
    monkeypatch.setattr(litellm, "redact_user_api_key_info", False)
    monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging._in_memory_loggers", [])
    endpoint = requests_mock.post("https://lens.example/v1/traces", content=b"")
    callback = build_custom_logger_compatible_class("lens", internal_usage_cache=None, llm_router=None)
    assert isinstance(callback, LensLogger)
    key_hash = "a" * 64
    with callback.tracer.start_as_current_span("managed completion") as span:
        callback.set_attributes(
            span,
            {
                "standard_logging_object": {"metadata": {"user_api_key_team_id": "other-team"}},
                "litellm_params": {
                    "metadata": {
                        "user_api_key_auth": UserAPIKeyAuth(api_key=key_hash, team_id="payments-team"),
                        "lens.config.id": "agent-config/cGF5bWVudHMtdGVhbQ/Y2FyZC1kZWxpdmVyeQ",
                        "lens.config.version": 2,
                    }
                },
            },
            None,
        )
    assert callback._tracer_provider.force_flush()
    (exported,) = _spans_in_batch(ExportTraceServiceRequest.FromString(endpoint.last_request.body))
    attributes = {attribute.key: attribute.value for attribute in exported.attributes}
    assert attributes["litellm.team.id"].string_value == "payments-team"
    assert attributes["litellm.api_key.hash"].string_value == key_hash
    assert attributes["lens.config.version"].int_value == 2


@pytest.mark.parametrize(("setting", "value"), (("message_logging", False), ("turn_off_message_logging", True)))
def test_lens_callback_does_not_export_content_when_disabled(
    setting: str, value: bool, monkeypatch: pytest.MonkeyPatch, requests_mock: requests_mock.Mocker
) -> None:
    monkeypatch.setenv("LENS_URL", "https://lens.example")
    monkeypatch.setenv("LENS_TRACING_KEY", "test-tracing-key")
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT")
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    monkeypatch.setattr(litellm, "callback_settings", {"lens": {setting: value}})
    monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging._in_memory_loggers", [])
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    callback: Final = build_custom_logger_compatible_class("lens", internal_usage_cache=None, llm_router=None)
    assert isinstance(callback, LensLogger)

    callback.log_success_event(
        {
            "litellm_params": {"metadata": {}},
            "standard_logging_object": {"metadata": {}},
            "messages": [{"role": "user", "content": "lens-private-prompt"}],
            "additional_args": {"complete_input_dict": {"prompt": "lens-private-prompt"}},
            "original_response": '{"text": "lens-private-response"}',
        },
        None,
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        datetime(2026, 1, 1, second=1, tzinfo=timezone.utc),
    )

    assert callback._tracer_provider.force_flush()
    assert endpoint.call_count == 1
    assert b"lens-private-prompt" not in endpoint.last_request.body
    assert b"lens-private-response" not in endpoint.last_request.body
    batch: Final = ExportTraceServiceRequest.FromString(endpoint.last_request.body)
    assert tuple(span.name for span in _spans_in_batch(batch)) == ("litellm_request",)


def test_lens_model_prefix_does_not_select_a_prompt_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LENS_URL", "https://lens.example")
    monkeypatch.setenv("LENS_TRACING_KEY", "test-tracing-key")
    monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging._in_memory_loggers", [])
    logger: Final = Logging(
        model="lens/custom-model",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp(),
        litellm_call_id="test-lens-model",
        function_id="test-function",
    )

    assert logger.get_custom_logger_for_prompt_management("lens/custom-model", {}) is None


@pytest.mark.parametrize("linked", [True, False])
def test_gateway_debug_content_does_not_depend_on_prompt_linkage(
    linked: bool, caplog: pytest.LogCaptureFixture
) -> None:
    logger = Logging(
        model="test-model",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp(),
        litellm_call_id="test-debug",
        function_id="test-function",
    )
    metadata = {"lens.config.id": "config", "lens.config.version": 1} if linked else {}
    logger.update_environment_variables(
        litellm_params={"metadata": metadata, "litellm_request_debug": True}, optional_params={}
    )
    marker = "synthetic diagnostic content"
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        logger.pre_call(input=marker, api_key=None, additional_args={"complete_input_dict": {"prompt": marker}})
        logger.post_call(original_response={"text": marker})
    assert marker in caplog.text


@pytest.mark.parametrize("metadata_field", (None, "metadata", "litellm_metadata", "proxy_server_request"))
@pytest.mark.parametrize("turn_off_message_logging", (False, True))
def test_lens_message_capture_does_not_depend_on_prompt_linkage(
    metadata_field: str | None,
    turn_off_message_logging: bool,
    monkeypatch: pytest.MonkeyPatch,
    requests_mock: requests_mock.Mocker,
) -> None:
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY")
    monkeypatch.setattr(litellm, "turn_off_message_logging", turn_off_message_logging)
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    callback: Final = LensLogger("https://lens.example", "<API_KEY>")
    metadata: Final = {"lens.config.id": "agent-config/team/support", "lens.config.version": 2}
    params: Final = (
        {
            metadata_field: {
                "headers": {
                    "x-litellm-lens-config-id": metadata["lens.config.id"],
                    "x-litellm-lens-config-version": "2",
                }
            }
        }
        if metadata_field == "proxy_server_request"
        else {metadata_field: metadata}
        if metadata_field
        else {}
    )
    marker = "synthetic prompt content"
    with callback.tracer.start_as_current_span("configured completion") as span:
        callback.set_attributes(
            span,
            {
                "litellm_params": params,
                "messages": [{"role": "system", "content": marker}],
                "standard_logging_object": {"metadata": {}, "call_type": "completion"},
            },
            None,
        )

    assert callback._tracer_provider.force_flush()
    batch: Final = ExportTraceServiceRequest.FromString(endpoint.last_request.body)
    (exported,) = _spans_in_batch(batch)
    attributes: Final = {attribute.key: attribute.value for attribute in exported.attributes}
    if metadata_field:
        assert attributes["lens.config.id"].string_value == "agent-config/team/support"
        assert attributes["lens.config.version"].int_value == 2
    else:
        assert "lens.config.id" not in attributes
        assert "lens.config.version" not in attributes
    assert (marker.encode() in endpoint.last_request.body) is not turn_off_message_logging


@pytest.mark.asyncio
@pytest.mark.parametrize("async_hook", (False, True))
@pytest.mark.parametrize("failed", (False, True))
@pytest.mark.parametrize("enabled", (False, True))
async def test_lens_callback_respects_authenticated_export_policy(
    async_hook: bool,
    failed: bool,
    enabled: bool,
    requests_mock: requests_mock.Mocker,
) -> None:
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    callback: Final = LensLogger("https://lens.example", "test-tracing-key")
    kwargs: Final = {
        "litellm_params": {
            "metadata": {"user_api_key_auth": UserAPIKeyAuth(metadata={"lens_enabled": enabled})},
        },
        "standard_logging_object": {"metadata": {}},
    }
    start: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    end: Final = datetime(2026, 1, 1, second=1, tzinfo=timezone.utc)
    if async_hook:
        log_async: Final = callback.async_log_failure_event if failed else callback.async_log_success_event
        await log_async(kwargs, None, start, end)
    else:
        log_sync: Final = callback.log_failure_event if failed else callback.log_success_event
        log_sync(kwargs, None, start, end)

    assert callback._tracer_provider.force_flush()
    assert bool(endpoint.call_count) is enabled


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", (False, True))
async def test_threaded_sdk_export_waits_for_the_proxy_owners_preference(
    allowed: bool, requests_mock: requests_mock.Mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.proxy import proxy_server

    reading: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def read(_sql: str, _owners: str) -> tuple[dict[str, str], ...]:
        reading.set()
        await release.wait()
        return () if allowed else ({"user_id": "owner"},)

    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=SimpleNamespace(query_raw=read)))
    monkeypatch.setattr(proxy_server.app.state, "lens_callback_loop", asyncio.get_running_loop(), raising=False)
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    callback: Final = LensLogger("https://lens.example", "<API_KEY>")
    auth: Final = UserAPIKeyAuth(user_id="owner", metadata={"lens_enabled": True})
    details: Final = {
        "litellm_params": {"metadata": {"user_api_key_auth": auth}},
        "standard_logging_object": {"metadata": {}},
    }
    start: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    await asyncio.to_thread(callback.log_success_event, details, None, start, start)
    await asyncio.wait_for(reading.wait(), timeout=5)
    assert endpoint.call_count == 0
    release.set()
    await GLOBAL_LOGGING_WORKER.flush()
    assert callback._tracer_provider.force_flush()
    assert bool(endpoint.call_count) is allowed


@pytest.mark.asyncio
async def test_slow_owner_lookup_preserves_preprocessing_on_the_finished_proxy_span(
    requests_mock: requests_mock.Mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.integrations.opentelemetry import LITELLM_PROXY_REQUEST_SPAN_NAME, PREPROCESSING_DURATION_MS_ATTRIBUTE
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.proxy import proxy_server

    first_read: Final = asyncio.Event()
    release: Final = asyncio.Event()
    scheduled: Final = asyncio.Event()

    async def read(_sql: str, _owners: str) -> tuple[()]:
        if not first_read.is_set():
            first_read.set()
            await release.wait()
        return ()

    async def mark_scheduled() -> None:
        scheduled.set()

    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(writer_db=SimpleNamespace(query_raw=read)))
    requests_mock.post("https://lens.example/v1/traces", content=b"")
    callback: Final = LensLogger("https://lens.example", "<API_KEY>")
    provider: Final = TracerProvider()
    finished: Final = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(finished))
    parent: Final = provider.get_tracer("proxy").start_span(LITELLM_PROXY_REQUEST_SPAN_NAME)
    auth: Final = UserAPIKeyAuth(user_id="owner", parent_otel_span=parent)
    start: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    logger: Final = Logging(
        model="test",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=start.timestamp(),
        litellm_call_id="call",
        function_id="function",
    )
    logger.model_call_details = {
        "litellm_params": {
            "metadata": {"user_api_key_auth": auth, "litellm_parent_otel_span": parent, "litellm_received_at": 1.0}
        },
        "standard_logging_object": {"metadata": {}},
        "first_api_call_start_time": 1.5,
    }
    response: Final = litellm.ModelResponse()
    await callback.async_post_call_success_hook({"litellm_logging_obj": logger}, auth, response)
    await asyncio.wait_for(first_read.wait(), timeout=5)
    await callback.async_log_success_event(logger.model_call_details, response, start, start)
    GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(mark_scheduled())
    await scheduled.wait()
    release.set()
    await GLOBAL_LOGGING_WORKER.flush()
    assert callback._tracer_provider.force_flush()
    (completed,) = finished.get_finished_spans()
    assert completed.attributes is not None and completed.attributes.get(PREPROCESSING_DURATION_MS_ATTRIBUTE) == 500.0


@pytest.mark.asyncio
async def test_lens_callback_skips_proxy_failure_export_for_an_opted_out_team(
    requests_mock: requests_mock.Mocker,
) -> None:
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    callback: Final = LensLogger("https://lens.example", "test-tracing-key")
    provider: Final = TracerProvider()
    with provider.get_tracer("proxy").start_as_current_span("proxy-request") as parent:
        auth: Final = UserAPIKeyAuth(parent_otel_span=parent, team_metadata={"lens_enabled": False})
        await callback.async_post_call_failure_hook({}, ValueError("test error"), auth)
        assert parent.is_recording()

    assert callback._tracer_provider.force_flush()
    assert endpoint.call_count == 0


@pytest.mark.asyncio
async def test_lens_callback_queues_async_exports_until_flushed(
    monkeypatch: pytest.MonkeyPatch,
    requests_mock: requests_mock.Mocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "3600000")
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    with caplog.at_level(logging.DEBUG, logger="LiteLLM"):
        callback: Final = LensLogger("https://lens.example", "test-tracing-key")
        await callback.async_log_success_event(
            {"litellm_params": {"metadata": {}}, "standard_logging_object": {"metadata": {}}},
            None,
            datetime(2026, 1, 1, tzinfo=timezone.utc),
            datetime(2026, 1, 1, second=1, tzinfo=timezone.utc),
        )

    assert "OTEL config settings=" in caplog.text
    assert "test-tracing-key" not in caplog.text
    assert endpoint.call_count == 0
    assert callback._tracer_provider.force_flush()
    assert endpoint.call_count == 1


@pytest.mark.parametrize("failed", (False, True))
def test_lens_callback_exports_request_span_under_a_foreign_parent(
    failed: bool,
    monkeypatch: pytest.MonkeyPatch,
    requests_mock: requests_mock.Mocker,
) -> None:
    monkeypatch.delenv("USE_OTEL_LITELLM_REQUEST_SPAN", raising=False)
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    callback: Final = LensLogger("https://lens.example", "test-tracing-key")
    provider: Final = TracerProvider()
    log: Final = callback.log_failure_event if failed else callback.log_success_event
    with provider.get_tracer("app").start_as_current_span("app-request") as parent:
        log(
            {"litellm_params": {"metadata": {}}, "standard_logging_object": {"metadata": {}}},
            None,
            datetime(2026, 1, 1, tzinfo=timezone.utc),
            datetime(2026, 1, 1, second=1, tzinfo=timezone.utc),
        )
        parent_id: Final = parent.get_span_context().span_id.to_bytes(8, "big")

    assert callback._tracer_provider.force_flush()
    batch: Final = ExportTraceServiceRequest.FromString(endpoint.last_request.body)
    assert tuple(span.parent_span_id for span in _spans_in_batch(batch) if span.name == "litellm_request") == (
        parent_id,
    )


def test_trace_agent_exports_the_named_root_and_requests_to_lens(
    monkeypatch: pytest.MonkeyPatch, requests_mock: requests_mock.Mocker
) -> None:
    monkeypatch.setenv("LENS_URL", "https://lens.example")
    monkeypatch.setenv("LENS_TRACING_KEY", "test-tracing-key")
    monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "3600000")
    monkeypatch.delenv("USE_OTEL_LITELLM_REQUEST_SPAN", raising=False)
    preset_exporter: Final = InMemorySpanExporter()
    preset_provider: Final = TracerProvider()
    preset_provider.add_span_processor(SimpleSpanProcessor(preset_exporter))
    preset: Final = ArizeLogger(
        config=OpenTelemetryConfig(exporter=preset_exporter), callback_name="arize", tracer_provider=preset_provider
    )
    monkeypatch.setattr(litellm, "callbacks", ["arize"])
    monkeypatch.setattr(litellm, "success_callback", ["lens"])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr("litellm.litellm_core_utils.litellm_logging._in_memory_loggers", [preset])
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")

    with litellm.trace_agent("pipeline"):
        callback: Final = build_custom_logger_compatible_class("lens", internal_usage_cache=None, llm_router=None)
        assert isinstance(callback, LensLogger)
        for _ in range(2):
            callback.log_success_event(
                {"litellm_params": {"metadata": {}}, "standard_logging_object": {"metadata": {}}},
                None,
                datetime(2026, 1, 1, tzinfo=timezone.utc),
                datetime(2026, 1, 1, second=1, tzinfo=timezone.utc),
            )

    assert callback._tracer_provider.force_flush()
    assert endpoint.call_count == 1
    batch: Final = ExportTraceServiceRequest.FromString(endpoint.last_request.body)
    spans: Final = tuple(_spans_in_batch(batch))
    (agent,) = tuple(span for span in spans if not span.parent_span_id)
    assert agent.name == "pipeline"
    attributes: Final = {attribute.key: attribute.value.string_value for attribute in agent.attributes}
    assert attributes["openinference.span.kind"] == "AGENT"
    assert attributes["gen_ai.agent.name"] == "pipeline"
    assert tuple(span.name for span in spans if span.parent_span_id == agent.span_id) == (
        "litellm_request",
        "litellm_request",
    )
    assert {span.trace_id for span in spans} == {agent.trace_id}
    assert preset_exporter.get_finished_spans() == ()
