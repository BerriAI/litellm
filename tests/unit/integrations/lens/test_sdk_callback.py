import asyncio
import json
import logging
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime, timezone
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
from litellm.caching.caching import DualCache
from litellm.integrations.arize.arize import ArizeLogger
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.lens.collection import CollectionSettings, CollectionState
from litellm.integrations.lens.sdk_callback import LensLogger
from litellm.integrations.opentelemetry import OpenTelemetryConfig
from litellm.litellm_core_utils.litellm_logging import Logging, build_custom_logger_compatible_class
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import LiteLLMPromptInjectionParams
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.hooks.prompt_injection_detection import OPTIONAL_PromptInjectionDetection
from litellm.proxy.utils import ProxyLogging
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
async def test_a_failed_requests_guardrail_run_reaches_lens_from_the_proxy_failure_hook(
    requests_mock: requests_mock.Mocker,
) -> None:
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    callback: Final = LensLogger("https://lens.example", "test-tracing-key")
    guardrail_run: Final = {
        "guardrail_name": "block-code",
        "guardrail_mode": "pre_call",
        "guardrail_response": "allow",
        "start_time": 1.0,
        "end_time": 2.0,
    }
    with TracerProvider().get_tracer("proxy").start_as_current_span("proxy-request") as parent:
        await callback.async_post_call_failure_hook(
            {
                "metadata": {
                    "litellm_parent_otel_span": parent,
                    "standard_logging_guardrail_information": [guardrail_run],
                }
            },
            ValueError("provider failed"),
            UserAPIKeyAuth(parent_otel_span=parent),
        )

    assert callback._tracer_provider.force_flush()
    exported: Final = tuple(
        span.name
        for request in endpoint.request_history
        for span in _spans_in_batch(ExportTraceServiceRequest.FromString(request.body))
    )
    assert exported.count("guardrail") == 1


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


def _gateway_request(caller: UserAPIKeyAuth) -> dict[str, object]:
    return {
        "litellm_params": {"litellm_session_id": "conversation-1", "metadata": {"user_api_key_auth": caller}},
        "standard_logging_object": {
            "call_type": "completion",
            "metadata": {
                "user_api_key_hash": "hashed-key",
                "user_api_key_team_id": "team-1",
                "user_api_key_user_id": "user-1",
                "user_api_key_org_id": "org-1",
            },
        },
        "model": "test-model",
        "optional_params": {},
        "messages": [{"role": "user", "content": "lens-private-prompt"}],
        "additional_args": {"complete_input_dict": {"prompt": "lens-private-prompt"}},
        "original_response": '{"text": "lens-private-response"}',
    }


_START: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
_END: Final = datetime(2026, 1, 1, second=1, tzinfo=timezone.utc)


def test_the_gateways_own_logger_sends_one_span_filed_under_the_requests_owner_and_conversation(
    lens_collection: Callable[..., CollectionState], requests_mock: requests_mock.Mocker
) -> None:
    lens_collection(CollectionSettings(mode="everyone", message_content=True))
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    logger: Final = LensLogger("https://lens.example", "gateway-service-credential", sends_as_gateway=True)

    logger.log_success_event(_gateway_request(UserAPIKeyAuth(api_key="hashed-key")), None, _START, _END)

    assert logger._tracer_provider.force_flush()
    assert endpoint.last_request.headers["Authorization"] == "Bearer gateway-service-credential"
    spans: Final = tuple(_spans_in_batch(ExportTraceServiceRequest.FromString(endpoint.last_request.body)))
    assert tuple(span.name for span in spans) == ("litellm_request",)
    sent: Final = {attribute.key: attribute.value.string_value for attribute in spans[0].attributes}
    assert {
        name: sent.get(name)
        for name in (
            "litellm.api_key.hash",
            "litellm.team.id",
            "litellm.metadata.user_api_key_user_id",
            "litellm.metadata.user_api_key_org_id",
            "session.id",
        )
    } == {
        "litellm.api_key.hash": "hashed-key",
        "litellm.team.id": "team-1",
        "litellm.metadata.user_api_key_user_id": "user-1",
        "litellm.metadata.user_api_key_org_id": "org-1",
        "session.id": "conversation-1",
    }


@pytest.mark.parametrize(
    ("saved", "configured", "carries_text"),
    ((True, False, True), (False, True, False)),
    ids=("switch-on-over-a-config-that-says-off", "switch-off-over-a-config-that-says-on"),
)
def test_the_saved_capture_switch_decides_message_text_once_a_default_is_saved(
    saved: bool,
    configured: bool,
    carries_text: bool,
    lens_collection: Callable[..., CollectionState],
    requests_mock: requests_mock.Mocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    lens_collection(CollectionSettings(mode="everyone", message_content=saved))
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    logger: Final = LensLogger(
        "https://lens.example", "gateway-service-credential", {"message_logging": configured}, sends_as_gateway=True
    )

    logger.log_success_event(_gateway_request(UserAPIKeyAuth(api_key="hashed-key")), None, _START, _END)

    assert logger._tracer_provider.force_flush()
    assert (b"lens-private-prompt" in endpoint.last_request.body) is carries_text


def test_a_configured_callback_stops_exporting_once_the_gateway_manages_collection(
    lens_collection: Callable[..., CollectionState], requests_mock: requests_mock.Mocker
) -> None:
    configured_endpoint: Final = requests_mock.post("https://gateway.example/v1/traces", content=b"")
    gateway_endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    configured: Final = LensLogger("https://gateway.example", "test-tracing-key")
    gateway: Final = LensLogger("https://lens.example", "gateway-service-credential", sends_as_gateway=True)
    request: Final = _gateway_request(UserAPIKeyAuth(api_key="hashed-key"))

    lens_collection(CollectionSettings())
    configured.log_success_event(dict(request), None, _START, _END)
    assert configured._tracer_provider.force_flush()
    assert configured_endpoint.call_count == 1

    lens_collection(CollectionSettings(mode="everyone"))
    configured.log_success_event(dict(request), None, _START, _END)
    gateway.log_success_event(dict(request), None, _START, _END)
    assert configured._tracer_provider.force_flush()
    assert gateway._tracer_provider.force_flush()
    assert (configured_endpoint.call_count, gateway_endpoint.call_count) == (1, 1)


@pytest.mark.parametrize("captures", (False, True), ids=("capture-off", "capture-on"))
def test_a_failed_request_keeps_its_error_class_and_code_but_not_its_error_text_while_capture_is_off(
    captures: bool,
    lens_collection: Callable[..., CollectionState],
    requests_mock: requests_mock.Mocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    lens_collection(CollectionSettings(mode="everyone", message_content=captures))
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    logger: Final = LensLogger("https://lens.example", "gateway-service-credential", sends_as_gateway=True)
    request: Final = _gateway_request(UserAPIKeyAuth(api_key="hashed-key"))
    failure: Final = {
        **request,
        "exception": ValueError("provider rejected: lens-private-error-text"),
        "standard_logging_object": {
            **request["standard_logging_object"],
            "error_information": {
                "error_code": "400",
                "error_class": "BadRequestError",
                "llm_provider": "openai",
                "error_message": "provider rejected: lens-private-error-text",
                "traceback": "Traceback: lens-private-stack-text",
            },
        },
    }

    logger.log_failure_event(failure, None, _START, _END)

    assert logger._tracer_provider.force_flush()
    body: Final = endpoint.last_request.body
    assert b"BadRequestError" in body and b"openai" in body
    assert (b"lens-private-error-text" in body, b"lens-private-stack-text" in body) == (captures, captures)


@pytest.mark.asyncio
@pytest.mark.parametrize("captures", (False, True), ids=("capture-off", "capture-on"))
async def test_proxy_failure_span_respects_the_gateway_capture_switch(
    captures: bool,
    lens_collection: Callable[..., CollectionState],
    requests_mock: requests_mock.Mocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    lens_collection(CollectionSettings(mode="everyone", message_content=captures))
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    logger: Final = LensLogger("https://lens.example", "<API_KEY>", sends_as_gateway=True)
    with TracerProvider().get_tracer("proxy").start_as_current_span("proxy-request") as parent:
        await logger.async_post_call_failure_hook(
            {}, ValueError("provider rejected: private prompt excerpt"), UserAPIKeyAuth(parent_otel_span=parent)
        )

    assert logger._tracer_provider.force_flush()
    assert (b"private prompt excerpt" in endpoint.last_request.body) is captures


class _RequestsSeen(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.litellm_params: Final[list[object]] = []  # mutable-ok: records what a callback is handed

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.litellm_params.append(kwargs.get("litellm_params"))


@pytest.mark.asyncio
async def test_the_moderator_respects_the_callers_collection_rule(
    lens_collection: Callable[..., CollectionState],
    requests_mock: requests_mock.Mocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lens_collection(
        CollectionSettings(mode="everyone", message_content=True, rules={"organization:private-org": False})
    )
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    logger: Final = LensLogger("https://lens.example", "<API_KEY>", sends_as_gateway=True)
    detector: Final = OPTIONAL_PromptInjectionDetection(
        prompt_injection_params=LiteLLMPromptInjectionParams(
            heuristics_check=False,
            llm_api_check=True,
            llm_api_name="moderator",
            llm_api_system_prompt="Return SAFE or UNSAFE.",
            llm_api_fail_call_string="UNSAFE",
        )
    )
    detector.update_environment(
        router=litellm.Router(
            model_list=[
                {
                    "model_name": "moderator",
                    "litellm_params": {"model": "openai/gpt-4o", "api_key": "<API_KEY>", "mock_response": "SAFE"},
                }
            ]
        )
    )
    other_callbacks: Final = _RequestsSeen()
    monkeypatch.setattr(litellm, "callbacks", [detector, logger, other_callbacks])
    monkeypatch.setattr(litellm, "_async_success_callback", [logger, other_callbacks])
    proxy: Final = ProxyLogging(user_api_key_cache=DualCache())

    for org, prompt in (("public-org", "public moderator input"), ("private-org", "private moderator input")):
        await proxy.during_call_hook(
            data={"model": "moderated", "messages": [{"role": "user", "content": prompt}]},
            user_api_key_dict=UserAPIKeyAuth(org_id=org),
            call_type="acompletion",
        )
    await GLOBAL_LOGGING_WORKER.flush()
    assert logger._tracer_provider.force_flush()
    exported: Final = tuple(request.body for request in endpoint.request_history)
    assert any(b"public moderator input" in body for body in exported)
    assert not any(b"private moderator input" in body for body in exported)
    assert len(other_callbacks.litellm_params) == 2
    for params in other_callbacks.litellm_params:
        assert "LensLoggingPolicy" not in repr(params)


@pytest.mark.parametrize("captures", (False, True), ids=("capture-off", "capture-on"))
def test_a_gateway_trace_names_tool_calls_but_quotes_them_only_while_capture_is_on(
    captures: bool,
    lens_collection: Callable[..., CollectionState],
    requests_mock: requests_mock.Mocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    lens_collection(CollectionSettings(mode="everyone", message_content=captures))
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    logger: Final = LensLogger("https://lens.example", "gateway-service-credential", sends_as_gateway=True)
    request: Final = _gateway_request(UserAPIKeyAuth(api_key="hashed-key"))
    quoted: Final = (
        b"lens-private-tool-argument",
        b"lens-private-tool-result",
        b"lens-private-template-input",
        b"lens-private-search-query",
        b"lens-private-search-result",
    )

    logger.log_success_event(
        {
            **request,
            "standard_logging_object": {
                **request["standard_logging_object"],
                "metadata": {
                    **request["standard_logging_object"]["metadata"],
                    "mcp_tool_call_metadata": {
                        "name": "ticket-search",
                        "arguments": {"query": "lens-private-tool-argument"},
                        "result": "lens-private-tool-result",
                    },
                    "prompt_management_metadata": {
                        "prompt_id": "support-reply",
                        "prompt_variables": {"customer_message": "lens-private-template-input"},
                        "prompt_integration": "dotprompt",
                    },
                    "vector_store_request_metadata": [
                        {
                            "vector_store_id": "handbook-store",
                            "query": "lens-private-search-query",
                            "vector_store_search_response": {"data": ["lens-private-search-result"]},
                        }
                    ],
                },
            },
        },
        None,
        _START,
        _END,
    )

    assert logger._tracer_provider.force_flush()
    body: Final = endpoint.last_request.body
    assert b"ticket-search" in body and b"support-reply" in body and b"handbook-store" in body
    assert tuple(text in body for text in quoted) == (captures,) * len(quoted)
    assert b"hashed-key" in body


@pytest.mark.parametrize(
    ("content", "user_agent", "is_title"),
    (
        ("<session>Read a file</session>", "claude-cli/1.0", True),
        ([{"type": "text", "text": "<session>Read a file</session>"}], "claude-cli/1.0", True),
        ("Give my document a title", "claude-cli/1.0", False),
        ("<session>Read a file</session>", "sample-client", False),
    ),
)
def test_only_claude_background_titles_are_marked(
    content: object,
    user_agent: str,
    is_title: bool,
    lens_collection: Callable[..., CollectionState],
    requests_mock: requests_mock.Mocker,
) -> None:
    lens_collection(CollectionSettings(mode="everyone", message_content=True))
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    logger: Final = LensLogger("https://lens.example", "example-service-key", sends_as_gateway=True)
    messages: Final = [{"role": "user", "content": content}]
    body: Final = {
        "output_config": {"format": {"schema": {"properties": {"title": {"type": "string"}}}}},
        "messages": messages,
    }
    request: Final = {
        "litellm_params": {"proxy_server_request": {"headers": {"user-agent": user_agent}, "body": body}},
        "messages": messages,
        "standard_logging_object": {"metadata": {}, "call_type": "anthropic_messages"},
    }
    logger.log_success_event(request, litellm.ModelResponse(), _START, _END)
    assert logger._tracer_provider.force_flush()
    span: Final = next(_spans_in_batch(ExportTraceServiceRequest.FromString(endpoint.last_request.body)))
    attributes: Final = {item.key: item.value.string_value for item in span.attributes}
    assert (attributes.get("query_source_safe") == "generate_session_title") is is_title


@pytest.mark.parametrize("captures", (False, True), ids=("capture-off", "capture-on"))
def test_gateway_keeps_anthropic_tool_result_error_flags(
    captures: bool,
    lens_collection: Callable[..., CollectionState],
    requests_mock: requests_mock.Mocker,
) -> None:
    lens_collection(CollectionSettings(mode="everyone", message_content=captures))
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    logger: Final = LensLogger("https://lens.example", "example-service-key", sends_as_gateway=True)
    content: Final = [{"type": "text", "text": "sample tool output"}]
    results: Final = [
        {"type": "tool_result", "tool_use_id": call_id, "content": content, "is_error": failed}
        for call_id, failed in (("first-call", True), ("second-call", False))
    ]
    request: Final = {
        "standard_logging_object": {"metadata": {}, "call_type": "anthropic_messages"},
        "messages": [{"role": "user", "content": results}],
        "litellm_params": {},
    }
    logger.log_success_event(request, litellm.ModelResponse(), _START, _END)
    assert logger._tracer_provider.force_flush()
    wire: Final = endpoint.last_request.body
    span: Final = next(_spans_in_batch(ExportTraceServiceRequest.FromString(wire)))
    attributes: Final = {attribute.key: attribute.value.string_value for attribute in span.attributes}
    if not captures:
        assert "gen_ai.input.messages" not in attributes
        assert b"sample tool output" not in wire
        return
    messages: Final = json.loads(attributes["gen_ai.input.messages"])
    assert [(message["tool_call_id"], message["parts"]) for message in messages] == [
        (
            result["tool_use_id"],
            [
                {
                    "type": "tool_call_response",
                    "id": result["tool_use_id"],
                    "response": {"content": content, "is_error": result["is_error"]},
                }
            ],
        )
        for result in results
    ]


@pytest.mark.parametrize("captures", (False, True), ids=("capture-off", "capture-on"))
@pytest.mark.parametrize("native", ("responses", "custom", "anthropic"))
def test_gateway_model_span_keeps_the_client_call_and_reported_result(
    captures: bool,
    native: str,
    lens_collection: Callable[..., CollectionState],
    requests_mock: requests_mock.Mocker,
) -> None:
    lens_collection(CollectionSettings(mode="everyone", message_content=captures))
    endpoint: Final = requests_mock.post("https://lens.example/v1/traces", content=b"")
    logger: Final = LensLogger("https://lens.example", "example-service-key", sends_as_gateway=True)
    custom: Final = native == "custom"
    call: Final = {
        "type": "custom_tool_call" if custom else "function_call",
        "call_id": "file-a",
        "name": "read",
        ("input" if custom else "arguments"): "file.txt",
    }
    history: Final = (
        [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "file-a", "name": "read", "input": "file.txt"}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "file-a", "content": "file-result"},
                    {"type": "text", "text": "Next question"},
                ],
            },
        ]
        if native == "anthropic"
        else [
            call,
            {"type": call["type"] + "_output", "call_id": "file-a", "output": "file-result"},
            {"role": "user", "content": "Next question"},
        ]
    )
    request: Final = {
        "standard_logging_object": {
            "metadata": {},
            "call_type": "anthropic_messages" if native == "anthropic" else "aresponses",
        },
        "messages": history,
        "litellm_params": {},
    }
    response: Final = (
        litellm.ModelResponse(
            choices=[
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": "file-a", "function": {"name": "read", "arguments": "file.txt"}, "type": "function"}
                        ],
                    }
                }
            ]
        )
        if native == "anthropic"
        else {"output": [call]}
    )
    logger.log_success_event(request, response, _START, _END)
    assert logger._tracer_provider.force_flush()
    body: Final = endpoint.last_request.body
    assert (b"file-result" in body) is captures
    assert (b"file.txt" in body) is captures
    if captures:
        span: Final = next(_spans_in_batch(ExportTraceServiceRequest.FromString(body)))
        attributes: Final = {attribute.key: attribute.value.string_value for attribute in span.attributes}
        assert attributes["lens.capture.source"] == "gateway"
        issued, result, followup = json.loads(attributes["gen_ai.input.messages"])
        assert issued["tool_calls"][0]["id"] == result["tool_call_id"] == "file-a"
        assert result == {
            "role": "tool",
            "parts": [{"type": "text", "content": "file-result"}],
            "tool_call_id": "file-a",
        }
        assert followup["role"] == "user"
        assert "Next question" in str(followup["parts"])
        output: Final = json.loads(attributes["gen_ai.output.messages"])[0]
        if native == "anthropic":
            assert output["tool_calls"][0]["id"] == "file-a"
            assert output["tool_calls"][0]["function"] == {"name": "read", "arguments": "file.txt"}
        else:
            assert output["parts"] == [{"type": "tool_call", "id": "file-a", "name": "read", "arguments": "file.txt"}]
