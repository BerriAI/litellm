from typing import Final

import pytest
import requests_mock
from opentelemetry import trace
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from litellm.integrations.lens.sdk_callback import LensLogger
from litellm.litellm_core_utils.litellm_logging import build_custom_logger_compatible_class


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
    assert trace.get_tracer_provider() is global_provider
    assert endpoint.call_count == 1
    assert endpoint.last_request.headers["Authorization"] == f"Bearer {key}"
    batch: Final = ExportTraceServiceRequest.FromString(endpoint.last_request.body)
    assert batch.resource_spans[0].scope_spans[0].spans[0].name == "lens-test"
