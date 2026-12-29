import asyncio, importlib, pytest_asyncio
import concurrent.futures
import contextlib
import gc
import json
import logging
import os
import sys
import threading
import time
import unittest
import weakref
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest

# Adds the grandparent directory to sys.path to allow importing project modules
from opentelemetry import trace
from opentelemetry._logs import LogRecord
from opentelemetry._logs.severity import SeverityNumber
from opentelemetry.sdk._logs import ReadableLogRecord
from opentelemetry.sdk._logs import LoggerProvider as OTLoggerProvider
from opentelemetry.sdk._logs.export import (
    InMemoryLogExporter,
    InMemoryLogRecordExporter,
    LogRecordExportResult,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import DataPointT, HistogramDataPoint, InMemoryMetricReader, MetricsData
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from parameterized import parameterized

import requests

from tests.unit.integrations.conftest import TlsSink, write_self_signed_cert
import litellm
from litellm._logging import verbose_logger
from litellm.integrations import opentelemetry as otel_module
from litellm.integrations.arize.arize_phoenix import ArizePhoenixLogger
from litellm.integrations.opentelemetry import (
    ESTIMATED_INPUT_TOKENS_ATTRIBUTE,
    LITELLM_REQUEST_SPAN_NAME,
    USAGE_PROVIDER_STATUS_ATTRIBUTE,
    OpenTelemetry,
    OpenTelemetryConfig,
    OTELMetricAttributeFilter,
    OTELSemconvCategory,
    RAW_REQUEST_SPAN_NAME,
    _normalize_team_metadata_keys,
)
from litellm.integrations.otel.model.semconv import PASSTHROUGH_OPERATION_KEY, GenAIOperation, MetricBuckets
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy import proxy_server
from litellm.proxy._types import ManagementEndpointLoggingPayload, ProxyException, SpanAttributes
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.services import ServiceLoggerPayload, ServiceTypes
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from litellm.constants import (
    FAILED_PROMPT_TOKEN_ESTIMATE_KEY,
    KUBERNETES_POD_ROUTING_KEY,
    LOGGING_WORKER_MAX_TIME_PER_COROUTINE,
    REDACTED_BY_LITELLM,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
from litellm.litellm_core_utils import litellm_logging as litellm_logging_module
from litellm.litellm_core_utils import token_counter as token_counter_module
from litellm.litellm_core_utils.token_counter import token_counter
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.hidden_params import set_hidden_params
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.base_llm.ocr.transformation import OCRPage, OCRPageDimensions, OCRResponse, OCRUsageInfo
from litellm.llms.base_llm.search.transformation import SearchResponse, SearchResult
from litellm.types.agents import LiteLLMSendMessageResponse
from litellm.types.decisions import OpenAIChoiceAnswer, OpenAIDecisionResponse, OpenAIDecisionUsage
from litellm.types.llms.openai import HttpxBinaryResponseContent
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Choices,
    Delta,
    Function,
    ModelResponse,
    ModelResponseStream,
    Message,
    StreamingChoices,
    Usage,
)
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

exporter = InMemorySpanExporter()


@pytest.fixture
def unset_global_tracer_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(trace._TRACER_PROVIDER_SET_ONCE, "_done", False)


class TestOpenTelemetryGuardrails(unittest.TestCase):
    @patch("litellm.integrations.opentelemetry.datetime")
    def test_create_guardrail_span_with_valid_info(self, mock_datetime):
        # Setup
        otel = OpenTelemetry()
        otel.tracer = MagicMock()
        mock_span = MagicMock()
        otel.tracer.start_span.return_value = mock_span

        # Create guardrail information
        guardrail_info = {
            "guardrail_name": "test_guardrail",
            "guardrail_mode": "input",
            "masked_entity_count": {"CREDIT_CARD": 2},
            "guardrail_response": "filtered_content",
            "start_time": 1609459200.0,
            "end_time": 1609459201.0,
        }

        # Create a kwargs dict with standard_logging_object containing guardrail information
        kwargs = {
            "standard_logging_object": {"guardrail_information": [guardrail_info]}
        }

        # Call the method
        otel._create_guardrail_span(kwargs=kwargs, context=None)

        # Assertions
        otel.tracer.start_span.assert_called_once()

        # print all calls to mock_span.set_attribute
        print("Calls to mock_span.set_attribute:")
        for call in mock_span.set_attribute.call_args_list:
            print(call)

        # Check that the span has the correct attributes set
        mock_span.set_attribute.assert_any_call("guardrail_name", "test_guardrail")
        mock_span.set_attribute.assert_any_call("guardrail_mode", "input")
        mock_span.set_attribute.assert_any_call(
            "guardrail_response", safe_dumps("filtered_content")
        )
        mock_span.set_attribute.assert_any_call(
            "masked_entity_count", safe_dumps({"CREDIT_CARD": 2})
        )

        # Verify that the span was ended
        mock_span.end.assert_called_once()

    def test_create_guardrail_span_with_no_info(self):
        # Setup
        otel = OpenTelemetry()
        otel.tracer = MagicMock()

        # Test with no guardrail information
        kwargs = {"standard_logging_object": {}}
        otel._create_guardrail_span(kwargs=kwargs, context=None)

        # Verify that start_span was never called
        otel.tracer.start_span.assert_not_called()

    @patch("litellm.integrations.opentelemetry.datetime")
    def test_guardrail_response_dict_is_json_serialized(self, mock_datetime):
        """Dict guardrail_response (e.g. OpenAI moderation result) must reach
        the span as a JSON string so downstream pipelines can parse it for
        metric extraction — this is the bug the PR fixes."""
        otel = OpenTelemetry()
        otel.tracer = MagicMock()
        mock_span = MagicMock()
        otel.tracer.start_span.return_value = mock_span

        moderation_payload = {
            "id": "modr-7740",
            "model": "omni-moderation-latest",
            "results": [{"categories": {"harassment": False}}],
        }
        guardrail_info = {
            "guardrail_name": "test_guardrail",
            "guardrail_mode": "input",
            "guardrail_response": moderation_payload,
            "start_time": 1609459200.0,
            "end_time": 1609459201.0,
        }
        kwargs = {
            "standard_logging_object": {"guardrail_information": [guardrail_info]}
        }

        otel._create_guardrail_span(kwargs=kwargs, context=None)

        mock_span.set_attribute.assert_any_call(
            "guardrail_response", safe_dumps(moderation_payload)
        )

    @patch("litellm.integrations.opentelemetry.datetime")
    def test_guardrail_response_none_is_skipped(self, mock_datetime):
        """When guardrail_response is None, the attribute must not be set —
        guards against round-tripping ``"null"`` into traces."""
        otel = OpenTelemetry()
        otel.tracer = MagicMock()
        mock_span = MagicMock()
        otel.tracer.start_span.return_value = mock_span

        guardrail_info = {
            "guardrail_name": "test_guardrail",
            "guardrail_mode": "input",
            "guardrail_response": None,
            "start_time": 1609459200.0,
            "end_time": 1609459201.0,
        }
        kwargs = {
            "standard_logging_object": {"guardrail_information": [guardrail_info]}
        }

        otel._create_guardrail_span(kwargs=kwargs, context=None)

        attribute_keys = [
            call.args[0] for call in mock_span.set_attribute.call_args_list
        ]
        self.assertNotIn("guardrail_response", attribute_keys)


class TestOpenTelemetryTeamAttributesOnChildSpans(unittest.TestCase):
    """team_id / team_alias must land on every child span of a
    litellm_request trace, not only the root litellm_request span."""

    def _slo_metadata(self):
        return {
            "user_api_key_team_id": "team-123",
            "user_api_key_team_alias": "my-team",
        }

    @patch("litellm.integrations.opentelemetry.datetime")
    def test_guardrail_span_has_team_attributes(self, mock_datetime):
        otel = OpenTelemetry()
        otel.tracer = MagicMock()
        mock_span = MagicMock()
        otel.tracer.start_span.return_value = mock_span

        guardrail_info = {
            "guardrail_name": "test_guardrail",
            "guardrail_mode": "input",
            "guardrail_response": "filtered_content",
            "start_time": 1609459200.0,
            "end_time": 1609459201.0,
        }
        kwargs = {
            "standard_logging_object": {
                "guardrail_information": [guardrail_info],
                "metadata": self._slo_metadata(),
            }
        }

        otel._create_guardrail_span(kwargs=kwargs, context=None)

        mock_span.set_attribute.assert_any_call(
            "metadata.user_api_key_team_id", "team-123"
        )
        mock_span.set_attribute.assert_any_call(
            "metadata.user_api_key_team_alias", "my-team"
        )

    @patch.dict(os.environ, {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": ""})
    @patch("litellm.turn_off_message_logging", False)
    def test_raw_request_span_has_team_attributes(self):
        otel = OpenTelemetry()
        otel.message_logging = True

        mock_tracer = MagicMock()
        mock_span = MagicMock()
        mock_tracer.start_span.return_value = mock_span
        otel.get_tracer_to_use_for_request = MagicMock(return_value=mock_tracer)
        otel.set_raw_request_attributes = MagicMock()
        otel._to_ns = MagicMock(return_value=1234567890)

        kwargs = {
            "litellm_params": {"metadata": {}},
            "standard_logging_object": {"metadata": self._slo_metadata()},
        }
        otel._maybe_log_raw_request(
            kwargs, {}, datetime.now(), datetime.now(), MagicMock()
        )

        mock_span.set_attribute.assert_any_call(
            "metadata.user_api_key_team_id", "team-123"
        )
        mock_span.set_attribute.assert_any_call(
            "metadata.user_api_key_team_alias", "my-team"
        )

    def test_helper_skips_when_team_values_missing(self):
        otel = OpenTelemetry()
        mock_span = MagicMock()

        otel._set_team_attributes_on_span(span=mock_span, team_id=None, team_alias=None)

        mock_span.set_attribute.assert_not_called()

    def test_helper_skips_when_team_values_are_empty_strings(self):
        """A master-key / team-less request carries user_api_key_team_id=''
        in metadata. Propagating '' to every span is noise that makes
        traces look mis-instrumented; treat empty as absent."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        otel._set_team_attributes_on_span(span=mock_span, team_id="", team_alias="")

        mock_span.set_attribute.assert_not_called()

    def test_helper_reads_metadata_from_kwargs(self):
        otel = OpenTelemetry()
        mock_span = MagicMock()

        otel._set_team_attributes_from_kwargs(
            mock_span,
            {"standard_logging_object": {"metadata": self._slo_metadata()}},
        )

        mock_span.set_attribute.assert_any_call(
            "metadata.user_api_key_team_id", "team-123"
        )
        mock_span.set_attribute.assert_any_call(
            "metadata.user_api_key_team_alias", "my-team"
        )

    def test_helper_handles_missing_standard_logging_object(self):
        otel = OpenTelemetry()
        mock_span = MagicMock()

        otel._set_team_attributes_from_kwargs(mock_span, {})

        mock_span.set_attribute.assert_not_called()

    def test_failure_hook_exception_span_has_team_attributes(self):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer(__name__)

        otel = OpenTelemetry()
        otel.tracer = tracer
        server_span = tracer.start_span("Received Proxy Server Request")

        user_api_key_dict = MagicMock()
        user_api_key_dict.parent_otel_span = server_span
        user_api_key_dict.team_id = "team-123"
        user_api_key_dict.team_alias = "my-team"

        asyncio.run(
            otel.async_post_call_failure_hook(
                request_data={},
                original_exception=ValueError("boom"),
                user_api_key_dict=user_api_key_dict,
                traceback_str="trace",
            )
        )

        finished = {s.name: s for s in exporter.get_finished_spans()}
        exception_span = finished["Failed Proxy Server Request"]
        assert exception_span.attributes["metadata.user_api_key_team_id"] == "team-123"
        assert (
            exception_span.attributes["metadata.user_api_key_team_alias"] == "my-team"
        )


def test_v1_routing_diagnostics_add_scalar_attributes_and_preserve_legacy_metadata() -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=provider)
    decision: Final = {
        "router_model_name": "auto-router",
        "routed_model": "answer",
        "router_config_id": "definition-1",
        "cause": "heuristic",
        "classifier_failure_reason": "timeout",
        "classifier_error_type": "TimeoutError",
        "classifier_input_budget_tokens": 24576,
        "classifier_input_tokens": 23000,
        "classifier_input_count_method": "estimated_tokens",
        "classifier_input_truncated": True,
        "classifier_input_budget_status": "truncated",
        "classifier_cost": 0.001,
    }
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "answer",
                "standard_logging_object": {
                    "id": "routing-call",
                    "call_type": "acompletion",
                    "metadata": {"routing_decision": decision},
                },
            },
            {"model": "answer", "choices": [], "usage": {}},
        )
    (finished,) = exporter.get_finished_spans()
    actual: Final = {
        key: value for key, value in finished.attributes.items() if key.startswith("litellm.routing.")
    }
    assert actual == {f"litellm.routing.{key}": value for key, value in decision.items()}
    assert finished.attributes["metadata.routing_decision"] == str(decision)


@pytest.mark.parametrize(
    ("decision", "expected"),
    [({"router_model_name": "auto-router", "routed_model": "answer"}, "answer"), ("not-a-mapping", "auto-router")],
    ids=["routed", "malformed-decision"],
)
def test_v1_auto_router_response_model_names_the_routed_model(decision: object, expected: str) -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=provider)
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "gpt-4o-mini",
                "standard_logging_object": {
                    "id": "routing-call",
                    "call_type": "acompletion",
                    "model_group": "auto-router",
                    "metadata": {"routing_decision": decision},
                },
            },
            {"model": "auto-router", "choices": [], "usage": {"prompt_tokens": 3}},
        )
    (finished,) = exporter.get_finished_spans()
    attributes: Final = finished.attributes
    assert (attributes["gen_ai.response.model"], attributes["gen_ai.usage.input_tokens"]) == (expected, 3)


def _response_with_provider_model(model: str, provider_model: str | None) -> litellm.ModelResponse:
    response: Final = litellm.ModelResponse(model=model)
    if provider_model:
        set_hidden_params(response, {"provider_response_model": provider_model})
    return response


def _aliased_response(provider_model: str | None) -> litellm.ModelResponse:
    return _response_with_provider_model("qwen-small", provider_model)


def _streamed_aliased_response(provider_model: str | None) -> litellm.ModelResponse:
    wrapper: Final = CustomStreamWrapper(
        completion_stream=None,
        model="qwen-small",
        logging_obj=Logging(
            model="qwen-small",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="acompletion",
            start_time=1.0,
            litellm_call_id="alias-call",
            function_id="test",
        ),
        custom_llm_provider="hosted_vllm",
    )
    chunks: Final = tuple(
        wrapper.chunk_creator(
            chunk=ModelResponseStream(
                id="chunk-1",
                model=provider_model,
                choices=[StreamingChoices(finish_reason=finish_reason, index=0, delta=delta)],
            )
        )
        for finish_reason, delta in ((None, Delta(content="hi")), ("stop", Delta()))
    )
    assembled: Final = litellm.stream_chunk_builder(chunks=list(chunks))
    assert isinstance(assembled, litellm.ModelResponse) and assembled.model == "qwen-small"
    return assembled


def _logged_model_names(
    response_obj: object, latest_semconv: bool, model_group: str = "qwen-small", decision: object = None
) -> tuple[object, object, object]:
    semconv: Final = {OTELSemconvCategory.GEN_AI_LATEST_EXPERIMENTAL} if latest_semconv else set[OTELSemconvCategory]()
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with patch.dict(os.environ, {"OTEL_SEMCONV_STABILITY_OPT_IN": ""}):
        otel: Final = OpenTelemetry(
            config=OpenTelemetryConfig(semconv_stability_opt_in=semconv), tracer_provider=provider
        )
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "qwen-dep",
                "standard_logging_object": {
                    "id": "alias-call",
                    "call_type": "acompletion",
                    "model_group": model_group,
                    "metadata": {"routing_decision": decision},
                },
            },
            response_obj,
        )
    (finished,) = exporter.get_finished_spans()
    attributes: Final = finished.attributes
    return (
        attributes.get("gen_ai.response.model"),
        attributes.get("litellm.model_group"),
        attributes.get("gen_ai.request.model"),
    )


@pytest.mark.parametrize(
    ("make_response", "provider_model", "latest_semconv", "expected_response_model"),
    [
        (_aliased_response, "Qwen3-0.6B-served", True, "Qwen3-0.6B-served"),
        (_streamed_aliased_response, "Qwen3-0.6B-served", True, "Qwen3-0.6B-served"),
        (_aliased_response, None, True, "qwen-dep"),
        (_aliased_response, "Qwen3-0.6B-served", False, "qwen-small"),
        (_streamed_aliased_response, "Qwen3-0.6B-served", False, "qwen-small"),
    ],
    ids=["semconv", "semconv-streamed", "semconv-deployment-fallback", "legacy", "legacy-streamed"],
)
def test_aliased_response_model_names_the_provider_model_only_under_latest_semconv(
    make_response: Callable[[str | None], litellm.ModelResponse],
    provider_model: str | None,
    latest_semconv: bool,
    expected_response_model: str,
) -> None:
    assert _logged_model_names(make_response(provider_model), latest_semconv) == (
        expected_response_model,
        "qwen-small",
        "qwen-dep",
    )


@pytest.mark.parametrize(
    ("provider_model", "expected_response_model"),
    [("Qwen3-0.6B-served", "Qwen3-0.6B-served"), (None, "answer")],
    ids=["provider-model", "routed-model"],
)
def test_latest_semconv_auto_router_response_model_prefers_provider_then_routed_model(
    provider_model: str | None, expected_response_model: str
) -> None:
    assert _logged_model_names(
        _response_with_provider_model("auto-router", provider_model),
        latest_semconv=True,
        model_group="auto-router",
        decision={"router_model_name": "auto-router", "routed_model": "answer"},
    ) == (expected_response_model, "auto-router", "qwen-dep")


def test_v1_server_tool_calls_lead_the_completion_function_call_attributes() -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=provider)
    response_obj: Final = litellm.ModelResponse(
        choices=[
            litellm.Choices(
                index=0,
                finish_reason="tool_calls",
                message=litellm.Message(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                        }
                    ],
                    provider_specific_fields={
                        "server_tool_calls": [
                            {
                                "id": "srvtoolu_01",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "persimmon"}'},
                            }
                        ]
                    },
                ),
            )
        ],
    )
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "claude-opus-5-5",
                "standard_logging_object": {"id": "server-tools-call", "call_type": "acompletion", "metadata": {}},
            },
            response_obj,
        )
    (finished,) = exporter.get_finished_spans()
    function_call_attributes: Final = {
        key: value for key, value in finished.attributes.items() if ".function_call." in key
    }
    assert function_call_attributes == {
        f"{SpanAttributes.LLM_COMPLETIONS.value}.0.function_call.name": "web_search",
        f"{SpanAttributes.LLM_COMPLETIONS.value}.0.function_call.arguments": '{"query": "persimmon"}',
        f"{SpanAttributes.LLM_COMPLETIONS.value}.1.function_call.name": "get_weather",
        f"{SpanAttributes.LLM_COMPLETIONS.value}.1.function_call.arguments": '{"city": "SF"}',
    }


def test_v1_server_tool_calls_stay_in_the_gen_ai_input_and_output_messages() -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=provider)
    weather_call: Final = {
        "id": "toolu_01",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
    }
    search_call: Final = {
        "id": "srvtoolu_01",
        "type": "function",
        "function": {"name": "web_search", "arguments": '{"query": "persimmon"}'},
    }
    replayed_assistant: Final = {
        "role": "assistant",
        "content": "Searching.",
        "tool_calls": [weather_call],
        "provider_specific_fields": {"server_tool_calls": [search_call]},
    }
    response_obj: Final = litellm.ModelResponse(
        choices=[
            litellm.Choices(
                index=0,
                finish_reason="tool_calls",
                message=litellm.Message(
                    role="assistant",
                    content=None,
                    tool_calls=[weather_call],
                    provider_specific_fields={"server_tool_calls": [search_call]},
                ),
            )
        ],
    )
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "claude-opus-5-5",
                "messages": [{"role": "user", "content": "Weather?"}, replayed_assistant],
                "standard_logging_object": {"id": "server-tools-call", "call_type": "acompletion", "metadata": {}},
            },
            response_obj,
        )
    (finished,) = exporter.get_finished_spans()
    input_messages: Final = json.loads(finished.attributes[SpanAttributes.GEN_AI_INPUT_MESSAGES.value])
    output_messages: Final = json.loads(finished.attributes[SpanAttributes.GEN_AI_OUTPUT_MESSAGES.value])
    assert [call["id"] for call in input_messages[1]["tool_calls"]] == ["srvtoolu_01", "toolu_01"]
    assert [call["id"] for call in output_messages[0]["tool_calls"]] == ["srvtoolu_01", "toolu_01"]


def test_v1_pod_routing_none_matches_other_none_metadata_attributes() -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=provider)
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "answer",
                "standard_logging_object": {
                    "id": "routing-call",
                    "call_type": "acompletion",
                    "metadata": {
                        KUBERNETES_POD_ROUTING_KEY: None,
                        "other_none": None,
                    },
                },
            },
            {"model": "answer", "choices": [], "usage": {}},
        )
    (finished,) = exporter.get_finished_spans()
    routing_attribute: Final = finished.attributes["metadata.kubernetes_pod_routing"]
    assert routing_attribute == finished.attributes["metadata.other_none"]
    assert routing_attribute != "null"


@pytest.mark.parametrize("decision", ["custom", 42, ["custom"]])
def test_v1_malformed_routing_metadata_preserves_inference_attributes(decision: object) -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=provider)
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "answer",
                "standard_logging_object": {
                    "id": "routing-call",
                    "call_type": "acompletion",
                    "metadata": {"routing_decision": decision},
                },
            },
            {"model": "answer", "choices": [], "usage": {}},
        )
    (finished,) = exporter.get_finished_spans()
    assert finished.attributes["gen_ai.request.model"] == "answer"
    assert not any(key.startswith("litellm.routing.") for key in finished.attributes)


def _a2a_span_attributes(call_type: str, response_obj: object) -> Mapping[str, object]:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=provider)
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "a2a_agent/echo",
                "call_type": call_type,
                "messages": "default-message-value",
                "standard_logging_object": {"id": "a2a-call", "call_type": call_type, "metadata": {}},
            },
            response_obj,
        )
    (finished,) = exporter.get_finished_spans()
    return finished.attributes or {}


_FAILED_A2A_RESULT: Final = {"kind": "task", "id": "task-1", "status": {"state": "failed"}}


def test_v1_a2a_send_message_span_reports_failed_task_state() -> None:
    response: Final = LiteLLMSendMessageResponse.from_dict({"id": "1", "jsonrpc": "2.0", "result": _FAILED_A2A_RESULT})

    attributes: Final = _a2a_span_attributes("asend_message", response)

    assert attributes["a2a.task.state"] == "failed"
    assert attributes[SpanAttributes.GEN_AI_OPERATION_NAME.value] == "asend_message"
    assert SpanAttributes.GEN_AI_INPUT_MESSAGES.value not in attributes


def test_v1_a2a_streaming_span_reports_failed_task_state() -> None:
    final_event: Final = {"kind": "status-update", "taskId": "task-1", "status": {"state": "failed"}, "final": True}

    attributes: Final = _a2a_span_attributes(
        "asend_message_streaming", {"id": "1", "jsonrpc": "2.0", "usage": {}, "result": final_event}
    )

    assert attributes["a2a.task.state"] == "failed"


@pytest.mark.parametrize(
    ("call_type", "result"),
    [
        ("asend_message", {"kind": "message", "role": "agent", "parts": []}),
        ("acompletion", _FAILED_A2A_RESULT),
    ],
)
def test_v1_span_omits_a2a_task_state_without_an_a2a_task(call_type: str, result: Mapping[str, object]) -> None:
    attributes: Final = _a2a_span_attributes(call_type, {"id": "1", "result": result})

    assert "a2a.task.state" not in attributes


class TestOpenTelemetryCostBreakdown(unittest.TestCase):
    def test_cost_breakdown_emitted_to_otel_span(self):
        """
        Test that cost breakdown from StandardLoggingPayload is emitted to OpenTelemetry span attributes.
        """
        otel = OpenTelemetry()
        mock_span = MagicMock()

        cost_breakdown = {
            "input_cost": 0.001,
            "output_cost": 0.002,
            "total_cost": 0.003,
            "tool_usage_cost": 0.0001,
            "original_cost": 0.004,
            "discount_percent": 0.25,
            "discount_amount": 0.001,
        }

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "cost_breakdown": cost_breakdown,
            },
        }

        response_obj = {
            "id": "test-response-id",
            "model": "gpt-4",
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        mock_span.set_attribute.assert_any_call("gen_ai.cost.input_cost", 0.001)
        mock_span.set_attribute.assert_any_call("gen_ai.cost.output_cost", 0.002)
        mock_span.set_attribute.assert_any_call("gen_ai.cost.total_cost", 0.003)
        mock_span.set_attribute.assert_any_call("gen_ai.cost.tool_usage_cost", 0.0001)
        mock_span.set_attribute.assert_any_call("gen_ai.cost.original_cost", 0.004)
        mock_span.set_attribute.assert_any_call("gen_ai.cost.discount_percent", 0.25)
        mock_span.set_attribute.assert_any_call("gen_ai.cost.discount_amount", 0.001)

    def test_cost_breakdown_with_partial_fields(self):
        """
        Test that cost breakdown works correctly when only some fields are present.
        """
        otel = OpenTelemetry()
        mock_span = MagicMock()

        cost_breakdown = {
            "input_cost": 0.001,
            "output_cost": 0.002,
            "total_cost": 0.003,
        }

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "cost_breakdown": cost_breakdown,
            },
        }

        response_obj = {
            "id": "test-response-id",
            "model": "gpt-4",
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        mock_span.set_attribute.assert_any_call("gen_ai.cost.input_cost", 0.001)
        mock_span.set_attribute.assert_any_call("gen_ai.cost.output_cost", 0.002)
        mock_span.set_attribute.assert_any_call("gen_ai.cost.total_cost", 0.003)

        call_args_list = [call[0] for call in mock_span.set_attribute.call_args_list]
        assert ("gen_ai.cost.tool_usage_cost", 0.0001) not in call_args_list
        assert ("gen_ai.cost.original_cost", 0.004) not in call_args_list

    def test_cache_hit_span_carries_cache_indicator_and_saved_cost(self):
        """
        A cache-hit span reports litellm.cache_hit and litellm.saved_cache_cost so cost
        attribution can tell a cache-served response apart from a billed call.
        """
        otel: Final = OpenTelemetry()
        mock_span: Final = MagicMock()

        kwargs: Final = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "cache_hit": True,
                "saved_cache_cost": 0.003,
                "cost_breakdown": {"input_cost": 0.0, "output_cost": 0.0, "total_cost": 0.0, "tool_usage_cost": 0.0},
            },
        }

        response_obj: Final = {
            "id": "test-response-id",
            "model": "gpt-4",
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        mock_span.set_attribute.assert_any_call("litellm.cache_hit", True)
        mock_span.set_attribute.assert_any_call("gen_ai.response.cached", True)
        mock_span.set_attribute.assert_any_call("litellm.saved_cache_cost", 0.003)
        mock_span.set_attribute.assert_any_call("gen_ai.cost.total_cost", 0.0)
        mock_span.set_attribute.assert_any_call("gen_ai.cost.input_cost", 0.0)
        mock_span.set_attribute.assert_any_call("gen_ai.cost.output_cost", 0.0)

    def test_non_cache_hit_span_reports_cache_hit_false(self):
        otel: Final = OpenTelemetry()
        mock_span: Final = MagicMock()

        kwargs: Final = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "cache_hit": False,
            },
        }

        response_obj: Final = {
            "id": "test-response-id",
            "model": "gpt-4",
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        call_args_list: Final = [call[0] for call in mock_span.set_attribute.call_args_list]
        assert ("litellm.cache_hit", False) in call_args_list
        assert all(key != "gen_ai.response.cached" for key, _value in call_args_list)
        assert all(key != "litellm.saved_cache_cost" for key, _value in call_args_list)
        assert all(not key.startswith("gen_ai.cost.") for key, _value in call_args_list)


class TestOpenTelemetryProviderInitialization(unittest.TestCase):
    """Test suite for verifying provider initialization respects existing providers"""

    def test_init_tracing_respects_existing_tracer_provider(self):
        """
        Unit test: _init_tracing() should respect existing TracerProvider.

        When a TracerProvider already exists (e.g., set by Langfuse SDK),
        LiteLLM should use it instead of creating a new one.
        """
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider

        # Setup: Create and set an existing TracerProvider
        tracer_provider = TracerProvider()
        trace.set_tracer_provider(tracer_provider)
        existing_provider = trace.get_tracer_provider()

        # Act: Initialize OpenTelemetry integration (should detect existing provider)
        otel_integration = OpenTelemetry()

        # Assert: The existing provider should still be active
        current_provider = trace.get_tracer_provider()
        assert (
            current_provider is existing_provider
        ), "Existing TracerProvider should be respected and not overridden"

    @patch.dict(
        os.environ, {"LITELLM_OTEL_INTEGRATION_ENABLE_METRICS": "true"}, clear=True
    )
    def test_init_metrics_creates_instruments_under_their_published_names(self):
        """
        The v1 engine's instrument names are a public contract.

        Every name here is what a backend queries: four are GenAI semantic
        conventions and gen_ai.usage.cost is the name backends query for spend.
        A rename is breaking for anyone charting them, so it has to be a
        deliberate edit to the shared Metric constants and to this list, never
        a silent drift between the v1 and v2 engines.
        """
        from opentelemetry import metrics

        metrics.set_meter_provider(MeterProvider(metric_readers=[InMemoryMetricReader()]))
        otel_integration = OpenTelemetry(config=OpenTelemetryConfig.from_env())

        assert {
            otel_integration._operation_duration_histogram.name,
            otel_integration._token_usage_histogram.name,
            otel_integration._cost_histogram.name,
            otel_integration._time_to_first_token_histogram.name,
            otel_integration._time_per_output_token_histogram.name,
            otel_integration._response_duration_histogram.name,
        } == {
            "gen_ai.client.operation.duration",
            "gen_ai.client.token.usage",
            "gen_ai.usage.cost",
            "gen_ai.server.time_to_first_token",
            "gen_ai.server.time_per_output_token",
            "gen_ai.client.response.duration",
        }

    @patch.dict(
        os.environ, {"LITELLM_OTEL_INTEGRATION_ENABLE_METRICS": "true"}, clear=True
    )
    def test_init_metrics_respects_existing_meter_provider(self):
        """
        Unit test: _init_metrics() should respect existing MeterProvider.

        When a MeterProvider already exists (e.g., set by Langfuse SDK),
        LiteLLM should use it instead of creating a new one.
        """
        from opentelemetry import metrics
        from opentelemetry.sdk.metrics import MeterProvider

        # Create and set an existing MeterProvider
        meter_provider = MeterProvider()
        metrics.set_meter_provider(meter_provider)
        existing_provider = metrics.get_meter_provider()

        # Act: Initialize OpenTelemetry integration (should detect existing provider)
        config = OpenTelemetryConfig.from_env()
        otel_integration = OpenTelemetry(config=config)

        # Assert: The existing provider should still be active
        current_provider = metrics.get_meter_provider()
        assert (
            current_provider is existing_provider
        ), "Existing MeterProvider should be respected and not overridden"

    @patch.dict(
        os.environ, {"LITELLM_OTEL_INTEGRATION_ENABLE_EVENTS": "true"}, clear=True
    )
    def test_init_logs_respects_existing_logger_provider(self):
        """
        Unit test: _init_logs() should respect existing LoggerProvider.

        When a LoggerProvider already exists (e.g., set by Langfuse SDK),
        LiteLLM should use it instead of creating a new one.
        """
        from opentelemetry._logs import get_logger_provider, set_logger_provider
        from opentelemetry.sdk._logs import LoggerProvider as OTLoggerProvider

        # Create and set an existing LoggerProvider
        logger_provider = OTLoggerProvider()
        set_logger_provider(logger_provider)
        existing_provider = get_logger_provider()

        # Act: Initialize OpenTelemetry integration (should detect existing provider)
        config = OpenTelemetryConfig.from_env()
        otel_integration = OpenTelemetry(config=config)

        # Assert: The existing provider should still be active
        current_provider = get_logger_provider()
        assert (
            current_provider is existing_provider
        ), "Existing LoggerProvider should be respected and not overridden"


class TestOpenTelemetryDualHandlerIsolation(unittest.TestCase):
    """Two OpenTelemetry handlers coexisting via skip_set_global=True
    must each get their own provider for every signal (tracer/meter/logger)."""

    @staticmethod
    def _wire_span_processor(exporter):
        """Context manager: while active, the next OpenTelemetry instance
        wires its TracerProvider to `exporter`."""
        return patch.object(
            OpenTelemetry,
            "_get_span_processor",
            lambda self, dynamic_headers=None: SimpleSpanProcessor(exporter),
        )

    def test_skip_set_global_creates_isolated_tracer_provider(self):
        from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider

        fake_existing = SDKTracerProvider()
        own_exporter = InMemorySpanExporter()
        cfg = OpenTelemetryConfig(
            exporter="console", service_name="iso-test", skip_set_global=True
        )
        with (
            patch.object(trace, "get_tracer_provider", return_value=fake_existing),
            patch.object(trace, "set_tracer_provider") as mock_set,
            self._wire_span_processor(own_exporter),
        ):
            handler = OpenTelemetry(config=cfg)

        self.assertIsNot(handler._tracer_provider, fake_existing)
        mock_set.assert_not_called()

        handler.tracer.start_span("isolation_check").end()
        handler._tracer_provider.force_flush(2000)
        self.assertEqual(
            [s.name for s in own_exporter.get_finished_spans()],
            ["isolation_check"],
        )

    def test_skip_set_global_via_callback_name_back_compat(self):
        from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider

        fake_existing = SDKTracerProvider()
        cfg = OpenTelemetryConfig(exporter="console", service_name="lf-back-compat")
        with (
            patch.object(trace, "get_tracer_provider", return_value=fake_existing),
            patch.object(trace, "set_tracer_provider"),
            self._wire_span_processor(InMemorySpanExporter()),
        ):
            handler = OpenTelemetry(config=cfg, callback_name="langfuse_otel")

        self.assertIsNot(handler._tracer_provider, fake_existing)

    def test_default_behavior_reuses_existing_sdk_tracer_provider(self):
        from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider

        fake_existing = SDKTracerProvider()
        with patch.object(trace, "get_tracer_provider", return_value=fake_existing):
            handler = OpenTelemetry(config=OpenTelemetryConfig(service_name="shared"))
        self.assertIs(handler._tracer_provider, fake_existing)

    def test_skip_set_global_creates_isolated_meter_provider(self):
        from opentelemetry import metrics
        from opentelemetry.sdk.metrics import MeterProvider as SDKMeterProvider

        fake_existing = SDKMeterProvider()
        cfg = OpenTelemetryConfig(
            exporter="console",
            service_name="meter-iso-test",
            enable_metrics=True,
            skip_set_global=True,
        )
        with (
            patch.object(metrics, "get_meter_provider", return_value=fake_existing),
            patch.object(metrics, "set_meter_provider") as mock_set,
            self._wire_span_processor(InMemorySpanExporter()),
        ):
            handler = OpenTelemetry(config=cfg)

        self.assertIsNot(handler._meter_provider, fake_existing)
        mock_set.assert_not_called()

    def test_skip_set_global_creates_isolated_logger_provider(self):
        from opentelemetry import _logs
        from opentelemetry.sdk._logs import LoggerProvider as SDKLoggerProvider

        fake_existing = SDKLoggerProvider()
        cfg = OpenTelemetryConfig(
            exporter="console",
            service_name="logger-iso-test",
            enable_events=True,
            skip_set_global=True,
        )
        with (
            patch.object(_logs, "get_logger_provider", return_value=fake_existing),
            patch.object(_logs, "set_logger_provider") as mock_set,
            self._wire_span_processor(InMemorySpanExporter()),
        ):
            handler = OpenTelemetry(config=cfg)

        self.assertIsNot(handler._logger_provider, fake_existing)
        mock_set.assert_not_called()

    def test_emitted_logs_route_to_isolated_logger_provider(self):
        # End-to-end: emitted logs land in the handler's private LoggerProvider,
        # not the global one. Guards against get_logger() bypassing self._logger_provider.
        from opentelemetry import _logs
        from opentelemetry.sdk._logs import LoggerProvider as SDKLoggerProvider

        global_exporter = InMemoryLogExporter()
        fake_existing = SDKLoggerProvider()
        fake_existing.add_log_record_processor(
            SimpleLogRecordProcessor(global_exporter)
        )

        private_exporter = InMemoryLogExporter()
        cfg = OpenTelemetryConfig(
            exporter="console",
            service_name="logger-emit-test",
            enable_events=True,
            skip_set_global=True,
        )
        with (
            patch.object(_logs, "get_logger_provider", return_value=fake_existing),
            patch.object(_logs, "set_logger_provider"),
            patch.object(
                OpenTelemetry, "_get_log_exporter", return_value=private_exporter
            ),
            self._wire_span_processor(InMemorySpanExporter()),
        ):
            handler = OpenTelemetry(config=cfg)

        span = handler.tracer.start_span("emit-test")
        handler._emit_semantic_logs(
            kwargs={"messages": [{"role": "user", "content": "hi"}]},
            response_obj={"choices": []},
            span=span,
        )
        span.end()
        handler._logger_provider.force_flush(2000)

        self.assertGreater(len(private_exporter.get_finished_logs()), 0)
        self.assertEqual(len(global_exporter.get_finished_logs()), 0)

    def test_two_handlers_each_receive_their_own_spans(self):
        # Handler A gets explicit injection (production-ish: claims the global).
        exporter_a = InMemorySpanExporter()
        provider_a = TracerProvider()
        provider_a.add_span_processor(SimpleSpanProcessor(exporter_a))
        handler_a = OpenTelemetry(
            config=OpenTelemetryConfig(service_name="handler-a"),
            tracer_provider=provider_a,
        )

        # Handler B comes along with the global appearing to be A's provider.
        exporter_b = InMemorySpanExporter()
        cfg_b = OpenTelemetryConfig(
            exporter="console", service_name="handler-b", skip_set_global=True
        )
        with (
            patch.object(trace, "get_tracer_provider", return_value=provider_a),
            patch.object(trace, "set_tracer_provider"),
            self._wire_span_processor(exporter_b),
        ):
            handler_b = OpenTelemetry(config=cfg_b)

        self.assertIsNot(handler_a._tracer_provider, handler_b._tracer_provider)

        handler_a.tracer.start_span("from_handler_a").end()
        handler_b.tracer.start_span("from_handler_b").end()
        provider_a.force_flush(2000)
        handler_b._tracer_provider.force_flush(2000)

        self.assertEqual(
            sorted(s.name for s in exporter_a.get_finished_spans()),
            ["from_handler_a"],
        )
        self.assertEqual(
            sorted(s.name for s in exporter_b.get_finished_spans()),
            ["from_handler_b"],
        )


class TestOpenTelemetryCaptureMessageContent(unittest.TestCase):
    """OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT and the
    OpenTelemetryConfig.capture_message_content programmatic override
    drive what the handler captures in spans vs events."""

    @staticmethod
    def _make(env=None, config_value=None, message_logging=True):
        env_dict = (
            {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": env}
            if env is not None
            else {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": ""}
        )
        with patch.dict(os.environ, env_dict):
            handler = OpenTelemetry(
                config=OpenTelemetryConfig(
                    exporter="console", capture_message_content=config_value
                )
            )
            handler.message_logging = message_logging
            return handler, handler._resolve_capture_mode()

    def test_no_explicit_setting_falls_back_to_message_logging_true(self):
        _, mode = self._make()
        self.assertEqual(mode, "SPAN_AND_EVENT")

    def test_no_explicit_setting_falls_back_to_message_logging_false(self):
        _, mode = self._make(message_logging=False)
        self.assertEqual(mode, "NO_CONTENT")

    def test_env_var_no_content(self):
        _, mode = self._make(env="NO_CONTENT")
        self.assertEqual(mode, "NO_CONTENT")

    def test_env_var_span_only(self):
        _, mode = self._make(env="SPAN_ONLY")
        self.assertEqual(mode, "SPAN_ONLY")

    def test_env_var_event_only(self):
        _, mode = self._make(env="EVENT_ONLY")
        self.assertEqual(mode, "EVENT_ONLY")

    def test_env_var_span_and_event(self):
        _, mode = self._make(env="SPAN_AND_EVENT")
        self.assertEqual(mode, "SPAN_AND_EVENT")

    def test_env_var_legacy_true_maps_to_event_only(self):
        _, mode = self._make(env="true")
        self.assertEqual(mode, "EVENT_ONLY")

    def test_env_var_legacy_false_maps_to_no_content(self):
        for env in ("false", "0"):
            with self.subTest(env=env):
                _, mode = self._make(env=env)
                self.assertEqual(mode, "NO_CONTENT")

    def test_env_var_unknown_value_falls_through_to_legacy(self):
        _, mode = self._make(env="garbage", message_logging=True)
        self.assertEqual(mode, "SPAN_AND_EVENT")

    def test_config_field_overrides_env(self):
        _, mode = self._make(env="EVENT_ONLY", config_value="SPAN_ONLY")
        self.assertEqual(mode, "SPAN_ONLY")

    def test_turn_off_message_logging_forces_no_content(self):
        with patch("litellm.turn_off_message_logging", True):
            _, mode = self._make(env="SPAN_AND_EVENT", message_logging=True)
            self.assertEqual(mode, "NO_CONTENT")

    def test_capture_in_span_and_event_predicates(self):
        cases = {
            "NO_CONTENT": (False, False),
            "SPAN_ONLY": (True, False),
            "EVENT_ONLY": (False, True),
            "SPAN_AND_EVENT": (True, True),
        }
        for mode, (in_span, in_event) in cases.items():
            handler, _ = self._make(env=mode)
            self.assertEqual(handler._capture_in_span(), in_span, msg=mode)
            self.assertEqual(handler._capture_in_event(), in_event, msg=mode)

    def test_two_handlers_can_have_different_modes(self):
        # FIL's stated requirement: one handler strips content, the other keeps it.
        with patch.dict(
            os.environ, {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": ""}
        ):
            stripped = OpenTelemetry(
                config=OpenTelemetryConfig(
                    exporter="console", capture_message_content="NO_CONTENT"
                )
            )
            kept = OpenTelemetry(
                config=OpenTelemetryConfig(
                    exporter="console", capture_message_content="SPAN_AND_EVENT"
                )
            )
        self.assertEqual(stripped._resolve_capture_mode(), "NO_CONTENT")
        self.assertEqual(kept._resolve_capture_mode(), "SPAN_AND_EVENT")
        self.assertFalse(stripped._capture_in_span())
        self.assertFalse(stripped._capture_in_event())
        self.assertTrue(kept._capture_in_span())
        self.assertTrue(kept._capture_in_event())


class TestOpenTelemetrySemconvStability(unittest.TestCase):
    """OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental opts into
    semconv-conformant span shape (name, kind, no raw_gen_ai_request child)."""

    @staticmethod
    def _make(env=None, config_value=None):
        env_value = env if env is not None else ""
        with patch.dict(os.environ, {"OTEL_SEMCONV_STABILITY_OPT_IN": env_value}):
            return OpenTelemetry(
                config=OpenTelemetryConfig(
                    exporter="console",
                    semconv_stability_opt_in=config_value or set(),
                )
            )

    def test_default_unset_keeps_legacy_span_name(self):
        h = self._make()
        self.assertFalse(h._gen_ai_semconv_latest_experimental)
        kwargs = {"model": "gpt-4", "call_type": "acompletion"}
        self.assertEqual(h._get_span_name(kwargs), "litellm_request")

    def test_opt_in_emits_semconv_span_name(self):
        h = self._make(env="gen_ai_latest_experimental")
        self.assertTrue(h._gen_ai_semconv_latest_experimental)
        kwargs = {"model": "gpt-4", "call_type": "acompletion"}
        self.assertEqual(h._get_span_name(kwargs), "chat gpt-4")

    def test_opt_in_supports_comma_separated_categories(self):
        h = self._make(env="other_category,gen_ai_latest_experimental")
        self.assertTrue(h._gen_ai_semconv_latest_experimental)

    def test_opt_in_ignores_unrelated_category(self):
        h = self._make(env="some_other_category")
        self.assertFalse(h._gen_ai_semconv_latest_experimental)

    def test_config_field_enables_without_env(self):
        h = self._make(
            env="", config_value={OTELSemconvCategory.GEN_AI_LATEST_EXPERIMENTAL}
        )
        self.assertTrue(h._gen_ai_semconv_latest_experimental)

    def test_config_field_unions_with_env(self):
        h = self._make(
            env="gen_ai_latest_experimental",
            config_value={OTELSemconvCategory.GEN_AI_LATEST_EXPERIMENTAL},
        )
        self.assertTrue(h._gen_ai_semconv_latest_experimental)

    def test_operation_name_for_embeddings(self):
        h = self._make(env="gen_ai_latest_experimental")
        kwargs = {
            "model": "text-embedding-3-small",
            "call_type": "aembedding",
        }
        self.assertEqual(h._get_span_name(kwargs), "embeddings text-embedding-3-small")

    def test_operation_name_for_text_completion(self):
        h = self._make(env="gen_ai_latest_experimental")
        kwargs = {"model": "babbage-002", "call_type": "atext_completion"}
        self.assertEqual(h._get_span_name(kwargs), "text_completion babbage-002")

    def test_operation_name_defaults_to_chat(self):
        h = self._make(env="gen_ai_latest_experimental")
        kwargs = {"model": "claude-sonnet-4-5", "call_type": "unknown"}
        self.assertEqual(h._get_span_name(kwargs), "chat claude-sonnet-4-5")

    def test_passthrough_operation_names_the_span(self) -> None:
        h: Final = self._make(env="gen_ai_latest_experimental")
        kwargs: Final = {
            "model": "unknown",
            "call_type": "pass_through_endpoint",
            PASSTHROUGH_OPERATION_KEY: GenAIOperation.RETRIEVAL,
        }
        self.assertEqual(h._get_span_name(kwargs), "retrieval unknown")

    def test_generation_name_metadata_overrides_semconv_name(self):
        h = self._make(env="gen_ai_latest_experimental")
        kwargs = {
            "model": "gpt-4",
            "call_type": "acompletion",
            "litellm_params": {"metadata": {"generation_name": "user-named-span"}},
        }
        self.assertEqual(h._get_span_name(kwargs), "user-named-span")

    def test_opt_in_skips_raw_gen_ai_request_span(self):
        h = self._make(env="gen_ai_latest_experimental")
        h._maybe_log_raw_request = OpenTelemetry._maybe_log_raw_request.__get__(h)
        h.tracer = MagicMock()
        h.set_raw_request_attributes = MagicMock()
        kwargs = {"litellm_params": {"metadata": {}}}
        h._maybe_log_raw_request(kwargs, {}, None, None, MagicMock())
        h.tracer.start_span.assert_not_called()

    def test_semconv_request_attributes_emit_when_present(self):
        h = self._make(env="gen_ai_latest_experimental")
        span = MagicMock()
        optional_params = {
            "frequency_penalty": 0.5,
            "presence_penalty": 0.2,
            "top_k": 40,
            "seed": 42,
            "stop": ["\n\n"],
            "stream": True,
            "n": 3,
        }
        h._set_semconv_request_attributes(span, optional_params)
        calls = {
            c.args[0] if c.args else c.kwargs.get("key"): c
            for c in span.set_attribute.call_args_list
        }
        self.assertIn("gen_ai.request.frequency_penalty", calls)
        self.assertIn("gen_ai.request.presence_penalty", calls)
        self.assertIn("gen_ai.request.top_k", calls)
        self.assertIn("gen_ai.request.seed", calls)
        self.assertIn("gen_ai.request.stop_sequences", calls)
        self.assertIn("gen_ai.request.stream", calls)
        self.assertIn("gen_ai.request.choice.count", calls)

    def test_semconv_request_choice_count_omitted_when_one(self):
        h = self._make(env="gen_ai_latest_experimental")
        span = MagicMock()
        h._set_semconv_request_attributes(span, {"n": 1})
        keys = {c.args[0] for c in span.set_attribute.call_args_list if c.args}
        self.assertNotIn("gen_ai.request.choice.count", keys)

    def test_semconv_request_choice_count_omitted_for_invalid_n(self):
        # n must be a valid count (int > 1); 0/negative/non-int are suppressed.
        h = self._make(env="gen_ai_latest_experimental")
        for bad_n in (0, -1, "2", 2.0):
            span = MagicMock()
            h._set_semconv_request_attributes(span, {"n": bad_n})
            keys = {c.args[0] for c in span.set_attribute.call_args_list if c.args}
            self.assertNotIn(
                "gen_ai.request.choice.count", keys, f"n={bad_n!r} should be omitted"
            )

    def _stream_calls(self, span):
        return [
            c
            for c in span.set_attribute.call_args_list
            if c.args and c.args[0] == "gen_ai.request.stream"
        ]

    def test_semconv_request_stream_emitted_as_bool_when_streaming(self):
        # Conditionally required per spec: present (as bool True) only when streaming.
        h = self._make(env="gen_ai_latest_experimental")
        span = MagicMock()
        h._set_semconv_request_attributes(span, {"stream": True})
        stream_calls = self._stream_calls(span)
        self.assertEqual(len(stream_calls), 1)
        self.assertIs(stream_calls[0].args[1], True)

    def test_semconv_request_stream_omitted_when_not_streaming(self):
        h = self._make(env="gen_ai_latest_experimental")
        span = MagicMock()
        h._set_semconv_request_attributes(span, {"stream": False})
        self.assertEqual(self._stream_calls(span), [])

    def test_semconv_request_stop_sequences_normalizes_string_to_list(self):
        # Spec types gen_ai.request.stop_sequences as string[]; a scalar stop
        # is wrapped, and the value is a real list (not a JSON-encoded string).
        h = self._make(env="gen_ai_latest_experimental")
        span = MagicMock()
        h._set_semconv_request_attributes(span, {"stop": "STOP_TOKEN"})
        stop_calls = [
            c
            for c in span.set_attribute.call_args_list
            if c.args and c.args[0] == "gen_ai.request.stop_sequences"
        ]
        self.assertEqual(len(stop_calls), 1)
        self.assertEqual(stop_calls[0].args[1], ["STOP_TOKEN"])

    def test_semconv_cache_token_attributes(self):
        h = self._make(env="gen_ai_latest_experimental")
        span = MagicMock()
        std_log = {
            "metadata": {
                "usage_object": {
                    "cache_creation_input_tokens": 12,
                    "cache_read_input_tokens": 34,
                }
            }
        }
        h._set_semconv_cache_token_attributes(span, std_log)
        keys = {
            c.args[0]: c.args[1] for c in span.set_attribute.call_args_list if c.args
        }
        self.assertEqual(keys.get("gen_ai.usage.cache_creation.input_tokens"), 12)
        self.assertEqual(keys.get("gen_ai.usage.cache_read.input_tokens"), 34)

    def test_semconv_cache_token_attributes_handles_none_metadata(self):
        # standard_logging_payload["metadata"] = None should not crash.
        h = self._make(env="gen_ai_latest_experimental")
        span = MagicMock()
        h._set_semconv_cache_token_attributes(span, {"metadata": None})
        span.set_attribute.assert_not_called()

    def test_semconv_cache_token_attributes_omitted_when_zero(self):
        h = self._make(env="gen_ai_latest_experimental")
        span = MagicMock()
        std_log = {
            "metadata": {
                "usage_object": {
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                }
            }
        }
        h._set_semconv_cache_token_attributes(span, std_log)
        keys = {c.args[0] for c in span.set_attribute.call_args_list if c.args}
        self.assertNotIn("gen_ai.usage.cache_creation.input_tokens", keys)
        self.assertNotIn("gen_ai.usage.cache_read.input_tokens", keys)

    def _set_attributes_keys(self, h: OpenTelemetry, provider: str | None = "openai") -> dict[str, object]:
        """Run set_attributes with a minimal chat payload; return {key: value}."""
        span = MagicMock()
        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hi"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": provider},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
        }
        response_obj = {"id": "r", "model": "gpt-4", "choices": []}
        h.set_attributes(span=span, kwargs=kwargs, response_obj=response_obj)
        return {
            c.args[0]: c.args[1] for c in span.set_attribute.call_args_list if c.args
        }

    def test_semconv_mode_emits_provider_name_not_system(self):
        # Latest-experimental semconv replaced gen_ai.system with
        # gen_ai.provider.name; only the conformant key is emitted.
        keys = self._set_attributes_keys(self._make(env="gen_ai_latest_experimental"))
        self.assertEqual(keys.get("gen_ai.provider.name"), "openai")
        self.assertNotIn("gen_ai.system", keys)

    def test_a_request_with_no_resolved_provider_is_labelled_unknown(self) -> None:
        self.assertEqual(self._set_attributes_keys(self._make(), provider=None).get("gen_ai.system"), "Unknown")
        span: Final = MagicMock()
        self._make().set_raw_request_attributes(
            span,
            {
                "litellm_params": {"custom_llm_provider": None},
                "additional_args": {"complete_input_dict": {"model": "gpt-4"}},
            },
            {},
        )
        names: Final = {c.args[0] for c in span.set_attribute.call_args_list if c.args}
        self.assertIn("llm.Unknown.model", names)

    def test_legacy_mode_emits_system_not_provider_name(self):
        keys = self._set_attributes_keys(self._make())
        self.assertEqual(keys.get("gen_ai.system"), "openai")
        self.assertNotIn("gen_ai.provider.name", keys)

    def test_opt_in_emits_consolidated_inference_details_event(self):
        from opentelemetry import _logs
        from opentelemetry._logs._internal import ProxyLoggerProvider

        log_exporter = InMemoryLogExporter()
        # Make _init_logs see a non-SDK global (the proxy default) so it
        # falls into the create_new branch and consults _get_log_exporter,
        # which we patch to return our in-memory exporter.
        with (
            patch.dict(
                os.environ,
                {"OTEL_SEMCONV_STABILITY_OPT_IN": "gen_ai_latest_experimental"},
            ),
            patch.object(
                _logs, "get_logger_provider", return_value=ProxyLoggerProvider()
            ),
            patch.object(_logs, "set_logger_provider"),
            patch.object(OpenTelemetry, "_get_log_exporter", return_value=log_exporter),
        ):
            h = OpenTelemetry(
                config=OpenTelemetryConfig(exporter="console", enable_events=True)
            )
        h.message_logging = True

        kwargs = {
            "model": "gpt-4",
            "call_type": "acompletion",
            "messages": [{"role": "user", "content": "hi"}],
            "litellm_params": {"custom_llm_provider": "openai"},
        }
        response_obj = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "hello"},
                    "finish_reason": "stop",
                }
            ]
        }
        span = h.tracer.start_span("test")
        h._emit_semantic_logs(kwargs, response_obj, span)
        span.end()
        h._logger_provider.force_flush(2000)

        records = [r.log_record for r in log_exporter.get_finished_logs()]
        # Exactly ONE inference details event, not the legacy per-message/choice pair.
        self.assertEqual(len(records), 1)
        attrs = dict(records[0].attributes or {})
        self.assertEqual(
            attrs["event_name"], "gen_ai.client.inference.operation.details"
        )
        self.assertEqual(attrs["gen_ai.provider.name"], "openai")
        self.assertEqual(attrs["gen_ai.operation.name"], "chat")
        self.assertIn("gen_ai.input.messages", attrs)
        self.assertIn("gen_ai.output.messages", attrs)

    def test_opt_in_inference_details_respects_content_kill_switch(self):
        from opentelemetry import _logs
        from opentelemetry._logs._internal import ProxyLoggerProvider

        log_exporter = InMemoryLogExporter()
        with (
            patch.dict(
                os.environ,
                {"OTEL_SEMCONV_STABILITY_OPT_IN": "gen_ai_latest_experimental"},
            ),
            patch("litellm.turn_off_message_logging", True),
            patch.object(
                _logs, "get_logger_provider", return_value=ProxyLoggerProvider()
            ),
            patch.object(_logs, "set_logger_provider"),
            patch.object(OpenTelemetry, "_get_log_exporter", return_value=log_exporter),
        ):
            h = OpenTelemetry(
                config=OpenTelemetryConfig(exporter="console", enable_events=True)
            )
            h.message_logging = True

            kwargs = {
                "model": "gpt-4",
                "call_type": "acompletion",
                "messages": [{"role": "user", "content": "private prompt"}],
                "litellm_params": {"custom_llm_provider": "openai"},
            }
            response_obj = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "private completion",
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
            span = h.tracer.start_span("test")
            h._emit_semantic_logs(kwargs, response_obj, span)
            span.end()
            h._logger_provider.force_flush(2000)

        records = [r.log_record for r in log_exporter.get_finished_logs()]
        self.assertEqual(len(records), 1)
        attrs = dict(records[0].attributes or {})
        self.assertNotIn("gen_ai.input.messages", attrs)
        self.assertNotIn("gen_ai.output.messages", attrs)


class TestOpenTelemetry(unittest.TestCase):
    POLL_INTERVAL = 0.05
    POLL_TIMEOUT = 2.0
    MODEL = "arn:aws:bedrock:us-west-2:1234567890123:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    HERE = os.path.dirname(__file__)

    @patch.dict(os.environ, {}, clear=True)
    def test_open_telemetry_config_manual_defaults(self):
        """Manual OpenTelemetryConfig creation should populate default identifiers."""
        config = OpenTelemetryConfig(exporter="console", endpoint="http://collector")
        self.assertEqual(config.service_name, "litellm")
        self.assertEqual(config.deployment_environment, "production")
        self.assertEqual(config.model_id, "litellm")

    @patch.dict(os.environ, {}, clear=True)
    def test_open_telemetry_config_custom_service_name(self):
        """Model ID should inherit provided service name when not explicitly set."""
        config = OpenTelemetryConfig(service_name="custom-service", exporter="console")
        self.assertEqual(config.service_name, "custom-service")
        self.assertEqual(config.deployment_environment, "production")
        self.assertEqual(config.model_id, "custom-service")

    @patch.dict(os.environ, {}, clear=True)
    def test_open_telemetry_config_auto_infer_otlp_http_when_endpoint_set(self):
        """When endpoint is set but exporter is default 'console', auto-infer 'otlp_http'.

        This fixes an issue where UI-configured OTEL settings would default to console
        output instead of sending traces to the configured endpoint.
        See: https://github.com/BerriAI/litellm/issues/XXXX
        """
        # When endpoint is specified without explicit exporter, should auto-infer otlp_http
        config = OpenTelemetryConfig(endpoint="https://otel-collector.example.com:443")
        self.assertEqual(config.exporter, "otlp_http")

        # When exporter is explicitly set to something other than console, should not override
        config_grpc = OpenTelemetryConfig(
            exporter="grpc", endpoint="https://otel-collector.example.com:443"
        )
        self.assertEqual(config_grpc.exporter, "grpc")

        # When no endpoint is set, should keep console as default
        config_no_endpoint = OpenTelemetryConfig()
        self.assertEqual(config_no_endpoint.exporter, "console")

    def wait_for_spans(self, exporter: InMemorySpanExporter, prefix: str):
        """Poll until we see at least one span with an attribute key starting with `prefix`."""
        deadline = time.time() + self.POLL_TIMEOUT
        while time.time() < deadline:
            spans = exporter.get_finished_spans()
            matches = [
                s
                for s in spans
                if s.attributes and any(str(k).startswith(prefix) for k in s.attributes)
            ]
            if matches:
                return matches
            time.sleep(self.POLL_INTERVAL)
        return []

    def wait_for_metric(self, reader: InMemoryMetricReader, name: str):
        """Poll until we see a metric with the given name."""
        deadline = time.time() + self.POLL_TIMEOUT
        while time.time() < deadline:
            data = reader.get_metrics_data()
            # guard against None or missing attribute
            if not data or not hasattr(data, "resource_metrics"):
                time.sleep(self.POLL_INTERVAL)
                continue

            for rm in data.resource_metrics:
                for sm in rm.scope_metrics:
                    for m in sm.metrics:
                        if m.name == name:
                            return m

            time.sleep(self.POLL_INTERVAL)
        return None

    def wait_for_log(self, reader: InMemoryLogExporter, name: str):
        """Poll until we see a log with the given name."""
        deadline = time.time() + self.POLL_TIMEOUT
        while time.time() < deadline:
            logs = reader.get_finished_logs()
            if not logs:
                time.sleep(self.POLL_INTERVAL)
                continue
            matches = [
                log
                for log in logs
                # if log.attributes and any(str(k).startswith(prefix) for k in log.attributes)
            ]
            if matches:
                return matches
            time.sleep(self.POLL_INTERVAL)
        return []


    def test_get_tracer_to_use_for_request_with_dynamic_headers(self):
        """Test that get_tracer_to_use_for_request returns a dynamic tracer when dynamic headers are present."""
        # Setup
        otel = OpenTelemetry()
        otel.tracer = MagicMock()

        # Mock the dynamic header extraction and tracer creation
        with (
            patch.object(
                otel, "_get_dynamic_otel_headers_from_kwargs"
            ) as mock_get_headers,
            patch.object(otel, "_get_tracer_with_dynamic_headers") as mock_get_tracer,
        ):
            # Test case 1: With dynamic headers
            mock_get_headers.return_value = {
                "arize-space-id": "test-space",
                "api_key": "test-key",
            }
            mock_dynamic_tracer = MagicMock()
            mock_get_tracer.return_value = mock_dynamic_tracer

            kwargs = {
                "standard_callback_dynamic_params": {"arize_space_key": "test-space"}
            }
            result = otel.get_tracer_to_use_for_request(kwargs)

            # Assertions
            mock_get_headers.assert_called_once_with(kwargs)
            mock_get_tracer.assert_called_once_with(
                {"arize-space-id": "test-space", "api_key": "test-key"}
            )
            self.assertEqual(result, mock_dynamic_tracer)

    def test_get_tracer_to_use_for_request_without_dynamic_headers(self):
        """Test that get_tracer_to_use_for_request returns the default tracer when no dynamic headers are present."""
        # Setup
        otel = OpenTelemetry()
        otel.tracer = MagicMock()

        # Mock the dynamic header extraction to return None
        with patch.object(
            otel, "_get_dynamic_otel_headers_from_kwargs"
        ) as mock_get_headers:
            mock_get_headers.return_value = None

            kwargs = {}
            result = otel.get_tracer_to_use_for_request(kwargs)

            # Assertions
            mock_get_headers.assert_called_once_with(kwargs)
            self.assertEqual(result, otel.tracer)

    def test_get_dynamic_otel_headers_from_kwargs(self):
        """Test that _get_dynamic_otel_headers_from_kwargs correctly extracts dynamic headers from kwargs."""
        # Setup
        otel = OpenTelemetry()

        # Mock the construct_dynamic_otel_headers method
        with patch.object(otel, "construct_dynamic_otel_headers") as mock_construct:
            # Test case 1: With standard_callback_dynamic_params
            mock_construct.return_value = {
                "arize-space-id": "test-space",
                "api_key": "test-key",
            }

            standard_params = {
                "arize_space_key": "test-space",
                "arize_api_key": "test-key",
            }
            kwargs = {"standard_callback_dynamic_params": standard_params}

            result = otel._get_dynamic_otel_headers_from_kwargs(kwargs)

            # Assertions
            mock_construct.assert_called_once_with(
                standard_callback_dynamic_params=standard_params
            )
            self.assertEqual(
                result, {"arize-space-id": "test-space", "api_key": "test-key"}
            )

            # Test case 2: Without standard_callback_dynamic_params
            kwargs_empty = {}
            result_empty = otel._get_dynamic_otel_headers_from_kwargs(kwargs_empty)

            # Should return None when no dynamic params
            self.assertIsNone(result_empty)

            # Test case 3: With empty construct result
            mock_construct.return_value = {}
            result_empty_construct = otel._get_dynamic_otel_headers_from_kwargs(kwargs)

            # Should return None when construct returns empty dict
            self.assertIsNone(result_empty_construct)

    @patch("opentelemetry.sdk.trace.TracerProvider")
    @patch("opentelemetry.sdk.resources.Resource")
    def test_get_tracer_with_dynamic_headers(self, mock_resource, mock_tracer_provider):
        """Test that _get_tracer_with_dynamic_headers creates a temporary tracer with dynamic headers."""
        # Setup
        otel = OpenTelemetry()

        # Mock the span processor creation
        with patch.object(otel, "_get_span_processor") as mock_get_span_processor:
            mock_span_processor = MagicMock()
            mock_get_span_processor.return_value = mock_span_processor

            # Mock the tracer provider and its methods
            mock_provider_instance = MagicMock()
            mock_tracer_provider.return_value = mock_provider_instance
            mock_tracer = MagicMock()
            mock_provider_instance.get_tracer.return_value = mock_tracer

            # Mock the resource
            mock_resource_instance = MagicMock()
            mock_resource.return_value = mock_resource_instance

            # Test
            dynamic_headers = {"arize-space-id": "test-space", "api_key": "test-key"}
            result = otel._get_tracer_with_dynamic_headers(dynamic_headers)

            # Assertions
            mock_get_span_processor.assert_called_once_with(
                dynamic_headers=dynamic_headers
            )
            mock_provider_instance.add_span_processor.assert_called_once_with(
                mock_span_processor
            )
            mock_provider_instance.get_tracer.assert_called_once_with("litellm")
            self.assertEqual(result, mock_tracer)

    @patch.dict(os.environ, {}, clear=True)
    @patch("opentelemetry.sdk.resources.Resource.create")
    @patch("opentelemetry.sdk.resources.OTELResourceDetector")
    def test_get_litellm_resource_with_defaults(
        self, mock_detector_cls, mock_resource_create
    ):
        """Test _get_litellm_resource with default values when no environment variables are set."""
        # Mock the Resource.create method
        mock_base_resource = MagicMock()
        mock_resource_create.return_value = mock_base_resource

        # Mock the OTELResourceDetector
        mock_detector = MagicMock()
        mock_detector_cls.return_value = mock_detector
        mock_env_resource = MagicMock()
        mock_detector.detect.return_value = mock_env_resource

        # Mock the merged resource
        mock_merged_resource = MagicMock()
        mock_base_resource.merge.return_value = mock_merged_resource

        config = OpenTelemetryConfig()
        result = OpenTelemetry._get_litellm_resource(config)

        # Verify Resource.create was called with correct default attributes
        expected_attributes = {
            "service.name": "litellm",
            "deployment.environment": "production",
            "model_id": "litellm",
        }
        mock_resource_create.assert_called_once_with(expected_attributes)
        mock_detector.detect.assert_called_once()
        mock_base_resource.merge.assert_called_once_with(mock_env_resource)
        self.assertEqual(result, mock_merged_resource)

    @patch.dict(
        os.environ,
        {
            "OTEL_SERVICE_NAME": "test-service",
            "OTEL_ENVIRONMENT_NAME": "staging",
            "OTEL_MODEL_ID": "test-model",
        },
        clear=True,
    )
    @patch("opentelemetry.sdk.resources.Resource.create")
    @patch("opentelemetry.sdk.resources.OTELResourceDetector")
    def test_get_litellm_resource_with_litellm_env_vars(
        self, mock_detector_cls, mock_resource_create
    ):
        """Test _get_litellm_resource with LiteLLM-specific environment variables."""
        # Mock the Resource.create method
        mock_base_resource = MagicMock()
        mock_resource_create.return_value = mock_base_resource

        # Mock the OTELResourceDetector
        mock_detector = MagicMock()
        mock_detector_cls.return_value = mock_detector
        mock_env_resource = MagicMock()
        mock_detector.detect.return_value = mock_env_resource

        # Mock the merged resource
        mock_merged_resource = MagicMock()
        mock_base_resource.merge.return_value = mock_merged_resource

        config = OpenTelemetryConfig.from_env()
        result = OpenTelemetry._get_litellm_resource(config)

        # Verify Resource.create was called with environment variable values
        expected_attributes = {
            "service.name": "test-service",
            "deployment.environment": "staging",
            "model_id": "test-model",
        }
        mock_resource_create.assert_called_once_with(expected_attributes)
        mock_detector.detect.assert_called_once()
        mock_base_resource.merge.assert_called_once_with(mock_env_resource)
        self.assertEqual(result, mock_merged_resource)

    @patch.dict(
        os.environ,
        {
            "OTEL_RESOURCE_ATTRIBUTES": "service.name=otel-service,deployment.environment=production,custom.attr=value",
            "OTEL_SERVICE_NAME": "should-be-overridden",
        },
        clear=True,
    )
    @patch("opentelemetry.sdk.resources.Resource.create")
    @patch("opentelemetry.sdk.resources.OTELResourceDetector")
    def test_get_litellm_resource_with_otel_resource_attributes(
        self, mock_detector_cls, mock_resource_create
    ):
        """Test _get_litellm_resource with OTEL_RESOURCE_ATTRIBUTES environment variable."""
        # Mock the Resource.create method to simulate the actual behavior
        # In reality, Resource.create() would parse OTEL_RESOURCE_ATTRIBUTES and merge it
        mock_base_resource = MagicMock()
        mock_resource_create.return_value = mock_base_resource

        # Mock the OTELResourceDetector
        mock_detector = MagicMock()
        mock_detector_cls.return_value = mock_detector
        mock_env_resource = MagicMock()
        mock_detector.detect.return_value = mock_env_resource

        # Mock the merged resource
        mock_merged_resource = MagicMock()
        mock_base_resource.merge.return_value = mock_merged_resource

        config = OpenTelemetryConfig.from_env()
        result = OpenTelemetry._get_litellm_resource(config)

        # Verify Resource.create was called with the base attributes
        # The actual OTEL_RESOURCE_ATTRIBUTES parsing is handled by OpenTelemetry SDK
        expected_attributes = {
            "service.name": "should-be-overridden",
            "deployment.environment": "production",
            "model_id": "should-be-overridden",
        }
        mock_resource_create.assert_called_once_with(expected_attributes)
        mock_detector.detect.assert_called_once()
        mock_base_resource.merge.assert_called_once_with(mock_env_resource)
        self.assertEqual(result, mock_merged_resource)

    @patch.dict(os.environ, {}, clear=True)
    def test_get_litellm_resource_integration_with_real_resource(self):
        """Integration test to verify _get_litellm_resource works with actual OpenTelemetry Resource."""
        config = OpenTelemetryConfig()
        result = OpenTelemetry._get_litellm_resource(config)

        # Verify the result is a Resource instance
        from opentelemetry.sdk.resources import Resource

        self.assertIsInstance(result, Resource)

        # Verify the resource has the expected default attributes
        attributes = result.attributes
        self.assertEqual(attributes.get("service.name"), "litellm")
        self.assertEqual(attributes.get("deployment.environment"), "production")
        self.assertEqual(attributes.get("model_id"), "litellm")

    @patch.dict(
        os.environ,
        {
            "OTEL_RESOURCE_ATTRIBUTES": "service.name=from-env,custom.attribute=test-value,deployment.environment=test-env"
        },
        clear=True,
    )
    def test_get_litellm_resource_real_otel_resource_attributes(self):
        """Integration test to verify OTEL_RESOURCE_ATTRIBUTES is properly handled."""
        config = OpenTelemetryConfig.from_env()
        result = OpenTelemetry._get_litellm_resource(config)

        print("RESULT", result)

        # Verify the result is a Resource instance
        from opentelemetry.sdk.resources import Resource

        self.assertIsInstance(result, Resource)

        # Verify that OTEL_RESOURCE_ATTRIBUTES values override the defaults
        attributes = result.attributes
        self.assertEqual(attributes.get("service.name"), "from-env")
        self.assertEqual(attributes.get("deployment.environment"), "test-env")
        self.assertEqual(attributes.get("custom.attribute"), "test-value")
        # model_id should still be set from the base attributes since it wasn't in OTEL_RESOURCE_ATTRIBUTES
        self.assertEqual(attributes.get("model_id"), "litellm")

    @patch.dict(
        os.environ,
        {
            "OTEL_SERVICE_NAME": "litellm-service",
            "OTEL_RESOURCE_ATTRIBUTES": "service.name=otel-override,extra.attr=extra-value",
        },
        clear=True,
    )
    def test_get_litellm_resource_precedence(self):
        """Test that OTEL_SERVICE_NAME takes precedence over OTEL_RESOURCE_ATTRIBUTES according to OpenTelemetry spec."""
        config = OpenTelemetryConfig.from_env()
        result = OpenTelemetry._get_litellm_resource(config)

        # Verify the result is a Resource instance
        from opentelemetry.sdk.resources import Resource

        self.assertIsInstance(result, Resource)

        # According to OpenTelemetry spec, OTEL_SERVICE_NAME takes precedence over service.name in OTEL_RESOURCE_ATTRIBUTES
        attributes = result.attributes
        self.assertEqual(attributes.get("service.name"), "litellm-service")
        # But other attributes from OTEL_RESOURCE_ATTRIBUTES should still be present
        self.assertEqual(attributes.get("extra.attr"), "extra-value")

    def test_handle_success_spans_only(self):
        # make sure neither events nor metrics is on
        os.environ.pop("LITELLM_OTEL_INTEGRATION_ENABLE_EVENTS", None)
        os.environ.pop("LITELLM_OTEL_INTEGRATION_ENABLE_METRICS", None)

        # ─── build in‐memory OTEL providers/exporters ─────────────────────────────
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        # no logs / no metrics
        log_exporter = InMemoryLogExporter()
        logger_provider = OTLoggerProvider()
        logger_provider.add_log_record_processor(SimpleLogRecordProcessor(log_exporter))
        metric_reader = InMemoryMetricReader()
        meter_provider = MeterProvider(metric_readers=[metric_reader])

        # ─── instantiate our OpenTelemetry logger with test providers ───────────
        otel = OpenTelemetry(
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,  # pass even if events disabled (safe)
        )
        # bind our tracer to the test tracer provider (global registration is a no-op after the first time)
        otel.tracer = tracer_provider.get_tracer(__name__)

        # ─── minimal input / output for a chat call ──────────────────────────────
        start = datetime.utcnow()
        end = start + timedelta(seconds=1)
        with open(
            os.path.join(self.HERE, "open_telemetry", "data", "captured_kwargs.json")
        ) as f:
            kwargs = json.load(f)
        with open(
            os.path.join(self.HERE, "open_telemetry", "data", "captured_response.json")
        ) as f:
            response_obj = json.load(f)

        # ─── exercise the hook ───────────────────────────────────────────────────
        otel._handle_success(kwargs, response_obj, start, end)

        # ─── assert spans only ───────────────────────────────────────────────────
        spans = span_exporter.get_finished_spans()
        self.assertTrue(spans, "Expected at least one span")
        # must have the top‐level litellm_request span
        # self.assertIn(
        #     LITELLM_REQUEST_SPAN_NAME,
        #     [s.name for s in spans],
        #     "litellm_request span missing",
        # )
        # model attribute should be on that span
        found = any(
            s.attributes and s.attributes.get("gen_ai.request.model") == self.MODEL
            for s in spans
        )
        self.assertTrue(found, "expected gen_ai.request.model on span attributes")

        # no metrics recorded
        self.assertIsNone(
            self.wait_for_metric(metric_reader, "gen_ai.client.operation.duration"),
            "Did not expect any metrics",
        )
        # no logs emitted
        logs = log_exporter.get_finished_logs()
        self.assertFalse(logs, "Did not expect any logs")

    @patch.dict(
        os.environ, {"LITELLM_OTEL_INTEGRATION_ENABLE_METRICS": "true"}, clear=True
    )
    def test_handle_success_spans_and_metrics(self):
        # ─── build in‐memory OTEL providers/exporters ─────────────────────────────
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        log_exporter = InMemoryLogExporter()
        logger_provider = OTLoggerProvider()
        logger_provider.add_log_record_processor(SimpleLogRecordProcessor(log_exporter))
        metric_reader = InMemoryMetricReader()
        meter_provider = MeterProvider(metric_readers=[metric_reader])

        # ─── instantiate our OpenTelemetry logger with test providers ───────────
        otel = OpenTelemetry(
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
            logger_provider=logger_provider,  # needed if events were enabled
        )
        otel.tracer = tracer_provider.get_tracer(__name__)

        # ─── minimal input / output for a chat call ──────────────────────────────
        start = datetime.utcnow()
        end = start + timedelta(seconds=1)
        with open(
            os.path.join(self.HERE, "open_telemetry", "data", "captured_kwargs.json")
        ) as f:
            kwargs = json.load(f)
        with open(
            os.path.join(self.HERE, "open_telemetry", "data", "captured_response.json")
        ) as f:
            response_obj = json.load(f)

        # ─── exercise the hook ───────────────────────────────────────────────────
        otel._handle_success(kwargs, response_obj, start, end)

        # ─── assert spans ────────────────────────────────────────────────────────
        spans = span_exporter.get_finished_spans()
        self.assertTrue(spans, "Expected at least one span")

        # ─── assert metrics ──────────────────────────────────────────────────────
        duration_metric = self.wait_for_metric(
            metric_reader, "gen_ai.client.operation.duration"
        )
        self.assertIsNotNone(duration_metric, "duration histogram was not recorded")
        # model attribute should be present on a data point
        found_dp = False
        if (
            duration_metric
            and hasattr(duration_metric, "data")
            and hasattr(duration_metric.data, "data_points")
        ):
            found_dp = any(
                dp.attributes.get("gen_ai.request.model") == self.MODEL
                for dp in duration_metric.data.data_points
            )
        self.assertTrue(
            found_dp, "expected gen_ai.request.model attribute on a data point"
        )
        self.assertEqual(
            {tuple(dp.explicit_bounds) for dp in duration_metric.data.data_points},
            {MetricBuckets.OPERATION_DURATION},
            "a one second call must not share the SDK default (0, 5] bucket with every faster call",
        )
        token_metric = self.wait_for_metric(metric_reader, "gen_ai.client.token.usage")
        self.assertEqual(
            {tuple(dp.explicit_bounds) for dp in token_metric.data.data_points},
            {MetricBuckets.TOKEN_USAGE},
        )

        # ─── no events when only metrics enabled ─────────────────────────────────
        logs = log_exporter.get_finished_logs()
        self.assertFalse(logs, "Did not expect any logs")

    def test_get_span_name_with_generation_name(self):
        """Test _get_span_name returns generation_name when present"""
        otel = OpenTelemetry()
        kwargs = {"litellm_params": {"metadata": {"generation_name": "custom_span"}}}
        result = otel._get_span_name(kwargs)
        self.assertEqual(result, "custom_span")

    def test_get_span_name_without_generation_name(self):
        """Test _get_span_name returns default when generation_name missing"""
        from litellm.integrations.opentelemetry import LITELLM_REQUEST_SPAN_NAME

        otel = OpenTelemetry()
        kwargs = {"litellm_params": {"metadata": {}}}
        result = otel._get_span_name(kwargs)
        self.assertEqual(result, LITELLM_REQUEST_SPAN_NAME)

    @patch.dict(os.environ, {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": ""})
    @patch("litellm.turn_off_message_logging", False)
    def test_maybe_log_raw_request_creates_span(self):
        """Test _maybe_log_raw_request creates span when logging enabled"""
        from litellm.integrations.opentelemetry import RAW_REQUEST_SPAN_NAME

        otel = OpenTelemetry()
        otel.message_logging = True

        mock_tracer = MagicMock()
        mock_span = MagicMock()
        mock_tracer.start_span.return_value = mock_span
        otel.get_tracer_to_use_for_request = MagicMock(return_value=mock_tracer)
        otel.set_raw_request_attributes = MagicMock()
        otel._to_ns = MagicMock(return_value=1234567890)

        kwargs = {"litellm_params": {"metadata": {}}}
        otel._maybe_log_raw_request(
            kwargs, {}, datetime.now(), datetime.now(), MagicMock()
        )

        mock_tracer.start_span.assert_called_once()
        self.assertEqual(
            mock_tracer.start_span.call_args[1]["name"], RAW_REQUEST_SPAN_NAME
        )

    @patch("litellm.turn_off_message_logging", True)
    def test_maybe_log_raw_request_skips_when_logging_disabled(self):
        """Test _maybe_log_raw_request skips when logging disabled"""
        otel = OpenTelemetry()
        mock_tracer = MagicMock()
        otel.get_tracer_to_use_for_request = MagicMock(return_value=mock_tracer)

        kwargs = {"litellm_params": {"metadata": {}}}
        otel._maybe_log_raw_request(
            kwargs, {}, datetime.now(), datetime.now(), MagicMock()
        )

        mock_tracer.start_span.assert_not_called()


@pytest.mark.parametrize(
    ("no_log_mode", "client_fields", "dynamic_params", "prompt_is_exported"),
    [
        pytest.param(
            "redact", {"no-log": True}, {"turn_off_message_logging": True}, False, id="redacted-no-log-request"
        ),
        pytest.param(
            "redact", {}, {"turn_off_message_logging": True}, True, id="request-without-no-log-keeps-the-span"
        ),
        pytest.param("redact", {}, {}, True, id="plain-request-keeps-the-span"),
        pytest.param(
            "skip", {"no-log": True}, {"turn_off_message_logging": True}, True, id="skip-mode-keeps-the-span-as-before"
        ),
    ],
)
def test_raw_provider_span_is_left_out_for_a_no_log_request_that_redact_mode_logs(
    monkeypatch: pytest.MonkeyPatch,
    no_log_mode: str,
    client_fields: dict[str, object],
    dynamic_params: dict[str, object],
    prompt_is_exported: bool,
) -> None:
    monkeypatch.setattr(litellm, "no_log_mode", no_log_mode)
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    spans: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    otel: Final = OpenTelemetry()
    otel.message_logging = True
    otel.tracer = provider.get_tracer(__name__)
    messages: Final = [{"role": "user", "content": "VERMILION-42"}]

    otel._maybe_log_raw_request(
        {
            "litellm_params": {
                "metadata": {},
                "custom_llm_provider": "openai",
                "proxy_server_request": {"body": {"model": "gpt-5.6", "messages": messages, **client_fields}},
            },
            "standard_callback_dynamic_params": dynamic_params,
            "additional_args": {"complete_input_dict": {"messages": messages}},
        },
        {},
        datetime(2026, 1, 1),
        datetime(2026, 1, 1),
        otel.tracer.start_span("litellm_request"),
    )

    exported: Final = json.dumps([dict(span.attributes or {}) for span in spans.get_finished_spans()], default=str)
    assert ("VERMILION-42" in exported) is prompt_is_exported


class TestOpenTelemetryToNs(unittest.TestCase):
    """``_to_ns`` converts a span boundary to epoch nanoseconds. Service spans now
    feed it real float/datetime windows, and a missing boundary arrives as
    ``None`` — all three shapes must convert without raising the ``AttributeError``
    a bare ``dt.timestamp()`` would on a float or ``None``."""

    def setUp(self):
        self.otel = OpenTelemetry()

    def test_datetime_converts_to_epoch_ns(self):
        dt = datetime(2026, 5, 26, 12, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(self.otel._to_ns(dt), int(dt.timestamp() * 1e9))

    def test_float_epoch_seconds_scaled_to_ns(self):
        self.assertEqual(self.otel._to_ns(1700.5), 1_700_500_000_000)

    def test_int_epoch_seconds_scaled_to_ns(self):
        self.assertEqual(self.otel._to_ns(1700), 1_700_000_000_000)

    @patch("litellm.integrations.opentelemetry.datetime")
    def test_none_falls_back_to_current_time(self, mock_datetime):
        mock_datetime.now.return_value.timestamp.return_value = 1700.0
        self.assertEqual(self.otel._to_ns(None), 1_700_000_000_000)


class TestOpenTelemetryHeaderSplitting(unittest.TestCase):
    """Test suite for _get_headers_dictionary method"""

    def test_split_multiple_headers_comma_separated(self):
        """Test splitting multiple headers separated by commas"""
        otel = OpenTelemetry()
        headers = "api-key=key,other-config-value=value"
        result = otel._get_headers_dictionary(headers)
        self.assertEqual(result, {"api-key": "key", "other-config-value": "value"})

    def test_split_headers_with_equals_in_values(self):
        """Test splitting headers where values contain equals signs (split only on first '=')"""
        otel = OpenTelemetry()
        headers = "api-key=value1=part2,config=setting=enabled"
        result = otel._get_headers_dictionary(headers)
        self.assertEqual(
            result, {"api-key": "value1=part2", "config": "setting=enabled"}
        )

    def test_accepts_any_mapping_not_only_dict(self):
        """The parameter is typed Mapping, so a non-dict Mapping must not silently drop
        every header and leave the exporter unauthenticated."""
        otel = OpenTelemetry()
        headers = MappingProxyType({"authorization": "Basic abc"})
        self.assertEqual(otel._get_headers_dictionary(headers), {"authorization": "Basic abc"})

    def test_returns_a_copy_so_the_exporter_never_aliases_the_caller(self):
        """The result is handed to a long-lived exporter, so it must not be the caller's
        own dict."""
        otel = OpenTelemetry()
        headers = {"authorization": "Basic abc"}
        result = otel._get_headers_dictionary(headers)
        self.assertIsNot(result, headers)
        self.assertEqual(result, headers)


class TestOpenTelemetryEndpointNormalization(unittest.TestCase):
    """Test suite for the unified _normalize_otel_endpoint method"""

    def test_normalize_traces_endpoint_from_logs_path(self):
        """Test normalizing endpoint with /v1/logs to /v1/traces"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint(
            "http://collector:4318/v1/logs", "traces"
        )
        self.assertEqual(result, "http://collector:4318/v1/traces")

    def test_normalize_traces_endpoint_from_metrics_path(self):
        """Test normalizing endpoint with /v1/metrics to /v1/traces"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint(
            "http://collector:4318/v1/metrics", "traces"
        )
        self.assertEqual(result, "http://collector:4318/v1/traces")

    def test_normalize_traces_endpoint_from_base_url(self):
        """Test adding /v1/traces to base URL"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint("http://collector:4318", "traces")
        self.assertEqual(result, "http://collector:4318/v1/traces")

    def test_normalize_traces_endpoint_from_v1_path(self):
        """Test adding traces to /v1 path"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint("http://collector:4318/v1", "traces")
        self.assertEqual(result, "http://collector:4318/v1/traces")

    def test_normalize_traces_endpoint_already_correct(self):
        """Test endpoint already ending with /v1/traces remains unchanged"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint(
            "http://collector:4318/v1/traces", "traces"
        )
        self.assertEqual(result, "http://collector:4318/v1/traces")

    def test_normalize_metrics_endpoint_from_traces_path(self):
        """Test normalizing endpoint with /v1/traces to /v1/metrics"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint(
            "http://collector:4318/v1/traces", "metrics"
        )
        self.assertEqual(result, "http://collector:4318/v1/metrics")

    def test_normalize_metrics_endpoint_from_logs_path(self):
        """Test normalizing endpoint with /v1/logs to /v1/metrics"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint(
            "http://collector:4318/v1/logs", "metrics"
        )
        self.assertEqual(result, "http://collector:4318/v1/metrics")

    def test_normalize_metrics_endpoint_from_base_url(self):
        """Test adding /v1/metrics to base URL"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint("http://collector:4318", "metrics")
        self.assertEqual(result, "http://collector:4318/v1/metrics")

    def test_normalize_metrics_endpoint_already_correct(self):
        """Test endpoint already ending with /v1/metrics remains unchanged"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint(
            "http://collector:4318/v1/metrics", "metrics"
        )
        self.assertEqual(result, "http://collector:4318/v1/metrics")

    def test_normalize_logs_endpoint_from_traces_path(self):
        """Test normalizing endpoint with /v1/traces to /v1/logs"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint(
            "http://collector:4318/v1/traces", "logs"
        )
        self.assertEqual(result, "http://collector:4318/v1/logs")

    def test_normalize_logs_endpoint_from_metrics_path(self):
        """Test normalizing endpoint with /v1/metrics to /v1/logs"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint(
            "http://collector:4318/v1/metrics", "logs"
        )
        self.assertEqual(result, "http://collector:4318/v1/logs")

    def test_normalize_logs_endpoint_from_base_url(self):
        """Test adding /v1/logs to base URL"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint("http://collector:4318", "logs")
        self.assertEqual(result, "http://collector:4318/v1/logs")

    def test_normalize_logs_endpoint_already_correct(self):
        """Test endpoint already ending with /v1/logs remains unchanged"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint("http://collector:4318/v1/logs", "logs")
        self.assertEqual(result, "http://collector:4318/v1/logs")

    def test_normalize_endpoint_with_trailing_slash(self):
        """Test that trailing slashes are properly handled"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint("http://collector:4318/", "traces")
        self.assertEqual(result, "http://collector:4318/v1/traces")

    @parameterized.expand(
        [
            (
                "https://ingest.eu1.observability.splunkcloud.com/v2/trace/otlp",
                "https://ingest.eu1.observability.splunkcloud.com/v2/trace/otlp",
            ),
            (
                "https://ingest.us0.observability.splunkcloud.com/v2/trace/otlp/",
                "https://ingest.us0.observability.splunkcloud.com/v2/trace/otlp",
            ),
            (
                "https://ingest.eu0.signalfx.com/v2/trace/otlp",
                "https://ingest.eu0.signalfx.com/v2/trace/otlp",
            ),
            (
                "https://example.com/prefix/v2/trace/otlp",
                "https://example.com/prefix/v2/trace/otlp",
            ),
        ]
    )
    def test_normalize_traces_nonstandard_otlp_ingest_urls_unchanged(
        self, input_url: str, expected: str
    ) -> None:
        """Splunk-style /v2/trace/otlp endpoints must not get /v1/traces appended."""
        otel = OpenTelemetry()
        self.assertEqual(
            otel._normalize_otel_endpoint(input_url, "traces"),
            expected,
        )

    @parameterized.expand(
        [
            ("https://app.langtrace.ai/api/trace", "https://app.langtrace.ai/api/trace"),
            ("https://app.langtrace.ai/api/trace/", "https://app.langtrace.ai/api/trace"),
            ("http://localhost:3000/api/trace", "http://localhost:3000/api/trace"),
        ]
    )
    def test_langtrace_callback_keeps_api_trace_endpoint_unchanged(self, input_url: str, expected: str) -> None:
        """Langtrace ingests OTLP at the complete /api/trace path, so no /v1/traces is appended."""
        otel = OpenTelemetry(callback_name="langtrace")
        self.assertEqual(otel._normalize_otel_endpoint(input_url, "traces"), expected)

    @parameterized.expand(
        [
            (None, "https://app.langtrace.ai/api/trace", "https://app.langtrace.ai/api/trace/v1/traces"),
            ("otel", "https://app.langtrace.ai/api/trace", "https://app.langtrace.ai/api/trace/v1/traces"),
            ("otel", "https://collector.example.com/api/trace", "https://collector.example.com/api/trace/v1/traces"),
            ("langtrace", "https://app.langtrace.ai", "https://app.langtrace.ai/v1/traces"),
        ]
    )
    def test_api_trace_exemption_is_scoped_to_langtrace_callback(
        self, callback_name: str | None, input_url: str, expected: str
    ) -> None:
        """Any other callback, or a Langtrace host without the /api/trace path, keeps OTLP normalization."""
        otel = OpenTelemetry(callback_name=callback_name)
        self.assertEqual(otel._normalize_otel_endpoint(input_url, "traces"), expected)

    def test_langtrace_callback_still_normalizes_logs_and_metrics(self) -> None:
        otel = OpenTelemetry(callback_name="langtrace")
        self.assertEqual(
            otel._normalize_otel_endpoint("https://app.langtrace.ai/api/trace", "logs"),
            "https://app.langtrace.ai/api/trace/v1/logs",
        )
        self.assertEqual(
            otel._normalize_otel_endpoint("https://app.langtrace.ai/api/trace", "metrics"),
            "https://app.langtrace.ai/api/trace/v1/metrics",
        )

    def test_normalize_endpoint_none(self):
        """Test that None endpoint returns None"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint(None, "traces")
        self.assertIsNone(result)

    def test_normalize_endpoint_empty_string(self):
        """Test that empty string returns empty string"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint("", "traces")
        self.assertEqual(result, "")

    def test_normalize_endpoint_invalid_signal_type(self):
        """Test that invalid signal type returns endpoint unchanged with warning"""
        otel = OpenTelemetry()
        endpoint = "http://collector:4318/v1/traces"

        with patch("litellm._logging.verbose_logger.warning") as mock_warning:
            result = otel._normalize_otel_endpoint(endpoint, "invalid")

            # Should return endpoint unchanged
            self.assertEqual(result, endpoint)

            # Should log a warning
            mock_warning.assert_called_once()
            # Check the warning was called with the expected format string and parameters
            call_args = mock_warning.call_args[0]
            self.assertIn("Invalid signal_type", call_args[0])
            self.assertEqual(call_args[1], "invalid")  # signal_type parameter
            self.assertEqual(
                call_args[2], {"traces", "metrics", "logs"}
            )  # valid_signals parameter

    def test_normalize_endpoint_https(self):
        """Test normalization works with https URLs"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint(
            "https://collector.example.com:4318", "logs"
        )
        self.assertEqual(result, "https://collector.example.com:4318/v1/logs")

    def test_normalize_endpoint_with_path_prefix(self):
        """Test normalization works with URLs that have path prefixes"""
        otel = OpenTelemetry()
        result = otel._normalize_otel_endpoint(
            "http://collector:4318/otel/v1/traces", "logs"
        )
        # Should replace the final /traces with /logs
        self.assertEqual(result, "http://collector:4318/otel/v1/logs")

    def test_normalize_endpoint_consistency_across_signals(self):
        """Test that normalization is consistent for all signal types from the same base"""
        otel = OpenTelemetry()
        base = "http://collector:4318"

        traces_result = otel._normalize_otel_endpoint(base, "traces")
        metrics_result = otel._normalize_otel_endpoint(base, "metrics")
        logs_result = otel._normalize_otel_endpoint(base, "logs")

        # All should have the same base with different signal paths
        self.assertEqual(traces_result, "http://collector:4318/v1/traces")
        self.assertEqual(metrics_result, "http://collector:4318/v1/metrics")
        self.assertEqual(logs_result, "http://collector:4318/v1/logs")

    def test_normalize_endpoint_signal_switching(self):
        """Test switching between different signal types on the same endpoint"""
        otel = OpenTelemetry()

        # Start with traces
        endpoint = "http://collector:4318/v1/traces"

        # Switch to metrics
        metrics = otel._normalize_otel_endpoint(endpoint, "metrics")
        self.assertEqual(metrics, "http://collector:4318/v1/metrics")

        # Switch to logs
        logs = otel._normalize_otel_endpoint(metrics, "logs")
        self.assertEqual(logs, "http://collector:4318/v1/logs")

        # Switch back to traces
        traces = otel._normalize_otel_endpoint(logs, "traces")
        self.assertEqual(traces, "http://collector:4318/v1/traces")


def _isolate_otlp_tls_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "SSL_VERIFY",
        "SSL_CERT_FILE",
        "OTEL_EXPORTER_OTLP_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_METRICS_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_LOGS_CERTIFICATE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "2")
    monkeypatch.setattr(litellm, "ssl_verify", True)


def _ended_span() -> tuple[TracerProvider, ReadableSpan]:
    provider: Final = TracerProvider()
    span = provider.get_tracer(__name__).start_span("tls-export-test")
    span.end()
    return provider, span


def _assert_export_rejected(processor, span: ReadableSpan, sink: TlsSink) -> None:
    with contextlib.suppress(requests.exceptions.SSLError):
        result: Final = processor.span_exporter.export([span])
        assert result is SpanExportResult.FAILURE, f"rejected export must report failure, got {result}"
    assert sink.received.empty(), "sink received a request it should never have trusted"


def _otlp_http_otel(endpoint: str) -> OpenTelemetry:
    return OpenTelemetry(config=OpenTelemetryConfig(exporter="otlp_http", endpoint=endpoint))


def test_otlp_http_span_export_trusts_ssl_cert_file(monkeypatch: pytest.MonkeyPatch, tls_sink: TlsSink) -> None:
    _isolate_otlp_tls_env(monkeypatch)
    monkeypatch.setenv("SSL_CERT_FILE", tls_sink.certificate_path)
    otel: Final = _otlp_http_otel(tls_sink.url)
    processor: Final = otel._get_span_processor()
    provider, span = _ended_span()
    try:
        result: Final = processor.span_exporter.export([span])
        assert result is SpanExportResult.SUCCESS, f"span export failed: {result}"
        assert tls_sink.received.get(timeout=5) == "/v1/traces"
    finally:
        processor.shutdown()
        provider.shutdown()


def test_otlp_http_metric_export_trusts_ssl_cert_file(monkeypatch: pytest.MonkeyPatch, tls_sink: TlsSink) -> None:
    _isolate_otlp_tls_env(monkeypatch)
    monkeypatch.setenv("SSL_CERT_FILE", tls_sink.certificate_path)
    otel: Final = _otlp_http_otel(tls_sink.url)
    reader: Final = otel._get_metric_reader()
    provider: Final = MeterProvider(metric_readers=[reader])
    try:
        provider.get_meter(__name__).create_counter("tls_export_test").add(1)
        assert provider.force_flush(), "metric flush failed"
        assert tls_sink.received.get(timeout=5) == "/v1/metrics"
    finally:
        provider.shutdown()


def test_otlp_http_log_export_trusts_ssl_cert_file(monkeypatch: pytest.MonkeyPatch, tls_sink: TlsSink) -> None:
    _isolate_otlp_tls_env(monkeypatch)
    monkeypatch.setenv("SSL_CERT_FILE", tls_sink.certificate_path)
    otel: Final = _otlp_http_otel(tls_sink.url)
    exporter: Final = otel._get_log_exporter()
    try:
        record: Final = LogRecord(
            timestamp=int(time.time() * 1e9),
            observed_timestamp=int(time.time() * 1e9),
            trace_id=0,
            span_id=0,
            trace_flags=trace.TraceFlags(0),
            severity_number=SeverityNumber.INFO,
            body="tls-export-test",
        )
        log_data: Final = ReadableLogRecord(
            log_record=record,
            resource=Resource({}),
            instrumentation_scope=InstrumentationScope("tls-export-test"),
        )
        result: Final = exporter.export([log_data])
        assert result is LogRecordExportResult.SUCCESS, f"log export failed: {result}"
        assert tls_sink.received.get(timeout=5) == "/v1/logs"
    finally:
        exporter.shutdown()


def test_otlp_http_export_skips_verification_when_ssl_verify_false(
    monkeypatch: pytest.MonkeyPatch, tls_sink: TlsSink
) -> None:
    _isolate_otlp_tls_env(monkeypatch)
    monkeypatch.setenv("SSL_VERIFY", "false")
    otel: Final = _otlp_http_otel(tls_sink.url)
    processor: Final = otel._get_span_processor()
    provider, span = _ended_span()
    try:
        result: Final = processor.span_exporter.export([span])
        assert result is SpanExportResult.SUCCESS, f"span export failed: {result}"
        assert tls_sink.received.get(timeout=5) == "/v1/traces"
    finally:
        processor.shutdown()
        provider.shutdown()


def test_otlp_http_export_rejects_untrusted_collector_by_default(
    monkeypatch: pytest.MonkeyPatch, tls_sink: TlsSink
) -> None:
    _isolate_otlp_tls_env(monkeypatch)
    otel: Final = _otlp_http_otel(tls_sink.url)
    processor: Final = otel._get_span_processor()
    provider, span = _ended_span()
    try:
        _assert_export_rejected(processor, span, tls_sink)
    finally:
        processor.shutdown()
        provider.shutdown()


def test_otel_certificate_env_takes_precedence_over_ssl_cert_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tls_sink: TlsSink
) -> None:
    _isolate_otlp_tls_env(monkeypatch)
    unrelated_certificate, _ = write_self_signed_cert(tmp_path, "unrelated")
    monkeypatch.setenv("SSL_CERT_FILE", tls_sink.certificate_path)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_CERTIFICATE", str(unrelated_certificate))
    otel: Final = _otlp_http_otel(tls_sink.url)
    processor: Final = otel._get_span_processor()
    provider, span = _ended_span()
    try:
        _assert_export_rejected(processor, span, tls_sink)
    finally:
        processor.shutdown()
        provider.shutdown()


class TestOpenTelemetryProtocolSelection(unittest.TestCase):
    """Test suite for verifying correct exporter selection based on protocol"""

    def test_get_span_processor_uses_http_exporter_for_otlp_http(self):
        """Test that otlp_http protocol uses OTLPSpanExporterHTTP"""
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter as OTLPSpanExporterHTTP,
        )
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        config = OpenTelemetryConfig(
            exporter="otlp_http", endpoint="http://collector:4318"
        )
        otel = OpenTelemetry(config=config)

        processor = otel._get_span_processor()

        # Verify it's a BatchSpanProcessor
        self.assertIsInstance(processor, BatchSpanProcessor)

        # Verify the exporter is the HTTP variant
        self.assertIsInstance(processor.span_exporter, OTLPSpanExporterHTTP)

    def test_get_span_processor_uses_grpc_exporter_for_otlp_grpc(self):
        """Test that otlp_grpc protocol uses OTLPSpanExporterGRPC"""
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter as OTLPSpanExporterGRPC,
        )
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        config = OpenTelemetryConfig(
            exporter="otlp_grpc", endpoint="http://collector:4317"
        )
        otel = OpenTelemetry(config=config)

        processor = otel._get_span_processor()

        # Verify it's a BatchSpanProcessor
        self.assertIsInstance(processor, BatchSpanProcessor)

        # Verify the exporter is the gRPC variant
        self.assertIsInstance(processor.span_exporter, OTLPSpanExporterGRPC)

    def test_get_span_processor_uses_grpc_exporter_for_grpc_alias(self):
        """Test that 'grpc' protocol alias uses OTLPSpanExporterGRPC"""
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter as OTLPSpanExporterGRPC,
        )
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        config = OpenTelemetryConfig(exporter="grpc", endpoint="http://collector:4317")
        otel = OpenTelemetry(config=config)

        processor = otel._get_span_processor()

        # Verify it's a BatchSpanProcessor
        self.assertIsInstance(processor, BatchSpanProcessor)

        # Verify the exporter is the gRPC variant
        self.assertIsInstance(processor.span_exporter, OTLPSpanExporterGRPC)

    def test_get_span_processor_uses_http_exporter_for_http_protobuf(self):
        """Test that http/protobuf protocol uses OTLPSpanExporterHTTP"""
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter as OTLPSpanExporterHTTP,
        )
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        config = OpenTelemetryConfig(
            exporter="http/protobuf", endpoint="http://collector:4318"
        )
        otel = OpenTelemetry(config=config)

        processor = otel._get_span_processor()

        # Verify it's a BatchSpanProcessor
        self.assertIsInstance(processor, BatchSpanProcessor)

        # Verify the exporter is the HTTP variant
        self.assertIsInstance(processor.span_exporter, OTLPSpanExporterHTTP)

    def test_get_span_processor_uses_console_exporter_for_console(self):
        """Test that console protocol uses ConsoleSpanExporter"""
        from opentelemetry.sdk.trace.export import (
            BatchSpanProcessor,
            ConsoleSpanExporter,
        )

        config = OpenTelemetryConfig(exporter="console")
        otel = OpenTelemetry(config=config)

        processor = otel._get_span_processor()

        # Verify it's a BatchSpanProcessor
        self.assertIsInstance(processor, BatchSpanProcessor)

        # Verify the exporter is the console variant
        self.assertIsInstance(processor.span_exporter, ConsoleSpanExporter)

    def test_get_log_exporter_uses_http_exporter_for_otlp_http(self):
        """Test that otlp_http protocol uses HTTP OTLPLogExporter"""
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter

        config = OpenTelemetryConfig(
            exporter="otlp_http", endpoint="http://collector:4318", enable_events=True
        )
        otel = OpenTelemetry(config=config)

        exporter = otel._get_log_exporter()

        # Verify the exporter is the HTTP variant
        self.assertIsInstance(exporter, OTLPLogExporter)

        # Check that it's from the http module by checking the module name
        self.assertIn("http", exporter.__class__.__module__)

    def test_get_log_exporter_uses_grpc_exporter_for_otlp_grpc(self):
        """Test that otlp_grpc protocol uses gRPC OTLPLogExporter"""
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter

        config = OpenTelemetryConfig(
            exporter="otlp_grpc", endpoint="http://collector:4317", enable_events=True
        )
        otel = OpenTelemetry(config=config)

        exporter = otel._get_log_exporter()

        # Verify the exporter is the gRPC variant
        self.assertIsInstance(exporter, OTLPLogExporter)

        # Check that it's from the grpc module by checking the module name
        self.assertIn("grpc", exporter.__class__.__module__)

    def test_get_log_exporter_uses_grpc_exporter_for_grpc_alias(self):
        """Test that 'grpc' protocol alias uses gRPC OTLPLogExporter"""
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter

        config = OpenTelemetryConfig(
            exporter="grpc", endpoint="http://collector:4317", enable_events=True
        )
        otel = OpenTelemetry(config=config)

        exporter = otel._get_log_exporter()

        # Verify the exporter is the gRPC variant
        self.assertIsInstance(exporter, OTLPLogExporter)

        # Check that it's from the grpc module by checking the module name
        self.assertIn("grpc", exporter.__class__.__module__)

    def test_get_log_exporter_uses_console_exporter_for_console(self):
        """Test that console protocol uses ConsoleLogExporter"""
        from opentelemetry.sdk._logs.export import ConsoleLogExporter

        config = OpenTelemetryConfig(exporter="console", enable_events=True)
        otel = OpenTelemetry(config=config)

        exporter = otel._get_log_exporter()

        # Verify the exporter is the console variant
        self.assertIsInstance(exporter, ConsoleLogExporter)

    def test_get_log_exporter_defaults_to_console_for_unknown_protocol(self):
        """Test that unknown protocol defaults to ConsoleLogExporter with warning"""
        from opentelemetry.sdk._logs.export import ConsoleLogExporter

        config = OpenTelemetryConfig(exporter="unknown_protocol", enable_events=True)
        otel = OpenTelemetry(config=config)

        with patch("litellm._logging.verbose_logger.warning") as mock_warning:
            exporter = otel._get_log_exporter()

            # Verify the exporter defaults to console
            self.assertIsInstance(exporter, ConsoleLogExporter)

            # Verify a warning was logged
            mock_warning.assert_called_once()
            args = mock_warning.call_args[0]
            self.assertIn("Unknown log exporter", args[0])
            self.assertIn("unknown_protocol", args[1])

    @patch.dict(
        os.environ,
        {
            "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318",
        },
        clear=False,
    )
    def test_protocol_selection_from_environment_http(self):
        """Test that protocol selection works correctly from environment variables for HTTP"""
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter as OTLPSpanExporterHTTP,
        )
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        config = OpenTelemetryConfig.from_env()
        otel = OpenTelemetry(config=config)

        processor = otel._get_span_processor()

        # Verify the HTTP exporter is used
        self.assertIsInstance(processor, BatchSpanProcessor)
        self.assertIsInstance(processor.span_exporter, OTLPSpanExporterHTTP)

    @patch.dict(
        os.environ,
        {
            "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4317",
        },
        clear=False,
    )
    def test_protocol_selection_from_environment_grpc(self):
        """Test that protocol selection works correctly from environment variables for gRPC"""
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter as OTLPSpanExporterGRPC,
        )
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        config = OpenTelemetryConfig.from_env()
        otel = OpenTelemetry(config=config)

        processor = otel._get_span_processor()

        # Verify the gRPC exporter is used
        self.assertIsInstance(processor, BatchSpanProcessor)
        self.assertIsInstance(processor.span_exporter, OTLPSpanExporterGRPC)

    @patch.dict(
        os.environ,
        {
            "OTEL_EXPORTER": "otlp_http",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318",
        },
        clear=False,
    )
    def test_protocol_selection_from_otel_exporter_fallback_http(self):
        """OTEL_EXPORTER drives protocol when OTEL_EXPORTER_OTLP_PROTOCOL is unset."""
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter as OTLPSpanExporterHTTP,
        )
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        popped_protocol = os.environ.pop("OTEL_EXPORTER_OTLP_PROTOCOL", None)
        try:
            config = OpenTelemetryConfig.from_env()
            self.assertEqual(config.exporter, "otlp_http")
            otel = OpenTelemetry(config=config)
            processor = otel._get_span_processor()
            self.assertIsInstance(processor, BatchSpanProcessor)
            self.assertIsInstance(processor.span_exporter, OTLPSpanExporterHTTP)
        finally:
            if popped_protocol is not None:
                os.environ["OTEL_EXPORTER_OTLP_PROTOCOL"] = popped_protocol

    @patch.dict(
        os.environ,
        {
            "OTEL_EXPORTER": "otlp_grpc",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4317",
        },
        clear=False,
    )
    def test_protocol_selection_from_otel_exporter_fallback_grpc(self):
        """OTEL_EXPORTER drives protocol when OTEL_EXPORTER_OTLP_PROTOCOL is unset."""
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter as OTLPSpanExporterGRPC,
        )
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        popped_protocol = os.environ.pop("OTEL_EXPORTER_OTLP_PROTOCOL", None)
        try:
            config = OpenTelemetryConfig.from_env()
            self.assertEqual(config.exporter, "otlp_grpc")
            otel = OpenTelemetry(config=config)
            processor = otel._get_span_processor()
            self.assertIsInstance(processor, BatchSpanProcessor)
            self.assertIsInstance(processor.span_exporter, OTLPSpanExporterGRPC)
        finally:
            if popped_protocol is not None:
                os.environ["OTEL_EXPORTER_OTLP_PROTOCOL"] = popped_protocol

    def test_http_exporter_endpoint_normalization_for_traces(self):
        """Test that HTTP trace exporter gets properly normalized endpoint"""
        config = OpenTelemetryConfig(
            exporter="otlp_http", endpoint="http://collector:4318"
        )
        otel = OpenTelemetry(config=config)

        processor = otel._get_span_processor()

        # Verify the endpoint was normalized to include /v1/traces
        # Access the private _endpoint attribute if available
        if hasattr(processor.span_exporter, "_endpoint"):
            self.assertEqual(processor.span_exporter._endpoint, "http://collector:4318/v1/traces")  # type: ignore[attr-defined]

    def test_grpc_exporter_endpoint_normalization_for_traces(self):
        """Test that gRPC trace exporter gets properly normalized endpoint"""
        config = OpenTelemetryConfig(
            exporter="otlp_grpc", endpoint="http://collector:4317"
        )
        otel = OpenTelemetry(config=config)

        processor = otel._get_span_processor()

        # Verify the endpoint was normalized to include /v1/traces
        # Note: gRPC exporters strip the http:// prefix, so we check for the normalized path
        if hasattr(processor.span_exporter, "_endpoint"):
            # gRPC exporter strips http:// prefix
            self.assertIn("collector:4317", processor.span_exporter._endpoint)  # type: ignore[attr-defined]
            # The endpoint should have been normalized with /v1/traces before being passed to gRPC exporter
            # We verify this by checking the normalization function was called correctly
            normalized = otel._normalize_otel_endpoint(
                "http://collector:4317", "traces"
            )
            self.assertEqual(normalized, "http://collector:4317/v1/traces")

    def test_http_log_exporter_endpoint_normalization_for_logs(self):
        """Test that HTTP log exporter gets properly normalized endpoint"""
        config = OpenTelemetryConfig(
            exporter="otlp_http",
            endpoint="http://collector:4318/v1/traces",
            enable_events=True,
        )
        otel = OpenTelemetry(config=config)

        exporter = otel._get_log_exporter()

        # Verify the endpoint was normalized to /v1/logs (not /v1/traces)
        # Access the private _endpoint attribute if available
        if hasattr(exporter, "_endpoint"):
            self.assertEqual(exporter._endpoint, "http://collector:4318/v1/logs")  # type: ignore[attr-defined]

    def test_grpc_log_exporter_endpoint_normalization_for_logs(self):
        """Test that gRPC log exporter gets properly normalized endpoint"""
        config = OpenTelemetryConfig(
            exporter="otlp_grpc",
            endpoint="http://collector:4317/v1/traces",
            enable_events=True,
        )
        otel = OpenTelemetry(config=config)

        exporter = otel._get_log_exporter()

        # Verify the endpoint was normalized to /v1/logs (not /v1/traces)
        # Note: gRPC exporters strip the http:// prefix, so we check for the normalized path
        if hasattr(exporter, "_endpoint"):
            # gRPC exporter strips http:// prefix
            self.assertIn("collector:4317", exporter._endpoint)  # type: ignore[attr-defined]
            # The endpoint should have been normalized with /v1/logs before being passed to gRPC exporter
            # We verify this by checking the normalization function was called correctly
            normalized = otel._normalize_otel_endpoint(
                "http://collector:4317/v1/traces", "logs"
            )
            self.assertEqual(normalized, "http://collector:4317/v1/logs")

    def test_get_metric_reader_uses_http_exporter_for_http_protobuf(self):
        """Test that http/protobuf protocol uses OTLPMetricExporterHTTP"""
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
            OTLPMetricExporter,
        )
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

        config = OpenTelemetryConfig(
            exporter="http/protobuf", endpoint="http://collector:4318"
        )
        otel = OpenTelemetry(config=config)

        reader = otel._get_metric_reader()

        self.assertIsInstance(reader, PeriodicExportingMetricReader)
        self.assertIsInstance(reader._exporter, OTLPMetricExporter)


class TestOpenTelemetryExternalSpan(unittest.TestCase):
    """
    Test suite for external span handling in OpenTelemetry integration.

    These tests verify that LiteLLM correctly handles spans created outside
    of LiteLLM (e.g., by Langfuse SDK, user application code, or global context)
    without closing them prematurely.

    Background:
    - External spans can come from: Langfuse SDK, user code, HTTP traceparent headers, global context
    - LiteLLM should NEVER close spans it did not create
    - Bug: LiteLLM was reusing and closing external spans in _start_primary_span
    """

    HERE = os.path.dirname(__file__)

    def setUp(self):
        """Set up common test fixtures"""
        self.span_exporter = InMemorySpanExporter()
        self.tracer_provider = TracerProvider()
        self.tracer_provider.add_span_processor(SimpleSpanProcessor(self.span_exporter))

        # Don't set global tracer provider - instead, get tracers directly from our provider
        # This avoids "Overriding of current TracerProvider is not allowed" warnings

        # Clear any existing spans
        self.span_exporter.clear()

    def _create_test_kwargs_and_response(self):
        """Load test data from JSON files"""
        with open(
            os.path.join(self.HERE, "open_telemetry", "data", "captured_kwargs.json")
        ) as f:
            kwargs = json.load(f)

        with open(
            os.path.join(self.HERE, "open_telemetry", "data", "captured_response.json")
        ) as f:
            response_obj = json.load(f)

        return kwargs, response_obj

    def _get_spans_by_name(self, name):
        """Get all spans with the given name"""
        spans = self.span_exporter.get_finished_spans()
        return [s for s in spans if s.name == name]

    @patch.dict(os.environ, {"USE_OTEL_LITELLM_REQUEST_SPAN": "false"}, clear=False)
    def test_external_span_not_closed_with_use_otel_litellm_request_span_false(self):
        """
        Test that external spans are not closed when USE_OTEL_LITELLM_REQUEST_SPAN=false (default).

        Expected behavior:
        - External span remains open (is_recording = True)
        - raw_gen_ai_request spans are direct children of external span (shallow hierarchy)
        - No litellm_request span is created
        - Multiple completions work correctly
        """
        # Initialize OpenTelemetry
        otel = OpenTelemetry(tracer_provider=self.tracer_provider)

        # Load test data
        kwargs, response_obj = self._create_test_kwargs_and_response()

        # Create external parent span using our test TracerProvider
        tracer = self.tracer_provider.get_tracer(__name__)

        with tracer.start_as_current_span("external_parent_span") as parent_span:
            parent_ctx = parent_span.get_span_context()
            parent_trace_id = parent_ctx.trace_id
            parent_span_id = parent_ctx.span_id

            self.assertTrue(
                parent_span.is_recording(),
                "External span should be recording before completion calls",
            )

            # First completion call
            start_time = datetime.utcnow()
            end_time = start_time + timedelta(seconds=1)
            otel._handle_success(kwargs, response_obj, start_time, end_time)

            # Verify parent span is still recording
            self.assertTrue(
                parent_span.is_recording(),
                "External span should still be recording after first completion",
            )

            # Second completion call
            start_time2 = end_time
            end_time2 = start_time2 + timedelta(seconds=1)
            otel._handle_success(kwargs, response_obj, start_time2, end_time2)

            # Verify parent span is still recording
            self.assertTrue(
                parent_span.is_recording(),
                "External span should still be recording after second completion",
            )

        # After exiting context, verify spans
        spans = self.span_exporter.get_finished_spans()

        # All spans should have the same trace_id
        for span in spans:
            self.assertEqual(
                span.context.trace_id,
                parent_trace_id,
                f"Span {span.name} should have same trace_id as parent",
            )

        # Should have external_parent_span
        parent_spans = self._get_spans_by_name("external_parent_span")
        self.assertEqual(
            len(parent_spans), 1, "Should have exactly one external_parent_span"
        )

        # Verify LiteLLM set attributes on external parent span
        parent_span_finished = parent_spans[0]
        self.assertIsNotNone(
            parent_span_finished.attributes,
            "Parent span should have attributes set by LiteLLM",
        )
        self.assertIn(
            "gen_ai.request.model",
            parent_span_finished.attributes,
            "Parent span should have model attribute from LiteLLM",
        )

        # Should have raw_gen_ai_request spans (if message_logging is on)
        raw_spans = self._get_spans_by_name("raw_gen_ai_request")
        # Note: May be 0 if message_logging is off, or 2 if on

        # Should NOT have litellm_request spans (USE_OTEL_LITELLM_REQUEST_SPAN=false)
        litellm_spans = self._get_spans_by_name("litellm_request")
        self.assertEqual(
            len(litellm_spans),
            0,
            "Should NOT have litellm_request spans when USE_OTEL_LITELLM_REQUEST_SPAN=false",
        )

        # Verify raw_gen_ai_request spans are direct children of external span
        for raw_span in raw_spans:
            self.assertEqual(
                raw_span.parent.span_id if raw_span.parent else None,
                parent_span_id,
                "raw_gen_ai_request should be direct child of external_parent_span",
            )

    @patch.dict(os.environ, {"USE_OTEL_LITELLM_REQUEST_SPAN": "true"}, clear=False)
    def test_external_span_not_closed_with_use_otel_litellm_request_span_true(self):
        """
        Test that external spans are not closed when USE_OTEL_LITELLM_REQUEST_SPAN=true.

        Expected behavior:
        - External span remains open (is_recording = True)
        - litellm_request spans are created as children of external span
        - raw_gen_ai_request spans are children of litellm_request spans
        - Correct hierarchy: external_parent → litellm_request → raw_gen_ai_request
        """
        import copy

        # Initialize OpenTelemetry
        otel = OpenTelemetry(tracer_provider=self.tracer_provider)

        kwargs1, response_obj = self._create_test_kwargs_and_response()
        kwargs2 = copy.deepcopy(kwargs1)

        # Create external parent span using our test TracerProvider
        tracer = self.tracer_provider.get_tracer(__name__)

        with tracer.start_as_current_span("external_parent_span") as parent_span:
            parent_ctx = parent_span.get_span_context()
            parent_trace_id = parent_ctx.trace_id
            parent_span_id = parent_ctx.span_id

            # First completion call
            start_time = datetime.utcnow()
            end_time = start_time + timedelta(seconds=1)
            otel._handle_success(kwargs1, response_obj, start_time, end_time)

            # Verify parent span is still recording
            self.assertTrue(
                parent_span.is_recording(),
                "External span should still be recording after first completion",
            )

            # Second completion call
            start_time2 = end_time
            end_time2 = start_time2 + timedelta(seconds=1)
            otel._handle_success(kwargs2, response_obj, start_time2, end_time2)

            # Verify parent span is still recording
            self.assertTrue(
                parent_span.is_recording(),
                "External span should still be recording after second completion",
            )

        # After exiting context, verify spans
        spans = self.span_exporter.get_finished_spans()

        # All spans should have the same trace_id
        for span in spans:
            self.assertEqual(
                span.context.trace_id,
                parent_trace_id,
                f"Span {span.name} should have same trace_id as parent",
            )

        # Should have litellm_request spans (USE_OTEL_LITELLM_REQUEST_SPAN=true)
        litellm_spans = self._get_spans_by_name("litellm_request")
        self.assertEqual(
            len(litellm_spans),
            2,
            "Should have 2 litellm_request spans when USE_OTEL_LITELLM_REQUEST_SPAN=true",
        )

        # Verify litellm_request spans are children of external span
        for litellm_span in litellm_spans:
            self.assertEqual(
                litellm_span.parent.span_id if litellm_span.parent else None,
                parent_span_id,
                "litellm_request should be child of external_parent_span",
            )

        # Verify raw_gen_ai_request spans (if present) are children of litellm_request
        raw_spans = self._get_spans_by_name("raw_gen_ai_request")
        if raw_spans:
            litellm_span_ids = {s.context.span_id for s in litellm_spans}
            for raw_span in raw_spans:
                self.assertIn(
                    raw_span.parent.span_id if raw_span.parent else None,
                    litellm_span_ids,
                    "raw_gen_ai_request should be child of litellm_request",
                )

    @patch.dict(os.environ, {"USE_OTEL_LITELLM_REQUEST_SPAN": "false"}, clear=False)
    def test_external_span_with_multiple_completions(self):
        """
        Test that multiple completion calls work correctly within external span context.

        Expected behavior:
        - Both completion calls succeed
        - All spans belong to the same trace
        - External span remains open throughout
        - No errors or warnings about "ended span"
        """
        # Initialize OpenTelemetry
        otel = OpenTelemetry(tracer_provider=self.tracer_provider)

        # Load test data
        kwargs, response_obj = self._create_test_kwargs_and_response()

        # Create external parent span using our test TracerProvider
        tracer = self.tracer_provider.get_tracer(__name__)

        with tracer.start_as_current_span("external_parent_span") as parent_span:
            parent_ctx = parent_span.get_span_context()
            parent_trace_id = parent_ctx.trace_id

            # Make multiple completion calls
            for i in range(3):
                start_time = datetime.utcnow()
                end_time = start_time + timedelta(seconds=1)

                # This should not raise any exceptions
                otel._handle_success(kwargs, response_obj, start_time, end_time)

                # Verify parent span is still recording after each call
                self.assertTrue(
                    parent_span.is_recording(),
                    f"External span should still be recording after completion #{i + 1}",
                )

        # Verify all spans have the same trace_id
        spans = self.span_exporter.get_finished_spans()
        for span in spans:
            self.assertEqual(
                span.context.trace_id,
                parent_trace_id,
                "All spans should belong to the same trace",
            )

        # Should have the external parent span
        parent_spans = self._get_spans_by_name("external_parent_span")
        self.assertEqual(
            len(parent_spans), 1, "Should have exactly one external_parent_span"
        )

        # Verify LiteLLM set attributes on external parent span
        parent_span_finished = parent_spans[0]
        self.assertIn(
            "gen_ai.request.model",
            parent_span_finished.attributes,
            "Parent span should have model attribute from LiteLLM",
        )

    @patch.dict(os.environ, {"USE_OTEL_LITELLM_REQUEST_SPAN": "false"}, clear=False)
    def test_external_span_from_global_context(self):
        """
        Test external span detection from global context (Priority 3 in _get_span_context).

        This simulates the case where a span is set in the global context
        (e.g., by user code or Langfuse SDK) and LiteLLM detects it via
        trace.get_current_span().

        Expected behavior:
        - LiteLLM detects the span from global context
        - External span is not closed
        - Correct parent-child relationship
        """
        # Initialize OpenTelemetry
        otel = OpenTelemetry(tracer_provider=self.tracer_provider)

        # Load test data
        kwargs, response_obj = self._create_test_kwargs_and_response()

        # Create external parent span and set it as current using our test TracerProvider
        tracer = self.tracer_provider.get_tracer(__name__)

        with tracer.start_as_current_span("external_global_span") as parent_span:
            parent_ctx = parent_span.get_span_context()
            parent_trace_id = parent_ctx.trace_id

            # Verify the span is in global context
            current_span = trace.get_current_span()
            self.assertEqual(
                current_span, parent_span, "Span should be in global context"
            )

            # Make completion call
            start_time = datetime.utcnow()
            end_time = start_time + timedelta(seconds=1)
            otel._handle_success(kwargs, response_obj, start_time, end_time)

            # Verify parent span is still recording
            self.assertTrue(
                parent_span.is_recording(),
                "External span from global context should not be closed",
            )

        # Verify trace structure
        spans = self.span_exporter.get_finished_spans()
        for span in spans:
            self.assertEqual(
                span.context.trace_id,
                parent_trace_id,
                "All spans should have the same trace_id",
            )

    @patch.dict(os.environ, {"USE_OTEL_LITELLM_REQUEST_SPAN": "false"}, clear=False)
    def test_external_span_hierarchy_preserved(self):
        """
        Test that span hierarchy is correctly preserved with external parent.

        Expected behavior:
        - Parent span IDs are correct
        - Trace structure matches expected hierarchy
        - Span names are correct
        """
        # Initialize OpenTelemetry
        otel = OpenTelemetry(tracer_provider=self.tracer_provider)
        otel.message_logging = (
            True  # Enable message logging to get raw_gen_ai_request spans
        )

        # Load test data
        kwargs, response_obj = self._create_test_kwargs_and_response()

        # Create external parent span using our test TracerProvider
        tracer = self.tracer_provider.get_tracer(__name__)

        with tracer.start_as_current_span("external_parent_span") as parent_span:
            parent_span_id = parent_span.get_span_context().span_id

            # Make completion call
            start_time = datetime.utcnow()
            end_time = start_time + timedelta(seconds=1)
            otel._handle_success(kwargs, response_obj, start_time, end_time)

        # Verify hierarchy
        spans = self.span_exporter.get_finished_spans()

        # Get spans by name
        parent_spans = self._get_spans_by_name("external_parent_span")
        raw_spans = self._get_spans_by_name("raw_gen_ai_request")

        self.assertEqual(len(parent_spans), 1, "Should have one parent span")

        # Verify parent-child relationship
        if raw_spans:  # If message_logging is on
            for raw_span in raw_spans:
                self.assertEqual(
                    raw_span.parent.span_id if raw_span.parent else None,
                    parent_span_id,
                    "raw_gen_ai_request should be child of external_parent_span",
                )

    @patch.dict(os.environ, {"USE_OTEL_LITELLM_REQUEST_SPAN": "false"}, clear=False)
    def test_external_span_not_ended_on_failure(self):
        """
        Test that external spans are not closed even on failure.

        Expected behavior:
        - When _handle_failure is called with external span context
        - External span remains open (is_recording = True)
        - Error span is created correctly
        - External span status is NOT changed by LiteLLM
        """
        # Initialize OpenTelemetry
        otel = OpenTelemetry(tracer_provider=self.tracer_provider)

        # Load test data
        kwargs, response_obj = self._create_test_kwargs_and_response()

        # Create external parent span using our test TracerProvider
        tracer = self.tracer_provider.get_tracer(__name__)

        with tracer.start_as_current_span("external_parent_span") as parent_span:
            parent_ctx = parent_span.get_span_context()
            parent_trace_id = parent_ctx.trace_id

            # Simulate failure
            start_time = datetime.utcnow()
            end_time = start_time + timedelta(seconds=1)

            # Create error response object
            error_response = {"error": "Test error"}

            # Call _handle_failure
            otel._handle_failure(kwargs, error_response, start_time, end_time)

            # Verify parent span is still recording
            self.assertTrue(
                parent_span.is_recording(),
                "External span should still be recording even after failure",
            )

        # Verify trace structure
        spans = self.span_exporter.get_finished_spans()

        # All spans should have the same trace_id
        for span in spans:
            self.assertEqual(
                span.context.trace_id,
                parent_trace_id,
                "All spans should have the same trace_id even on failure",
            )

        # Should have external_parent_span
        parent_spans = self._get_spans_by_name("external_parent_span")
        self.assertEqual(
            len(parent_spans), 1, "Should have exactly one external_parent_span"
        )

        # Verify LiteLLM set attributes on external parent span even on failure
        parent_span_finished = parent_spans[0]
        self.assertIn(
            "gen_ai.request.model",
            parent_span_finished.attributes,
            "Parent span should have model attribute from LiteLLM even on failure",
        )


_FIXED_START: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


class TestOpenTelemetrySemanticConventions138(unittest.TestCase):
    """
    Test suite for OpenTelemetry 1.38 Semantic Conventions compliance.

    These tests verify that LiteLLM emits span attributes following the
    OpenTelemetry GenAI semantic conventions v1.38, including:
    - gen_ai.input.messages (JSON string with parts array)
    - gen_ai.output.messages (JSON string with parts array)
    - gen_ai.usage.input_tokens / output_tokens (new naming)
    - gen_ai.response.finish_reasons (JSON array)

    See: https://github.com/BerriAI/litellm/issues/17794
    """

    def setUp(self):
        # Insulate from a shell-set OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT
        # so these tests exercise the legacy default path (message_logging=True).
        self._prev = os.environ.pop(
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", None
        )

    def tearDown(self):
        if self._prev is not None:
            os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] = (
                self._prev
            )

    def test_input_messages_uses_parts_structure(self):
        """
        Test that gen_ai.input.messages uses the OTEL 1.38 parts array structure.

        Expected format:
        [{"role": "user", "parts": [{"type": "text", "content": "Hello"}]}]
        """
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello world"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
        }

        response_obj = {
            "id": "test-response-id",
            "model": "gpt-4",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Hi there!"},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        # Find the call that set gen_ai.input.messages
        input_messages_calls = [
            call
            for call in mock_span.set_attribute.call_args_list
            if call[0][0] == "gen_ai.input.messages"
        ]
        self.assertEqual(
            len(input_messages_calls),
            1,
            "Should have exactly one gen_ai.input.messages attribute",
        )

        input_messages_value = input_messages_calls[0][0][1]
        parsed = json.loads(input_messages_value)

        # Verify structure
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["role"], "user")
        self.assertIn("parts", parsed[0])
        self.assertEqual(parsed[0]["parts"][0]["type"], "text")
        self.assertEqual(parsed[0]["parts"][0]["content"], "Hello world")

    def test_output_messages_uses_parts_structure(self):
        """
        Test that gen_ai.output.messages uses the OTEL 1.38 parts array structure.

        Expected format:
        [{"role": "assistant", "parts": [{"type": "text", "content": "Hi!"}], "finish_reason": "stop"}]
        """
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
        }

        response_obj = {
            "id": "test-response-id",
            "model": "gpt-4",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Hello back!"},
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        # Find the call that set gen_ai.output.messages
        output_messages_calls = [
            call
            for call in mock_span.set_attribute.call_args_list
            if call[0][0] == "gen_ai.output.messages"
        ]
        self.assertEqual(
            len(output_messages_calls),
            1,
            "Should have exactly one gen_ai.output.messages attribute",
        )

        output_messages_value = output_messages_calls[0][0][1]
        parsed = json.loads(output_messages_value)

        # Verify structure
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["role"], "assistant")
        self.assertIn("parts", parsed[0])
        self.assertEqual(parsed[0]["parts"][0]["type"], "text")
        self.assertEqual(parsed[0]["parts"][0]["content"], "Hello back!")
        self.assertEqual(parsed[0]["finish_reason"], "stop")

    def test_output_messages_record_tool_calls_of_a_model_response_as_parts(self):
        otel: Final = OpenTelemetry()
        mock_span: Final = MagicMock()
        kwargs: Final = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {"id": "test-id", "call_type": "completion", "metadata": {}},
        }
        response_obj: Final = litellm.ModelResponse(
            id="test-response-id",
            model="gpt-4",
            choices=[
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"q": "weather"}'},
                            }
                        ],
                    },
                }
            ],
        )

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        output_messages: Final = [
            json.loads(call[0][1])
            for call in mock_span.set_attribute.call_args_list
            if call[0][0] == "gen_ai.output.messages"
        ]
        self.assertEqual(
            output_messages,
            [
                [
                    {
                        "role": "assistant",
                        "parts": [{"type": "tool_call", "id": "call_1", "name": "lookup", "arguments": {"q": "weather"}}],
                        "finish_reason": "tool_calls",
                    }
                ]
            ],
        )

    def test_input_messages_record_assistant_tool_calls_after_the_text_part(self):
        tool_call: Final = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "not json"}}

        transformed: Final = OpenTelemetry()._transform_messages_to_otel_semantic_conventions(
            [{"role": "assistant", "content": "Checking.", "tool_calls": [tool_call]}]
        )

        self.assertEqual(
            transformed[0]["parts"],
            [
                {"type": "text", "content": "Checking."},
                {"type": "tool_call", "id": "call_1", "name": "lookup", "arguments": "not json"},
            ],
        )

    def test_system_instructions_that_are_not_content_blocks_do_not_stop_later_attributes(self):
        span = MagicMock()
        OpenTelemetry().set_attributes(
            span=span,
            kwargs={
                "model": "claude-opus-5-5",
                "system": ["be nice"],
                "optional_params": {},
                "litellm_params": {"custom_llm_provider": "anthropic"},
                "standard_logging_object": {"id": "test-id", "call_type": "acompletion", "metadata": {}},
            },
            response_obj={"model": "claude-opus-5-5"},
        )

        attributes = {call[0][0]: call[0][1] for call in span.set_attribute.call_args_list}
        self.assertIn("gen_ai.operation.name", attributes)
        self.assertNotIn("gen_ai.system_instructions", attributes)

    def test_embedding_token_array_input_does_not_stop_later_attributes(self):
        for tokens in ([1, 2, 3], [[1, 2, 3], [4, 5]], [{"role": "user", "content": "hi"}, [1, 2, 3]]):
            with self.subTest(tokens=tokens):
                span = MagicMock()
                kwargs = {
                    "model": "text-embedding-3-small",
                    "messages": tokens,
                    "optional_params": {},
                    "litellm_params": {"custom_llm_provider": "openai"},
                    "standard_logging_object": {"id": "test-id", "call_type": "aembedding", "metadata": {}},
                }

                OpenTelemetry().set_attributes(span=span, kwargs=kwargs, response_obj={"model": "text-embedding-3-small"})

                attributes = {call[0][0]: call[0][1] for call in span.set_attribute.call_args_list}
                self.assertIn("gen_ai.operation.name", attributes)
                self.assertNotIn("gen_ai.input.messages", attributes)

    def test_usage_tokens_use_new_naming_convention(self):
        """
        Test that token usage uses the OTEL 1.38 naming convention:
        - gen_ai.usage.input_tokens (not prompt_tokens)
        - gen_ai.usage.output_tokens (not completion_tokens)
        """
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
        }

        response_obj = {
            "id": "test-response-id",
            "model": "gpt-4",
            "choices": [],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            },
        }

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        # Verify new naming convention is used
        mock_span.set_attribute.assert_any_call("gen_ai.usage.input_tokens", 100)
        mock_span.set_attribute.assert_any_call("gen_ai.usage.output_tokens", 50)
        mock_span.set_attribute.assert_any_call("gen_ai.usage.total_tokens", 150)

    def test_finish_reasons_is_string_array(self):
        """
        Test that gen_ai.response.finish_reasons is a string array, as the GenAI semantic conventions define it.
        """
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
        }

        response_obj = {
            "id": "test-response-id",
            "model": "gpt-4",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Hi"},
                },
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        # Find the call that set gen_ai.response.finish_reasons
        finish_reasons_calls = [
            call
            for call in mock_span.set_attribute.call_args_list
            if call[0][0] == "gen_ai.response.finish_reasons"
        ]
        self.assertEqual(
            len(finish_reasons_calls),
            1,
            "Should have exactly one gen_ai.response.finish_reasons attribute",
        )

        self.assertEqual(finish_reasons_calls[0][0][1], ["stop"])

    def test_operation_name_is_chat_for_completion(self):
        """
        Test that gen_ai.operation.name is 'chat' for completion calls.
        """
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
        }

        response_obj = {
            "id": "test-response-id",
            "model": "gpt-4",
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        }

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        mock_span.set_attribute.assert_any_call("gen_ai.operation.name", "chat")

    @parameterized.expand([("_handle_success",), ("_handle_failure",)])
    def test_handle_success_failure_nulls_parent_span_if_ignore_context_propagation(
        self, handle_method: str
    ):
        """
        If ignore_context_propagation is True, _handle_success should ignore any parent span
        and create a root-level span. This could be useful for langfuse_otel where
        _handle_success may ignore parent spans from other providers and create a root-level
        span (symmetric with _handle_failure).
        """
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(
            config=OpenTelemetryConfig(ignore_context_propagation=True),
            tracer_provider=tracer_provider,
        )
        otel.tracer = tracer_provider.get_tracer("litellm")

        other_tracer = tracer_provider.get_tracer("other_provider")
        other_span = other_tracer.start_span("parent_span")

        start = datetime.now(timezone.utc)
        end = start + timedelta(seconds=1)

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {
                "custom_llm_provider": "openai",
                "metadata": {"litellm_parent_otel_span": other_span},
            },
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
            "exception": Exception("test error"),
        }

        with patch.dict(os.environ, {"USE_OTEL_LITELLM_REQUEST_SPAN": "true"}):
            if handle_method == "_handle_success":
                otel._handle_success(kwargs, None, start, end)
            elif handle_method == "_handle_failure":
                otel._handle_failure(kwargs, None, start, end)
            else:
                self.fail(f"Invalid handle_method: {handle_method}")

        other_span.end()

        spans = span_exporter.get_finished_spans()
        child_spans = [s for s in spans if s.name != "parent_span"]
        child_span_ids = {s.context.span_id for s in child_spans if s.context}

        self.assertTrue(child_spans, "Expected at least one child span")
        for span in child_spans:
            assert (
                span.parent is None or span.parent.span_id in child_span_ids
            ), f"if ignore_context_propagation is True, span should not have parent from other providers, but got parent: {span.parent}"

    @parameterized.expand([("_handle_success",), ("_handle_failure",)])
    def test_handle_success_failure_default_preserves_parent_span(
        self, handle_method: str
    ):
        """
        For default otel callbacks, _handle_success should use parent spans normally.
        (symmetric with _handle_failure)
        """
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer("litellm")

        parent_span = otel.tracer.start_span("parent_span")

        start = datetime.now(timezone.utc)
        end = start + timedelta(seconds=1)

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {
                "custom_llm_provider": "openai",
                "metadata": {"litellm_parent_otel_span": parent_span},
            },
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
            "exception": Exception("test error"),
        }

        with patch.dict(os.environ, {"USE_OTEL_LITELLM_REQUEST_SPAN": "true"}):
            if handle_method == "_handle_success":
                otel._handle_success(kwargs, None, start, end)
            elif handle_method == "_handle_failure":
                otel._handle_failure(kwargs, None, start, end)
            else:
                self.fail(f"Invalid handle_method: {handle_method}")

        parent_span.end()

        spans = span_exporter.get_finished_spans()
        child_spans = [s for s in spans if s.name != "parent_span"]

        self.assertTrue(child_spans, "Expected at least one child span")
        for span in child_spans:
            assert (
                span.parent is not None
            ), f"By default parent span should be preserved, but got None parent for span: {span.name}"

    @parameterized.expand([("_handle_success",), ("_handle_failure",)])
    def test_handle_success_failure_with_context_propagation_preserves_parent_span(
        self, handle_method: str
    ):
        """
        For otel callbacks with context propagation enabled, _handle_success should
        use parent spans normally. (symmetric with _handle_failure)
        """
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(
            config=OpenTelemetryConfig(ignore_context_propagation=False),
            tracer_provider=tracer_provider,
        )
        otel.tracer = tracer_provider.get_tracer("litellm")

        parent_span = otel.tracer.start_span("parent_span")

        start = datetime.now(timezone.utc)
        end = start + timedelta(seconds=1)

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {
                "custom_llm_provider": "openai",
                "metadata": {"litellm_parent_otel_span": parent_span},
            },
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
            "exception": Exception("test error"),
        }

        with patch.dict(os.environ, {"USE_OTEL_LITELLM_REQUEST_SPAN": "true"}):
            if handle_method == "_handle_success":
                otel._handle_success(kwargs, None, start, end)
            elif handle_method == "_handle_failure":
                otel._handle_failure(kwargs, None, start, end)
            else:
                self.fail(f"Invalid handle_method: {handle_method}")

        parent_span.end()

        spans = span_exporter.get_finished_spans()
        child_spans = [s for s in spans if s.name != "parent_span"]

        self.assertTrue(child_spans, "Expected at least one child span")
        for span in child_spans:
            assert (
                span.parent is not None
            ), f"If ignore_context_propagation is False, parent span should be preserved, but got None parent for span: {span.name}"

    def test_handle_failure_hasattr_guard_on_parent_name(self):
        """
        _handle_failure should not raise AttributeError when parent_otel_span
        lacks a 'name' attribute (e.g., NonRecordingSpan).
        """
        otel = OpenTelemetry()
        otel.tracer = MagicMock()
        mock_span = MagicMock()
        otel.tracer.start_span.return_value = mock_span
        parent_without_name = MagicMock()
        del parent_without_name.name

        start = datetime.utcnow()
        end = start + timedelta(seconds=1)

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {
                "custom_llm_provider": "openai",
                "metadata": {"litellm_parent_otel_span": parent_without_name},
            },
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
        }

        try:
            otel._handle_failure(kwargs, None, start, end)
        except AttributeError as e:
            self.fail(
                f"_handle_failure raised AttributeError on parent span without 'name': {e}"
            )

    def test_handle_failure_creates_error_span(self):
        """
        _handle_failure should create a span with ERROR status.
        """
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer("litellm")

        start = datetime.utcnow()
        end = start + timedelta(seconds=1)

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
            "exception": Exception("test error"),
        }

        otel._handle_failure(kwargs, None, start, end)

        spans = span_exporter.get_finished_spans()
        self.assertTrue(spans, "Expected at least one span")

        from opentelemetry.trace import StatusCode

        error_spans = [s for s in spans if s.status.status_code == StatusCode.ERROR]
        self.assertTrue(error_spans, "Expected at least one span with ERROR status")

    @parameterized.expand(
        [
            (
                "own_span_error_information",
                False,
                {
                    "error_str": "litellm.ServiceUnavailableError: upstream returned 503",
                    "error_information": {
                        "error_class": "ServiceUnavailableError",
                        "error_message": "upstream returned 503",
                    },
                },
                "upstream returned 503",
            ),
            (
                "own_span_error_str_only",
                False,
                {"error_str": "litellm.ServiceUnavailableError: upstream returned 503"},
                "litellm.ServiceUnavailableError: upstream returned 503",
            ),
            (
                "own_span_error_str_only_cut_to_the_attribute_length_limit",
                False,
                {"error_str": "litellm.ServiceUnavailableError: upstream returned 503"},
                "litellm.Serv",
                12,
            ),
            (
                "own_span_empty_error_message",
                False,
                {"error_information": {"error_class": "ServiceUnavailableError", "error_message": ""}},
                "ServiceUnavailableError",
            ),
            (
                "parent_span_error_information",
                True,
                {
                    "error_information": {
                        "error_class": "ServiceUnavailableError",
                        "error_message": "upstream returned 503",
                    }
                },
                "upstream returned 503",
            ),
        ]
    )
    def test_handle_failure_error_status_carries_the_error_message(
        self,
        _name: str,
        has_parent_span: bool,
        error_fields: Mapping[str, object],
        expected_description: str,
        max_attribute_length: int | None = None,
    ) -> None:
        span_exporter: Final = InMemorySpanExporter()
        tracer_provider: Final = TracerProvider(span_limits=SpanLimits(max_attribute_length=max_attribute_length))
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
        otel: Final = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer("litellm")
        active_parent_span: Final = (
            trace.use_span(tracer_provider.get_tracer("proxy").start_span("parent_span"), end_on_exit=True)
            if has_parent_span
            else contextlib.nullcontext()
        )
        start: Final = _FIXED_START
        end: Final = start + timedelta(seconds=1)
        kwargs: Final = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {"id": "test-id", "call_type": "completion", "metadata": {}, **error_fields},
            "exception": Exception("upstream returned 503"),
        }

        with patch.dict(os.environ, {"USE_OTEL_LITELLM_REQUEST_SPAN": "false"}), active_parent_span:
            otel._handle_failure(kwargs, None, start, end)

        error_spans: Final = [
            s for s in span_exporter.get_finished_spans() if s.status.status_code == trace.StatusCode.ERROR
        ]
        self.assertEqual(len(error_spans), 1)
        self.assertEqual(error_spans[0].name, "parent_span" if has_parent_span else "litellm_request")
        self.assertEqual(error_spans[0].status.description, expected_description)


class TestRawSpanAttributeIsolation(unittest.TestCase):
    """Issue #3: raw_gen_ai_request span should only contain provider-specific
    llm.{provider}.* attributes, not the duplicated gen_ai.* / metadata.* attrs."""

    @patch("litellm.turn_off_message_logging", False)
    def test_raw_span_does_not_duplicate_parent_attributes(self):
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.message_logging = True

        mock_tracer = tracer_provider.get_tracer(__name__)
        otel.get_tracer_to_use_for_request = MagicMock(return_value=mock_tracer)

        raw_span = mock_tracer.start_span("raw_gen_ai_request")

        kwargs = {
            "litellm_params": {"custom_llm_provider": "vertex_ai"},
            "optional_params": {"temperature": 0.7},
            "original_response": '{"predictions": [1,2,3]}',
            "additional_args": {
                "complete_input_dict": {"instances": [{"content": "hello"}]}
            },
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "embedding",
                "metadata": {"user_api_key_hash": "abc123"},
                "hidden_params": {},
            },
        }
        response_obj = {"model": "text-embedding-004", "usage": {"total_tokens": 5}}

        otel.set_raw_request_attributes(raw_span, kwargs, response_obj)
        raw_span.end()

        spans = span_exporter.get_finished_spans()
        raw = [s for s in spans if s.name == "raw_gen_ai_request"][0]
        attr_keys = set(raw.attributes.keys()) if raw.attributes else set()

        # Provider-specific attributes SHOULD be present
        self.assertTrue(
            any(k.startswith("llm.vertex_ai.") for k in attr_keys),
            f"Expected llm.vertex_ai.* attributes, got: {attr_keys}",
        )
        # Standard gen_ai / metadata attributes should NOT be present
        self.assertFalse(
            any(k.startswith("gen_ai.") for k in attr_keys),
            f"raw span should not contain gen_ai.* attributes, got: {attr_keys}",
        )
        self.assertFalse(
            any(k.startswith("metadata.") for k in attr_keys),
            f"raw span should not contain metadata.* attributes, got: {attr_keys}",
        )


class TestNoParentSpanDuplication(unittest.TestCase):
    """Issue #4: When litellm_request child span exists, the parent
    litellm_proxy_request span should NOT get set_attributes() called."""

    HERE = os.path.dirname(__file__)

    @patch.dict(os.environ, {"USE_OTEL_LITELLM_REQUEST_SPAN": "true"}, clear=False)
    def test_parent_proxy_span_not_duplicated(self):
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)

        with open(
            os.path.join(self.HERE, "open_telemetry", "data", "captured_kwargs.json")
        ) as f:
            kwargs = json.load(f)
        with open(
            os.path.join(self.HERE, "open_telemetry", "data", "captured_response.json")
        ) as f:
            response_obj = json.load(f)

        # Simulate proxy flow: create a parent proxy span
        tracer = tracer_provider.get_tracer(__name__)
        from litellm.integrations.opentelemetry import LITELLM_PROXY_REQUEST_SPAN_NAME

        parent_span = tracer.start_span(name=LITELLM_PROXY_REQUEST_SPAN_NAME)
        # Inject parent span into kwargs so _get_span_context finds it
        kwargs["litellm_params"]["metadata"]["litellm_parent_otel_span"] = parent_span

        start = datetime.utcnow()
        end = start + timedelta(seconds=1)
        otel._handle_success(kwargs, response_obj, start, end)

        spans = span_exporter.get_finished_spans()
        proxy_spans = [s for s in spans if s.name == LITELLM_PROXY_REQUEST_SPAN_NAME]
        self.assertEqual(len(proxy_spans), 1, "Should have exactly one proxy span")

        proxy_attrs = proxy_spans[0].attributes or {}
        # The parent proxy span should NOT have gen_ai.request.model set
        self.assertNotIn(
            "gen_ai.request.model",
            proxy_attrs,
            "Parent proxy span should NOT duplicate gen_ai.request.model (Issue #4)",
        )


class TestGuardrailSpanParenting(unittest.TestCase):
    """Issue #5: Guardrail spans must not be orphaned — they should always
    be children of the litellm_request span (or parent span)."""

    def test_guardrail_span_is_child_of_litellm_request(self):
        """When no parent proxy span exists, guardrail spans should be
        children of the litellm_request span, not orphaned root spans."""
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        guardrail_info = {
            "guardrail_name": "pii_filter",
            "guardrail_mode": "pre_call",
            "guardrail_response": "ok",
            "start_time": time.time(),
            "end_time": time.time() + 0.1,
        }

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai", "metadata": {}},
            "standard_logging_object": {
                "id": "test-guardrail-id",
                "call_type": "completion",
                "metadata": {},
                "hidden_params": {},
                "guardrail_information": [guardrail_info],
            },
        }
        response_obj = {
            "id": "chatcmpl-test",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {"content": "Hi!", "role": "assistant"},
                }
            ],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "total_tokens": 7,
            },
        }

        start = datetime.utcnow()
        end = start + timedelta(seconds=1)
        otel._handle_success(kwargs, response_obj, start, end)

        spans = span_exporter.get_finished_spans()
        guardrail_spans = [s for s in spans if s.name == "guardrail"]
        litellm_spans = [s for s in spans if s.name == "litellm_request"]

        self.assertTrue(guardrail_spans, "Expected at least one guardrail span")
        self.assertTrue(litellm_spans, "Expected a litellm_request span")

        litellm_span = litellm_spans[0]
        for gs in guardrail_spans:
            # All spans should share the same trace_id (not orphaned)
            self.assertEqual(
                gs.context.trace_id,
                litellm_span.context.trace_id,
                "Guardrail span should share trace_id with litellm_request (not orphaned)",
            )
            # Guardrail should be a child of the litellm_request span
            self.assertIsNotNone(
                gs.parent,
                "Guardrail span should have a parent (not be a root span)",
            )
            self.assertEqual(
                gs.parent.span_id,
                litellm_span.context.span_id,
                "Guardrail span should be a child of litellm_request",
            )

    def test_guardrail_span_parented_on_failure(self):
        """Guardrail spans should also be properly parented in the failure path."""
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        guardrail_info = {
            "guardrail_name": "content_filter",
            "guardrail_mode": "pre_call",
            "guardrail_response": "blocked",
            "start_time": time.time(),
            "end_time": time.time() + 0.05,
        }

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai", "metadata": {}},
            "standard_logging_object": {
                "id": "test-fail-id",
                "call_type": "completion",
                "metadata": {},
                "hidden_params": {},
                "guardrail_information": [guardrail_info],
            },
            "exception": Exception("test error"),
        }

        start = datetime.utcnow()
        end = start + timedelta(seconds=1)
        otel._handle_failure(kwargs, None, start, end)

        spans = span_exporter.get_finished_spans()
        guardrail_spans = [s for s in spans if s.name == "guardrail"]

        self.assertTrue(guardrail_spans, "Expected at least one guardrail span")
        for gs in guardrail_spans:
            self.assertIsNotNone(
                gs.parent,
                "Guardrail span should have a parent on failure path too",
            )


class TestResponseIdFallback(unittest.TestCase):
    """Issue #8: gen_ai.response.id should be set for embeddings and image gen
    using standard_logging_payload['id'] as fallback."""

    def test_response_id_from_response_obj(self):
        """When response_obj has an id, it should be used."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = {
            "model": "gpt-4",
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "litellm-call-id-123",
                "call_type": "completion",
                "metadata": {},
            },
        }
        response_obj = {
            "id": "chatcmpl-provider-id-456",
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {"content": "Hi", "role": "assistant"},
                }
            ],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "total_tokens": 7,
            },
        }

        otel.set_attributes(mock_span, kwargs, response_obj)

        # Should use provider response ID, not litellm call ID
        mock_span.set_attribute.assert_any_call(
            "gen_ai.response.id", "chatcmpl-provider-id-456"
        )

    def test_response_id_fallback_for_embeddings(self):
        """When response_obj has no id (embeddings), fallback to
        standard_logging_payload['id']."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = {
            "model": "text-embedding-ada-002",
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "litellm-embed-call-789",
                "call_type": "embedding",
                "metadata": {},
            },
        }
        # Embedding response has no "id" field
        response_obj = {
            "object": "list",
            "data": [{"embedding": [0.1, 0.2], "index": 0}],
            "model": "text-embedding-ada-002",
            "usage": {"prompt_tokens": 5, "total_tokens": 5},
        }

        otel.set_attributes(mock_span, kwargs, response_obj)

        # Should fallback to litellm call ID
        mock_span.set_attribute.assert_any_call(
            "gen_ai.response.id", "litellm-embed-call-789"
        )

    def test_response_id_fallback_for_image_gen(self):
        """When response_obj has no id (image gen), fallback to
        standard_logging_payload['id']."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = {
            "model": "dall-e-3",
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "litellm-img-call-101",
                "call_type": "image_generation",
                "metadata": {},
            },
        }
        # Image response has no "id" field
        response_obj = {
            "created": 1234567890,
            "data": [{"url": "https://example.com/img.png"}],
        }

        otel.set_attributes(mock_span, kwargs, response_obj)

        # Should fallback to litellm call ID
        mock_span.set_attribute.assert_any_call(
            "gen_ai.response.id", "litellm-img-call-101"
        )

    def test_litellm_call_id_emitted_as_span_attribute(self):
        """litellm.call_id must be set on the span from standard_logging_payload."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        call_id = "my-litellm-call-uuid-456"
        kwargs = {
            "model": "gpt-4o",
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "chatcmpl-provider-id",
                "litellm_call_id": call_id,
                "call_type": "completion",
                "metadata": {},
            },
        }
        response_obj = {"id": "chatcmpl-provider-id", "model": "gpt-4o"}

        otel.set_attributes(mock_span, kwargs, response_obj)

        mock_span.set_attribute.assert_any_call("litellm.call_id", call_id)


class TestOpenTelemetryResponsesAPI(unittest.TestCase):
    """
    Tests for Responses API (/v1/responses) OTel span attributes.

    The Responses API uses ``output`` (list of output items) instead of
    ``choices``, ``instructions`` instead of ``system_instructions``, and
    ``status`` instead of per-choice ``finish_reason``.

    See: https://github.com/BerriAI/litellm/issues/25840
    """

    def _base_kwargs(self, **overrides):
        """Return minimal kwargs for set_attributes with Responses API defaults."""
        kwargs = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "resp_abc123",
                "call_type": "responses",
                "metadata": {},
            },
        }
        kwargs.update(overrides)
        return kwargs

    def _responses_api_response_obj(self, text="The answer is 4.", status="completed"):
        """Return a dict mimicking ResponsesAPIResponse with a message output."""
        return {
            "id": "resp_abc123",
            "model": "gpt-4o",
            "status": status,
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": text,
                        }
                    ],
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            },
        }

    def _get_attr(self, mock_span, attr_name):
        """Extract the value set for a specific attribute name, or None."""
        calls = [
            call
            for call in mock_span.set_attribute.call_args_list
            if call[0][0] == attr_name
        ]
        if not calls:
            return None
        return calls[0][0][1]

    # ------------------------------------------------------------------
    # gen_ai.output.messages
    # ------------------------------------------------------------------

    def test_output_messages_populated_for_responses_api(self):
        """gen_ai.output.messages must be set when response has output items."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = self._base_kwargs()
        response_obj = self._responses_api_response_obj(text="The answer is 4.")

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        raw = self._get_attr(mock_span, "gen_ai.output.messages")
        self.assertIsNotNone(raw, "gen_ai.output.messages should be set")

        parsed = json.loads(raw)
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["role"], "assistant")
        self.assertIn("parts", parsed[0])
        self.assertEqual(parsed[0]["parts"][0]["type"], "text")
        self.assertEqual(parsed[0]["parts"][0]["content"], "The answer is 4.")

    def test_output_messages_with_multiple_content_items(self):
        """Multiple output_text items in a single message should all appear as parts."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        response_obj = {
            "id": "resp_multi",
            "model": "gpt-4o",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "First paragraph."},
                        {"type": "output_text", "text": "Second paragraph."},
                    ],
                }
            ],
        }

        otel.set_attributes(
            span=mock_span, kwargs=self._base_kwargs(), response_obj=response_obj
        )

        raw = self._get_attr(mock_span, "gen_ai.output.messages")
        parsed = json.loads(raw)
        self.assertEqual(len(parsed[0]["parts"]), 2)
        self.assertEqual(parsed[0]["parts"][0]["content"], "First paragraph.")
        self.assertEqual(parsed[0]["parts"][1]["content"], "Second paragraph.")

    def test_output_messages_with_function_call(self):
        """function_call output items should appear as tool_call parts."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        response_obj = {
            "id": "resp_fc",
            "model": "gpt-4o",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "call_id": "call_abc",
                    "arguments": '{"location": "SF"}',
                }
            ],
        }

        otel.set_attributes(
            span=mock_span, kwargs=self._base_kwargs(), response_obj=response_obj
        )

        raw = self._get_attr(mock_span, "gen_ai.output.messages")
        parsed = json.loads(raw)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["role"], "assistant")
        self.assertEqual(parsed[0]["parts"][0]["type"], "tool_call")
        self.assertEqual(parsed[0]["parts"][0]["name"], "get_weather")
        self.assertEqual(parsed[0]["parts"][0]["arguments"], '{"location": "SF"}')
        self.assertEqual(parsed[0]["parts"][0]["id"], "call_abc")

    def test_output_messages_mixed_message_and_function_call(self):
        """Mixed output with both message and function_call items."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        response_obj = {
            "id": "resp_mixed",
            "model": "gpt-4o",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Let me check the weather."},
                    ],
                },
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "call_id": "call_xyz",
                    "arguments": "{}",
                },
            ],
        }

        otel.set_attributes(
            span=mock_span, kwargs=self._base_kwargs(), response_obj=response_obj
        )

        raw = self._get_attr(mock_span, "gen_ai.output.messages")
        parsed = json.loads(raw)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["role"], "assistant")
        self.assertEqual(parsed[0]["parts"][0]["content"], "Let me check the weather.")
        self.assertEqual(parsed[1]["parts"][0]["type"], "tool_call")

    def test_output_messages_empty_text_skipped(self):
        """Output items with empty text should not produce parts."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        response_obj = {
            "id": "resp_empty",
            "model": "gpt-4o",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": ""}],
                }
            ],
        }

        otel.set_attributes(
            span=mock_span, kwargs=self._base_kwargs(), response_obj=response_obj
        )

        # No output messages should be set since the text is empty
        raw = self._get_attr(mock_span, "gen_ai.output.messages")
        self.assertIsNone(
            raw, "Empty output text should not produce gen_ai.output.messages"
        )

    def test_choices_still_work(self):
        """Existing choices-based responses must still work (no regression)."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
            },
        }

        response_obj = {
            "id": "chatcmpl-123",
            "model": "gpt-4",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Hi there!"},
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
        }

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        raw = self._get_attr(mock_span, "gen_ai.output.messages")
        parsed = json.loads(raw)
        self.assertEqual(parsed[0]["parts"][0]["content"], "Hi there!")
        self.assertEqual(parsed[0]["finish_reason"], "stop")

    # ------------------------------------------------------------------
    # gen_ai.response.finish_reasons
    # ------------------------------------------------------------------

    def test_finish_reasons_from_status(self):
        """gen_ai.response.finish_reasons should use ResponsesAPIResponse.status."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        otel.set_attributes(
            span=mock_span,
            kwargs=self._base_kwargs(),
            response_obj=self._responses_api_response_obj(status="completed"),
        )

        self.assertEqual(self._get_attr(mock_span, "gen_ai.response.finish_reasons"), ["completed"])

    def test_finish_reasons_incomplete_status(self):
        """Non-completed status values should still be captured."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        otel.set_attributes(
            span=mock_span,
            kwargs=self._base_kwargs(),
            response_obj=self._responses_api_response_obj(status="incomplete"),
        )

        self.assertEqual(self._get_attr(mock_span, "gen_ai.response.finish_reasons"), ["incomplete"])

    # ------------------------------------------------------------------
    # gen_ai.system_instructions
    # ------------------------------------------------------------------

    def test_system_instructions_from_instructions_kwarg(self):
        """Responses API passes system prompt as kwargs['instructions']."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = self._base_kwargs(instructions="You are a math tutor.")
        response_obj = self._responses_api_response_obj()

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        value = self._get_attr(mock_span, "gen_ai.system_instructions")
        self.assertEqual(value, "You are a math tutor.")

    def test_system_instructions_from_system_kwarg(self):
        """Anthropic Messages API passes system prompt as kwargs['system']."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = self._base_kwargs(system="You are a helpful assistant.")
        response_obj = self._responses_api_response_obj()

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        value = self._get_attr(mock_span, "gen_ai.system_instructions")
        self.assertEqual(value, "You are a helpful assistant.")

    def test_system_instructions_keep_the_text_of_a_content_block_system_kwarg(self):
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = self._base_kwargs(
            system=[
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.299.e4f; cc_entrypoint=cli;"},
                {"type": "text", "text": "You are a helpful assistant."},
            ]
        )

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=self._responses_api_response_obj())

        self.assertEqual(
            json.loads(self._get_attr(mock_span, "gen_ai.system_instructions")),
            [
                {
                    "role": "system",
                    "parts": [
                        {
                            "type": "text",
                            "content": "x-anthropic-billing-header: cc_version=2.1.299.e4f; cc_entrypoint=cli;",
                        },
                        {"type": "text", "content": "You are a helpful assistant."},
                    ],
                }
            ],
        )

    def test_system_instructions_from_system_instructions_kwarg(self):
        """Vertex AI Gemini path uses kwargs['system_instructions'] (existing behavior)."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = self._base_kwargs(
            system_instructions=[{"role": "system", "content": "Be concise."}]
        )
        response_obj = self._responses_api_response_obj()

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        raw = self._get_attr(mock_span, "gen_ai.system_instructions")
        self.assertIsNotNone(raw)
        parsed = json.loads(raw)
        self.assertEqual(parsed[0]["role"], "system")
        self.assertIn("parts", parsed[0])

    def test_system_instructions_precedence(self):
        """system_instructions takes precedence over instructions and system."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = self._base_kwargs(
            system_instructions="From Gemini",
            instructions="From Responses API",
            system="From Anthropic",
        )
        response_obj = self._responses_api_response_obj()

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        # system_instructions (string) should win — it's checked first
        value = self._get_attr(mock_span, "gen_ai.system_instructions")
        self.assertEqual(value, "From Gemini")

    def test_no_system_instructions_when_absent(self):
        """No gen_ai.system_instructions attr when none of the kwargs are set."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = self._base_kwargs()
        response_obj = self._responses_api_response_obj()

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        value = self._get_attr(mock_span, "gen_ai.system_instructions")
        self.assertIsNone(value)


class TestTransformResponsesAPIOutput(unittest.TestCase):
    """
    Unit tests for _transform_responses_api_output_to_otel.
    """

    def test_message_with_output_text(self):
        otel = OpenTelemetry()
        output = [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello!"}],
            }
        ]
        result = otel._transform_responses_api_output_to_otel(output)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["role"], "assistant")
        self.assertEqual(result[0]["parts"], [{"type": "text", "content": "Hello!"}])

    def test_function_call_item(self):
        otel = OpenTelemetry()
        output = [
            {
                "type": "function_call",
                "name": "search",
                "call_id": "call_1",
                "arguments": '{"q": "test"}',
            }
        ]
        result = otel._transform_responses_api_output_to_otel(output)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["role"], "assistant")
        self.assertEqual(result[0]["parts"][0]["type"], "tool_call")
        self.assertEqual(result[0]["parts"][0]["name"], "search")
        self.assertEqual(result[0]["parts"][0]["id"], "call_1")

    def test_function_call_without_call_id(self):
        otel = OpenTelemetry()
        output = [
            {
                "type": "function_call",
                "name": "search",
                "arguments": "{}",
            }
        ]
        result = otel._transform_responses_api_output_to_otel(output)
        self.assertNotIn("id", result[0]["parts"][0])

    def test_unknown_type_ignored(self):
        otel = OpenTelemetry()
        output = [{"type": "reasoning", "content": "thinking..."}]
        result = otel._transform_responses_api_output_to_otel(output)
        self.assertEqual(result, [])

    def test_non_dict_items_ignored(self):
        otel = OpenTelemetry()
        output = ["not a dict", 42, None]
        result = otel._transform_responses_api_output_to_otel(output)
        self.assertEqual(result, [])

    def test_empty_output(self):
        otel = OpenTelemetry()
        result = otel._transform_responses_api_output_to_otel([])
        self.assertEqual(result, [])

    def test_message_with_empty_text_skipped(self):
        otel = OpenTelemetry()
        output = [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": ""}],
            }
        ]
        result = otel._transform_responses_api_output_to_otel(output)
        self.assertEqual(result, [])

    def test_message_default_role(self):
        """Messages without explicit role should default to assistant."""
        otel = OpenTelemetry()
        output = [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "Hi"}],
            }
        ]
        result = otel._transform_responses_api_output_to_otel(output)
        self.assertEqual(result[0]["role"], "assistant")

    def test_pydantic_like_objects_accepted(self):
        """Items with .get() but not isinstance(dict) should be accepted."""

        class FakeOutputItem:
            """Mimics BaseLiteLLMOpenAIResponseObject duck-typing."""

            def __init__(self, data):
                self._data = data

            def get(self, key, default=None):
                return self._data.get(key, default)

        class FakeContent:
            def __init__(self, data):
                self._data = data

            def get(self, key, default=None):
                return self._data.get(key, default)

        otel = OpenTelemetry()
        output = [
            FakeOutputItem(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        FakeContent({"type": "output_text", "text": "Pydantic works!"}),
                    ],
                }
            )
        ]
        result = otel._transform_responses_api_output_to_otel(output)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["parts"][0]["content"], "Pydantic works!")


class TestSystemInstructionsPrecedence(unittest.TestCase):
    """Tests for the is-not-None precedence in system_instructions coalescing."""

    def _get_attr(self, mock_span, attr_name):
        calls = [
            call
            for call in mock_span.set_attribute.call_args_list
            if call[0][0] == attr_name
        ]
        if not calls:
            return None
        return calls[0][0][1]

    def _base_kwargs(self, **overrides):
        kwargs = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hi"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "responses",
                "metadata": {},
            },
        }
        kwargs.update(overrides)
        return kwargs

    def test_empty_list_system_instructions_does_not_fallthrough(self):
        """An empty list for system_instructions should NOT fall through to instructions."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        kwargs = self._base_kwargs(
            system_instructions=[],
            instructions="Should not be used",
        )
        response_obj = {"id": "r1", "model": "gpt-4o"}

        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)

        # system_instructions is [] (falsy but not None), so it wins.
        # Since it's an empty list, no attribute should be set (nothing to transform).
        value = self._get_attr(mock_span, "gen_ai.system_instructions")
        # The empty list is truthy for `is not None` but produces empty
        # transformed output — the attribute should NOT contain "Should not be used".
        if value is not None:
            self.assertNotIn("Should not be used", str(value))


class TestResponsesAPIToolCallSpanAttributes(unittest.TestCase):
    """Tests for per-tool-call span attributes on Responses API function_call items."""

    def _base_kwargs(self):
        return {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "What is the weather?"}],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": {
                "id": "resp_tc",
                "call_type": "responses",
                "metadata": {},
            },
        }

    def test_per_tool_call_attributes_emitted(self):
        """function_call output items should produce per-tool-call span attributes."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        response_obj = {
            "id": "resp_tc",
            "model": "gpt-4o",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "call_id": "call_abc",
                    "arguments": '{"location": "SF"}',
                }
            ],
        }

        otel.set_attributes(
            span=mock_span, kwargs=self._base_kwargs(), response_obj=response_obj
        )

        # Verify per-tool-call attributes were set (same format as choices branch)
        attr_names = [call[0][0] for call in mock_span.set_attribute.call_args_list]
        tool_call_attrs = [a for a in attr_names if "function_call" in a]
        self.assertTrue(
            len(tool_call_attrs) > 0, "Per-tool-call span attributes should be emitted"
        )

        # Verify the name attribute specifically
        mock_span.set_attribute.assert_any_call(
            "gen_ai.completion.0.function_call.name", "get_weather"
        )
        mock_span.set_attribute.assert_any_call(
            "gen_ai.completion.0.function_call.arguments", '{"location": "SF"}'
        )

    def test_multiple_tool_calls_indexed(self):
        """Multiple function_call items should be indexed correctly."""
        otel = OpenTelemetry()
        mock_span = MagicMock()

        response_obj = {
            "id": "resp_tc2",
            "model": "gpt-4o",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "call_id": "call_1",
                    "arguments": "{}",
                },
                {
                    "type": "function_call",
                    "name": "get_time",
                    "call_id": "call_2",
                    "arguments": "{}",
                },
            ],
        }

        otel.set_attributes(
            span=mock_span, kwargs=self._base_kwargs(), response_obj=response_obj
        )

        mock_span.set_attribute.assert_any_call(
            "gen_ai.completion.0.function_call.name", "get_weather"
        )
        mock_span.set_attribute.assert_any_call(
            "gen_ai.completion.1.function_call.name", "get_time"
        )


class TestOpenTelemetryProxyParentSpanChildEmission(unittest.TestCase):
    """When metadata includes litellm_parent_otel_span (the proxy
    span), the primary litellm_request span must still be created as a child
    so the trace hierarchy is complete."""

    def _build_kwargs(self, parent_span):
        return {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {
                "custom_llm_provider": "openai",
                "metadata": {"litellm_parent_otel_span": parent_span},
            },
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "hidden_params": {},
            },
        }

    def test_get_span_context_returns_none_parent_for_metadata_span(self):
        """_get_span_context Priority 1 must return (ctx, None) — never the
        parent span object — so callers always create litellm_request as a
        child of ctx."""
        tracer_provider = TracerProvider()
        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        parent_span = otel.tracer.start_span("some_external_parent")
        kwargs = self._build_kwargs(parent_span)

        ctx, returned_parent = otel._get_span_context(kwargs)

        self.assertIsNotNone(ctx, "ctx should carry the parent for child spans")
        self.assertIsNone(
            returned_parent,
            "parent_span return slot must be None so callers create litellm_request",
        )
        parent_span.end()

    def test_litellm_request_emitted_as_child_of_proxy_parent_span(self):
        """End-to-end: proxy span in metadata should yield exactly one
        litellm_request span parented to it, with no extra root span."""
        from litellm.integrations.opentelemetry import (
            LITELLM_PROXY_REQUEST_SPAN_NAME,
            LITELLM_REQUEST_SPAN_NAME,
        )

        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        proxy_span = otel.tracer.start_span(LITELLM_PROXY_REQUEST_SPAN_NAME)
        kwargs = self._build_kwargs(proxy_span)

        start = datetime.utcnow()
        end = start + timedelta(seconds=1)
        otel._handle_success(kwargs, response_obj=None, start_time=start, end_time=end)

        spans = span_exporter.get_finished_spans()
        litellm_spans = [s for s in spans if s.name == LITELLM_REQUEST_SPAN_NAME]
        proxy_spans = [s for s in spans if s.name == LITELLM_PROXY_REQUEST_SPAN_NAME]

        self.assertEqual(
            len(litellm_spans), 1, "Exactly one litellm_request span must be emitted"
        )
        self.assertEqual(
            len(proxy_spans), 1, "Proxy span should be closed exactly once"
        )

        litellm_span = litellm_spans[0]
        self.assertIsNotNone(
            litellm_span.parent, "litellm_request must have a parent (not root)"
        )
        self.assertEqual(
            litellm_span.parent.span_id,
            proxy_spans[0].context.span_id,
            "litellm_request must be a child of the proxy span",
        )

    def test_end_proxy_span_from_kwargs_closes_recording_proxy_span(self):
        from litellm.integrations.opentelemetry import LITELLM_PROXY_REQUEST_SPAN_NAME

        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        proxy_span = otel.tracer.start_span(LITELLM_PROXY_REQUEST_SPAN_NAME)
        self.assertTrue(proxy_span.is_recording())

        kwargs = {
            "litellm_params": {
                "metadata": {"litellm_parent_otel_span": proxy_span},
            }
        }
        otel._end_proxy_span_from_kwargs(kwargs, end_time=datetime.utcnow())

        self.assertFalse(
            proxy_span.is_recording(), "Proxy span should be closed by helper"
        )

    def test_end_proxy_span_from_kwargs_does_not_close_external_span(self):
        """Spans not named LITELLM_PROXY_REQUEST_SPAN_NAME must not be closed —
        they may belong to external owners (Langfuse SDK, user code, etc.)."""
        tracer_provider = TracerProvider()
        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        external = otel.tracer.start_span("external_caller_span")
        kwargs = {
            "litellm_params": {
                "metadata": {"litellm_parent_otel_span": external},
            }
        }
        otel._end_proxy_span_from_kwargs(kwargs, end_time=datetime.utcnow())

        self.assertTrue(
            external.is_recording(),
            "External (non-proxy) parent span must not be closed by LiteLLM",
        )
        external.end()


class TestOpenTelemetryProxyLoggerFirstRegisteredWins(unittest.TestCase):
    """open_telemetry_logger ownership must not be silently
    overwritten by later handlers. First-registered wins."""

    def _install_fake_proxy_server(self):
        """Install a stub ``litellm.proxy.proxy_server`` so the test does
        not depend on optional proxy dependencies (websockets, etc.).
        Returns (fake_module, cleanup_fn)."""
        import importlib
        import types

        proxy_pkg_name = "litellm.proxy"
        proxy_server_name = "litellm.proxy.proxy_server"

        previous_pkg = sys.modules.get(proxy_pkg_name)
        previous_mod = sys.modules.get(proxy_server_name)

        # Ensure litellm.proxy package object exists
        if previous_pkg is None:
            try:
                pkg = importlib.import_module(proxy_pkg_name)
            except Exception:
                pkg = types.ModuleType(proxy_pkg_name)
                sys.modules[proxy_pkg_name] = pkg
        else:
            pkg = previous_pkg

        fake = types.ModuleType(proxy_server_name)
        fake.open_telemetry_logger = None
        sys.modules[proxy_server_name] = fake
        setattr(pkg, "proxy_server", fake)

        def cleanup():
            if previous_mod is not None:
                sys.modules[proxy_server_name] = previous_mod
                setattr(pkg, "proxy_server", previous_mod)
            else:
                sys.modules.pop(proxy_server_name, None)
                if hasattr(pkg, "proxy_server"):
                    try:
                        delattr(pkg, "proxy_server")
                    except AttributeError:
                        pass
            if previous_pkg is None and proxy_pkg_name in sys.modules:
                if sys.modules[proxy_pkg_name] is pkg:
                    # Leave it in place — removing it would break later imports
                    pass

        return fake, cleanup

    def test_first_registered_handler_keeps_ownership(self):
        fake_proxy_server, cleanup = self._install_fake_proxy_server()
        try:
            first = OpenTelemetry()
            self.assertIs(
                fake_proxy_server.open_telemetry_logger,
                first,
                "First registered handler must own the proxy logger slot",
            )

            second = OpenTelemetry()
            self.assertIs(
                fake_proxy_server.open_telemetry_logger,
                first,
                "Second handler must NOT overwrite the first-registered logger",
            )
            self.assertIsNot(
                fake_proxy_server.open_telemetry_logger,
                second,
                "Proxy logger must remain pointed at the first handler",
            )
        finally:
            cleanup()

    def test_assignment_happens_when_slot_is_unset(self):
        fake_proxy_server, cleanup = self._install_fake_proxy_server()
        try:
            handler = OpenTelemetry()
            self.assertIs(fake_proxy_server.open_telemetry_logger, handler)
        finally:
            cleanup()

    def test_existing_non_none_logger_is_preserved(self):
        """If ``proxy_server.open_telemetry_logger`` is already set to any
        non-None value, a new handler must not overwrite it — even if the
        existing value is not an OpenTelemetry instance."""
        fake_proxy_server, cleanup = self._install_fake_proxy_server()
        try:
            sentinel = object()
            fake_proxy_server.open_telemetry_logger = sentinel
            OpenTelemetry()
            self.assertIs(
                fake_proxy_server.open_telemetry_logger,
                sentinel,
                "Existing non-None logger must not be overwritten",
            )
        finally:
            cleanup()


class TestOpenTelemetrySpanDedupe(unittest.TestCase):
    """``_emit_once`` is a per-request, per-handler idempotency guard that
    prevents duplicate span emission across two distinct dual-fire patterns:

    1. Handler-level: streaming triggers both sync and async success/failure
       callbacks for one request — the second call would otherwise produce a
       duplicate ``litellm_request`` span.
    2. Payload-driven entry-level: ``_create_guardrail_span`` is invoked
       from three lifecycle points (post-call hook, success, failure) and
       re-reads a mutating list — the same logical guardrail invocation
       would otherwise be emitted up to three times.
    """

    def _build_kwargs(self, *, exception: bool = False):
        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": {},
            "litellm_params": {
                "custom_llm_provider": "openai",
                "metadata": {},
            },
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "hidden_params": {},
            },
        }
        if exception:
            kwargs["exception"] = Exception("test error")
        return kwargs

    def test_emit_once_first_call_returns_true_then_false(self):
        otel = OpenTelemetry()
        kwargs = self._build_kwargs()
        self.assertTrue(otel._emit_once(kwargs, "success"))
        self.assertFalse(
            otel._emit_once(kwargs, "success"),
            "Repeat call for same handler+scope+kwargs must be deduped",
        )

    def test_emit_once_distinct_scopes_dont_collide(self):
        """Different scopes on the same handler+kwargs must each emit once."""
        otel = OpenTelemetry()
        kwargs = self._build_kwargs()
        self.assertTrue(otel._emit_once(kwargs, "success"))
        self.assertTrue(
            otel._emit_once(kwargs, "failure"),
            "Failure scope must be independent of success scope",
        )
        self.assertTrue(
            otel._emit_once(kwargs, "guardrail", "block-code", 1.0, "pre_call"),
            "Guardrail entry scope must be independent of success/failure scopes",
        )
        self.assertFalse(otel._emit_once(kwargs, "success"))
        self.assertFalse(otel._emit_once(kwargs, "failure"))
        self.assertFalse(
            otel._emit_once(kwargs, "guardrail", "block-code", 1.0, "pre_call")
        )

    def test_emit_once_separate_handlers_each_emit(self):
        """Two distinct handler instances must each emit exactly once for the
        same scope."""
        otel_a = OpenTelemetry()
        otel_b = OpenTelemetry()
        kwargs = self._build_kwargs()
        self.assertTrue(otel_a._emit_once(kwargs, "success"))
        self.assertTrue(
            otel_b._emit_once(kwargs, "success"),
            "Different handler instance must not share the first handler's marker",
        )
        self.assertFalse(otel_a._emit_once(kwargs, "success"))
        self.assertFalse(otel_b._emit_once(kwargs, "success"))

    def test_emit_once_handles_missing_metadata(self):
        otel = OpenTelemetry()
        kwargs = {"litellm_params": {}}
        self.assertTrue(otel._emit_once(kwargs, "success"))
        self.assertFalse(otel._emit_once(kwargs, "success"))

    def test_emit_once_handles_missing_litellm_params(self):
        otel = OpenTelemetry()
        kwargs = {}
        self.assertTrue(otel._emit_once(kwargs, "success"))
        self.assertFalse(otel._emit_once(kwargs, "success"))

    def test_emit_once_accepts_list_valued_scope_part(self):
        """Regression for LIT-3428 / LIT-3764: a list-valued ``guardrail_mode``
        (the shape Presidio expands to with ``output_parse_pii: true``) must
        not raise ``TypeError: unhashable type: 'list'`` when building the
        dedupe key. Pre-fix, this call crashed inside ``dict.get``."""
        otel = OpenTelemetry()
        kwargs = self._build_kwargs()
        self.assertTrue(
            otel._emit_once(kwargs, "guardrail", "pii", 1.0, ["pre_call", "post_call"])
        )
        self.assertFalse(
            otel._emit_once(kwargs, "guardrail", "pii", 1.0, ["pre_call", "post_call"]),
            "Same list scope must dedupe to False on the second call",
        )

    def test_emit_once_distinct_list_scopes_dont_collide(self):
        """Two different list-valued scopes on the same handler/kwargs must
        each emit exactly once. Catches a regression where every list collapses
        to the same key (e.g. ``str(list)`` collisions on near-identical input)."""
        otel = OpenTelemetry()
        kwargs = self._build_kwargs()
        self.assertTrue(otel._emit_once(kwargs, "guardrail", "pii", 1.0, ["pre_call"]))
        self.assertTrue(
            otel._emit_once(kwargs, "guardrail", "pii", 1.0, ["pre_call", "post_call"]),
            "Distinct list scopes must produce distinct dedupe keys",
        )
        self.assertFalse(otel._emit_once(kwargs, "guardrail", "pii", 1.0, ["pre_call"]))
        self.assertFalse(
            otel._emit_once(kwargs, "guardrail", "pii", 1.0, ["pre_call", "post_call"])
        )

    def test_emit_once_accepts_dict_and_set_scope_parts(self):
        """``guardrail_mode`` can also arrive as a ``GuardrailMode`` TypedDict
        (i.e. a plain dict at runtime). Sets are not produced today but flow
        through the same normalization. Both must hash without raising."""
        otel = OpenTelemetry()
        kwargs = self._build_kwargs()
        self.assertTrue(
            otel._emit_once(kwargs, "guardrail", "pii", 1.0, {"tags": ["pre", "post"]})
        )
        self.assertFalse(
            otel._emit_once(kwargs, "guardrail", "pii", 1.0, {"tags": ["pre", "post"]})
        )
        self.assertTrue(otel._emit_once(kwargs, "guardrail", "pii", 1.0, {"a", "b"}))

    def test_emit_once_handles_self_referential_scope_without_recursion_error(self):
        """``_freeze_for_dedupe`` caps recursion at ``_FREEZE_MAX_DEPTH`` and
        falls back to ``repr`` past the cap, so a self-referential container
        in scope must not crash ``_emit_once``. ``guardrail_mode`` cannot
        construct such input today, but the cap is the bound that justifies
        recursion on the logging hot path."""
        otel = OpenTelemetry()
        kwargs = self._build_kwargs()
        cyclic: list = []
        cyclic.append(cyclic)
        self.assertTrue(otel._emit_once(kwargs, "guardrail", "pii", 1.0, cyclic))
        self.assertFalse(otel._emit_once(kwargs, "guardrail", "pii", 1.0, cyclic))

    def test_create_guardrail_span_does_not_raise_on_list_mode(self):
        """End-to-end regression for LIT-3428: ``_create_guardrail_span``
        must produce exactly one span (not raise ``TypeError``) when the
        guardrail entry's ``guardrail_mode`` is a list."""
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "litellm_params": {"custom_llm_provider": "openai", "metadata": {}},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "hidden_params": {},
                "guardrail_information": [
                    {
                        "guardrail_name": "presidio-pii",
                        "guardrail_mode": ["pre_call", "post_call"],
                        "guardrail_response": "ok",
                        "start_time": 1.0,
                        "end_time": 2.0,
                    }
                ],
            },
        }

        otel._create_guardrail_span(kwargs=kwargs, context=None)
        otel._create_guardrail_span(kwargs=kwargs, context=None)

        guardrail_spans = [
            s for s in span_exporter.get_finished_spans() if s.name == "guardrail"
        ]
        self.assertEqual(
            len(guardrail_spans),
            1,
            "List-valued guardrail_mode must emit exactly one guardrail span "
            "across repeated lifecycle entrypoints",
        )

    def test_handle_success_emits_single_litellm_request_span_on_double_call(self):
        """Sync + async callback paths firing for the same kwargs must
        result in exactly one litellm_request span."""
        from litellm.integrations.opentelemetry import LITELLM_REQUEST_SPAN_NAME

        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        kwargs = self._build_kwargs()
        start = datetime.utcnow()
        end = start + timedelta(seconds=1)

        otel._handle_success(kwargs, response_obj=None, start_time=start, end_time=end)
        otel._handle_success(kwargs, response_obj=None, start_time=start, end_time=end)

        spans = span_exporter.get_finished_spans()
        litellm_spans = [s for s in spans if s.name == LITELLM_REQUEST_SPAN_NAME]
        self.assertEqual(
            len(litellm_spans),
            1,
            f"Exactly one litellm_request span expected, got {len(litellm_spans)}",
        )

    def test_handle_success_dedupe_skip_still_closes_proxy_span(self):
        """When the success path is short-circuited as a duplicate, the
        proxy span must still be closed so traces don't leak."""
        from litellm.integrations.opentelemetry import LITELLM_PROXY_REQUEST_SPAN_NAME

        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        proxy_span = otel.tracer.start_span(LITELLM_PROXY_REQUEST_SPAN_NAME)
        kwargs = self._build_kwargs()
        kwargs["litellm_params"]["metadata"]["litellm_parent_otel_span"] = proxy_span

        otel._emit_once(kwargs, "success")  # pre-mark to force dedupe-skip branch
        self.assertTrue(proxy_span.is_recording())

        start = datetime.utcnow()
        end = start + timedelta(seconds=1)
        otel._handle_success(kwargs, response_obj=None, start_time=start, end_time=end)

        self.assertFalse(
            proxy_span.is_recording(),
            "Dedupe-skip path must still close the proxy span via _end_proxy_span_from_kwargs",
        )

    def test_handle_failure_emits_single_error_span_on_double_call(self):
        """Sync + async failure callback paths firing for the same kwargs
        must result in exactly one ERROR litellm_request span."""
        from opentelemetry.trace import StatusCode

        from litellm.integrations.opentelemetry import LITELLM_REQUEST_SPAN_NAME

        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        kwargs = self._build_kwargs(exception=True)
        start = datetime.utcnow()
        end = start + timedelta(seconds=1)

        otel._handle_failure(kwargs, response_obj=None, start_time=start, end_time=end)
        otel._handle_failure(kwargs, response_obj=None, start_time=start, end_time=end)

        spans = span_exporter.get_finished_spans()
        litellm_spans = [s for s in spans if s.name == LITELLM_REQUEST_SPAN_NAME]
        self.assertEqual(
            len(litellm_spans),
            1,
            f"Exactly one litellm_request ERROR span expected, got {len(litellm_spans)}",
        )
        self.assertEqual(litellm_spans[0].status.status_code, StatusCode.ERROR)

    def test_handle_failure_emits_each_attempt_with_its_destination(self) -> None:
        from opentelemetry.trace import StatusCode

        from litellm.integrations.opentelemetry import LITELLM_REQUEST_SPAN_NAME

        exporter: Final = InMemorySpanExporter()
        provider: Final = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        otel: Final = OpenTelemetry(tracer_provider=provider)
        kwargs: Final = self._build_kwargs(exception=True)
        start: Final = datetime(2026, 1, 1)
        for index in range(3):
            marker: Final = start + timedelta(seconds=index)
            kwargs["current_attempt_api_call_start_time"] = marker
            kwargs["standard_logging_object"]["api_base"] = f"https://region-{index}.example:{8443 + index}/v1"
            otel._handle_failure(kwargs, None, marker, marker + timedelta(milliseconds=500))
            otel._handle_failure(kwargs, None, marker, marker + timedelta(milliseconds=500))
        spans: Final = tuple(s for s in exporter.get_finished_spans() if s.name == LITELLM_REQUEST_SPAN_NAME)
        assert len(spans) == 3
        assert [s.attributes["server.address"] for s in spans] == [f"region-{i}.example" for i in range(3)]
        assert [s.attributes["server.port"] for s in spans] == [8443, 8444, 8445]
        assert all(s.status.status_code is StatusCode.ERROR for s in spans)

    def test_create_guardrail_span_dedupes_across_lifecycle_entrypoints(self):
        """``_create_guardrail_span`` is called from post-call-success hook,
        ``_handle_success``, and ``_handle_failure``. A single guardrail
        invocation (identified by ``(name, start_time, mode)``) must produce
        exactly one span per handler even when the underlying entry is
        mutated between calls (e.g. proxy enriches ``guardrail_response``)."""
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        kwargs = self._build_kwargs()
        guardrail_entry = {
            "guardrail_name": "block-code",
            "guardrail_mode": "pre_call",
            "guardrail_response": "allow",
            "start_time": 1.0,
            "end_time": 2.0,
        }
        kwargs["standard_logging_object"]["guardrail_information"] = [guardrail_entry]

        otel._create_guardrail_span(kwargs=kwargs, context=None)
        # Mutate the entry between calls — proxy enriches the response.
        guardrail_entry["guardrail_response"] = [
            {"type": "code_block", "action_taken": "block"}
        ]
        guardrail_entry["end_time"] = 3.0
        otel._create_guardrail_span(kwargs=kwargs, context=None)
        otel._create_guardrail_span(kwargs=kwargs, context=None)

        guardrail_spans = [
            s for s in span_exporter.get_finished_spans() if s.name == "guardrail"
        ]
        self.assertEqual(
            len(guardrail_spans),
            1,
            f"Exactly one guardrail span expected per logical invocation, got {len(guardrail_spans)}",
        )

    def test_create_guardrail_span_emits_distinct_entries(self):
        """Two real guardrail invocations (different ``start_time``) must
        each emit a span — entry-level dedupe must not collapse them."""
        span_exporter = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

        otel = OpenTelemetry(tracer_provider=tracer_provider)
        otel.tracer = tracer_provider.get_tracer(__name__)

        kwargs = self._build_kwargs()
        kwargs["standard_logging_object"]["guardrail_information"] = [
            {
                "guardrail_name": "block-code",
                "guardrail_mode": "pre_call",
                "guardrail_response": "allow",
                "start_time": 1.0,
                "end_time": 2.0,
            },
            {
                "guardrail_name": "block-code",
                "guardrail_mode": "post_call",
                "guardrail_response": "allow",
                "start_time": 5.0,
                "end_time": 6.0,
            },
        ]

        otel._create_guardrail_span(kwargs=kwargs, context=None)
        otel._create_guardrail_span(kwargs=kwargs, context=None)

        guardrail_spans = [
            s for s in span_exporter.get_finished_spans() if s.name == "guardrail"
        ]
        self.assertEqual(
            len(guardrail_spans),
            2,
            f"Two distinct guardrail invocations expected, got {len(guardrail_spans)}",
        )


class TestOpenTelemetryHttpStatusCodeAttribute(unittest.TestCase):
    """PR 1: the failure recorder also exposes the HTTP status under the
    OTel-standard ``http.response.status_code`` (as an int), while keeping the
    legacy ``error.code`` for back-compat and leaving span status untouched.
    """

    def _record(self, error_information):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer(__name__)

        otel = OpenTelemetry()
        span = tracer.start_span("Received Proxy Server Request")
        kwargs = {
            "exception": ValueError("boom"),
            "standard_logging_object": {"error_information": error_information},
        }
        otel._record_exception_on_span(span=span, kwargs=kwargs)
        span.end()

        finished = exporter.get_finished_spans()
        assert len(finished) == 1
        return finished[0]

    def test_401_sets_int_status_code_and_error_type(self):
        span = self._record({"error_code": "401", "error_class": "AuthenticationError"})
        assert span.attributes["http.response.status_code"] == 401
        assert isinstance(span.attributes["http.response.status_code"], int)
        assert span.attributes["error.type"] == "AuthenticationError"

    def test_429_terminal(self):
        span = self._record({"error_code": "429"})
        assert span.attributes["http.response.status_code"] == 429

    def test_500_sets_status_code_and_records_exception_event(self):
        span = self._record({"error_code": "500"})
        assert span.attributes["http.response.status_code"] == 500
        assert any(e.name == "exception" for e in span.events)

    def test_legacy_error_code_still_present_no_regression(self):
        span = self._record({"error_code": "401"})
        assert span.attributes["error.code"] == "401"

    def test_non_numeric_error_code_omits_status_code(self):
        span = self._record({"error_code": "ContextWindowExceeded"})
        assert "http.response.status_code" not in span.attributes
        # legacy attribute still set so existing dashboards don't regress
        assert span.attributes["error.code"] == "ContextWindowExceeded"

    def test_empty_error_code_omits_status_code(self):
        span = self._record({"error_code": ""})
        assert "http.response.status_code" not in span.attributes

    def test_recorder_does_not_touch_span_status(self):
        span = self._record({"error_code": "401"})
        assert span.status.status_code == trace.StatusCode.UNSET


class TestOpenTelemetryFailureHookStampsServerSpan(unittest.TestCase):
    """Error attributes must land on the SERVER span dashboards query.
    ``_handle_failure`` records on the litellm_request child span, so
    ``async_post_call_failure_hook`` — which holds the SERVER span via
    ``user_api_key_dict.parent_otel_span`` — is where it gets stamped.
    """

    def _run_hook(self, exception):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer(__name__)

        otel = OpenTelemetry()
        otel.tracer = tracer
        server_span = tracer.start_span("Received Proxy Server Request")

        user_api_key_dict = MagicMock()
        user_api_key_dict.parent_otel_span = server_span

        asyncio.run(
            otel.async_post_call_failure_hook(
                request_data={},
                original_exception=exception,
                user_api_key_dict=user_api_key_dict,
                traceback_str="trace",
            )
        )

        finished = {s.name: s for s in exporter.get_finished_spans()}
        assert "Received Proxy Server Request" in finished
        return finished["Received Proxy Server Request"]

    def test_server_span_gets_int_status_code_and_error_type(self):
        class _Boom(Exception):
            status_code = 500

        span = self._run_hook(_Boom("upstream blew up"))
        assert span.attributes["http.response.status_code"] == 500
        assert isinstance(span.attributes["http.response.status_code"], int)
        assert span.attributes["error.type"] == "_Boom"
        assert span.attributes["error.code"] == "500"  # legacy, string
        assert span.status.status_code == trace.StatusCode.ERROR

    def test_non_numeric_code_omits_status_code_no_crash(self):
        class _Boom(Exception):
            code = "ContextWindowExceeded"

        span = self._run_hook(_Boom("bad"))
        assert "http.response.status_code" not in span.attributes
        assert span.attributes["error.code"] == "ContextWindowExceeded"

    def _exception_echoing_prompt(self):
        from litellm.proxy._types import ProxyException

        return ProxyException(
            message="Filtered",
            type="invalid_request_error",
            param=None,
            code=400,
            provider_specific_fields={
                "innererror": {"code": "ContentFiltered"},
                "input": [{"content": "secret prompt"}],
            },
        )

    def _stored_provider_fields(self, span):
        from litellm.integrations._types.open_inference import ErrorAttributes

        return json.loads(span.attributes[ErrorAttributes.ERROR_PROVIDER_SPECIFIC_FIELDS])

    def test_server_span_redacts_prompts_in_provider_fields_while_spans_capture_content(self):
        stored = self._stored_provider_fields(self._run_hook(self._exception_echoing_prompt()))
        assert stored == {"innererror": {"code": "ContentFiltered"}, "input": "redacted-by-litellm"}

    def test_client_exception_stamp_redacts_prompts_in_provider_fields(self):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        server_span = provider.get_tracer(__name__).start_span("Received Proxy Server Request")

        OpenTelemetry().record_error_attributes_on_span(server_span, self._exception_echoing_prompt(), 400)
        server_span.end()

        (span,) = exporter.get_finished_spans()
        assert self._stored_provider_fields(span) == {
            "innererror": {"code": "ContentFiltered"},
            "input": "redacted-by-litellm",
        }

    def test_no_parent_span_is_noop(self):
        otel = OpenTelemetry()
        otel.tracer = MagicMock()
        user_api_key_dict = MagicMock()
        user_api_key_dict.parent_otel_span = None
        # Must not raise when there is no SERVER span (e.g. pre-auth 401).
        asyncio.run(
            otel.async_post_call_failure_hook(
                request_data={},
                original_exception=ValueError("x"),
                user_api_key_dict=user_api_key_dict,
                traceback_str=None,
            )
        )


_PROXY_KEY_ERROR: Final = "Authentication Error, invalid proxy key"


def _proxy_key_exception() -> ProxyException:
    return ProxyException(message=_PROXY_KEY_ERROR, type="auth_error", param="None", code=401)


def _fail_proxy_request(provider: TracerProvider) -> None:
    otel: Final = OpenTelemetry(tracer_provider=provider)
    asyncio.run(
        otel.async_post_call_failure_hook(
            request_data={},
            original_exception=_proxy_key_exception(),
            user_api_key_dict=UserAPIKeyAuth(parent_otel_span=otel.tracer.start_span("Received Proxy Server Request")),
        )
    )


def _fail_management_request(provider: TracerProvider) -> None:
    otel: Final = OpenTelemetry(tracer_provider=provider)
    now: Final = _FIXED_START
    asyncio.run(
        otel.async_management_endpoint_failure_hook(
            logging_payload=ManagementEndpointLoggingPayload(
                route="/key/generate", request_data={}, exception=_proxy_key_exception(), start_time=now, end_time=now
            ),
            parent_otel_span=otel.tracer.start_span("Received Proxy Server Request"),
        )
    )


def _fail_service_call(provider: TracerProvider) -> None:
    otel: Final = OpenTelemetry(tracer_provider=provider)
    now: Final = _FIXED_START
    asyncio.run(
        otel.async_service_failure_hook(
            payload=ServiceLoggerPayload(
                is_error=True,
                error="redis connection refused",
                service=ServiceTypes.REDIS,
                duration=0.1,
                call_type="async_get_cache",
                event_metadata=None,
            ),
            error="redis connection refused",
            parent_otel_span=otel.tracer.start_span("Received Proxy Server Request"),
            start_time=now,
            end_time=now,
        )
    )


_FAILED_SPANS: Final = pytest.mark.parametrize(
    ("fail", "expected_description"),
    [
        (_fail_proxy_request, _PROXY_KEY_ERROR),
        (_fail_management_request, _PROXY_KEY_ERROR),
        (_fail_service_call, "redis connection refused"),
    ],
    ids=["proxy_request", "management_request", "service_call"],
)


def _error_status_descriptions(fail: Callable[[TracerProvider], None], provider: TracerProvider) -> set[str | None]:
    exporter: Final = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    fail(provider)
    error_spans: Final = [s for s in exporter.get_finished_spans() if s.status.status_code == trace.StatusCode.ERROR]
    assert error_spans
    return {s.status.description for s in error_spans}


@_FAILED_SPANS
def test_every_error_span_carries_the_error_message_in_its_status(
    fail: Callable[[TracerProvider], None], expected_description: str
) -> None:
    assert _error_status_descriptions(fail, TracerProvider()) == {expected_description}


@_FAILED_SPANS
def test_error_status_is_cut_to_the_span_attribute_length_limit(
    fail: Callable[[TracerProvider], None], expected_description: str
) -> None:
    limit: Final = 12
    provider: Final = TracerProvider(span_limits=SpanLimits(max_attribute_length=limit))

    assert _error_status_descriptions(fail, provider) == {expected_description[:limit]}


_ECHOED_PROMPT: Final = "summarize my medical history"
_PROMPT_ECHO_ERROR: Final = f"Invalid request body {{'messages': [{{'role': 'user', 'content': '{_ECHOED_PROMPT}'}}]}}"
_PROMPT_ECHO_TRACEBACK: Final = f'Traceback (most recent call last):\nBadRequestError: {{"input": "{_ECHOED_PROMPT}"}}\n'


def _prompt_echo_exception() -> litellm.BadRequestError:
    return litellm.BadRequestError(message=_PROMPT_ECHO_ERROR, model="gpt-4o", llm_provider="openai")


def _spans_by_name(record: Callable[[OpenTelemetry], None]) -> Mapping[str, ReadableSpan]:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    record(OpenTelemetry(tracer_provider=provider))
    return {span.name: span for span in exporter.get_finished_spans()}


def _exception_event(span: ReadableSpan) -> Mapping[str, object]:
    (event,) = [event for event in span.events if event.name == "exception"]
    return event.attributes or {}


def _exception_with_the_prompt_only_in_its_cause() -> litellm.BadRequestError:
    try:
        raise litellm.BadRequestError(message="Invalid request", model="gpt-4o", llm_provider="openai") from ValueError(
            _PROMPT_ECHO_ERROR
        )
    except litellm.BadRequestError as wrapped:
        return wrapped


def _fail_request(
    otel: OpenTelemetry, exception: BaseException, error_message: str, turn_off_message_logging: bool
) -> None:
    otel._handle_failure(
        {
            "model": "gpt-4o",
            "messages": [],
            "optional_params": {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_callback_dynamic_params": {"turn_off_message_logging": turn_off_message_logging},
            "standard_logging_object": {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "error_information": {"error_class": "BadRequestError", "error_message": error_message},
            },
            "exception": exception,
        },
        None,
        _FIXED_START,
        _FIXED_START + timedelta(seconds=1),
    )


@pytest.mark.parametrize(
    ("exception", "payload_error_message", "turn_off_message_logging", "keeps_prompt"),
    [
        (_prompt_echo_exception(), _PROMPT_ECHO_ERROR, False, True),
        (_prompt_echo_exception(), f"Invalid request body {{'messages': \"{REDACTED_BY_LITELLM}\"}}", True, False),
        (_exception_with_the_prompt_only_in_its_cause(), "Invalid request", True, False),
    ],
    ids=["message_logging_on", "message_logging_off", "message_logging_off_prompt_only_in_the_cause"],
)
def test_request_span_exception_event_follows_the_payload_redaction(
    exception: BaseException, payload_error_message: str, turn_off_message_logging: bool, keeps_prompt: bool
) -> None:
    spans: Final = _spans_by_name(
        lambda otel: _fail_request(otel, exception, payload_error_message, turn_off_message_logging)
    )
    event: Final = _exception_event(spans[LITELLM_REQUEST_SPAN_NAME])
    stack_trace: Final = str(event["exception.stacktrace"])

    assert event["exception.type"] == "litellm.exceptions.BadRequestError"
    assert [_ECHOED_PROMPT in text for text in (str(event["exception.message"]), stack_trace)] == [
        keeps_prompt and exception.__cause__ is None,
        keeps_prompt,
    ]
    assert (REDACTED_BY_LITELLM in stack_trace) is not keeps_prompt


def _fail_proxy_request_echoing_prompt(otel: OpenTelemetry) -> None:
    asyncio.run(
        otel.async_post_call_failure_hook(
            request_data={},
            original_exception=_prompt_echo_exception(),
            user_api_key_dict=UserAPIKeyAuth(parent_otel_span=otel.tracer.start_span("Received Proxy Server Request")),
            traceback_str=_PROMPT_ECHO_TRACEBACK,
        )
    )


def _fail_management_request_echoing_prompt(otel: OpenTelemetry) -> None:
    asyncio.run(
        otel.async_management_endpoint_failure_hook(
            logging_payload=ManagementEndpointLoggingPayload(
                route="/key/generate",
                request_data={},
                exception=_prompt_echo_exception(),
                start_time=_FIXED_START,
                end_time=_FIXED_START,
            ),
            parent_otel_span=otel.tracer.start_span("Received Proxy Server Request"),
        )
    )


@pytest.mark.parametrize(
    ("fail", "failure_span_name"),
    [
        (_fail_proxy_request_echoing_prompt, "Failed Proxy Server Request"),
        (_fail_management_request_echoing_prompt, "/key/generate"),
    ],
    ids=["proxy_request", "management_request"],
)
def test_proxy_server_spans_redact_prompts_echoed_in_the_exception_while_capturing_content(
    fail: Callable[[OpenTelemetry], None], failure_span_name: str
) -> None:
    spans: Final = _spans_by_name(fail)
    server: Final = spans["Received Proxy Server Request"]
    failure: Final = spans[failure_span_name]
    event: Final = _exception_event(server)
    texts: Final = (
        str(event["exception.message"]),
        str(event["exception.stacktrace"]),
        str(server.attributes["error.message"]),
        str(server.status.description),
        str(failure.attributes["exception"]),
        str(failure.status.description),
    )

    assert [_ECHOED_PROMPT in text for text in texts] == [False] * len(texts)
    assert [REDACTED_BY_LITELLM in text for text in texts] == [True] * len(texts)
    assert event["exception.type"] == "litellm.exceptions.BadRequestError"
    assert server.attributes["error.type"] == "BadRequestError"
    assert server.attributes["error.code"] == "400"


def test_proxy_request_span_redacts_prompts_echoed_in_the_traceback() -> None:
    server: Final = _spans_by_name(_fail_proxy_request_echoing_prompt)["Received Proxy Server Request"]
    stack_trace: Final = str(server.attributes["error.stack_trace"])

    assert _ECHOED_PROMPT not in stack_trace
    assert f'BadRequestError: {{"input": "{REDACTED_BY_LITELLM}"}}' in stack_trace


def test_client_error_stamp_redacts_prompts_echoed_in_the_exception() -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    server_span: Final = provider.get_tracer(__name__).start_span("Received Proxy Server Request")

    description: Final = OpenTelemetry().record_error_attributes_on_span(server_span, _prompt_echo_exception(), 400)
    server_span.end()

    (span,) = exporter.get_finished_spans()
    texts: Final = (str(description), str(span.attributes["error.message"]))
    assert [_ECHOED_PROMPT in text for text in texts] == [False, False]
    assert [REDACTED_BY_LITELLM in text for text in texts] == [True, True]


class TestOpenTelemetrySetProxyRequestRouteAttributes(unittest.TestCase):
    """http.route (template) + url.path (literal) must land on the SERVER
    span. The logging handlers write the litellm_request child span, so
    this is set from the auth path on the freshly-created SERVER span.
    """

    def _set(self, **kwargs):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer(__name__)

        otel = OpenTelemetry()
        span = tracer.start_span("Received Proxy Server Request")
        otel.set_proxy_request_route_attributes(span, **kwargs)
        span.end()
        return exporter.get_finished_spans()[0]

    def test_sets_named_template_and_literal(self):
        span = self._set(
            url_path="/v1/threads/abc123/runs",
            http_route="/v1/threads/{thread_id}/runs",
        )
        # Exact OTel-standard names — NOT metadata.* (naming regression guard).
        assert span.attributes["url.path"] == "/v1/threads/abc123/runs"
        assert span.attributes["http.route"] == "/v1/threads/{thread_id}/runs"
        assert span.attributes["http.route"] != span.attributes["url.path"]
        assert "metadata.http_route" not in span.attributes

    def test_flat_route_template_equals_literal(self):
        span = self._set(
            url_path="/v1/chat/completions",
            http_route="/v1/chat/completions",
        )
        assert span.attributes["http.route"] == "/v1/chat/completions"
        assert span.attributes["url.path"] == "/v1/chat/completions"

    def test_missing_http_route_omits_only_that_attribute(self):
        span = self._set(url_path="/v1/chat/completions", http_route=None)
        assert span.attributes["url.path"] == "/v1/chat/completions"
        assert "http.route" not in span.attributes

    def test_missing_both_sets_nothing(self):
        span = self._set(url_path=None, http_route=None)
        assert "url.path" not in span.attributes
        assert "http.route" not in span.attributes

    def test_none_span_is_noop(self):
        otel = OpenTelemetry()
        # Mirrors the Langfuse-override path (create span returns None).
        otel.set_proxy_request_route_attributes(None, url_path="/x", http_route="/x")


class TestOpenTelemetrySetResponseStatusCodeAttribute(unittest.TestCase):
    """http.response.status_code must land on the SERVER span on the
    success path too (failure path sets it in _record_exception_on_span).
    Without this the attribute is failure-only, so error-ratio /
    status-breakdown dashboards have no 2xx bucket.
    """

    def _set(self, status_code):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer(__name__)

        otel = OpenTelemetry()
        span = tracer.start_span("Received Proxy Server Request")
        otel.set_response_status_code_attribute(span, status_code)
        span.end()
        return exporter.get_finished_spans()[0]

    def test_success_sets_int_200(self):
        span = self._set(200)
        # Exact OTel-standard name, stored as int (regression guard).
        assert span.attributes["http.response.status_code"] == 200
        assert isinstance(span.attributes["http.response.status_code"], int)

    def test_none_status_code_omits_attribute(self):
        span = self._set(None)
        assert "http.response.status_code" not in span.attributes

    def test_none_span_is_noop(self):
        otel = OpenTelemetry()
        # Mirrors the Langfuse-override path (create span returns None).
        otel.set_response_status_code_attribute(None, 200)


class TestOpenTelemetryPreprocessingDuration(unittest.TestCase):
    """litellm.preprocessing.duration_ms (proxy-receive -> first provider
    handoff) on the SERVER span. Read from container metadata so the
    success (model_call_details) and failure (request_data) paths work
    uniformly. Excludes retries via the set-once first_api_call_start_time.
    """

    def _span(self):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer(__name__)
        return tracer.start_span("Received Proxy Server Request"), exporter

    def _attr(self, span, exporter):
        span.end()
        return exporter.get_finished_spans()[0].attributes

    def test_success_shape_model_call_details(self):
        # success path: first_api_call_start_time top-level,
        # received-at under litellm_params.metadata
        received = datetime(2026, 1, 1, 0, 0, 0)
        handoff = datetime(2026, 1, 1, 0, 0, 0, 250000)  # +250ms
        otel = OpenTelemetry()
        span, exp = self._span()
        otel.set_preprocessing_duration_attribute(
            span,
            {
                "first_api_call_start_time": handoff,
                "litellm_params": {"metadata": {"litellm_received_at": received}},
            },
        )
        attrs = self._attr(span, exp)
        self.assertAlmostEqual(
            attrs["litellm.preprocessing.duration_ms"], 250.0, places=1
        )

    def test_failure_shape_request_data(self):
        # failure path: request_data with first_api_call_start_time lifted
        # to the TOP LEVEL by the proxy (off the logging object, before it
        # is popped) and received-at riding the metadata variable. The
        # user metadata sub-dict is never used for the handoff anchor.
        received = datetime(2026, 1, 1, 0, 0, 0)
        handoff = datetime(2026, 1, 1, 0, 0, 0, 30000)  # +30ms
        otel = OpenTelemetry()
        span, exp = self._span()
        otel.set_preprocessing_duration_attribute(
            span,
            {
                "first_api_call_start_time": handoff,
                "metadata": {"litellm_received_at": received},
            },
        )
        attrs = self._attr(span, exp)
        self.assertAlmostEqual(
            attrs["litellm.preprocessing.duration_ms"], 30.0, places=1
        )

    def test_missing_received_at_omits(self):
        otel = OpenTelemetry()
        span, exp = self._span()
        otel.set_preprocessing_duration_attribute(
            span, {"first_api_call_start_time": datetime(2026, 1, 1)}
        )
        assert "litellm.preprocessing.duration_ms" not in self._attr(span, exp)

    def test_missing_handoff_omits(self):
        otel = OpenTelemetry()
        span, exp = self._span()
        otel.set_preprocessing_duration_attribute(
            span, {"metadata": {"litellm_received_at": datetime(2026, 1, 1)}}
        )
        assert "litellm.preprocessing.duration_ms" not in self._attr(span, exp)

    def test_negative_duration_omitted(self):
        # clock skew: handoff before receive -> omit, not a negative value
        otel = OpenTelemetry()
        span, exp = self._span()
        otel.set_preprocessing_duration_attribute(
            span,
            {
                "first_api_call_start_time": datetime(2026, 1, 1, 0, 0, 0),
                "metadata": {"litellm_received_at": datetime(2026, 1, 1, 0, 0, 5)},
            },
        )
        assert "litellm.preprocessing.duration_ms" not in self._attr(span, exp)


    def test_non_dict_container_is_noop(self):
        otel = OpenTelemetry()
        span, exp = self._span()
        otel.set_preprocessing_duration_attribute(span, None)
        assert "litellm.preprocessing.duration_ms" not in self._attr(span, exp)


class TestGetSpanContextLitellmMetadataFallback(unittest.TestCase):
    """
    Tests for _get_span_context() falling back to litellm_metadata.

    On /v1/messages (Anthropic Messages API) and other LITELLM_METADATA_ROUTES,
    litellm_parent_otel_span is stored in litellm_params["litellm_metadata"]
    instead of litellm_params["metadata"].  _get_span_context() must check
    both locations.

    Fixes: https://github.com/BerriAI/litellm/issues/27934
    """

    def test_span_context_from_metadata(self):
        """Parent span is found when stored in litellm_params['metadata'] (OpenAI path)."""
        otel = OpenTelemetry()
        mock_span = MagicMock()
        mock_span.get_span_context.return_value = MagicMock(is_valid=True)

        kwargs = {
            "litellm_params": {
                "metadata": {"litellm_parent_otel_span": mock_span},
            }
        }

        ctx, detected_span = otel._get_span_context(kwargs)
        self.assertIsNotNone(ctx)
        # Should NOT fall through to "no parent context" path
        self.assertIsNone(detected_span)

    def test_span_context_from_litellm_metadata_fallback(self):
        """Parent span is found when stored in litellm_params['litellm_metadata'] (Anthropic path)."""
        otel = OpenTelemetry()
        mock_span = MagicMock()
        mock_span.get_span_context.return_value = MagicMock(is_valid=True)

        kwargs = {
            "litellm_params": {
                "metadata": {
                    "user_id": "test-user"
                },  # Anthropic native metadata, no span
                "litellm_metadata": {"litellm_parent_otel_span": mock_span},
            }
        }

        ctx, detected_span = otel._get_span_context(kwargs)
        self.assertIsNotNone(ctx)
        self.assertIsNone(detected_span)

    def test_span_context_metadata_takes_priority(self):
        """When both metadata and litellm_metadata have the span, metadata wins."""
        otel = OpenTelemetry()
        span_from_metadata = MagicMock(name="span_from_metadata")
        span_from_metadata.get_span_context.return_value = MagicMock(is_valid=True)
        span_from_litellm_metadata = MagicMock(name="span_from_litellm_metadata")
        span_from_litellm_metadata.get_span_context.return_value = MagicMock(
            is_valid=True
        )

        kwargs = {
            "litellm_params": {
                "metadata": {"litellm_parent_otel_span": span_from_metadata},
                "litellm_metadata": {
                    "litellm_parent_otel_span": span_from_litellm_metadata
                },
            }
        }

        ctx, detected_span = otel._get_span_context(kwargs)
        self.assertIsNotNone(ctx)
        self.assertIsNone(detected_span)
        # metadata span is found first, so get_span_context on the
        # litellm_metadata span should never be called — proving
        # metadata takes priority over litellm_metadata.
        span_from_litellm_metadata.get_span_context.assert_not_called()

    def test_span_context_no_parent_when_neither_has_span(self):
        """When neither metadata nor litellm_metadata has a span, returns (None, None)."""
        otel = OpenTelemetry()

        kwargs = {
            "litellm_params": {
                "metadata": {"user_id": "test-user"},
                "litellm_metadata": {"some_key": "some_value"},
            }
        }

        ctx, detected_span = otel._get_span_context(kwargs)
        # No parent span in either metadata dict and no active span in test
        # context, so both should be None.
        self.assertIsNone(ctx)
        self.assertIsNone(detected_span)


class TestInboundTraceContextKeepsCallerTracestate(unittest.TestCase):
    """The request span built from inbound W3C headers must carry the caller's
    tracestate so outbound propagation (passthrough) re-emits it instead of
    dropping it alongside the stripped stale header."""

    CALLER_TRACEPARENT = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"
    CALLER_TRACESTATE = "vendor=abc,other=xyz"

    def _otel(self):
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))
        otel = OpenTelemetry()
        otel.tracer = provider.get_tracer(__name__)
        return otel

    def test_request_span_propagates_caller_tracestate_downstream(self):
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        from litellm.integrations.otel.plumbing.context import inject_trace_context

        inbound = {"traceparent": self.CALLER_TRACEPARENT, "tracestate": self.CALLER_TRACESTATE}
        span = self._otel().create_litellm_proxy_request_started_span(
            start_time=datetime.now(timezone.utc), headers=inbound
        )
        outbound = inject_trace_context(inbound, parent_span=span)
        span.end()

        propagated = trace.get_current_span(TraceContextTextMapPropagator().extract(outbound)).get_span_context()
        self.assertEqual(outbound["tracestate"], self.CALLER_TRACESTATE)
        self.assertEqual(propagated.trace_id, span.get_span_context().trace_id)
        self.assertEqual(propagated.span_id, span.get_span_context().span_id)
        self.assertNotEqual(outbound["traceparent"], self.CALLER_TRACEPARENT)

    def test_request_span_without_caller_tracestate_emits_none(self):
        from litellm.integrations.otel.plumbing.context import inject_trace_context

        inbound = {"traceparent": self.CALLER_TRACEPARENT}
        span = self._otel().create_litellm_proxy_request_started_span(
            start_time=datetime.now(timezone.utc), headers=inbound
        )
        outbound = inject_trace_context(inbound, parent_span=span)
        span.end()

        self.assertNotIn("tracestate", outbound)
        self.assertNotEqual(outbound["traceparent"], self.CALLER_TRACEPARENT)

    def test_span_context_from_header_keeps_caller_tracestate(self):
        kwargs = {
            "litellm_params": {
                "proxy_server_request": {
                    "headers": {"traceparent": self.CALLER_TRACEPARENT, "tracestate": self.CALLER_TRACESTATE}
                }
            }
        }
        ctx, detected_span = self._otel()._get_span_context(kwargs)
        self.assertIsNone(detected_span)
        self.assertEqual(trace.get_current_span(ctx).get_span_context().trace_state.to_header(), self.CALLER_TRACESTATE)


class TestEndProxySpanLitellmMetadataFallback(unittest.TestCase):
    """
    Tests for _end_proxy_span_from_kwargs() falling back to litellm_metadata.

    Fixes: https://github.com/BerriAI/litellm/issues/27934
    """

    def test_end_proxy_span_from_metadata(self):
        """Proxy span is found and ended from litellm_params['metadata']."""
        otel = OpenTelemetry()
        mock_span = MagicMock()
        mock_span.name = "Received Proxy Server Request"
        mock_span.is_recording.return_value = True

        kwargs = {
            "litellm_params": {
                "metadata": {"litellm_parent_otel_span": mock_span},
            }
        }

        otel._end_proxy_span_from_kwargs(kwargs, end_time=datetime.now())
        mock_span.end.assert_called_once()

    def test_end_proxy_span_from_litellm_metadata(self):
        """Proxy span is found and ended from litellm_params['litellm_metadata'] (fallback)."""
        otel = OpenTelemetry()
        mock_span = MagicMock()
        mock_span.name = "Received Proxy Server Request"
        mock_span.is_recording.return_value = True

        kwargs = {
            "litellm_params": {
                "metadata": {"user_id": "test-user"},  # No span here
                "litellm_metadata": {"litellm_parent_otel_span": mock_span},
            }
        }

        otel._end_proxy_span_from_kwargs(kwargs, end_time=datetime.now())
        mock_span.end.assert_called_once()


class TestOpenTelemetryInferenceIdentityAttributes(unittest.TestCase):
    """team_metadata, http.route, and both model names (the user-facing
    model_group alias and the dispatched provider model) must land on the
    inference span via set_attributes."""

    def _span(self):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer(__name__)
        return tracer.start_span("litellm_request"), exporter

    def _attr(self, span, exporter):
        span.end()
        return exporter.get_finished_spans()[0].attributes

    def _kwargs(self):
        return {
            "model": "gpt-4o",
            "optional_params": {},
            "litellm_params": {
                "custom_llm_provider": "azure",
                "metadata": {
                    "user_api_key_team_metadata": {
                        "tier": "gold",
                        "cost_center": "42",
                    }
                },
            },
            "standard_logging_object": {
                "metadata": {
                    "user_api_key_request_route": "/v1/chat/completions",
                    "user_api_key_team_id": "team-1",
                },
                "call_type": "completion",
                "model_group": "gpt-4o",
                "model": "azure/my-deployment",
                "hidden_params": {"litellm_model_name": "azure/my-deployment"},
                "id": "req-1",
                "litellm_call_id": "call-1",
            },
        }

    def _otel_with_team_metadata_keys(self, keys):
        return OpenTelemetry(
            config=OpenTelemetryConfig(baggage_team_metadata_keys=keys)
        )

    def test_all_identity_attributes_stamped(self):
        otel = self._otel_with_team_metadata_keys(["tier", "cost_center"])
        span, exp = self._span()
        otel.set_attributes(span, self._kwargs(), {"model": "azure/gpt-4o"})
        attrs = self._attr(span, exp)

        assert attrs["http.route"] == "/v1/chat/completions"
        assert json.loads(attrs["litellm.team.metadata"]) == {
            "tier": "gold",
            "cost_center": "42",
        }
        assert attrs["litellm.model_group"] == "gpt-4o"
        assert attrs["litellm.provider.model"] == "azure/my-deployment"

    def test_team_metadata_defaults_to_none_stamped(self):
        """With no allowlist configured (the default), a team's metadata must
        never be stamped, even when present on the request."""
        otel = OpenTelemetry()
        span, exp = self._span()
        otel.set_attributes(span, self._kwargs(), {"model": "azure/gpt-4o"})
        assert "litellm.team.metadata" not in self._attr(span, exp)

    def test_only_allowlisted_team_metadata_keys_stamped(self):
        """Sub-keys outside the allowlist are excluded from the stamped value."""
        otel = self._otel_with_team_metadata_keys(["tier"])
        span, exp = self._span()
        otel.set_attributes(span, self._kwargs(), {"model": "azure/gpt-4o"})
        assert json.loads(self._attr(span, exp)["litellm.team.metadata"]) == {
            "tier": "gold"
        }

    def test_team_metadata_allowlist_from_config_yaml_kwarg(self):
        """callback_settings.otel.baggage_team_metadata_keys arrives as a kwarg
        and must drive the allowlist."""
        otel = OpenTelemetry(baggage_team_metadata_keys=["cost_center"])
        span, exp = self._span()
        otel.set_attributes(span, self._kwargs(), {"model": "azure/gpt-4o"})
        assert json.loads(self._attr(span, exp)["litellm.team.metadata"]) == {
            "cost_center": "42"
        }

    def test_provider_model_falls_back_to_payload_model(self):
        """Without hidden_params.litellm_model_name the dispatched model is
        the payload model (the SDK path, where no router renaming happened)."""
        otel = OpenTelemetry()
        kwargs = self._kwargs()
        kwargs["standard_logging_object"]["hidden_params"] = {}
        span, exp = self._span()
        otel.set_attributes(span, kwargs, {"model": "azure/gpt-4o"})
        assert self._attr(span, exp)["litellm.provider.model"] == "azure/my-deployment"

    def test_empty_team_metadata_is_dropped(self):
        """An empty team_metadata dict must not stamp a useless '{}'."""
        otel = OpenTelemetry()
        kwargs = self._kwargs()
        kwargs["litellm_params"]["metadata"]["user_api_key_team_metadata"] = {}
        span, exp = self._span()
        otel.set_attributes(span, kwargs, {"model": "azure/gpt-4o"})
        assert "litellm.team.metadata" not in self._attr(span, exp)

    def test_missing_route_is_dropped(self):
        """An SDK request has no route; http.route must be absent, not empty."""
        otel = OpenTelemetry()
        kwargs = self._kwargs()
        del kwargs["standard_logging_object"]["metadata"]["user_api_key_request_route"]
        span, exp = self._span()
        otel.set_attributes(span, kwargs, {"model": "azure/gpt-4o"})
        assert "http.route" not in self._attr(span, exp)

    def test_nested_metadata_key_promoted_under_caller_path(self):
        """``baggage_metadata_keys: [requester_metadata.trace_id]`` stamps the
        caller's nested metadata value as ``litellm.metadata.trace_id`` and a deeper
        path keeps its dotted name; unlisted siblings stay inside the
        ``metadata.requester_metadata`` blob."""
        otel = OpenTelemetry(
            config=OpenTelemetryConfig(
                baggage_metadata_keys=["requester_metadata.trace_id", "requester_metadata.nested.deep"]
            )
        )
        kwargs = self._kwargs()
        kwargs["standard_logging_object"]["metadata"]["requester_metadata"] = {
            "trace_id": "abc",
            "nested": {"deep": "x", "skipped": "y"},
        }
        span, exp = self._span()
        otel.set_attributes(span, kwargs, {"model": "azure/gpt-4o"})
        attrs = self._attr(span, exp)
        assert attrs["litellm.metadata.trace_id"] == "abc"
        assert attrs["litellm.metadata.nested.deep"] == "x"
        assert "litellm.metadata.deep" not in attrs
        assert "litellm.metadata.nested.skipped" not in attrs
        assert not any(k.startswith("litellm.metadata.requester_metadata") for k in attrs)

    def test_metadata_keys_default_to_none_promoted(self):
        otel = OpenTelemetry()
        kwargs = self._kwargs()
        kwargs["standard_logging_object"]["metadata"]["requester_metadata"] = {"trace_id": "abc"}
        span, exp = self._span()
        otel.set_attributes(span, kwargs, {"model": "azure/gpt-4o"})
        assert not any(k.startswith("litellm.metadata.") for k in self._attr(span, exp))

    def test_team_metadata_json_helper(self):
        keys = ["a", "b"]
        assert OpenTelemetry._team_metadata_json(None, keys) is None
        assert OpenTelemetry._team_metadata_json("not-a-dict", keys) is None
        assert OpenTelemetry._team_metadata_json({}, keys) is None
        # empty allowlist -> nothing stamped, even with data present
        assert OpenTelemetry._team_metadata_json({"a": 1}, []) is None
        # no allowlisted key present -> dropped, not a useless "{}"
        assert OpenTelemetry._team_metadata_json({"c": 1}, keys) is None
        # only allowlisted sub-keys survive
        assert json.loads(
            OpenTelemetry._team_metadata_json({"a": 1, "c": 2}, keys)
        ) == {"a": 1}


class TestOpenTelemetryTeamMetadataKeysConfig(unittest.TestCase):
    def test_normalize_from_csv_string(self):
        # comma-separated env var: strip whitespace and drop empties
        assert _normalize_team_metadata_keys("tier, cost_center , ,") == [
            "tier",
            "cost_center",
        ]

    def test_normalize_from_list(self):
        assert _normalize_team_metadata_keys(["tier", " cost_center ", ""]) == [
            "tier",
            "cost_center",
        ]

    def test_normalize_none(self):
        assert _normalize_team_metadata_keys(None) == []

    def test_config_reads_csv_env_var(self):
        with patch.dict(
            "os.environ",
            {"LITELLM_OTEL_BAGGAGE_TEAM_METADATA_KEYS": "tier, cost_center"},
        ):
            assert OpenTelemetryConfig().baggage_team_metadata_keys == [
                "tier",
                "cost_center",
            ]

    def test_explicit_keys_win_over_env_var(self):
        with patch.dict(
            "os.environ",
            {"LITELLM_OTEL_BAGGAGE_TEAM_METADATA_KEYS": "from_env"},
        ):
            cfg = OpenTelemetryConfig(baggage_team_metadata_keys=["from_arg"])
            assert cfg.baggage_team_metadata_keys == ["from_arg"]

    def test_metadata_keys_from_kwargs_and_env(self):
        with patch.dict("os.environ", {"LITELLM_OTEL_BAGGAGE_METADATA_KEYS": "requester_metadata.trace_id, a.b"}):
            assert OpenTelemetryConfig().baggage_metadata_keys == ["requester_metadata.trace_id", "a.b"]
        assert OpenTelemetry(baggage_metadata_keys="x.y").config.baggage_metadata_keys == ["x.y"]


class TestOpenTelemetryMetricAttributeFiltering(unittest.TestCase):
    """LIT-3600: include/exclude control over which attributes are stamped on
    emitted metrics, to cap metric cardinality. These drive the real
    _handle_success -> _record_metrics path through an in-memory reader and
    read attributes straight off the recorded data points, so they fail if the
    filtering feature is reverted and pass only when it works end to end."""

    HERE = os.path.dirname(__file__)
    POLL_INTERVAL = 0.05
    POLL_TIMEOUT = 2.0
    DURATION_METRIC = "gen_ai.client.operation.duration"
    TOKEN_METRIC = "gen_ai.client.token.usage"

    # High-cardinality attributes the captured fixture emits by default. Each is
    # a member of VALID_METRIC_ATTRIBUTE_NAMES and is present on the recorded
    # metric when no filter is configured (verified by the backward-compat test).
    HIGH_CARDINALITY_KEYS = (
        "hidden_params",
        "metadata.user_api_key_hash",
        "metadata.requester_ip_address",
        "metadata.requester_metadata",
        "metadata.applied_guardrails",
    )
    RETAINED_LOW_CARDINALITY_KEY = "gen_ai.request.model"

    def _load_fixtures(self):
        with open(
            os.path.join(self.HERE, "open_telemetry", "data", "captured_kwargs.json")
        ) as f:
            kwargs = json.load(f)
        with open(
            os.path.join(self.HERE, "open_telemetry", "data", "captured_response.json")
        ) as f:
            response_obj = json.load(f)
        return kwargs, response_obj

    def _record(
        self,
        attributes,
        requester_metadata: dict[str, object] | None = None,
        response_cost: float | None = None,
        call_type: str | None = None,
        price_is_known: bool | None = None,
    ):
        """Run a real success hook with metrics enabled and return the reader."""
        metric_reader = InMemoryMetricReader()
        meter_provider = MeterProvider(metric_readers=[metric_reader])
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))
        otel = OpenTelemetry(
            config=OpenTelemetryConfig(
                exporter="console", enable_metrics=True, attributes=attributes
            ),
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
        )
        otel.tracer = tracer_provider.get_tracer(__name__)

        kwargs, response_obj = self._load_fixtures()
        if requester_metadata is not None:
            kwargs["standard_logging_object"]["metadata"]["requester_metadata"] = requester_metadata
        if response_cost is not None:
            kwargs["response_cost"] = response_cost
        if call_type is not None:
            kwargs["call_type"] = call_type
        if price_is_known is not None:
            kwargs["response_price_is_known"] = price_is_known
        start = datetime.utcnow()
        end = start + timedelta(seconds=1)
        otel._handle_success(kwargs, response_obj, start, end)
        return metric_reader

    @staticmethod
    def _cost_points(reader: InMemoryMetricReader) -> list[DataPointT]:
        return [
            dp
            for rm in reader.get_metrics_data().resource_metrics
            for sm in rm.scope_metrics
            for m in sm.metrics
            if m.name == "gen_ai.usage.cost"
            for dp in m.data.data_points
        ]

    def test_zero_cost_is_recorded_on_the_cost_histogram(self):
        cost_points = self._cost_points(self._record(None, response_cost=0.0))

        self.assertEqual(len(cost_points), 1)
        self.assertEqual(cost_points[0].count, 1)
        self.assertEqual(cost_points[0].sum, 0)

    def test_zero_cost_of_a_read_charged_elsewhere_is_not_recorded(self):
        reader = self._record(None, response_cost=0.0, call_type="aget_responses")

        self.assertEqual(self._cost_points(reader), [])

    def test_zero_cost_of_a_call_whose_price_is_unknown_is_not_recorded(self):
        reader = self._record(None, response_cost=0.0, price_is_known=False)

        self.assertEqual(self._cost_points(reader), [])

    def _attributes(self, reader, metric_name):
        """Attribute dicts, one per recorded data point of `metric_name`."""
        deadline = time.time() + self.POLL_TIMEOUT
        while time.time() < deadline:
            data = reader.get_metrics_data()
            if data and hasattr(data, "resource_metrics"):
                for rm in data.resource_metrics:
                    for sm in rm.scope_metrics:
                        for m in sm.metrics:
                            if m.name == metric_name:
                                return [dict(dp.attributes) for dp in m.data.data_points]
            time.sleep(self.POLL_INTERVAL)
        return None

    def _keysets(self, reader, metric_name):
        """Attribute-key sets, one per recorded data point of `metric_name`."""
        attributes: Final = self._attributes(reader, metric_name)
        return None if attributes is None else [set(attrs) for attrs in attributes]

    def test_exclude_list_strips_high_cardinality_keys_across_metrics(self):
        """The bug: high-cardinality metadata/hidden_params explode metric
        cardinality. With exclude_list set, none of them reach any data point,
        while the retained low-cardinality model attribute survives. Asserted
        on both the duration and token-usage histograms."""
        reader = self._record(
            OTELMetricAttributeFilter(exclude_list=list(self.HIGH_CARDINALITY_KEYS))
        )
        excluded = set(self.HIGH_CARDINALITY_KEYS)

        for metric_name in (self.DURATION_METRIC, self.TOKEN_METRIC):
            keysets = self._keysets(reader, metric_name)
            self.assertTrue(keysets, f"{metric_name} was not recorded")
            for keys in keysets:
                self.assertTrue(
                    excluded.isdisjoint(keys),
                    f"{metric_name} leaked excluded keys: {excluded & keys}",
                )
                self.assertIn(self.RETAINED_LOW_CARDINALITY_KEY, keys)

    def test_include_list_allows_only_listed_attributes(self):
        """An allowlist caps emitted attributes to exactly the listed set.
        gen_ai.token.type is a structural discriminator added to the token
        histogram after filtering, so it is the only key permitted beyond the
        allowlist, and only on that metric."""
        include = ["gen_ai.request.model", "gen_ai.system"]
        reader = self._record(OTELMetricAttributeFilter(include_list=include))
        allowed = set(include)

        duration_keysets = self._keysets(reader, self.DURATION_METRIC)
        self.assertTrue(duration_keysets, "duration metric was not recorded")
        for keys in duration_keysets:
            self.assertEqual(keys, allowed)

        token_keysets = self._keysets(reader, self.TOKEN_METRIC)
        self.assertTrue(token_keysets, "token-usage metric was not recorded")
        for keys in token_keysets:
            self.assertEqual(keys - {"gen_ai.token.type"}, allowed)

    def test_include_list_deep_metadata_path_emits_only_that_value(self):
        """A metadata.<field>.<path> entry stamps the scalar at that path as its own
        attribute, so a bounded value inside requester_metadata can be kept on
        metrics without the per-request blob around it. Containers and missing
        paths are skipped rather than serialized."""
        include: Final = [
            "gen_ai.request.model",
            "metadata.requester_metadata.component",
            "metadata.requester_metadata.context.platform",
            "metadata.requester_metadata.context",
            "metadata.requester_metadata.missing",
        ]
        reader: Final = self._record(
            OTELMetricAttributeFilter(include_list=include),
            requester_metadata={
                "component": "gateway",
                "context": {"platform": "aws", "traceparent": "00-abc-def-01"},
                "traceparent": "00-abc-def-01",
            },
        )

        duration_attributes: Final = self._attributes(reader, self.DURATION_METRIC)
        self.assertTrue(duration_attributes, "duration metric was not recorded")
        for attrs in duration_attributes:
            self.assertEqual(
                {k: v for k, v in attrs.items() if k != self.RETAINED_LOW_CARDINALITY_KEY},
                {
                    "metadata.requester_metadata.component": "gateway",
                    "metadata.requester_metadata.context.platform": "aws",
                },
            )
            self.assertIn(self.RETAINED_LOW_CARDINALITY_KEY, attrs)

    def test_deep_metadata_path_rejected_in_exclude_list(self):
        with self.assertRaises(ValueError):
            OpenTelemetry(
                config=OpenTelemetryConfig(
                    exporter="console",
                    attributes=OTELMetricAttributeFilter(
                        exclude_list=["metadata.requester_metadata.traceparent"]
                    ),
                )
            )

    def test_deep_path_under_unknown_metadata_field_raises_value_error(self):
        with self.assertRaises(ValueError):
            OpenTelemetry(
                config=OpenTelemetryConfig(
                    exporter="console",
                    attributes=OTELMetricAttributeFilter(
                        include_list=["metadata.does_not_exist.component"]
                    ),
                )
            )

    def test_no_filter_preserves_high_cardinality_keys(self):
        """Backward compatibility: with no attributes config, every
        high-cardinality key the fixture carries is still stamped on the
        metric, so existing customers who rely on them are unaffected."""
        reader = self._record(None)
        expected = set(self.HIGH_CARDINALITY_KEYS)

        for metric_name in (self.DURATION_METRIC, self.TOKEN_METRIC):
            keysets = self._keysets(reader, metric_name)
            self.assertTrue(keysets, f"{metric_name} was not recorded")
            for keys in keysets:
                self.assertTrue(
                    expected.issubset(keys),
                    f"{metric_name} dropped {expected - keys} by default",
                )
                self.assertIn(self.RETAINED_LOW_CARDINALITY_KEY, keys)

    def test_proxy_callback_settings_attributes_applied_without_kwarg(self):
        """Regression for the proxy path: the OpenTelemetry logger is constructed
        before the proxy populates litellm.callback_settings['otel']['attributes'],
        and without the attributes kwarg, so the filter must be resolved at record
        time rather than at __init__. Otherwise metrics ship at full cardinality
        (the bug the live proxy surfaced; constructing with the kwarg, or with
        callback_settings already set, hid it)."""
        previous = litellm.callback_settings
        litellm.callback_settings = {}  # not yet populated when the logger is built
        try:
            metric_reader = InMemoryMetricReader()
            meter_provider = MeterProvider(metric_readers=[metric_reader])
            tracer_provider = TracerProvider()
            tracer_provider.add_span_processor(
                SimpleSpanProcessor(InMemorySpanExporter())
            )
            otel = OpenTelemetry(
                config=OpenTelemetryConfig(exporter="console", enable_metrics=True),
                tracer_provider=tracer_provider,
                meter_provider=meter_provider,
            )
            otel.tracer = tracer_provider.get_tracer(__name__)
            # The proxy sets this only after the logger already exists.
            litellm.callback_settings = {
                "otel": {
                    "attributes": {"exclude_list": list(self.HIGH_CARDINALITY_KEYS)}
                }
            }
            kwargs, response_obj = self._load_fixtures()
            start = datetime.utcnow()
            otel._handle_success(
                kwargs, response_obj, start, start + timedelta(seconds=1)
            )
        finally:
            litellm.callback_settings = previous

        excluded = set(self.HIGH_CARDINALITY_KEYS)
        for metric_name in (self.DURATION_METRIC, self.TOKEN_METRIC):
            keysets = self._keysets(metric_reader, metric_name)
            self.assertTrue(keysets, f"{metric_name} was not recorded")
            for keys in keysets:
                self.assertTrue(
                    excluded.isdisjoint(keys),
                    f"{metric_name} leaked {excluded & keys} via callback_settings",
                )
                self.assertIn(self.RETAINED_LOW_CARDINALITY_KEY, keys)

    def test_callback_settings_validation_failure_is_not_sticky(self):
        """On the lazy callback_settings path a validation failure must not cache
        the bad config. Once the operator corrects
        callback_settings['otel']['attributes'], the next record resolves the
        fixed filter instead of re-raising the stale error until a restart."""
        previous = litellm.callback_settings
        litellm.callback_settings = {
            "otel": {
                "attributes": {
                    "include_list": ["gen_ai.system"],
                    "exclude_list": ["hidden_params"],
                }
            }
        }
        try:
            otel = OpenTelemetry(config=OpenTelemetryConfig(exporter="console"))
            attrs = {"gen_ai.system": "openai", "hidden_params": "{}"}

            with self.assertRaises(ValueError):
                otel._filter_metric_attributes(attrs)

            litellm.callback_settings = {
                "otel": {"attributes": {"exclude_list": ["hidden_params"]}}
            }
            filtered = otel._filter_metric_attributes(attrs)
        finally:
            litellm.callback_settings = previous

        self.assertEqual(filtered, {"gen_ai.system": "openai"})

    def test_include_and_exclude_together_raise_value_error(self):
        with self.assertRaises(ValueError):
            OpenTelemetry(
                config=OpenTelemetryConfig(
                    exporter="console",
                    attributes=OTELMetricAttributeFilter(
                        include_list=["gen_ai.system"],
                        exclude_list=["hidden_params"],
                    ),
                )
            )

    def test_unknown_include_name_raises_value_error(self):
        with self.assertRaises(ValueError):
            OpenTelemetry(
                config=OpenTelemetryConfig(
                    exporter="console",
                    attributes=OTELMetricAttributeFilter(
                        include_list=["not.a.real.attribute"]
                    ),
                )
            )

    def test_unknown_exclude_name_raises_value_error(self):
        with self.assertRaises(ValueError):
            OpenTelemetry(
                config=OpenTelemetryConfig(
                    exporter="console",
                    attributes=OTELMetricAttributeFilter(
                        exclude_list=["metadata.does_not_exist"]
                    ),
                )
            )

    def test_non_string_attribute_name_reports_unknown_name(self):
        for list_key in ("include_list", "exclude_list"):
            for bad_name in (123, None):
                with self.subTest(list_key=list_key, bad_name=bad_name):
                    with self.assertRaisesRegex(ValueError, r"unknown attribute name\(s\)"):
                        OpenTelemetry(attributes={list_key: [bad_name]})

    def test_dict_attributes_kwarg_path_validates(self):
        """The YAML/kwargs entry point (a plain dict) flows through
        _build_metric_attribute_filter and hits the same validation."""
        with self.assertRaises(ValueError):
            OpenTelemetry(
                attributes={
                    "include_list": ["gen_ai.system"],
                    "exclude_list": ["hidden_params"],
                }
            )

    def test_no_filter_keeps_every_attribute(self):
        """The no-config path drops nothing: every attribute the caller set reaches the meter."""
        otel = OpenTelemetry(config=OpenTelemetryConfig(exporter="console"))
        attrs = {"gen_ai.request.model": "m", "hidden_params": "{}"}
        self.assertEqual(otel._filter_metric_attributes(attrs), attrs)

    def test_token_type_discriminator_rejected_from_either_list(self):
        """gen_ai.token.type is a structural discriminator stamped onto the
        input/output token series after filtering; it cannot be filtered without
        collapsing the two series into one. Listing it in include_list or
        exclude_list is rejected loudly at startup rather than silently ignored,
        so an operator gets an error instead of a no-op."""
        for attributes in (
            OTELMetricAttributeFilter(exclude_list=["gen_ai.token.type"]),
            OTELMetricAttributeFilter(include_list=["gen_ai.token.type"]),
        ):
            with self.assertRaises(ValueError):
                OpenTelemetry(
                    config=OpenTelemetryConfig(
                        exporter="console", attributes=attributes
                    )
                )


class TestOTELServiceTierAttributes(unittest.TestCase):
    """The tier a request asked for and the tier the provider served must land on
    the litellm_request span, so tier usage is segmentable in traces."""

    REQUEST_KEY = "gen_ai.openai.request.service_tier"
    RESPONSE_KEY = "gen_ai.openai.response.service_tier"

    def _span_attributes(self, standard_logging_object, response_obj):
        otel = OpenTelemetry()
        mock_span = MagicMock()
        kwargs = {
            "model": "gpt-5-mini",
            "messages": [{"role": "user", "content": "Hello"}],
            "optional_params": standard_logging_object.get("model_parameters") or {},
            "litellm_params": {"custom_llm_provider": "openai"},
            "standard_logging_object": standard_logging_object,
        }
        otel.set_attributes(span=mock_span, kwargs=kwargs, response_obj=response_obj)
        return {call[0][0]: call[0][1] for call in mock_span.set_attribute.call_args_list}

    def test_served_tier_from_response_and_requested_tier_are_stamped(self):
        response_obj = {
            "id": "chatcmpl-1",
            "model": "gpt-5-mini",
            "service_tier": "scale",
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
        attributes = self._span_attributes(
            {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "model_parameters": {"service_tier": "auto"},
                "response": response_obj,
            },
            response_obj,
        )
        self.assertEqual(attributes[self.RESPONSE_KEY], "scale")
        self.assertEqual(attributes[self.REQUEST_KEY], "auto")

    def test_served_tier_read_from_usage_object(self):
        """Anthropic reports the served tier on the usage object, not the top level."""
        response_obj = {
            "id": "chatcmpl-2",
            "model": "claude-sonnet-4-5",
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
        attributes = self._span_attributes(
            {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {"usage_object": {"service_tier": "priority"}},
                "model_parameters": {},
                "response": response_obj,
            },
            response_obj,
        )
        self.assertEqual(attributes[self.RESPONSE_KEY], "priority")
        self.assertNotIn(self.REQUEST_KEY, attributes)

    def test_no_tier_anywhere_stamps_nothing(self):
        response_obj = {
            "id": "chatcmpl-3",
            "model": "gpt-5-mini",
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
        attributes = self._span_attributes(
            {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "model_parameters": {},
                "response": response_obj,
            },
            response_obj,
        )
        self.assertNotIn(self.RESPONSE_KEY, attributes)
        self.assertNotIn(self.REQUEST_KEY, attributes)

    def test_unknown_requested_tier_is_not_stamped(self):
        """The requested tier is caller-controlled, so an unrecognized value is
        dropped rather than written verbatim onto the span."""
        response_obj = {
            "id": "chatcmpl-4",
            "model": "gpt-5-mini",
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
        attributes = self._span_attributes(
            {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "model_parameters": {"service_tier": "Z" * 5000},
                "response": response_obj,
            },
            response_obj,
        )
        self.assertNotIn(self.REQUEST_KEY, attributes)

    def test_served_tier_is_stamped_even_when_unrecognized(self):
        """The served tier comes from the provider, not the caller, so a tier a
        provider adds later is still stamped."""
        response_obj = {
            "id": "chatcmpl-5",
            "model": "gpt-5-mini",
            "service_tier": "tier-added-by-provider-later",
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
        attributes = self._span_attributes(
            {
                "id": "test-id",
                "call_type": "completion",
                "metadata": {},
                "model_parameters": {},
                "response": response_obj,
            },
            response_obj,
        )
        self.assertEqual(attributes[self.RESPONSE_KEY], "tier-added-by-provider-later")


class TestOpenTelemetryProviderlessCallAttributes(unittest.TestCase):
    """Regression for the OTLP exporter rejecting a None gen_ai.system or gen_ai.request.model
    attribute on every export cycle."""

    HERE = os.path.dirname(__file__)
    POLL_INTERVAL = 0.05
    POLL_TIMEOUT = 2.0

    def _providerless_kwargs(self) -> tuple[dict[str, object], dict[str, object]]:
        with open(os.path.join(self.HERE, "open_telemetry", "data", "captured_kwargs.json")) as f:
            kwargs = json.load(f)
        with open(os.path.join(self.HERE, "open_telemetry", "data", "captured_response.json")) as f:
            response_obj = json.load(f)
        kwargs["litellm_params"]["custom_llm_provider"] = None
        return kwargs, response_obj

    def _modelless_kwargs(self) -> tuple[dict[str, object], dict[str, object]]:
        kwargs, response_obj = self._providerless_kwargs()
        kwargs["model"] = None
        return kwargs, response_obj

    def _recorded_metrics(self, kwargs: dict[str, object], response_obj: dict[str, object]) -> MetricsData | None:
        metric_reader = InMemoryMetricReader()
        meter_provider = MeterProvider(metric_readers=[metric_reader])
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(InMemorySpanExporter()))
        otel = OpenTelemetry(
            config=OpenTelemetryConfig(exporter="console", enable_metrics=True),
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
        )
        otel.tracer = tracer_provider.get_tracer(__name__)

        start = datetime.utcnow()
        otel._handle_success(kwargs, response_obj, start, start + timedelta(seconds=1))

        deadline = time.time() + self.POLL_TIMEOUT
        while time.time() < deadline:
            data = metric_reader.get_metrics_data()
            if data and getattr(data, "resource_metrics", None):
                return data
            time.sleep(self.POLL_INTERVAL)
        return None

    def _emitted_log_records(self, semconv_opt_in: str) -> tuple[ReadableLogRecord, ...]:
        log_exporter = InMemoryLogExporter()
        logger_provider = OTLoggerProvider()
        logger_provider.add_log_record_processor(SimpleLogRecordProcessor(log_exporter))
        with patch.dict(os.environ, {"OTEL_SEMCONV_STABILITY_OPT_IN": semconv_opt_in}):
            handler = OpenTelemetry(
                config=OpenTelemetryConfig(exporter="console", enable_events=True),
                logger_provider=logger_provider,
            )
        handler.message_logging = True

        kwargs, response_obj = self._providerless_kwargs()
        span = handler.tracer.start_span("test")
        with self.assertNoLogs("opentelemetry.attributes", level="WARNING"):
            handler._emit_semantic_logs(kwargs, response_obj, span)
        span.end()
        handler._logger_provider.force_flush(2000)
        return log_exporter.get_finished_logs()

    def _assert_every_attribute_encodes(self, attrs: dict[str, object]) -> None:
        from opentelemetry.exporter.otlp.proto.common._internal import _encode_attributes

        self.assertEqual(len(_encode_attributes(attrs) or []), len(attrs))

    def _recorded_data_points(self, kwargs: dict[str, object], response_obj: dict[str, object]) -> list[object]:
        data = self._recorded_metrics(kwargs, response_obj)
        self.assertIsNotNone(data, "no metrics were recorded")
        data_points = [
            dp
            for rm in data.resource_metrics
            for sm in rm.scope_metrics
            for m in sm.metrics
            for dp in m.data.data_points
        ]
        self.assertTrue(data_points, "no metric data points were recorded")
        return data_points

    def test_metrics_are_encodable_and_carry_no_provider_label(self):
        kwargs, response_obj = self._providerless_kwargs()
        for dp in self._recorded_data_points(kwargs, response_obj):
            self.assertNotIn("gen_ai.system", dp.attributes)
            self.assertEqual(dp.attributes["gen_ai.request.model"], kwargs["model"])
            self._assert_every_attribute_encodes(dict(dp.attributes))

    def test_metrics_are_encodable_and_carry_no_model_label_when_the_call_has_none(self):
        for dp in self._recorded_data_points(*self._modelless_kwargs()):
            self.assertNotIn("gen_ai.request.model", dp.attributes)
            self._assert_every_attribute_encodes(dict(dp.attributes))

    def test_legacy_content_events_are_encodable_and_carry_no_provider_label(self):
        logs = self._emitted_log_records("")
        self.assertTrue(logs, "no content events were emitted")
        for log in logs:
            attrs = dict(log.log_record.attributes or {})
            self.assertNotIn("gen_ai.system", attrs)
            self.assertNotIn(None, attrs.values())
            self._assert_every_attribute_encodes(attrs)

    def test_inference_details_event_is_encodable_and_carries_no_provider_label(self):
        logs = self._emitted_log_records("gen_ai_latest_experimental")
        self.assertEqual(len(logs), 1)
        attrs = dict(logs[0].log_record.attributes or {})
        self.assertEqual(attrs["event_name"], "gen_ai.client.inference.operation.details")
        self.assertNotIn("gen_ai.provider.name", attrs)
        self.assertNotIn(None, attrs.values())
        self._assert_every_attribute_encodes(attrs)


class TestDynamicTracerProviderCache(unittest.TestCase):
    """Every credential-scoped TracerProvider that owns its exporter also owns a
    BatchSpanProcessor worker thread that only stops on shutdown, so the cache holding them
    must be bounded and must shut down whatever it drops (LIT-5437: threads accumulated
    until pods were OOMKilled)."""

    def setUp(self) -> None:
        processor: Final = BatchSpanProcessor(InMemorySpanExporter())
        try:
            self.bsp_thread_name = processor._batch_processor._worker_thread.name
        finally:
            processor.shutdown()

    def _logger(self, cap=3, exporter="console"):
        logger = OpenTelemetry(
            config=OpenTelemetryConfig(exporter=exporter, skip_set_global=True),
            max_dynamic_tracer_providers=cap,
        )
        self.addCleanup(logger._tracer_provider.shutdown)
        self.addCleanup(self._drain, logger)
        return logger

    def _drain(self, logger):
        for entry in list(logger._tracer_provider_cache.values()):
            entry.provider.shutdown()
        logger._tracer_provider_cache.clear()

    def _live_exporter_threads(self):
        return [t for t in threading.enumerate() if t.name == self.bsp_thread_name]

    def _wait_for_exporter_threads(self, expected, timeout=10.0):
        """Dropped providers are shut down off-thread, so poll instead of sleeping."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            count = len(self._live_exporter_threads())
            if count <= expected:
                return count
            time.sleep(0.05)
        return len(self._live_exporter_threads())

    def test_distinct_credential_sets_stay_bounded(self):
        """One tenant per credential set must not mean one live thread per credential set."""
        logger = self._logger(cap=3)
        before = len(self._live_exporter_threads())

        for i in range(25):
            logger._get_tracer_with_dynamic_headers({"authorization": f"Basic tenant-{i}"})

        self.assertEqual(len(logger._tracer_provider_cache), 3)
        self.assertGreaterEqual(len(self._live_exporter_threads()), 1)
        self.assertLessEqual(self._wait_for_exporter_threads(before + 3) - before, 3)

    def test_evicted_provider_is_shut_down(self):
        """An evicted provider is stopped, not silently dropped with its thread running."""
        logger = self._logger(cap=3)
        before = len(self._live_exporter_threads())
        with patch.object(otel_module, "_shutdown_tracer_provider") as mock_shutdown:
            logger._get_tracer_with_dynamic_headers({"authorization": "Basic evict-me"})
            evicted = next(iter(logger._tracer_provider_cache.values()))

            for i in range(3):
                logger._get_tracer_with_dynamic_headers({"authorization": f"Basic keep-{i}"})

            self.assertNotIn(evicted, logger._tracer_provider_cache.values())
            self._wait_for_call(mock_shutdown)
            mock_shutdown.assert_called_once_with(evicted.provider)

        # The patch stopped the real shutdown, so stop the victim here; leaving its
        # exporter thread alive would perturb the thread-census assertions elsewhere.
        evicted.provider.shutdown()
        still_cached = len(logger._tracer_provider_cache)
        self.assertEqual(self._wait_for_exporter_threads(before + still_cached), before + still_cached)

    def _wait_for_call(self, mock_fn, timeout=10.0):
        """The shutdown runs on a worker thread, so give it a moment to land."""
        deadline = time.time() + timeout
        while time.time() < deadline and not mock_fn.call_args_list:
            time.sleep(0.05)

    def test_concurrent_first_requests_build_one_provider(self):
        """Concurrent misses on one credential set race to build; only the winner may survive,
        and the losers must be shut down rather than orphaned with their threads running."""
        logger = self._logger(cap=3)
        before = len(self._live_exporter_threads())
        headers = {"authorization": "Basic same-tenant"}
        barrier = threading.Barrier(16)

        def _request_tracer(_):
            barrier.wait()
            return logger._get_tracer_with_dynamic_headers(headers)

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(_request_tracer, range(16)))

        self.assertEqual(len(logger._tracer_provider_cache), 1)
        self.assertEqual(self._wait_for_exporter_threads(before + 1) - before, 1)

    def test_shared_exporter_instance_survives_dropped_providers(self):
        """A caller-supplied SpanExporter is shared with the logger's own provider, so a
        dropped provider must not shut it down and silence the whole process."""
        shared = InMemorySpanExporter()
        logger = self._logger(cap=1, exporter=shared)
        with logger.tracer.start_as_current_span("before"):
            pass

        for i in range(4):
            logger._get_tracer_with_dynamic_headers({"authorization": f"Basic tenant-{i}"})

        with logger.tracer.start_as_current_span("after"):
            pass

        self.assertEqual(
            [span.name for span in shared.get_finished_spans()], ["before", "after"]
        )

    def test_mixed_ownership_cache_shuts_down_only_the_victims_that_own_their_exporter(self):
        """Both dynamic entry points share one cache, so it can hold providers of mixed
        ownership. Whether an evicted provider may be shut down is a property of that
        provider, not of the request that evicted it."""
        shared = InMemorySpanExporter()
        logger = self._logger(cap=1, exporter=shared)
        with logger.tracer.start_as_current_span("before"):
            pass

        # Cached by the headers path, so its processor wraps the SHARED exporter.
        logger._get_tracer_with_dynamic_headers({"authorization": "Basic shared-owner"})
        # Evicted by the config path, which builds its OWN exporter from a named kind.
        logger._get_tracer_with_dynamic_config(
            OpenTelemetryConfig(exporter="console", skip_set_global=True)
        )

        with logger.tracer.start_as_current_span("after"):
            pass

        self.assertFalse(shared._stopped)
        self.assertEqual(
            [span.name for span in shared.get_finished_spans()], ["before", "after"]
        )

    def test_mixed_ownership_cache_still_reclaims_a_thread_owning_victim(self):
        """The other direction of the same defect: a victim that owns a real exporter
        thread must still be shut down even when the evicting request does not."""
        shared = InMemorySpanExporter()
        logger = self._logger(cap=1, exporter=shared)
        before = len(self._live_exporter_threads())

        # Cached by the config path with a named kind, so it owns a BatchSpanProcessor thread.
        logger._get_tracer_with_dynamic_config(
            OpenTelemetryConfig(exporter="console", skip_set_global=True)
        )
        self.assertEqual(len(self._live_exporter_threads()) - before, 1)

        # Evicted by the headers path, whose own exporter is the shared instance.
        logger._get_tracer_with_dynamic_headers({"authorization": "Basic shared-owner"})

        self.assertEqual(self._wait_for_exporter_threads(before) - before, 0)

    def test_dropped_shared_exporter_provider_is_not_retained_by_an_exit_hook(self):
        """A provider we may never shut down must not register an interpreter-exit hook.
        The hook holds a strong reference, so the provider would be pinned for the life of
        the process (the very leak this fixes) and would stop the shared exporter at exit."""
        shared = InMemorySpanExporter()
        logger = self._logger(cap=1, exporter=shared)

        logger._get_tracer_with_dynamic_headers({"authorization": "Basic a"})
        entry = next(iter(logger._tracer_provider_cache.values()))
        self.assertFalse(entry.owns_exporter)
        victim = weakref.ref(entry.provider)

        logger._get_tracer_with_dynamic_headers({"authorization": "Basic b"})
        del entry
        gc.collect()

        self.assertIsNone(victim(), "evicted shared-exporter provider is still referenced")

    def test_provider_that_owns_its_exporter_keeps_its_exit_flush(self):
        """The counterpart: a provider that owns a buffering processor must keep its exit
        hook so its last batch still flushes when the process stops."""
        logger = self._logger(cap=3)
        logger._get_tracer_with_dynamic_headers({"authorization": "Basic owned"})
        entry = next(iter(logger._tracer_provider_cache.values()))

        self.assertTrue(entry.owns_exporter)
        self.assertIsNotNone(entry.provider._atexit_handler)

    def test_dynamic_providers_share_one_resource(self):
        """Building the Resource scans every installed distribution's entry points, and the
        dynamic providers reach it from the async logging path, so one logger builds it once."""
        logger = self._logger(cap=8)

        for i in range(4):
            logger._get_tracer_with_dynamic_headers({"authorization": f"Basic tenant-{i}"})

        entries = list(logger._tracer_provider_cache.values())
        self.assertEqual(len(entries), 4)
        self.assertEqual(len({id(entry.provider.resource) for entry in entries}), 1)
        self.assertIs(entries[0].provider.resource, logger._litellm_resource())

    def test_resource_is_memoized_per_logger_not_shared(self):
        """Two loggers must not share a Resource; the second's service.name would be wrong."""
        first = self._logger()
        second = OpenTelemetry(
            config=OpenTelemetryConfig(exporter="console", skip_set_global=True, service_name="svc-second")
        )
        self.addCleanup(second._tracer_provider.shutdown)

        self.assertIsNot(first._litellm_resource(), second._litellm_resource())
        self.assertEqual(second._litellm_resource().attributes.get("service.name"), "svc-second")


class TestOpenTelemetryDatabaseSemconvAttributes(unittest.TestCase):
    """A Postgres service span must name the PostgreSQL server it reached.

    Without ``db.system`` and ``server.address``, the only host in the trace is
    the loopback address of Prisma's local query engine, so the backend
    attributes the wait to ``localhost`` and it cannot be correlated with the
    database's own metrics.
    """

    DSN = "postgresql://llmproxy:dbpassword9090@litellm-prod.abc123.us-east-1.rds.amazonaws.com:6432/litellm?schema=reporting"
    REPLICA_DSN = "postgresql://reader:r3ad0nly@litellm-prod-ro.abc123.us-east-1.rds.amazonaws.com/litellm"

    def _service_span(self, service, call_type, dsn, error=None, replica_dsn=None):
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        otel = OpenTelemetry()
        otel.tracer = provider.get_tracer(__name__)
        parent = otel.tracer.start_span("Received Proxy Server Request")
        payload = ServiceLoggerPayload(
            is_error=error is not None,
            error=error,
            service=service,
            duration=0.25,
            call_type=call_type,
            event_metadata=None,
        )
        hook = otel.async_service_failure_hook if error else otel.async_service_success_hook
        kwargs = {"error": error} if error else {}
        env = {k: v for k, v in (("DATABASE_URL", dsn), ("DATABASE_URL_READ_REPLICA", replica_dsn)) if v}
        with patch.dict(os.environ, env, clear=False):
            for absent in {"DATABASE_URL", "DATABASE_URL_READ_REPLICA"} - set(env):
                os.environ.pop(absent, None)
            asyncio.run(
                hook(
                    payload=payload,
                    parent_otel_span=parent,
                    start_time=datetime.now(),
                    end_time=datetime.now(),
                    **kwargs,
                )
            )
        parent.end()
        return next(s for s in exporter.get_finished_spans() if s.name == service.value)

    def test_postgres_span_names_the_database_server(self):
        span = self._service_span(ServiceTypes.DB, "get_data", self.DSN)
        self.assertEqual(span.attributes["db.system.name"], "postgresql")
        self.assertEqual(span.attributes["db.operation.name"], "get_data")
        self.assertEqual(
            span.attributes["server.address"],
            "litellm-prod.abc123.us-east-1.rds.amazonaws.com",
        )
        self.assertEqual(span.attributes["server.port"], 6432)
        self.assertEqual(span.attributes["db.namespace"], "litellm|reporting")

    def test_datastore_span_is_a_client_span_carrying_the_legacy_db_system(self):
        """Datadog types a span as a database call from CLIENT kind plus
        ``db.system``; an INTERNAL span is classified as custom work."""
        span = self._service_span(ServiceTypes.DB, "get_data", self.DSN)
        self.assertEqual(span.kind, trace.SpanKind.CLIENT)
        self.assertEqual(span.attributes["db.system"], "postgresql")

    def test_internal_service_span_stays_internal(self):
        span = self._service_span(ServiceTypes.RESET_BUDGET_JOB, "reset_budget", self.DSN)
        self.assertEqual(span.kind, trace.SpanKind.INTERNAL)
        self.assertNotIn("db.system.name", span.attributes)
        self.assertNotIn("server.address", span.attributes)

    def test_existing_service_and_call_type_attributes_are_unchanged(self):
        span = self._service_span(ServiceTypes.DB, "get_data", self.DSN)
        self.assertEqual(span.attributes["service"], "postgres")
        self.assertEqual(span.attributes["call_type"], "get_data")

    def test_failed_postgres_span_also_names_the_database_server(self):
        span = self._service_span(ServiceTypes.DB, "get_data", self.DSN, error="connection refused")
        self.assertEqual(span.attributes["db.system.name"], "postgresql")
        self.assertEqual(span.kind, trace.SpanKind.CLIENT)
        self.assertEqual(
            span.attributes["server.address"],
            "litellm-prod.abc123.us-east-1.rds.amazonaws.com",
        )
        self.assertEqual(span.attributes["error"], "connection refused")

    def test_no_credential_from_the_dsn_lands_on_the_span(self):
        span = self._service_span(ServiceTypes.DB, "get_data", self.DSN)
        exported = " ".join(str(value) for value in span.attributes.values())
        self.assertIn("litellm-prod.abc123.us-east-1.rds.amazonaws.com", exported)
        self.assertNotIn("dbpassword9090", exported)
        self.assertNotIn("llmproxy", exported)

    def test_redis_span_does_not_borrow_the_postgres_endpoint(self):
        span = self._service_span(ServiceTypes.REDIS, "async_set_cache", self.DSN)
        self.assertEqual(span.attributes["db.system.name"], "redis")
        self.assertEqual(span.kind, trace.SpanKind.CLIENT)
        self.assertNotIn("server.address", span.attributes)

    def test_configured_read_replica_suppresses_the_endpoint(self):
        span = self._service_span(ServiceTypes.DB, "get_data", self.DSN, replica_dsn=self.REPLICA_DSN)
        self.assertEqual(span.attributes["db.system.name"], "postgresql")
        self.assertNotIn("server.address", span.attributes)
        self.assertNotIn("db.namespace", span.attributes)

    def test_unset_database_url_leaves_the_span_without_endpoint_attributes(self):
        span = self._service_span(ServiceTypes.DB, "get_data", None)
        self.assertEqual(span.attributes["db.system.name"], "postgresql")
        self.assertNotIn("server.address", span.attributes)


class TestOpenTelemetryNonInferenceUsage(unittest.TestCase):
    """Reading a stored response replays the usage of the call that created it, so emitting those
    token counts again on the read's span reports the same tokens a second time. Regression tests
    for LIT-5602, covering the legacy emitter that runs by default."""

    USAGE = {"prompt_tokens": 4000, "completion_tokens": 2000, "total_tokens": 6000}
    TOKEN_KEYS = frozenset({"gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens", "gen_ai.usage.total_tokens"})
    BACKGROUND_POLL = {"internal_call_origin": "background_response_cost_poll"}
    RESPONSE_OBJ = {"id": "resp_lit5602", "model": "gpt-4o", "usage": USAGE}
    BACKGROUND_RESPONSE_OBJ = {**RESPONSE_OBJ, "background": True}

    def _kwargs(self, call_type, litellm_metadata=None):
        return {
            "model": "gpt-4o",
            "call_type": call_type,
            "optional_params": {},
            "litellm_params": {
                "custom_llm_provider": "openai",
                "litellm_metadata": litellm_metadata or {},
            },
            "standard_logging_object": {"id": "lit5602", "call_type": call_type, "metadata": {}},
        }

    def _token_attributes_on_span(self, call_type, litellm_metadata=None, response_obj=None):
        otel = OpenTelemetry()
        mock_span = MagicMock()
        otel.set_attributes(
            span=mock_span,
            kwargs=self._kwargs(call_type, litellm_metadata),
            response_obj=response_obj or dict(self.RESPONSE_OBJ),
        )
        return {call[0][0] for call in mock_span.set_attribute.call_args_list if call[0][0] in self.TOKEN_KEYS}

    def _token_histogram_calls(self, call_type, litellm_metadata=None, response_obj=None):
        otel = OpenTelemetry()
        otel._operation_duration_histogram = MagicMock()
        otel._token_usage_histogram = MagicMock()
        otel._cost_histogram = None
        now = datetime.now()
        otel._record_metrics(
            self._kwargs(call_type, litellm_metadata), response_obj or dict(self.RESPONSE_OBJ), now, now
        )
        return otel._token_usage_histogram.record.call_count

    def _time_per_output_token_calls(self, call_type, litellm_metadata=None, response_obj=None):
        otel = OpenTelemetry()
        otel._time_per_output_token_histogram = MagicMock()
        now = datetime.now()
        otel._record_time_per_output_token_metric(
            self._kwargs(call_type, litellm_metadata), response_obj or dict(self.RESPONSE_OBJ), now, 1.0, {}
        )
        return otel._time_per_output_token_histogram.record.call_count

    def test_inference_call_still_reports_its_tokens_on_the_span(self):
        self.assertEqual(self._token_attributes_on_span("acompletion"), set(self.TOKEN_KEYS))

    def test_response_read_does_not_report_the_retrieved_tokens_on_the_span(self):
        self.assertEqual(self._token_attributes_on_span("aget_responses"), set())

    def test_background_cost_poll_read_still_reports_its_tokens_on_the_span(self):
        self.assertEqual(self._token_attributes_on_span("aget_responses", self.BACKGROUND_POLL), set(self.TOKEN_KEYS))

    def test_inference_call_still_records_the_token_usage_histogram(self):
        self.assertEqual(self._token_histogram_calls("acompletion"), 2)

    def test_response_read_does_not_record_the_token_usage_histogram(self):
        self.assertEqual(self._token_histogram_calls("aget_responses"), 0)

    def test_background_cost_poll_read_still_records_the_token_usage_histogram(self):
        self.assertEqual(self._token_histogram_calls("aget_responses", self.BACKGROUND_POLL), 2)

    def test_background_response_read_still_reports_its_tokens_on_the_span(self):
        self.assertEqual(
            self._token_attributes_on_span("aget_responses", response_obj=self.BACKGROUND_RESPONSE_OBJ),
            set(self.TOKEN_KEYS),
        )

    def test_background_response_read_still_records_the_token_usage_histogram(self):
        self.assertEqual(self._token_histogram_calls("aget_responses", response_obj=self.BACKGROUND_RESPONSE_OBJ), 2)

    def test_inference_call_still_records_time_per_output_token(self):
        self.assertEqual(self._time_per_output_token_calls("acompletion"), 1)

    def test_response_read_does_not_divide_its_latency_by_the_retrieved_token_count(self):
        self.assertEqual(self._time_per_output_token_calls("aget_responses"), 0)

    def test_background_response_read_still_records_time_per_output_token(self):
        self.assertEqual(
            self._time_per_output_token_calls("aget_responses", response_obj=self.BACKGROUND_RESPONSE_OBJ), 1
        )


def _histogram_points(reader: InMemoryMetricReader, name: str) -> tuple[HistogramDataPoint, ...]:
    data: Final = reader.get_metrics_data()
    assert data is not None
    scopes: Final = chain.from_iterable(resource.scope_metrics for resource in data.resource_metrics)
    metrics: Final = chain.from_iterable(scope.metrics for scope in scopes)
    points: Final = chain.from_iterable(metric.data.data_points for metric in metrics if metric.name == name)
    return tuple(point for point in points if isinstance(point, HistogramDataPoint))


@patch.dict(os.environ, {"LITELLM_OTEL_INTEGRATION_ENABLE_METRICS": "true"})
def test_every_histogram_gets_the_bucket_boundaries_for_its_own_unit() -> None:
    metric_reader: Final = InMemoryMetricReader()
    otel: Final = OpenTelemetry(meter_provider=MeterProvider(metric_readers=[metric_reader]))
    expected: Final = {
        "gen_ai.client.operation.duration": MetricBuckets.OPERATION_DURATION,
        "gen_ai.client.token.usage": MetricBuckets.TOKEN_USAGE,
        "gen_ai.usage.cost": MetricBuckets.TOKEN_COST,
        "gen_ai.server.time_to_first_token": MetricBuckets.TIME_TO_FIRST_TOKEN,
        "gen_ai.server.time_per_output_token": MetricBuckets.TIME_PER_OUTPUT_TOKEN,
        "gen_ai.client.response.duration": MetricBuckets.RESPONSE_DURATION,
    }

    for histogram in (
        otel._operation_duration_histogram,
        otel._token_usage_histogram,
        otel._cost_histogram,
        otel._time_to_first_token_histogram,
        otel._time_per_output_token_histogram,
        otel._response_duration_histogram,
    ):
        assert histogram is not None
        histogram.record(1)

    assert {
        name: {tuple(point.explicit_bounds) for point in _histogram_points(metric_reader, name)} for name in expected
    } == {name: {boundaries} for name, boundaries in expected.items()}


@patch.dict(os.environ, {"LITELLM_OTEL_INTEGRATION_ENABLE_METRICS": "true"})
def test_decision_usage_reaches_the_span_and_the_token_metrics() -> None:
    span_exporter: Final = InMemorySpanExporter()
    tracer_provider: Final = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    metric_reader: Final = InMemoryMetricReader()
    otel: Final = OpenTelemetry(
        tracer_provider=tracer_provider, meter_provider=MeterProvider(metric_readers=[metric_reader])
    )
    start: Final = datetime.now(timezone.utc)

    otel._handle_success(
        {
            "model": "decision-model",
            "call_type": "adecisions",
            "litellm_params": {"custom_llm_provider": "openai", "metadata": {}},
            "standard_logging_object": {"id": "decision-call", "call_type": "adecisions", "metadata": {}},
        },
        OpenAIDecisionResponse(
            model="decision-model",
            answers=(OpenAIChoiceAnswer(name="intent", choice="refund", probabilities=()),),
            usage=OpenAIDecisionUsage(input_tokens=11, output_tokens=2, total_tokens=13),
        ),
        start,
        start + timedelta(seconds=1),
    )

    span_attributes: Final = chain.from_iterable(
        (span.attributes or {}).items() for span in span_exporter.get_finished_spans()
    )
    span_usage: Final = {key: value for key, value in span_attributes if key.startswith("gen_ai.usage.")}
    assert span_usage == {
        "gen_ai.usage.input_tokens": 11,
        "gen_ai.usage.output_tokens": 2,
        "gen_ai.usage.total_tokens": 13,
    }
    token_points: Final = _histogram_points(metric_reader, "gen_ai.client.token.usage")
    assert {point.attributes["gen_ai.token.type"]: point.sum for point in token_points} == {"input": 11, "output": 2}
    assert len(_histogram_points(metric_reader, "gen_ai.server.time_per_output_token")) == 1


def _raw_response_span_attributes(original_response: str) -> dict[str, object]:
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    span = tracer_provider.get_tracer(__name__).start_span("raw_gen_ai_request")

    OpenTelemetry(tracer_provider=tracer_provider).set_raw_request_attributes(
        span,
        {"litellm_params": {"custom_llm_provider": "vertex_ai"}, "original_response": original_response},
        None,
    )
    span.end()

    return dict(span_exporter.get_finished_spans()[0].attributes or {})


@pytest.mark.parametrize(
    ("original_response", "expected"),
    [
        ('{"id": "r1", "model": "m"}', {"llm.vertex_ai.id": "r1", "llm.vertex_ai.model": "m"}),
        ("{}", {}),
        ("not json", {"llm.vertex_ai.stringified_raw_response": "not json"}),
        ("[1, 2]", {}),
        ('"text"', {}),
        ("7", {}),
        ("null", {}),
    ],
)
def test_set_raw_request_attributes_stamps_only_json_object_responses(
    original_response: str, expected: dict[str, object]
):
    assert _raw_response_span_attributes(original_response) == expected


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)

@pytest_asyncio.fixture(loop_scope="function")
async def drain_logging_worker(isolate_litellm_state: None) -> AsyncIterator[None]:
    yield
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)

LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS: Final = LOGGING_WORKER_MAX_TIME_PER_COROUTINE + 5.0

@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm state to the true defaults captured at conftest import time,
    then restores after the test. This prevents module-level mutations (e.g.
    `litellm.num_retries = 3` at the top of test_langfuse_e2e_test.py) from
    leaking across tests within the same xdist worker.
    """
    from litellm.litellm_core_utils import litellm_logging as ll_logging
    from litellm.proxy.management_helpers import audit_logs as ll_audit_logs

    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    ll_logging._in_memory_loggers.clear()
    ll_audit_logs._audit_log_callback_cache.clear()
    for attr in _LIST_ATTRS:
        if attr in _DEFAULTS:
            default = _DEFAULTS[attr]
            setattr(litellm, attr, default.copy() if isinstance(default, list) else default)
    for attr in _SCALAR_ATTRS:
        if attr in _DEFAULTS:
            setattr(litellm, attr, _DEFAULTS[attr])
    yield
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    ll_logging._in_memory_loggers.clear()
    ll_audit_logs._audit_log_callback_cache.clear()
    for attr in _LIST_ATTRS:
        if attr in _DEFAULTS:
            default = _DEFAULTS[attr]
            setattr(litellm, attr, default.copy() if isinstance(default, list) else default)
    for attr in _SCALAR_ATTRS:
        if attr in _DEFAULTS:
            setattr(litellm, attr, _DEFAULTS[attr])

_LIST_ATTRS = (
    "callbacks",
    "success_callback",
    "failure_callback",
    "_async_success_callback",
    "_async_failure_callback",
    "service_callback",
    "pre_call_rules",
    "post_call_rules",
)

_SCALAR_ATTRS = (
    "set_verbose",
    "cache",
    "num_retries",
    "num_retries_per_request",
    "turn_off_message_logging",
    "redact_messages_in_exceptions",
    "redact_user_api_key_info",
    "s3_callback_params",
    "s3_audit_callback_params",
    "datadog_params",
    "vector_store_registry",
)

_DEFAULTS: dict = {}

@pytest.fixture(scope="module")
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception as e:
            print(f"Error reloading litellm.proxy.proxy_server: {e}")
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    yield


def validate_redacted_message_span_attributes(span: ReadableSpan) -> None:
    required_attributes: Final = frozenset(
        {
            "gen_ai.request.model",
            "gen_ai.system",
            "llm.is_streaming",
            "llm.request.type",
            "gen_ai.response.id",
            "gen_ai.response.model",
            "gen_ai.usage.total_tokens",
            "gen_ai.usage.output_tokens",
            "gen_ai.usage.input_tokens",
        }
    )
    span_attributes: Final = {name.value if isinstance(name, SpanAttributes) else str(name) for name in span.attributes}
    assert required_attributes <= span_attributes
    non_required_attributes: Final = span_attributes - required_attributes
    assert all(
        attribute.startswith(
            (
                "metadata.",
                "hidden_params",
                "gen_ai.cost.",
                "gen_ai.operation.",
                "gen_ai.request.",
                "litellm.",
            )
        )
        for attribute in non_required_attributes
    )


@pytest.mark.usefixtures("unset_global_tracer_provider")
@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("global_redact", [True, False])
async def test_awesome_otel_with_message_logging_off(streaming, global_redact):
    """
    No content should be logged when message logging is off

    tests when litellm.turn_off_message_logging is set to True
    tests when OpenTelemetry(message_logging=False) is set
    """
    litellm.set_verbose = True

    # Clear exporter at the start to ensure clean state
    exporter.clear()

    litellm.callbacks = [OpenTelemetry(config=OpenTelemetryConfig(exporter=exporter))]
    if global_redact is False:
        otel_logger = OpenTelemetry(
            message_logging=False, config=OpenTelemetryConfig(exporter="console")
        )
    else:
        # use global redaction
        litellm.turn_off_message_logging = True
        otel_logger = OpenTelemetry(config=OpenTelemetryConfig(exporter="console"))

    litellm.callbacks = [otel_logger]
    litellm.success_callback = []
    litellm.failure_callback = []

    response = await litellm.acompletion(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="hi",
        stream=streaming,
    )
    print("response", response)

    if streaming is True:
        async for chunk in response:
            print("chunk", chunk)

    await asyncio.sleep(1)
    spans = exporter.get_finished_spans()
    print("spans", spans)
    assert len(spans) == 1

    _span = spans[0]
    print("span attributes", _span.attributes)

    validate_redacted_message_span_attributes(_span)

    # clear in memory exporter
    exporter.clear()

    if global_redact is True:
        litellm.turn_off_message_logging = False


@pytest.mark.usefixtures("unset_global_tracer_provider", "drained_logging_worker")
@pytest.mark.asyncio
async def test_arize_phoenix_creates_nested_spans_on_dedicated_provider():
    """
    ArizePhoenixLogger creates its own dedicated TracerProvider so it can
    coexist with the generic ``otel`` callback.  In proxy mode it creates a
    ``litellm_proxy_request`` parent span and a ``litellm_request`` child span
    on its *own* provider — completely independent of the global provider.

    This test verifies:
    1. Phoenix creates both parent and child spans on its dedicated exporter.
    2. The spans form a proper parent-child hierarchy (same trace ID).
    3. A raw_gen_ai_request sub-span is also produced.
    """
    from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    phoenix_exporter = InMemorySpanExporter()

    litellm.logging_callback_manager._reset_all_callbacks()

    # ArizePhoenixLogger builds its own TracerProvider internally.
    # We pass our in-memory exporter so we can inspect spans.
    phoenix_logger = ArizePhoenixLogger(
        config=OpenTelemetryConfig(exporter=phoenix_exporter),
        callback_name="arize_phoenix",
    )

    litellm.callbacks = [phoenix_logger]
    litellm.success_callback = []
    litellm.failure_callback = []

    # Simulate a proxy request by injecting proxy_server_request as a top-level kwarg.
    # This triggers ArizePhoenixLogger._get_phoenix_context to create its own parent span.
    await litellm.acompletion(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": "ping"}],
        mock_response="pong",
        proxy_server_request={
            "url": "/chat/completions",
            "method": "POST",
            "headers": {},
        },
    )

    # Flush async span processing
    await asyncio.sleep(1)

    spans = phoenix_exporter.get_finished_spans()
    span_names = [s.name for s in spans]

    # Phoenix creates its own span names on its dedicated TracerProvider:
    # - "litellm_proxy_request" (parent) — created by _get_phoenix_context
    # - "litellm_request" (child)       — the LLM call span
    # - "raw_gen_ai_request"            — raw request sub-span
    assert (
        "litellm_proxy_request" in span_names
    ), f"Expected proxy parent span, got: {span_names}"
    assert (
        LITELLM_REQUEST_SPAN_NAME in span_names
    ), f"Expected request child span, got: {span_names}"
    assert (
        RAW_REQUEST_SPAN_NAME in span_names
    ), f"Expected raw request span, got: {span_names}"

    # All spans should share the same trace ID (proper hierarchy)
    trace_ids = {s.context.trace_id for s in spans}
    assert len(trace_ids) == 1, f"Expected single trace, got {len(trace_ids)} traces"

    phoenix_exporter.clear()


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
class TestOpentelemetryUnitTests:
    def test_parallel_tool_calls(self):
        tool_calls: Final = [
            ChatCompletionMessageToolCall(
                function=Function(arguments='{"city": "New York"}', name="get_weather"),
                id="call_weather",
                type="function",
            ),
            ChatCompletionMessageToolCall(
                function=Function(arguments='{"city": "New York"}', name="get_news"),
                id="call_news",
                type="function",
            ),
        ]
        from litellm.integrations.opentelemetry import OpenTelemetry
        from litellm.proxy._types import SpanAttributes

        kv_pair_dict = OpenTelemetry._tool_calls_kv_pair(tool_calls)

        assert kv_pair_dict == {
            f"{SpanAttributes.LLM_COMPLETIONS.value}.0.function_call.arguments": '{"city": "New York"}',
            f"{SpanAttributes.LLM_COMPLETIONS.value}.0.function_call.name": "get_weather",
            f"{SpanAttributes.LLM_COMPLETIONS.value}.1.function_call.arguments": '{"city": "New York"}',
            f"{SpanAttributes.LLM_COMPLETIONS.value}.1.function_call.name": "get_news",
        }

    def test_chat_response_tool_calls_are_recorded_per_call_on_the_span(self):
        from litellm.types.utils import ModelResponse

        response: Final = ModelResponse(
            id="chatcmpl-tools",
            model="gpt-4o",
            choices=[
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_weather",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                            },
                            {
                                "id": "call_time",
                                "type": "function",
                                "function": {"name": "get_time", "arguments": "{}"},
                            },
                        ],
                    },
                }
            ],
        )
        span: Final = TracerProvider().get_tracer("otel-tool-call-tests").start_span("litellm_request")

        OpenTelemetry().set_attributes(
            span=span,
            kwargs={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "weather and time in SF?"}],
                "optional_params": {},
                "litellm_params": {"custom_llm_provider": "openai"},
                "standard_logging_object": {"id": "call-tools", "call_type": "completion", "metadata": {}},
            },
            response_obj=response,
        )

        completions: Final = SpanAttributes.LLM_COMPLETIONS.value
        assert {key: value for key, value in span.attributes.items() if ".function_call." in key} == {
            f"{completions}.0.function_call.name": "get_weather",
            f"{completions}.0.function_call.arguments": '{"city": "SF"}',
            f"{completions}.1.function_call.name": "get_time",
            f"{completions}.1.function_call.arguments": "{}",
        }

    @pytest.mark.asyncio
    async def test_opentelemetry_integration(self):
        """
        Unit test to confirm external parent otel spans are NOT ended by LiteLLM.

        External spans (passed via metadata) should be managed by their creators,
        not by LiteLLM. This prevents premature closure of spans from Langfuse,
        user code, or other external observability tools.
        """
        # Reset all callbacks to ensure clean state
        litellm.logging_callback_manager._reset_all_callbacks()

        parent_otel_span = MagicMock()
        litellm.callbacks = ["otel"]

        await litellm.acompletion(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "Hello, world!"}],
            mock_response="Hey!",
            metadata={"litellm_parent_otel_span": parent_otel_span},
        )

        await asyncio.sleep(1)

        # Verify external span was NOT ended by LiteLLM
        # External spans should only be closed by their creators
        parent_otel_span.end.assert_not_called()

    def test_get_span_context_detects_active_span(self):
        """
        Unit test: _get_span_context() should auto-detect active spans from global context.

        Active spans should be automatically detected without explicit metadata
        """
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider

        from litellm.integrations.opentelemetry import OpenTelemetry

        # Setup: Create TracerProvider and tracer
        tracer_provider = TracerProvider()
        trace.set_tracer_provider(tracer_provider)
        tracer = trace.get_tracer(__name__)

        # Create OpenTelemetry integration
        otel_integration = OpenTelemetry()

        # Act: Create an active span and test detection
        with tracer.start_as_current_span("test_parent") as parent_span:
            parent_span_context = parent_span.get_span_context()

            # Call _get_span_context without explicit parent in metadata
            kwargs = {"litellm_params": {"metadata": {}}}
            detected_context, detected_span = otel_integration._get_span_context(kwargs)

            # Assert: Should detect the active span
            assert detected_span is not None, "Should detect active span from global context"
            assert detected_span is parent_span, "Detected span should be the active parent span"

            detected_span_context = detected_span.get_span_context()
            assert detected_span_context.trace_id == parent_span_context.trace_id, (
                "Detected span should have same trace_id as parent"
            )
            assert detected_span_context.span_id == parent_span_context.span_id, (
                "Detected span should have same span_id as parent"
            )

    def test_record_exception_on_span(self):
        """
        Test that _record_exception_on_span properly records exception information.

        This test verifies that StandardLoggingPayloadErrorInformation is properly
        extracted and set as span attributes using ErrorAttributes constants.
        """
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider

        from litellm.integrations._types.open_inference import ErrorAttributes
        from litellm.integrations.opentelemetry import OpenTelemetry

        # Setup: Create TracerProvider and tracer
        tracer_provider = TracerProvider()
        trace.set_tracer_provider(tracer_provider)
        tracer = trace.get_tracer(__name__)

        # Create OpenTelemetry integration
        otel_integration = OpenTelemetry()

        # Create a mock span
        mock_span = MagicMock()

        # Create test exception
        test_exception = ValueError("Test error message")

        # Create kwargs with exception and error_information
        kwargs = {
            "exception": test_exception,
            "standard_logging_object": {
                "error_information": {
                    "error_code": "500",
                    "error_class": "ValueError",
                    "llm_provider": "openai",
                    "traceback": "Traceback (most recent call last)...",
                    "error_message": "Test error message",
                },
                "error_str": "Test error message",
            },
        }

        # Act: Record exception on span
        otel_integration._record_exception_on_span(span=mock_span, kwargs=kwargs)

        # Assert: span.record_exception should be called with the exception
        mock_span.record_exception.assert_called_once_with(test_exception, attributes=None)

        # Assert: Error attributes should be set using ErrorAttributes constants
        expected_calls = [
            (ErrorAttributes.ERROR_CODE, "500"),
            (ErrorAttributes.ERROR_TYPE, "ValueError"),
            (ErrorAttributes.ERROR_MESSAGE, "Test error message"),
            (ErrorAttributes.ERROR_LLM_PROVIDER, "openai"),
            (ErrorAttributes.ERROR_STACK_TRACE, "Traceback (most recent call last)..."),
        ]

        # Check that set_attribute was called with expected values
        actual_calls = [call.args for call in mock_span.set_attribute.call_args_list]

        for expected_call in expected_calls:
            assert expected_call in actual_calls, (
                f"Expected set_attribute call {expected_call} not found in actual calls: {actual_calls}"
            )

    def test_record_exception_on_span_with_fallback(self):
        """
        Test that _record_exception_on_span falls back to error_str when error_information is None.
        """
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider

        from litellm.integrations._types.open_inference import ErrorAttributes
        from litellm.integrations.opentelemetry import OpenTelemetry

        # Setup: Create TracerProvider and tracer
        tracer_provider = TracerProvider()
        trace.set_tracer_provider(tracer_provider)
        tracer = trace.get_tracer(__name__)

        # Create OpenTelemetry integration
        otel_integration = OpenTelemetry()

        # Create a mock span
        mock_span = MagicMock()

        # Create test exception
        test_exception = ValueError("Test error message")

        # Create kwargs without error_information (should fallback to error_str)
        kwargs = {
            "exception": test_exception,
            "standard_logging_object": {
                "error_information": None,
                "error_str": "Fallback error message",
            },
        }

        # Act: Record exception on span
        otel_integration._record_exception_on_span(span=mock_span, kwargs=kwargs)

        # Assert: span.record_exception should be called
        mock_span.record_exception.assert_called_once_with(test_exception, attributes=None)

        # Assert: error.message should be set from error_str using ErrorAttributes constant
        mock_span.set_attribute.assert_called_with(ErrorAttributes.ERROR_MESSAGE, "Fallback error message")


_PROMPT_SECRET: Final = "confidential-prompt-marker"
_SECRET_PROMPT: Final = ({"role": "user", "content": " ".join([_PROMPT_SECRET] * 200)},)
_UNCOUNTABLE_PROMPT: Final = ({"role": "assistant", "content": None, "tool_calls": [{"id": "call_without_function"}]},)
_STRUCTURED_TEXT_PROMPT: Final = (
    {"role": "system", "content": [{"type": "text", "text": "Answer briefly."}]},
    {"role": "user", "content": ["plain part", {"type": "text", "text": _PROMPT_SECRET}]},
)
_PDF_BASE64: Final = "JVBERi0xLjQK"
_ANTHROPIC_PDF_DOCUMENT: Final = {
    "type": "document",
    "source": {"type": "base64", "media_type": "application/pdf", "data": _PDF_BASE64},
}
_FAILED_MODEL: Final = "hosted_vllm/test-model"
_SYNC_THEN_ASYNC: Final = "sync_redaction_first"
_ASYNC_THEN_SYNC: Final = "async_callback_first"
_GEN_AI_USAGE_KEYS: Final = (
    SpanAttributes.GEN_AI_USAGE_INPUT_TOKENS.value,
    SpanAttributes.GEN_AI_USAGE_OUTPUT_TOKENS.value,
    SpanAttributes.GEN_AI_USAGE_TOTAL_TOKENS.value,
)


@pytest.fixture
def tracer_provider() -> Iterator[TracerProvider]:
    provider: Final = TracerProvider()
    yield provider
    provider.shutdown()


@pytest.fixture
def in_memory_otel(tracer_provider: TracerProvider) -> tuple[OpenTelemetry, InMemorySpanExporter]:
    exporter: Final = InMemorySpanExporter()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=tracer_provider)
    otel.tracer = tracer_provider.get_tracer("litellm")
    return otel, exporter


def _redacted_logging(
    otel: OpenTelemetry, messages: list[dict[str, object]] | None, call_type: str = "acompletion"
) -> LitellmLogging:
    logging_obj: Final = LitellmLogging(
        model=_FAILED_MODEL,
        messages=messages,
        stream=False,
        call_type=call_type,
        start_time=_FIXED_START,
        litellm_call_id="failed-request-call-id",
        function_id="failed-request-function-id",
        dynamic_failure_callbacks=[otel],
        dynamic_async_failure_callbacks=[otel],
        kwargs={"turn_off_message_logging": True},
    )
    logging_obj.update_environment_variables(model=_FAILED_MODEL, user="", optional_params={}, litellm_params={})
    return logging_obj


async def _fail(logging_obj: LitellmLogging, exporter: InMemorySpanExporter, order: str) -> ReadableSpan:
    error: Final = litellm.Timeout(message="timed out", model="test-model", llm_provider="hosted_vllm")
    if order == _SYNC_THEN_ASYNC:
        logging_obj.failure_handler(error, "tb", for_async_request=True)
        await logging_obj.async_failure_handler(error, "tb")
    else:
        await logging_obj.async_failure_handler(error, "tb")
        logging_obj.failure_handler(error, "tb", for_async_request=True)
    assert logging_obj.model_call_details["messages"] == [{"role": "user", "content": REDACTED_BY_LITELLM}]
    (span,) = exporter.get_finished_spans()
    return span


def _span_text(span: ReadableSpan) -> str:
    event_attributes: Final = tuple(dict(event.attributes or {}) for event in span.events)
    return safe_dumps({"attributes": dict(span.attributes or {}), "events": event_attributes})


def _assert_unknown_usage(attributes: Mapping[str, object]) -> None:
    assert attributes[USAGE_PROVIDER_STATUS_ATTRIBUTE] == "unknown"
    assert not any(key in attributes for key in _GEN_AI_USAGE_KEYS)


@pytest.mark.asyncio
@pytest.mark.parametrize("order", [_SYNC_THEN_ASYNC, _ASYNC_THEN_SYNC])
async def test_failed_chat_span_flags_unknown_usage_with_pre_redaction_prompt_estimate(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter], order: str
) -> None:
    otel, exporter = in_memory_otel
    expected_estimate: Final = token_counter(model=_FAILED_MODEL, messages=list(_SECRET_PROMPT))
    redacted_estimate: Final = token_counter(
        model=_FAILED_MODEL, messages=[{"role": "user", "content": REDACTED_BY_LITELLM}]
    )
    assert expected_estimate != redacted_estimate

    span: Final = await _fail(_redacted_logging(otel, list(_SECRET_PROMPT)), exporter, order)

    attributes: Final = dict(span.attributes or {})
    _assert_unknown_usage(attributes)
    assert attributes[ESTIMATED_INPUT_TOKENS_ATTRIBUTE] == expected_estimate
    assert _PROMPT_SECRET not in _span_text(span)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "messages",
    [
        None,
        [],
        list(_UNCOUNTABLE_PROMPT),
        [{"role": "user", "content": [{"type": [], "text": _PROMPT_SECRET}]}],
        [{"role": "user", "content": [{"type": {"name": "text"}, "text": _PROMPT_SECRET}]}],
        [{"role": "user", "content": {"type": "text", "text": _PROMPT_SECRET}}],
    ],
    ids=[
        "no_messages",
        "empty_messages",
        "tokenizer_failure",
        "list_block_type",
        "dict_block_type",
        "mapping_content",
    ],
)
async def test_failed_chat_span_flags_unknown_usage_without_inventing_an_estimate(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter], messages: list[dict[str, object]] | None
) -> None:
    otel, exporter = in_memory_otel

    span: Final = await _fail(_redacted_logging(otel, messages), exporter, _SYNC_THEN_ASYNC)

    attributes: Final = dict(span.attributes or {})
    _assert_unknown_usage(attributes)
    assert ESTIMATED_INPUT_TOKENS_ATTRIBUTE not in attributes
    assert span.status.status_code == trace.StatusCode.ERROR
    assert any("Timeout" in str((event.attributes or {}).get("exception.type")) for event in span.events)
    assert _PROMPT_SECRET not in _span_text(span)


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ["acompletion", "completion"], ids=["async_request", "sync_request"])
async def test_failed_prompt_estimate_keeps_the_prompt_out_of_debug_logs(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter], caplog: pytest.LogCaptureFixture, call_type: str
) -> None:
    otel, exporter = in_memory_otel
    logging_obj: Final = _redacted_logging(otel, list(_SECRET_PROMPT), call_type=call_type)
    error: Final = litellm.Timeout(message="timed out", model="test-model", llm_provider="hosted_vllm")

    with caplog.at_level("DEBUG", logger="LiteLLM"):
        if call_type == "acompletion":
            logging_obj.failure_handler(error, "tb", for_async_request=True)
            await logging_obj.async_failure_handler(error, "tb")
        else:
            logging_obj.failure_handler(error, "tb")

    assert caplog.records
    assert logging_obj.model_call_details[FAILED_PROMPT_TOKEN_ESTIMATE_KEY] == token_counter(
        model=_FAILED_MODEL, messages=list(_SECRET_PROMPT)
    )
    assert _PROMPT_SECRET not in caplog.text
    assert not any(_PROMPT_SECRET in _span_text(span) for span in exporter.get_finished_spans())


async def _raise_offload_error(error: BaseException) -> int:
    raise error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("seam", "error"),
    [
        ("offload", RuntimeError("can't start new thread")),
        ("offload", OSError("worker unavailable")),
        ("counter", RuntimeError("tokenizer failed to load")),
    ],
    ids=["offload_runtime_error", "offload_os_error", "counter_runtime_error"],
)
async def test_failed_chat_span_survives_estimate_errors(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter],
    monkeypatch: pytest.MonkeyPatch,
    seam: str,
    error: Exception,
) -> None:
    otel, exporter = in_memory_otel

    def failing_counter(**_kwargs: object) -> int:
        raise error

    if seam == "offload":
        monkeypatch.setattr(
            token_counter_module, "offload_token_count", lambda _function: lambda: _raise_offload_error(error)
        )
    else:
        monkeypatch.setattr(litellm_logging_module, "get_token_counter_new", lambda: failing_counter)

    span: Final = await _fail(_redacted_logging(otel, list(_SECRET_PROMPT)), exporter, _SYNC_THEN_ASYNC)

    attributes: Final = dict(span.attributes or {})
    _assert_unknown_usage(attributes)
    assert ESTIMATED_INPUT_TOKENS_ATTRIBUTE not in attributes
    assert span.status.status_code == trace.StatusCode.ERROR
    assert any("Timeout" in str((event.attributes or {}).get("exception.type")) for event in span.events)


@pytest.mark.asyncio
async def test_cancelled_prompt_estimate_cancels_async_failure_logging(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter], monkeypatch: pytest.MonkeyPatch
) -> None:
    otel, exporter = in_memory_otel
    monkeypatch.setattr(
        token_counter_module,
        "offload_token_count",
        lambda _function: lambda: _raise_offload_error(asyncio.CancelledError()),
    )
    logging_obj: Final = _redacted_logging(otel, list(_SECRET_PROMPT))

    with pytest.raises(asyncio.CancelledError):
        await logging_obj.async_failure_handler(
            litellm.Timeout(message="timed out", model="test-model", llm_provider="hosted_vllm"), "tb"
        )

    assert exporter.get_finished_spans() == ()


@pytest.mark.asyncio
async def test_failed_chat_span_estimates_sdk_message_objects_like_dicts(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter],
) -> None:
    otel, exporter = in_memory_otel
    text: Final = " ".join([_PROMPT_SECRET] * 50)

    message_span: Final = await _fail(
        _redacted_logging(otel, [Message(role="user", content=text)]), exporter, _SYNC_THEN_ASYNC
    )
    exporter.clear()
    dict_span: Final = await _fail(
        _redacted_logging(otel, [{"role": "user", "content": text}]), exporter, _SYNC_THEN_ASYNC
    )

    message_estimate: Final = dict(message_span.attributes or {}).get(ESTIMATED_INPUT_TOKENS_ATTRIBUTE)
    assert isinstance(message_estimate, int)
    assert message_estimate == dict(dict_span.attributes or {}).get(ESTIMATED_INPUT_TOKENS_ATTRIBUTE)
    assert _PROMPT_SECRET not in _span_text(message_span)


@pytest.mark.asyncio
async def test_failed_chat_span_estimates_structured_text_prompts(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter],
) -> None:
    otel, exporter = in_memory_otel

    span: Final = await _fail(_redacted_logging(otel, list(_STRUCTURED_TEXT_PROMPT)), exporter, _SYNC_THEN_ASYNC)

    attributes: Final = dict(span.attributes or {})
    _assert_unknown_usage(attributes)
    assert attributes[ESTIMATED_INPUT_TOKENS_ATTRIBUTE] == token_counter(
        model=_FAILED_MODEL, messages=list(_STRUCTURED_TEXT_PROMPT)
    )
    assert _PROMPT_SECRET not in _span_text(span)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "attachment",
    [
        {"type": "file", "file": {"filename": "report.pdf", "file_data": f"data:application/pdf;base64,{_PDF_BASE64}"}},
        _ANTHROPIC_PDF_DOCUMENT,
        {"type": "tool_result", "tool_use_id": "toolu_report", "content": [_ANTHROPIC_PDF_DOCUMENT]},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    ],
    ids=["openai_file", "anthropic_document", "document_inside_tool_result", "image_url"],
)
async def test_failed_chat_span_skips_the_estimate_for_prompts_with_attachments(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter],
    monkeypatch: pytest.MonkeyPatch,
    attachment: dict[str, object],
) -> None:
    otel, exporter = in_memory_otel
    parsed_pdfs: Final[list[str]] = []

    def record_pdf_parse(data_url: str, *_args: object) -> None:
        parsed_pdfs.append(data_url)

    monkeypatch.setattr(token_counter_module, "_count_inline_pdf_tokens", record_pdf_parse)
    messages: Final = [{"role": "user", "content": [{"type": "text", "text": _PROMPT_SECRET}, attachment]}]

    span: Final = await _fail(_redacted_logging(otel, messages), exporter, _SYNC_THEN_ASYNC)

    attributes: Final = dict(span.attributes or {})
    _assert_unknown_usage(attributes)
    assert ESTIMATED_INPUT_TOKENS_ATTRIBUTE not in attributes
    assert parsed_pdfs == []
    assert _PROMPT_SECRET not in _span_text(span)


@pytest.mark.asyncio
async def test_async_failure_counts_the_prompt_off_the_event_loop(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter], monkeypatch: pytest.MonkeyPatch
) -> None:
    otel, exporter = in_memory_otel
    counting_started: Final = threading.Event()
    release_counting: Final = threading.Event()

    def blocked_token_counter(**_kwargs: object) -> int:
        counting_started.set()
        release_counting.wait(timeout=30)
        return 4321

    monkeypatch.setattr(litellm_logging_module, "get_token_counter_new", lambda: blocked_token_counter)
    failure: Final = asyncio.create_task(
        _fail(_redacted_logging(otel, list(_SECRET_PROMPT)), exporter, _SYNC_THEN_ASYNC)
    )
    try:
        assert await asyncio.to_thread(counting_started.wait, 30)
        other_coroutine_ran: Final = asyncio.Event()

        async def other_request() -> None:
            other_coroutine_ran.set()

        await asyncio.create_task(other_request())
        assert other_coroutine_ran.is_set()
        assert not failure.done()
    finally:
        release_counting.set()
        await asyncio.gather(failure, return_exceptions=True)
    span: Final = failure.result()

    attributes: Final = dict(span.attributes or {})
    _assert_unknown_usage(attributes)
    assert attributes[ESTIMATED_INPUT_TOKENS_ATTRIBUTE] == 4321


@pytest.mark.asyncio
async def test_failed_chat_span_flags_unknown_usage_without_estimate_when_token_counter_is_disabled(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter], monkeypatch: pytest.MonkeyPatch
) -> None:
    otel, exporter = in_memory_otel
    monkeypatch.setattr(litellm, "disable_token_counter", True)

    span: Final = await _fail(_redacted_logging(otel, list(_SECRET_PROMPT)), exporter, _SYNC_THEN_ASYNC)

    attributes: Final = dict(span.attributes or {})
    _assert_unknown_usage(attributes)
    assert ESTIMATED_INPUT_TOKENS_ATTRIBUTE not in attributes


@pytest.mark.asyncio
async def test_failure_inside_active_parent_span_records_unknown_usage_on_the_parent(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter],
    tracer_provider: TracerProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    otel, exporter = in_memory_otel
    monkeypatch.delenv("USE_OTEL_LITELLM_REQUEST_SPAN", raising=False)
    logging_obj: Final = _redacted_logging(otel, list(_SECRET_PROMPT))
    error: Final = litellm.Timeout(message="timed out", model="test-model", llm_provider="hosted_vllm")

    with trace.use_span(tracer_provider.get_tracer("caller").start_span("caller_request"), end_on_exit=True):
        logging_obj.failure_handler(error, "tb")
        await logging_obj.async_failure_handler(error, "tb")

    (parent,) = exporter.get_finished_spans()
    attributes: Final = dict(parent.attributes or {})
    assert parent.name == "caller_request"
    _assert_unknown_usage(attributes)
    assert attributes[ESTIMATED_INPUT_TOKENS_ATTRIBUTE] == token_counter(
        model=_FAILED_MODEL, messages=list(_SECRET_PROMPT)
    )
    assert _PROMPT_SECRET not in _span_text(parent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "recovered",
    [
        Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        Usage(prompt_tokens=120, completion_tokens=7, total_tokens=127),
    ],
    ids=["recovered_zero", "recovered_partial_stream"],
)
async def test_failed_chat_span_adds_no_usage_attributes_when_usage_was_recovered(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter], recovered: Usage
) -> None:
    otel, exporter = in_memory_otel
    logging_obj: Final = _redacted_logging(otel, list(_SECRET_PROMPT))
    logging_obj.record_partial_usage_for_failure(recovered, 0.0)

    span: Final = await _fail(logging_obj, exporter, _SYNC_THEN_ASYNC)

    attributes: Final = dict(span.attributes or {})
    assert USAGE_PROVIDER_STATUS_ATTRIBUTE not in attributes
    assert ESTIMATED_INPUT_TOKENS_ATTRIBUTE not in attributes
    assert not any(key in attributes for key in _GEN_AI_USAGE_KEYS)


@pytest.mark.asyncio
async def test_failed_non_chat_span_gets_no_failure_usage_flags(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter],
) -> None:
    otel, exporter = in_memory_otel
    logging_obj: Final = _redacted_logging(otel, list(_SECRET_PROMPT), call_type="aresponses")

    span: Final = await _fail(logging_obj, exporter, _SYNC_THEN_ASYNC)

    attributes: Final = dict(span.attributes or {})
    assert USAGE_PROVIDER_STATUS_ATTRIBUTE not in attributes
    assert ESTIMATED_INPUT_TOKENS_ATTRIBUTE not in attributes


@pytest.mark.parametrize(
    ("api_base", "hostname", "port"),
    [
        ("http://127.0.0.1:abc/v1", "127.0.0.1", None),
        ("http://127.0.0.1:99999/v1", "127.0.0.1", None),
        ("http://[::1/v1", None, None),
        ("http://[not-ipv6]/v1", None, None),
        ("http://127.0.0.1:8080/v1", "127.0.0.1", 8080),
        ("", None, None),
    ],
)
def test_malformed_destination_preserves_other_span_attributes(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter],
    api_base: str,
    hostname: str | None,
    port: int | None,
) -> None:
    otel, exporter = in_memory_otel
    data_dir: Final = Path(__file__).parent / "open_telemetry" / "data"
    captured: Final = json.loads((data_dir / "captured_kwargs.json").read_text())
    kwargs: Final = {
        **captured,
        "standard_logging_object": {**captured["standard_logging_object"], "api_base": api_base},
    }
    response: Final = json.loads((data_dir / "captured_response.json").read_text())

    otel.log_success_event(kwargs, response, _FIXED_START, _FIXED_START + timedelta(seconds=1))

    span: Final = next(span for span in exporter.get_finished_spans() if span.name == LITELLM_REQUEST_SPAN_NAME)
    attributes: Final = dict(span.attributes or {})
    assert attributes["gen_ai.request.model"] == captured["model"]
    assert attributes.get("server.address") == hostname
    assert attributes.get("server.port") == port


def test_successful_span_reports_provider_usage_without_failure_usage_flags(
    in_memory_otel: tuple[OpenTelemetry, InMemorySpanExporter],
) -> None:
    otel, exporter = in_memory_otel
    data_dir: Final = Path(__file__).parent / "open_telemetry" / "data"
    kwargs: Final = {
        **json.loads((data_dir / "captured_kwargs.json").read_text()),
        FAILED_PROMPT_TOKEN_ESTIMATE_KEY: 999,
    }
    response_obj: Final = json.loads((data_dir / "captured_response.json").read_text())

    otel.log_success_event(kwargs, response_obj, _FIXED_START, _FIXED_START + timedelta(seconds=1))

    span_attributes: Final = tuple(dict(span.attributes or {}) for span in exporter.get_finished_spans())
    input_tokens: Final = {attrs.get(SpanAttributes.GEN_AI_USAGE_INPUT_TOKENS.value) for attrs in span_attributes}
    assert response_obj["usage"]["prompt_tokens"] in input_tokens
    assert not any(USAGE_PROVIDER_STATUS_ATTRIBUTE in attrs for attrs in span_attributes)
    assert not any(ESTIMATED_INPUT_TOKENS_ATTRIBUTE in attrs for attrs in span_attributes)


_CHART_QUESTION: Final = {"type": "text", "text": "What does this chart show?"}
_CHART_QUESTION_PART: Final = {"type": "text", "content": "What does this chart show?"}
_CHART_IMAGE: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
_CHART_TOOL_NOTE: Final = {"type": "text", "text": "Rendered the chart."}
_CHART_TOOL_IMAGE: Final = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}
_MESSAGES_WITH_ATTACHMENTS: Final = [
    {
        "role": "user",
        "content": [
            _CHART_QUESTION,
            _CHART_IMAGE,
            {"type": "tool_result", "tool_use_id": "toolu_chart", "content": [_CHART_TOOL_NOTE, _CHART_TOOL_IMAGE]},
        ],
    }
]
_MESSAGES_WITHOUT_ATTACHMENTS: Final = [
    {
        "role": "user",
        "content": [
            _CHART_QUESTION,
            {"type": "tool_result", "tool_use_id": "toolu_chart", "content": [_CHART_TOOL_NOTE]},
        ],
    }
]
_STRIP_SETTING_CASES: Final = pytest.mark.parametrize(
    ("strip", "exported_messages"),
    [(True, _MESSAGES_WITHOUT_ATTACHMENTS), (False, _MESSAGES_WITH_ATTACHMENTS)],
    ids=["strip_on", "strip_off"],
)


def _semantic_log_records(config: OpenTelemetryConfig) -> tuple[ReadableLogRecord, ...]:
    log_exporter: Final = InMemoryLogExporter()
    logger_provider: Final = OTLoggerProvider()
    logger_provider.add_log_record_processor(SimpleLogRecordProcessor(log_exporter))
    otel: Final = OpenTelemetry(config=config, tracer_provider=TracerProvider(), logger_provider=logger_provider)
    span: Final = otel.tracer.start_span("inference")
    otel._emit_semantic_logs(
        {"messages": _MESSAGES_WITH_ATTACHMENTS, "litellm_params": {"custom_llm_provider": "anthropic"}},
        {"choices": []},
        span,
    )
    span.end()
    return tuple(log_exporter.get_finished_logs())


@_STRIP_SETTING_CASES
def test_v1_gen_ai_input_messages_drop_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip: bool, exported_messages: list[dict[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=provider)
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "claude-opus-5-5",
                "messages": _MESSAGES_WITH_ATTACHMENTS,
                "standard_logging_object": {"id": "chart-call", "call_type": "acompletion", "metadata": {}},
            },
            {"model": "claude-opus-5-5", "choices": [], "usage": {}},
        )

    (finished,) = exporter.get_finished_spans()
    assert json.loads(finished.attributes[SpanAttributes.GEN_AI_INPUT_MESSAGES.value]) == [
        {"role": "user", "parts": exported_messages[0]["content"]}
    ]


def test_sdk_message_objects_are_still_recorded_once_strip_base64_files_from_logs_converts_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", True)
    assistant_turn: Final = ResponseOutputMessage(
        id="msg_1",
        role="assistant",
        status="completed",
        type="message",
        content=[ResponseOutputText(type="output_text", text="blue", annotations=[])],
    )
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=provider)
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "a color"}, assistant_turn, {"role": "user", "content": "why"}],
                "standard_logging_object": {"id": "multi-turn", "call_type": "aresponses", "metadata": {}},
            },
            {"model": "gpt-4o-mini", "choices": [], "usage": {}},
        )

    (finished,) = exporter.get_finished_spans()
    recorded: Final = json.loads(finished.attributes[SpanAttributes.GEN_AI_INPUT_MESSAGES.value])
    assert [message["role"] for message in recorded] == ["user", "assistant", "user"], recorded


@pytest.mark.parametrize(("strip", "exported_parts"), [(True, [_CHART_QUESTION_PART]), (False, [_CHART_QUESTION_PART, _CHART_IMAGE])])
def test_system_instructions_drop_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip: bool, exported_parts: list[dict[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=provider)
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "claude-opus-5-5",
                "system": [_CHART_QUESTION, _CHART_IMAGE],
                "standard_logging_object": {"id": "chart-call", "call_type": "acompletion", "metadata": {}},
            },
            {"model": "claude-opus-5-5", "choices": [], "usage": {}},
        )

    (finished,) = exporter.get_finished_spans()
    assert json.loads(finished.attributes[SpanAttributes.GEN_AI_SYSTEM_INSTRUCTIONS.value]) == [
        {"role": "system", "parts": exported_parts}
    ]


@pytest.mark.parametrize(
    "system", ["You are a helpful assistant.", [{"type": "text", "text": "You are a helpful assistant."}]]
)
def test_system_instructions_hide_the_system_kwarg_when_the_request_asks_for_redaction(system: object) -> None:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(tracer_provider=provider)
    with provider.get_tracer(__name__).start_as_current_span("inference") as span:
        otel.set_attributes(
            span,
            {
                "model": "claude-opus-5-5",
                "system": system,
                "litellm_params": {"metadata": {"headers": {"litellm-enable-message-redaction": "true"}}},
                "standard_logging_object": {"id": "redacted-call", "call_type": "acompletion", "metadata": {}},
            },
            {"model": "claude-opus-5-5", "choices": [], "usage": {}},
        )

    (finished,) = exporter.get_finished_spans()
    assert finished.attributes[SpanAttributes.GEN_AI_SYSTEM_INSTRUCTIONS.value] == "redacted-by-litellm"


@_STRIP_SETTING_CASES
def test_prompt_events_drop_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip: bool, exported_messages: list[dict[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    monkeypatch.delenv("OTEL_SEMCONV_STABILITY_OPT_IN", raising=False)

    records: Final = _semantic_log_records(OpenTelemetryConfig(exporter="console", enable_events=True))

    assert [
        record.log_record.body
        for record in records
        if (record.log_record.attributes or {}).get("event_name") == "gen_ai.content.prompt"
    ] == exported_messages


@_STRIP_SETTING_CASES
def test_semconv_inference_event_drops_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip: bool, exported_messages: list[dict[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)

    (record,) = _semantic_log_records(
        OpenTelemetryConfig(
            exporter="console",
            enable_events=True,
            semconv_stability_opt_in={OTELSemconvCategory.GEN_AI_LATEST_EXPERIMENTAL},
        )
    )

    assert json.loads(str((record.log_record.attributes or {})["gen_ai.input.messages"])) == [
        {"role": "user", "parts": exported_messages[0]["content"]}
    ]


@pytest.mark.parametrize("strip", [True, False])
def test_raw_request_span_leaves_out_the_provider_body_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip: bool
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    contents: Final = [{"role": "user", "parts": [{"inline_data": {"mime_type": "image/png", "data": "QUJD"}}]}]

    with provider.get_tracer(__name__).start_as_current_span("raw_gen_ai_request") as span:
        OpenTelemetry(tracer_provider=provider).set_raw_request_attributes(
            span,
            {
                "litellm_params": {"custom_llm_provider": "gemini"},
                "additional_args": {"complete_input_dict": {"contents": contents}},
                "original_response": '{"responseId": "r1"}',
            },
            None,
        )

    (raw,) = exporter.get_finished_spans()
    assert set(raw.attributes or {}) == {"llm.gemini.responseId"} | (set() if strip else {"llm.gemini.contents"})


class _ErrorLogRecorder(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.messages: tuple[str, ...] = ()

    def emit(self, record: logging.LogRecord) -> None:
        self.messages = (*self.messages, record.getMessage())


def _speech_result() -> HttpxBinaryResponseContent[httpx.Response]:
    return HttpxBinaryResponseContent(
        httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=b"audio"),
        usage=Usage(prompt_tokens=12, completion_tokens=0, total_tokens=12),
    )


def _ocr_result() -> OCRResponse:
    return OCRResponse(
        pages=[OCRPage(index=0, markdown="page", dimensions=OCRPageDimensions(dpi=72, height=10, width=10))],
        model="mistral-ocr-latest",
        usage_info=OCRUsageInfo(pages_processed=1, doc_size_bytes=10),
    )


def _search_result() -> SearchResponse:
    return SearchResponse(results=[SearchResult(title="title", url="https://search.example/a", snippet="snippet")])


def _agent_message_result() -> LiteLLMSendMessageResponse:
    return LiteLLMSendMessageResponse(
        id="agent-message", result={"parts": [{"kind": "text", "text": "hello"}]}, usage={"total_tokens": 7}
    )


_RESULTS_WITHOUT_DICT_ACCESS: Final = (
    pytest.param("speech", _speech_result, "speech", id="speech"),
    pytest.param("ocr", _ocr_result, "ocr", id="ocr"),
    pytest.param("search", _search_result, "search", id="search"),
    pytest.param("send_message", _agent_message_result, "agent-message", id="agent_message"),
)

_BUILDERS_WITHOUT_DICT_ACCESS: Final = tuple(
    pytest.param(*result.values[:2], id=result.id) for result in _RESULTS_WITHOUT_DICT_ACCESS
)


@dataclass(frozen=True, slots=True)
class _LoggedSignals:
    spans: tuple[ReadableSpan, ...]
    metrics: InMemoryMetricReader
    events: tuple[Mapping[str, object], ...]
    event_bodies: tuple[object, ...]
    errors: tuple[str, ...]


async def _otel_signals_for(
    call_type: str,
    served: object,
    *,
    sync: bool,
    semconv: frozenset[OTELSemconvCategory] = frozenset(),
    capture_message_content: str | None = None,
    duration: timedelta = timedelta(),
    first_token_after: timedelta | None = None,
) -> _LoggedSignals:
    span_exporter: Final = InMemorySpanExporter()
    tracer_provider: Final = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    metric_reader: Final = InMemoryMetricReader()
    log_exporter: Final = InMemoryLogRecordExporter()
    logger_provider: Final = OTLoggerProvider()
    logger_provider.add_log_record_processor(SimpleLogRecordProcessor(log_exporter))
    with patch.dict(os.environ, {"OTEL_SEMCONV_STABILITY_OPT_IN": ""}):
        otel: Final = OpenTelemetry(
            config=OpenTelemetryConfig(
                exporter="console",
                enable_metrics=True,
                enable_events=True,
                semconv_stability_opt_in=set(semconv),
                capture_message_content=capture_message_content,
            ),
            tracer_provider=tracer_provider,
            meter_provider=MeterProvider(metric_readers=[metric_reader]),
            logger_provider=logger_provider,
        )
    logging_obj: Final = LitellmLogging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type=call_type,
        start_time=_FIXED_START,
        litellm_call_id=call_type,
        function_id=call_type,
        dynamic_success_callbacks=[otel] if sync else None,
        dynamic_async_success_callbacks=None if sync else [otel],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {}},
        custom_llm_provider="openai",
    )
    if first_token_after is not None:
        logging_obj.update_completion_start_time(_FIXED_START + first_token_after)
    errors: Final = _ErrorLogRecorder()
    verbose_logger.addHandler(errors)
    try:
        if sync:
            logging_obj.success_handler(result=served, start_time=_FIXED_START, end_time=_FIXED_START + duration)
        else:
            await logging_obj.async_success_handler(
                result=served, start_time=_FIXED_START, end_time=_FIXED_START + duration
            )
    finally:
        verbose_logger.removeHandler(errors)
    return _LoggedSignals(
        spans=tuple(span_exporter.get_finished_spans()),
        metrics=metric_reader,
        events=tuple(dict(record.log_record.attributes or {}) for record in log_exporter.get_finished_logs()),
        event_bodies=tuple(record.log_record.body for record in log_exporter.get_finished_logs()),
        errors=errors.messages,
    )


def _histogram_points(reader: InMemoryMetricReader, name: str) -> tuple[object, ...]:
    data: Final = reader.get_metrics_data()
    assert data is not None
    scopes: Final = chain.from_iterable(resource.scope_metrics for resource in data.resource_metrics)
    metrics: Final = chain.from_iterable(scope.metrics for scope in scopes)
    return tuple(chain.from_iterable(metric.data.data_points for metric in metrics if metric.name == name))


def _token_usage_by_type(reader: InMemoryMetricReader) -> Mapping[object, object]:
    return {
        getattr(point, "attributes", {}).get("gen_ai.token.type"): getattr(point, "sum", None)
        for point in _histogram_points(reader, "gen_ai.client.token.usage")
    }


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
@pytest.mark.parametrize(("call_type", "build_served", "response_id"), _RESULTS_WITHOUT_DICT_ACCESS)
async def test_otel_records_the_call_id_response_id_and_operation_of_a_result_without_dict_access(
    call_type: str, build_served: Callable[[], object], response_id: str, sync: bool
) -> None:
    logged: Final = await _otel_signals_for(call_type, build_served(), sync=sync)

    (request_span,) = (span for span in logged.spans if span.name == LITELLM_REQUEST_SPAN_NAME)
    attributes: Final = request_span.attributes or {}
    assert attributes.get("litellm.call_id") == call_type
    assert attributes.get("gen_ai.response.id") == response_id
    assert attributes.get("gen_ai.operation.name") == call_type
    assert logged.errors == ()


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state")
@pytest.mark.asyncio
async def test_otel_records_the_model_an_ocr_result_names() -> None:
    served: Final = _ocr_result()

    logged: Final = await _otel_signals_for("ocr", served, sync=False)

    (request_span,) = (span for span in logged.spans if span.name == LITELLM_REQUEST_SPAN_NAME)
    assert (request_span.attributes or {}).get("gen_ai.response.model") == served.model


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "build_served", "token_counts"),
    [
        pytest.param("speech", _speech_result, {"input": 12, "output": 0}, id="speech"),
        pytest.param("send_message", _agent_message_result, {"input": 0, "output": 0}, id="agent_message"),
    ],
)
async def test_otel_token_usage_metric_reads_the_usage_of_a_result_without_dict_access(
    call_type: str, build_served: Callable[[], object], token_counts: Mapping[str, int]
) -> None:
    logged: Final = await _otel_signals_for(call_type, build_served(), sync=False)

    assert _token_usage_by_type(logged.metrics) == token_counts
    assert logged.errors == ()


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("semconv", "event_names"),
    [
        pytest.param(frozenset(), ("gen_ai.content.prompt",), id="legacy"),
        pytest.param(
            frozenset({OTELSemconvCategory.GEN_AI_LATEST_EXPERIMENTAL}),
            ("gen_ai.client.inference.operation.details",),
            id="latest_semconv",
        ),
    ],
)
@pytest.mark.parametrize(("call_type", "build_served"), _BUILDERS_WITHOUT_DICT_ACCESS)
async def test_otel_events_for_a_result_without_dict_access_log_the_request_without_an_error(
    call_type: str,
    build_served: Callable[[], object],
    semconv: frozenset[OTELSemconvCategory],
    event_names: tuple[str, ...],
) -> None:
    logged: Final = await _otel_signals_for(call_type, build_served(), sync=False, semconv=semconv)

    assert tuple(event.get("event_name") for event in logged.events) == event_names
    assert logged.errors == ()


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state")
@pytest.mark.asyncio
async def test_otel_records_no_time_per_output_token_for_a_speech_result_without_output_tokens() -> None:
    logged: Final = await _otel_signals_for(
        "speech",
        _speech_result(),
        sync=False,
        duration=timedelta(seconds=1),
        first_token_after=timedelta(milliseconds=500),
    )

    assert _histogram_points(logged.metrics, "gen_ai.server.time_per_output_token") == ()
    assert logged.errors == ()


def _chat_result() -> ModelResponse:
    return ModelResponse(
        id="chatcmpl-events",
        model="gpt-5.6",
        choices=[
            Choices(index=0, finish_reason="stop", message=Message(role="assistant", content="hello")),
            Choices(index=1, finish_reason="length", message=Message(role="assistant", content=None)),
        ],
        usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )


def _chat_result_dict_without_roles() -> Mapping[str, object]:
    return {
        "id": "chatcmpl-events",
        "model": "gpt-5.6",
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"content": "hello"}},
            {"index": 1, "finish_reason": "length", "message": {}},
        ],
    }


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "build_served",
    [pytest.param(_chat_result, id="model_response"), pytest.param(_chat_result_dict_without_roles, id="dict")],
)
@pytest.mark.parametrize(
    ("capture", "attribute_content", "body_content"),
    [
        pytest.param("SPAN_AND_EVENT", {"message.content": "hello"}, {"content": "hello"}, id="content_captured"),
        pytest.param("NO_CONTENT", {}, {}, id="content_left_out"),
    ],
)
async def test_otel_legacy_completion_events_describe_each_choice_of_a_chat_result(
    build_served: Callable[[], object],
    capture: str,
    attribute_content: Mapping[str, str],
    body_content: Mapping[str, str],
) -> None:
    logged: Final = await _otel_signals_for(
        "acompletion", build_served(), sync=False, capture_message_content=capture
    )

    completions: Final = tuple(
        (attributes, body)
        for attributes, body in zip(logged.events, logged.event_bodies, strict=True)
        if attributes.get("event_name") == "gen_ai.content.completion"
    )
    assert completions == (
        (
            {
                "event_name": "gen_ai.content.completion",
                "gen_ai.system": "openai",
                "index": 0,
                "finish_reason": "stop",
                **attribute_content,
            },
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **body_content}},
        ),
        (
            {"event_name": "gen_ai.content.completion", "gen_ai.system": "openai", "index": 1, "finish_reason": "length"},
            {"index": 1, "finish_reason": "length", "message": {"role": "assistant"}},
        ),
    )
    assert logged.errors == ()


def _llm_span_models(span_exporter: InMemorySpanExporter) -> list[tuple[object, object, object]]:
    return sorted(
        (
            (
                span.attributes.get("litellm.cache_hit"),
                span.attributes.get("gen_ai.response.cached"),
                span.attributes.get("gen_ai.request.model"),
            )
            for span in span_exporter.get_finished_spans()
            if "litellm.cache_hit" in (span.attributes or {})
        ),
        key=str,
    )


@pytest.fixture
def cached_otel_spans(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    from litellm.caching.caching import Cache

    span_exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [OpenTelemetry(tracer_provider=provider)])
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    return span_exporter


def test_sync_cache_hit_span_reports_the_same_request_model_as_the_miss(
    cached_otel_spans: InMemorySpanExporter,
) -> None:
    for _ in range(2):
        litellm.completion(model="openai/gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], mock_response="x")

    deadline: Final = time.monotonic() + 10
    while len(_llm_span_models(cached_otel_spans)) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)

    assert _llm_span_models(cached_otel_spans) == [(False, None, "gpt-4o-mini"), (True, True, "gpt-4o-mini")]


@pytest.mark.asyncio
async def test_async_cache_hit_span_keeps_a_model_name_that_starts_with_its_provider(
    cached_otel_spans: InMemorySpanExporter,
) -> None:
    for _ in range(2):
        await litellm.acompletion(
            model="openrouter/openrouter/auto", messages=[{"role": "user", "content": "hi"}], mock_response="x"
        )
        await asyncio.sleep(0.5)

    deadline: Final = time.monotonic() + 10
    while len(_llm_span_models(cached_otel_spans)) < 2 and time.monotonic() < deadline:
        await asyncio.sleep(0.05)

    assert _llm_span_models(cached_otel_spans) == [(False, None, "openrouter/auto"), (True, True, "openrouter/auto")]
